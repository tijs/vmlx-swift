// SPDX-License-Identifier: Apache-2.0
// The 3-bit unpack and reduction order follow MLX quantized.h, qmv_fast_impl.
import Foundation
import MLX

package enum Qwen35Q3GateUp {
    static let enabled = ProcessInfo.processInfo.environment["VMLX_QWEN35_Q3_ROUTED_GATE_UP"] == "1"
    private static let reportActive: Void = {
        RuntimeDiagnostics.write(Data("[Qwen35] Q3 routed gate/up and SwiGLU active\n".utf8))
    }()

    package static let reduceEnabled = ProcessInfo.processInfo.environment["VMLX_QWEN35_Q3_ROUTED_DOWN"] == "1"
    private static let reportDown: Void = {
        RuntimeDiagnostics.write(Data("[Qwen35] Q3 routed down and weighted sum active\n".utf8))
    }()

    private static let header = """
        template<class T>
        inline float q3_load(const device T* x, thread float* v) {
            float sum = 0;
            for (uint i = 0; i < 16; i += 8) {
                const device T* xi = x + i;
                sum += float(xi[0]) + float(xi[1]) + float(xi[2]) + float(xi[3])
                     + float(xi[4]) + float(xi[5]) + float(xi[6]) + float(xi[7]);
                v[i] = float(xi[0]); v[i+1] = float(xi[1])/8;
                v[i+2] = float(xi[2])/64; v[i+3] = float(xi[3])/2;
                v[i+4] = float(xi[4])/16; v[i+5] = float(xi[5])/128;
                v[i+6] = float(xi[6])/4; v[i+7] = float(xi[7])/32;
            }
            return sum;
        }
        inline float q3_dot(const device uchar* weights, const thread float* v) {
            float dot = 0;
            for (uint pack = 0; pack < 2; ++pack) {
                const device uchar* q = weights + pack * 3;
                const thread float* a = v + pack * 8;
                dot += (q[0] & 7) * a[0]; dot += (q[0] & 56) * a[1];
                dot += (q[0] & 192) * a[2]; dot += (q[1] & 1) * (a[2] * 256);
                dot += (q[1] & 14) * a[3]; dot += (q[1] & 112) * a[4];
                dot += (q[1] & 128) * a[5]; dot += (q[2] & 3) * (a[5] * 256);
                dot += (q[2] & 28) * a[6]; dot += (q[2] & 224) * a[7];
            }
            return dot;
        }
        """

    private static let kernel = MLXFast.metalKernel(
        name: "vmlx_qwen35_q3_gate_up", inputNames: ["x", "w", "scales", "biases", "ids"],
        outputNames: ["out"], source: """
            const uint lane = thread_index_in_simdgroup;
            const uint block = threadgroup_position_in_grid.y;
            const uint slot = block / 128;
            const uint first = (block % 128) * 4 + simdgroup_index_in_threadgroup * 2;
            const uint base = uint(ids[slot]) * 1024 + first;
            float acc[4] = {};
            for (uint k = lane * 16; k < 2048; k += 512) {
                float v[16];
                float sum = q3_load(x + k, v);
                for (uint r = 0; r < 4; ++r) {
                    const uint row = base + r % 2 + (r / 2) * 512;
                    const device uchar* weights = (const device uchar*)w + row * 768 + (k / 8) * 3;
                    float dot = q3_dot(weights, v);
                    const uint group = row * 32 + k / 64;
                    acc[r] += float(scales[group]) * dot + sum * float(biases[group]);
                }
            }
            for (uint r = 0; r < 4; ++r) acc[r] = simd_sum(acc[r]);
            if (lane == 0) {
                for (uint r = 0; r < 2; ++r) {
                    const T g = T(acc[r]);
                    auto y = 1 / (1 + metal::precise::exp(metal::abs(g)));
                    T sigmoid = (g < 0) ? y : 1 - y;
                    T silu = g * sigmoid;
                    out[slot * 512 + first + r] = silu * T(acc[r+2]);
                }
            }
            """, header: header)

    static func apply(_ x: MLXArray, indices: MLXArray, weight: MLXArray,
                      scales: MLXArray, biases: MLXArray) -> MLXArray? {
        guard enabled, Device.defaultDevice().deviceType == .gpu, !CompiledDecodeTrace.isActive,
              x.shape == [1, 1, 2048], x.dtype == .bfloat16,
              indices.shape == [1, 1, 8], indices.dtype == .uint32 || indices.dtype == .int32,
              weight.shape == [256, 1024, 192], weight.dtype == .uint32,
              scales.shape == [256, 1024, 32], scales.dtype == x.dtype,
              biases.shape == scales.shape, biases.dtype == x.dtype else { return nil }
        _ = reportActive
        return kernel([x, weight, scales, biases, indices], template: [("T", x.dtype)],
                      grid: (32, 2048, 1), threadGroup: (32, 2, 1),
                      outputShapes: [[1, 1, 8, 1, 512]], outputDTypes: [x.dtype])[0]
    }

    private static let downKernel = MLXFast.metalKernel(
        name: "vmlx_qwen35_q3_routed_down", inputNames: ["x", "w", "scales", "biases", "ids", "scores"],
        outputNames: ["out"], source: """
            const uint lane = thread_index_in_simdgroup;
            const uint slot = simdgroup_index_in_threadgroup;
            const uint h = threadgroup_position_in_grid.y * 2;
            const uint row = uint(ids[slot]) * 2048 + h;
            const uint k = lane * 16;
            float v[16];
            float sum = q3_load(x + slot * 512 + k, v);
            threadgroup T weighted[8][2];
            for (uint r = 0; r < 2; ++r) {
                const device uchar* weights = (const device uchar*)w + (row+r) * 192 + (k/8) * 3;
                const uint group = (row+r) * 8 + k/64;
                float dot = q3_dot(weights, v);
                float result = simd_sum(float(scales[group])*dot + sum*float(biases[group]));
                if (lane == 0) weighted[slot][r] = T(float(T(result))*float(scores[slot]));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (slot == 0 && lane < 2) {
                T acc = weighted[0][lane];
                for (uint j = 1; j < 8; ++j) acc = T(float(weighted[j][lane]) + float(acc));
                out[h + lane] = acc;
            }
            """, header: header)

    static func reduce(_ x: MLXArray, indices: MLXArray, scores: MLXArray, down: QuantizedSwitchLinear) -> MLXArray? {
        guard reduceEnabled, x.shape == [1,1,8,1,512], x.dtype == .bfloat16,
              scores.shape == [1,1,8], scores.dtype == x.dtype,
              down.bits == 3, down.groupSize == 64, down.mode == .affine, down.bias == nil,
              down.weight.shape == [256,2048,48], down.weight.dtype == .uint32,
              down.scales.shape == [256,2048,8], down.scales.dtype == x.dtype,
              let biases = down.biases, biases.shape == down.scales.shape, biases.dtype == x.dtype else { return nil }
        _ = reportDown
        return downKernel([x, down.weight, down.scales, biases, indices, scores], template: [("T", x.dtype)],
                          grid: (32, 8192, 1), threadGroup: (32, 8, 1),
                          outputShapes: [[1,1,2048]], outputDTypes: [x.dtype])[0]
    }
}
