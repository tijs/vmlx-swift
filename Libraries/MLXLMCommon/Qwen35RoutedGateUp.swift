// SPDX-License-Identifier: Apache-2.0
// Adapted from oMLX 0.8.4's qwen35_moe_routed_decode and Apple's MLX qmv_fast.
import Foundation
import MLX

enum Qwen35RoutedGateUp {
    static let enabled = ProcessInfo.processInfo.environment["VMLX_QWEN35_ROUTED_GATE_UP"] == "1"

    private static let reportActive: Void = {
        RuntimeDiagnostics.write(Data("[Qwen35] Q4 routed gate/up and SwiGLU active\n".utf8))
    }()

    private static let kernel = MLXFast.metalKernel(
        name: "vmlx_qwen35_routed_gate_up_q4", inputNames: ["x", "w", "scales", "biases", "ids"],
        outputNames: ["out"], source: """
            const uint lane = thread_index_in_simdgroup;
            const uint block = threadgroup_position_in_grid.y;
            const uint slot = block / 128;
            const uint first = (block % 128) * 4 + simdgroup_index_in_threadgroup * 2;
            const uint expertBase = uint(ids[slot]) * 1024;
            float acc[4] = {};
            for (uint k = lane * 16; k < 2048; k += 512) {
                float v[16], sum = 0;
                for (uint i = 0; i < 16; i += 4) {
                    sum += float(x[k+i]) + float(x[k+i+1]) + float(x[k+i+2]) + float(x[k+i+3]);
                    v[i] = float(x[k+i]);
                    v[i+1] = float(x[k+i+1]) / 16;
                    v[i+2] = float(x[k+i+2]) / 256;
                    v[i+3] = float(x[k+i+3]) / 4096;
                }
                for (uint r = 0; r < 4; ++r) {
                    const uint row = expertBase + first + (r % 2) + (r / 2) * 512;
                    const device ushort* weights = (const device ushort*)w + row * 512 + k / 4;
                    float dot = 0;
                    for (uint i = 0; i < 4; ++i) {
                        ushort q = weights[i];
                        dot += v[i*4] * (q & 15) + v[i*4+1] * (q & 240)
                             + v[i*4+2] * (q & 3840) + v[i*4+3] * (q & 61440);
                    }
                    uint group = row * 32 + k / 64;
                    acc[r] += float(scales[group]) * dot + sum * float(biases[group]);
                }
            }
            for (uint r = 0; r < 4; ++r) acc[r] = simd_sum(acc[r]);
            if (lane == 0) {
                for (uint r = 0; r < 2; ++r) {
                    T g = T(acc[r]);
                    auto y = 1 / (1 + metal::precise::exp(metal::abs(g)));
                    T sigmoid = (g < 0) ? y : 1 - y;
                    T silu = g * sigmoid;
                    out[slot * 512 + first + r] = silu * T(acc[r+2]);
                }
            }
            """)

    static func apply(_ input: MLXArray, indices: MLXArray, weight: MLXArray,
                      scales: MLXArray, biases: MLXArray) -> MLXArray? {
        guard Device.defaultDevice().deviceType == .gpu, !CompiledDecodeTrace.isActive,
              input.shape == [1, 1, 2048], input.dtype == .bfloat16,
              indices.shape == [1, 1, 8], indices.dtype == .uint32 || indices.dtype == .int32,
              weight.shape == [256, 1024, 256], weight.dtype == .uint32,
              scales.shape == [256, 1024, 32], biases.shape == scales.shape,
              scales.dtype == input.dtype, biases.dtype == input.dtype else { return nil }
        _ = reportActive
        return kernel([input, weight, scales, biases, indices], template: [("T", input.dtype)],
                      grid: (32, 2 * 8 * 128, 1), threadGroup: (32, 2, 1),
                      outputShapes: [[1, 1, 8, 1, 512]], outputDTypes: [input.dtype])[0]
    }
}
