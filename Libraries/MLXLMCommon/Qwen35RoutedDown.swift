// SPDX-License-Identifier: Apache-2.0
// Based on the qmv_fast accumulation and down/combine in oMLX 0.8.4.
import Foundation
import MLX

package enum Qwen35RoutedDown {
    package static let enabled = ProcessInfo.processInfo.environment["VMLX_QWEN35_ROUTED_DOWN"] == "1"

    // One simdgroup per selected expert. Every group computes the same two
    // output coordinates, so the routing reduction needs no global temporary.
    private static let reportActive: Void = {
        RuntimeDiagnostics.write(Data("[Qwen35] Q4 routed down and weighted sum active\n".utf8))
    }()

    private static let kernel = MLXFast.metalKernel(
        name: "vmlx_qwen35_down_sum_q4", inputNames: ["x", "w", "scales", "biases", "ids", "scores"],
        outputNames: ["out"], source: """
            const uint lane = thread_index_in_simdgroup;
            const uint slot = simdgroup_index_in_threadgroup;
            const uint h = threadgroup_position_in_grid.y * 2;
            const uint row = uint(ids[slot]) * 2048 + h;
            const uint k = lane * 16;
            float v[16], sum = 0;
            for (uint i = 0; i < 16; i += 4) {
                const device T* xi = x + slot * 512 + k + i;
                sum += float(xi[0]) + float(xi[1]) + float(xi[2]) + float(xi[3]);
                v[i] = float(xi[0]);
                v[i+1] = float(xi[1]) / 16;
                v[i+2] = float(xi[2]) / 256;
                v[i+3] = float(xi[3]) / 4096;
            }
            threadgroup T weighted[8][2];
            for (uint r = 0; r < 2; ++r) {
                const device ushort* weights = (const device ushort*)w + (row + r) * 128 + k / 4;
                float dot = 0;
                for (uint i = 0; i < 4; ++i) {
                    ushort q = weights[i];
                    dot += v[i*4] * (q & 15) + v[i*4+1] * (q & 240)
                         + v[i*4+2] * (q & 3840) + v[i*4+3] * (q & 61440);
                }
                uint group = (row + r) * 8 + k / 64;
                float result = simd_sum(float(scales[group]) * dot + sum * float(biases[group]));
                if (lane == 0) weighted[slot][r] = T(float(T(result)) * float(scores[slot]));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (slot == 0 && lane < 2) {
                T acc = weighted[0][lane];
                for (uint j = 1; j < 8; ++j) acc = T(float(weighted[j][lane]) + float(acc));
                out[h + lane] = acc;
            }
            """)

    static func reduce(_ activated: MLXArray, indices: MLXArray, scores: MLXArray,
                       weight: MLXArray, scales: MLXArray, biases: MLXArray) -> MLXArray {
        _ = reportActive
        return kernel([activated, weight, scales, biases, indices, scores], template: [("T", activated.dtype)],
               grid: (32, 8 * 1024, 1), threadGroup: (32, 8, 1),
               outputShapes: [[1, 1, 2048]], outputDTypes: [activated.dtype])[0]
    }
}
