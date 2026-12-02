// SPDX-License-Identifier: Apache-2.0
import Foundation
import MLX
import MLXFast

// One-row expert combine adapted from oMLX v0.8.4 qwen35_moe_router.py (Apache-2.0).
package enum Qwen35DecodeCombine {
    static let enabled = ProcessInfo.processInfo.environment["VMLX_QWEN35_FUSED_COMBINE"] == "1"
    private static let kernel = MLXFast.metalKernel(
        name: "vmlx_qwen35_decode_combine",
        inputNames: ["routed", "scores", "shared", "gate"], outputNames: ["out"],
        source: """
            const uint h = thread_position_in_grid.x;
            if (h >= uint(H)) return;
            const device T* rp = routed + h;
            T lane[8];
            for (int l = 0; l < 8; ++l) {
                lane[l] = T(0.0f);
            }
            for (int j = 0; j < K; ++j) {
                const T p = T(float(rp[j * H]) * float(scores[j]));
                lane[j % 8] = T(float(p) + float(lane[j % 8]));
            }
            T acc = lane[0];
            for (int l = 1; l < 8; ++l) {
                acc = T(float(lane[l]) + float(acc));
            }
            T s;
            if constexpr (metal::is_same<T, half>::value) {
                const T g = gate[0];
                auto y = 1 / (1 + metal::precise::exp(metal::abs(g)));
                s = (g < 0) ? y : 1 - y;
            } else {
                const float g = float(gate[0]);
                const T e = T(1.0f + float(T(metal::precise::exp(metal::abs(g)))));
                const T y = T(metal::precise::divide(1.0f, float(e)));
                s = g < 0.0f ? y : T(1.0f - float(y));
            }
            const T sh = T(float(s) * float(shared[h]));
            out[h] = T(float(acc) + float(sh));
        """)
    package static func apply(_ routed: MLXArray, scores: MLXArray,
                              shared: MLXArray, gate: MLXArray) -> MLXArray? {
        guard enabled, !CompiledDecodeTrace.isActive, Device.defaultDevice().deviceType == .gpu,
              routed.ndim == 4, routed.dim(0) == 1, routed.dim(1) == 1,
              routed.dtype == .bfloat16 || routed.dtype == .float16,
              shared.dtype == routed.dtype, gate.dtype == routed.dtype, scores.dtype == routed.dtype
        else { return nil }
        let topK = routed.dim(2), hidden = routed.dim(3)
        guard topK == 8 || topK == 10, scores.shape == [1, 1, topK],
              shared.shape == [1, 1, hidden], gate.shape == [1, 1, 1] else { return nil }
        return kernel([routed, scores, shared, gate],
                      template: [("T", routed.dtype), ("K", topK), ("H", hidden)],
                      grid: (hidden, 1, 1), threadGroup: (min(256, hidden), 1, 1),
                      outputShapes: [shared.shape], outputDTypes: [routed.dtype])[0]
    }
}
