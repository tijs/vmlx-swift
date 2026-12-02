// SPDX-License-Identifier: Apache-2.0
import Foundation
import MLX
import MLXFast

// Combine sorted expert outputs directly, retaining the ordinary BF16
// product rounding and the eight-expert reduction order.
package enum Qwen35PrefillCombine {
    package static let enabled = ProcessInfo.processInfo.environment["VMLX_QWEN35_PREFILL_COMBINE"] == "1"

    private static let report: Void =
        RuntimeDiagnostics.write(Data("[Qwen35] sorted prefill expert reduction active\n".utf8))

    private static let kernel = MLXFast.metalKernel(
        name: "vmlx_qwen35_sorted_prefill_combine",
        inputNames: ["sorted", "inverse", "scores"], outputNames: ["out"],
        source: """
            const uint channel = thread_position_in_grid.x;
            const uint token = thread_position_in_grid.y;
            T result = T(0);
            for (uint choice = 0; choice < 8; ++choice) {
                const uint slot = token * 8 + choice;
                const uint row = uint(inverse[slot]);
                const T product = T(float(sorted[row * H + channel]) * float(scores[slot]));
                result = T(float(result) + float(product));
            }
            out[token * H + channel] = result;
            """)
    static func apply(_ sorted: MLXArray, inverse: MLXArray, scores: MLXArray) -> MLXArray {
        let tokens = scores.dim(1), hidden = sorted.dim(-1)
        _ = report
        return kernel([sorted, inverse, scores.asType(sorted.dtype)],
                      template: [("T", sorted.dtype), ("H", hidden)],
                      grid: (hidden, tokens, 1), threadGroup: (128, 1, 1),
                      outputShapes: [[1, tokens, hidden]], outputDTypes: [sorted.dtype])[0]
    }
}
