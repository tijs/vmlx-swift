// SPDX-License-Identifier: Apache-2.0
import MLX
@testable import MLXLMCommon
import Testing

@Suite("Qwen Q4 routed down projection", .serialized)
struct Qwen35RoutedDownTests {
    @Test func matchesGatherAndSlotOrderedReduction() throws {
        let weights = MLXRandom.normal([8, 2048, 512], key: MLXRandom.key(41)).asType(.bfloat16)
        let (packed, scales, optionalBiases) = quantized(weights, groupSize: 64, bits: 4)
        let biases = try #require(optionalBiases)
        let inputs = MLXRandom.normal([1, 1, 8, 1, 512], key: MLXRandom.key(42)).asType(.bfloat16)
        let ids = MLXArray([UInt32(7), 1, 3, 0, 5, 2, 4, 6], [1, 1, 8])
        let projected = gatherQuantizedMM(
            inputs, packed, scales: scales, biases: biases, rhsIndices: ids,
            transpose: true, groupSize: 64, bits: 4
        ).squeezed(axis: -2)
        for weights: [Float] in [[1, 0, 0, 0, 0, 0, 0, 0],
                                 [0.17, 0.04, 0.05, 0.33, 0.08, 0.15, 0.11, 0.07]] {
            let scores = MLXArray(weights, [1, 1, 8]).asType(.bfloat16)
            let expected = (projected * scores.expandedDimensions(axis: -1)).sum(axis: -2)
            let result = Qwen35RoutedDown.reduce(inputs, indices: ids, scores: scores,
                                                 weight: packed, scales: scales, biases: biases)
            #expect(result.shape == expected.shape)
            #expect(result.asData(access: .copy).data == expected.asData(access: .copy).data)
        }
    }
}
