#if canImport(Darwin)
import Foundation
import MLX
import MLXLLM
import XCTest

@testable import MLXLMCommon

final class ActiveKVCausalAttentionTests: XCTestCase {
    func testTextModelSpillsFullAttentionAndRetainsRecurrentState() throws {
        try Device.withDefaultDevice(.cpu) {
            let config = try JSONDecoder().decode(Qwen35TextConfiguration.self, from: Data("""
                {
                  "hidden_size": 32, "num_hidden_layers": 4, "intermediate_size": 64,
                  "num_attention_heads": 4, "num_key_value_heads": 2,
                  "linear_num_value_heads": 4, "linear_num_key_heads": 2,
                  "linear_key_head_dim": 8, "linear_value_head_dim": 8,
                  "linear_conv_kernel_dim": 4, "head_dim": 8, "full_attention_interval": 4,
                  "vocab_size": 32, "partial_rotary_factor": 1.0
                }
                """.utf8))
            let model = Qwen35TextModel(config)
            let geometry = try XCTUnwrap(model.activeKVSpillGeometry)
            XCTAssertEqual(geometry.diskBytesPerToken, 2 * 8 * 2 * 4)
            XCTAssertGreaterThan(geometry.residentBytesPerToken, geometry.diskBytesPerToken)
            XCTAssertGreaterThan(try XCTUnwrap(geometry.residentBytes(forTokens: 8)),
                                 try XCTUnwrap(geometry.residentBytes(forTokens: 6)))

            let resident = model.newCache(parameters: nil)
            let spill = try model.newSpillCache(
                parameters: nil, directory: FileManager.default.temporaryDirectory,
                pageTokens: 2, byteLimit: 4096)
            XCTAssertEqual(spill.filter { $0 is MambaCache }.count, 3)
            for tokens: [Int32] in [[4, 7, 9], [12, 11], [10]] {
                let input = LMInput.Text(tokens: MLXArray(tokens, [1, tokens.count]))
                let expected = try model.generationForward(input, cache: resident, state: nil).logits
                let actual = try model.generationForward(input, cache: spill, state: nil).logits
                XCTAssertEqual(actual.shape, expected.shape)
                XCTAssertEqual(actual.asArray(Float.self), expected.asArray(Float.self))
                for (streamed, dense) in zip(spill, resident) {
                    XCTAssertEqual(streamed.offset, dense.offset)
                }
            }
            let usage = try XCTUnwrap(ActiveKVSpillUsage.measure(cache: spill))
            XCTAssertGreaterThan(usage.bytesRead, 0)
            XCTAssertGreaterThan(usage.bytesWritten, 0)
        }
    }

    func testGroupedCausalAttentionAcrossPagesAndRestoredTail() throws {
        try Device.withDefaultDevice(.cpu) {
            let history = ActiveKVSpillHistory(
                directory: FileManager.default.temporaryDirectory, pageTokens: 2, byteLimit: 4096)
            let cache = ActiveKVCausalAttention(history: history)
            let keys = MLXArray((0..<12).map { Float($0 - 4) / 8 }, [1, 1, 6, 2])
            let values = MLXArray((0..<18).map { Float($0 - 4) / 8 }, [1, 1, 6, 3])
            let queries = MLXArray((0..<24).map { Float($0 % 7) / 4 }, [1, 2, 6, 2])
            let scale: Float = 0.5

            func check(_ cache: ActiveKVCausalAttention, _ range: Range<Int>) throws -> [Float] {
                let chunk = queries[.ellipsis, range, 0...]
                let result = try cache.attention(
                    queries: chunk, keys: keys[.ellipsis, range, 0...],
                    values: values[.ellipsis, range, 0...], scale: scale)
                let scores = matmul(
                    chunk * scale, keys[.ellipsis, ..<range.upperBound, 0...].swappedAxes(-1, -2))
                let visible = MLXArray(range).expandedDimensions(axis: 1) .>= MLXArray(0..<range.upperBound)
                let masked = MLX.where(visible, scores, MLXArray(-Float.infinity))
                let dense = matmul(softmax(masked, axis: -1), values[.ellipsis, ..<range.upperBound, 0...])
                let actual = result.asArray(Float.self)
                let expected = dense.asArray(Float.self)
                XCTAssertEqual(actual.count, expected.count)
                for (streamed, resident) in zip(actual, expected) {
                    XCTAssertEqual(streamed, resident, accuracy: 0.000_001)
                }
                XCTAssertEqual(cache.offset, range.upperBound)
                return actual
            }

            _ = try check(cache, 0..<3)
            XCTAssertGreaterThan(history.bytesWritten, 0)
            let restoredHistory = try XCTUnwrap(history.fork())
            let restored = ActiveKVCausalAttention(history: restoredHistory)
            let cold = try check(cache, 3..<6)
            let warm = try check(restored, 3..<6)
            XCTAssertEqual(cold, warm)
            XCTAssertGreaterThan(restoredHistory.bytesRead, 0)
        }
    }
}
#endif
