import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXVLM
import XCTest

final class Gemma4AffineCacheTests: XCTestCase {
    func testTextAndMultimodalEntrypointsContinueAfterSlidingWindowWrap() throws {
        let lock = lockSerializedMLXTest()
        defer { lock.unlock() }

        let json = """
            {"model_type":"gemma4_text","hidden_size":64,"intermediate_size":64,
             "num_hidden_layers":4,"num_attention_heads":2,"num_key_value_heads":1,
             "head_dim":64,"global_head_dim":64,"vocab_size":64,"sliding_window":4,
             "num_kv_shared_layers":2,
             "layer_types":["sliding_attention","full_attention","sliding_attention","full_attention"]}
            """
        let decoder = JSONDecoder()
        let models: [any LanguageModel] = [
            Gemma4TextModel(try decoder.decode(Gemma4TextConfiguration.self, from: Data(json.utf8))),
            Gemma4(try decoder.decode(Gemma4Configuration.self,
                from: Data("{\"model_type\":\"gemma4\",\"text_config\":\(json)}".utf8))),
        ]
        for model in models {
            var cache = model.newCache(parameters: GenerateParameters(maxKVSize: 32))
            eval(model(MLXArray([Int32(1), 2, 3]).reshaped(1, 3), cache: cache))
            maybeQuantizeKVCache(cache: &cache, kvBits: 8)
            XCTAssertTrue(cache.allSatisfy { $0 is QuantizedRotatingKVCache })

            for ids: [Int32] in [[4], [5, 6, 7], [8, 9], [10]] {
                let logits = model(MLXArray(ids).reshaped(1, ids.count), cache: cache)
                XCTAssertEqual(logits.dim(1), ids.count)
                XCTAssertTrue(MLX.all(isFinite(logits)).item(Bool.self))
            }
            XCTAssertEqual(cache.map(\.offset), [10, 10])
            XCTAssertEqual(cache[0].state.first?.dim(2), 4)
            XCTAssertEqual(cache[1].state.first?.dim(2), 10)
        }
    }
}
