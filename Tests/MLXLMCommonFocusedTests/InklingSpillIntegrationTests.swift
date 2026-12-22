import Foundation
import MLX
import MLXLMCommon
import os
import XCTest
@testable import MLXLLM

final class InklingSpillIntegrationTests: XCTestCase {
    override func setUpWithError() throws {
        try XCTSkipIf(inklingUseKernels, "Run CPU fixtures with VMLX_INKLING2_KERNELS=0")
    }

    func configurationData() throws -> Data {
        try JSONSerialization.data(withJSONObject: [
            "model_type":"inkling2_loop", "text_config":[
                "model_type":"inkling2_loop_text", "hidden_size":32, "num_hidden_layers":4,
                "vocab_size":32,"unpadded_vocab_size":31,"num_attention_heads":2,"num_key_value_heads":1,"head_dim":16,
                "swa_num_attention_heads":2,"swa_num_key_value_heads":1,"swa_head_dim":16,
                "d_rel":2,"rel_extent":4,"sliding_window_size":3,"sconv_kernel_size":2,
                "intermediate_size":32,"n_routed_experts":4,"num_experts_per_tok":2,"n_shared_experts":0,
                "n_layers_per_attn_res_block":1,"local_layer_ids":[0,2],"rms_norm_eps":1e-6,
                "route_scale":2.0,"qk_l2_clip_threshold":4.0,"rel_l2_clip_threshold":2.0,
                "mlp_gate_softcap":4.0,"mlp_up_softcap":25.0,"final_logit_softcapping":30.0,
                "log_scaling_alpha":0.1,"log_scaling_n_floor":8,
                "attn_res_normalize_values":true,"use_value_norm_no_gamma":true,
                "loop_config":["core_start":1,"core_end":3,"num_passes":3,"gate_rank":2,"is_varloop":false]
            ]
        ])
    }
    func config() throws -> Inkling2LoopConfiguration { try JSONDecoder().decode(Inkling2LoopConfiguration.self,from:configurationData()) }
    func difference(_ a:MLXArray,_ b:MLXArray)->Float { max(abs(a.asType(.float32)-b.asType(.float32))).item(Float.self) }
#if canImport(Darwin)
    func testInklingSpilledAttentionThroughFullModelPreservesVisitLogits() throws {
        try Device.withDefaultDevice(.cpu) {
            let model = Inkling2LoopModel(try config())
            let resident = model.newCache(parameters: nil)
            let spilled = try model.newSpillCache(
                parameters: nil, directory: FileManager.default.temporaryDirectory,
                pageTokens: 2, byteLimit: 65536)
            XCTAssertEqual(spilled.count, 16)
            XCTAssertEqual(spilled.filter { $0 is MambaCache }.count, 8)
            XCTAssertEqual(model.activeKVSpillGeometry?.diskBytesPerToken, 4 * 16 * 2 * 4)
            for tokens in [[1, 3, 5], [7, 9], [11]] {
                let input = MLXArray(tokens).expandedDimensions(axis: 0)
                let expected = model(input, cache: resident)
                let actual = try model.generationForward(.init(tokens: input), cache: spilled, state: nil)
                XCTAssertLessThan(difference(expected, actual.logits), 0.001)
                XCTAssertEqual(spilled.map(\.offset), resident.map(\.offset))
            }
        }
    }

    func testSpilledPrefixRestoresCompleteChunksFromAnUnalignedSeed() throws {
        try Device.withDefaultDevice(.cpu) {
            let model = Inkling2LoopModel(try config())
            let parameters = GenerateParameters(maxTokens: 2, temperature: 0, prefillStepSize: 2)
            let prefixCache = ActiveKVSpillPrefixCache(maxResidentBytes: 1 << 20)
            func freshCache() throws -> [KVCache] {
                try model.newSpillCache(
                    parameters: parameters, directory: FileManager.default.temporaryDirectory,
                    pageTokens: 2, byteLimit: 65536)
            }
            let seed = [1, 3, 5, 7, 9]
            var previous = try TokenIterator(
                input: LMInput(tokens: MLXArray(seed)), model: model, cache: freshCache(),
                parameters: parameters, activeSpillPrefixCache: prefixCache)
            _ = previous.next()
            _ = previous.next()

            let extensionPrompt = seed + [11, 13]
            let restored = OSAllocatedUnfairLock(initialState: 0)
            var warm = try TokenIterator(
                input: LMInput(tokens: MLXArray(extensionPrompt)), model: model, cache: freshCache(),
                parameters: parameters,
                prefillProgressHandler: { progress in
                    if progress.stage == .cacheRestore {
                        restored.withLock { $0 = progress.completedUnitCount }
                    }
                }, activeSpillPrefixCache: prefixCache)
            var cold = try TokenIterator(
                input: LMInput(tokens: MLXArray(extensionPrompt)), model: model, cache: freshCache(),
                parameters: parameters)
            XCTAssertEqual(restored.withLock { $0 }, 4)
            for _ in 0..<2 {
                let next = try XCTUnwrap(cold.next())
                XCTAssertEqual(warm.next(), next)
            }
            let warmUsage = try XCTUnwrap(warm.activeKVSpillUsage)
            let coldUsage = try XCTUnwrap(cold.activeKVSpillUsage)
            XCTAssertLessThan(warmUsage.bytesWritten, coldUsage.bytesWritten)
            XCTAssertGreaterThan(warmUsage.prefillBytesRead, 0)
        }
    }

    func testInklingSpilledAttentionTurnsIOFailureIntoTerminalGenerationFailure() throws {
        try Device.withDefaultDevice(.cpu) {
            let model = Inkling2LoopModel(try config())
            let directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
            let parameters = GenerateParameters(maxTokens: 3, temperature: 0)
            let cache = try model.newSpillCache(
                parameters: parameters, directory: directory, pageTokens: 2, byteLimit: 65536)
            var iterator = try TokenIterator(
                input: LMInput(tokens: MLXArray([1])), model: model,
                cache: cache, parameters: parameters)
            XCTAssertNil(iterator.next())
            XCTAssertEqual(iterator.generationFailure?.stage, .decoding)
            XCTAssertTrue(iterator.generationFailure?.cause.contains("open live KV spill file") == true)
            XCTAssertNil(iterator.next())
        }
    }

    func testSpillRejectsBatchesBeforePrefill() throws {
        try Device.withDefaultDevice(.cpu) {
            let model = Inkling2LoopModel(try config())
            let cache = try model.newSpillCache(
                parameters: nil, directory: FileManager.default.temporaryDirectory,
                pageTokens: 2, byteLimit: 65536)
            XCTAssertThrowsError(try TokenIterator(
                input: LMInput(tokens: MLXArray([1, 2, 3, 4], [2, 2])), model: model,
                cache: cache, parameters: GenerateParameters())) { error in
                    XCTAssertEqual((error as? GenerationFailure)?.stage, .preparation)
                }
            XCTAssertTrue(cache.allSatisfy { $0.offset == 0 })
        }
    }
#endif
}
