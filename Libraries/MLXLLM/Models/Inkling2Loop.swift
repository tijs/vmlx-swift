// Copyright © 2026. Apache-2.0.
// Architecture adapted from HuggingFace/MLX-VLM Inkling2 at 392052b4439c
// plus nativ-community Inkling2Mini patch e504b0e4. Apache-2.0 notices retained
// in docs/INKLING2_SOURCE.md. This is the single-request text AR envelope.
import Foundation
import MLX
import MLXFast
import MLXLMCommon
import MLXNN

public struct Inkling2LoopConfiguration: Decodable, Sendable {
    public struct Loop: Decodable, Sendable {
        let coreStart: Int, coreEnd: Int, passes: Int, gateRank: Int
        let variable: Bool
        enum CodingKeys: String, CodingKey {
            case coreStart = "core_start", coreEnd = "core_end", passes = "num_passes"
            case gateRank = "gate_rank", variable = "is_varloop"
        }
        public init(from decoder: Decoder) throws {
            let c = try decoder.container(keyedBy: CodingKeys.self)
            coreStart = try c.decode(Int.self, forKey: .coreStart)
            coreEnd = try c.decode(Int.self, forKey: .coreEnd)
            passes = try c.decode(Int.self, forKey: .passes)
            gateRank = try c.decode(Int.self, forKey: .gateRank)
            variable = try c.decode(Bool.self, forKey: .variable)
            struct Key: CodingKey {
                let stringValue: String
                var intValue: Int? { nil }
                init?(stringValue: String) { self.stringValue = stringValue }
                init?(intValue: Int) { return nil }
            }
            let keys = try decoder.container(keyedBy: Key.self).allKeys.map(\.stringValue)
            guard Set(keys) == ["core_start", "core_end", "num_passes", "gate_rank", "is_varloop"]
            else { throw ContractError.invalid("unknown loop execution settings") }
        }
    }
    public struct Text: Decodable, Sendable {
        let modelType: String
        let hidden: Int, layers: Int, vocab: Int, unpaddedVocab: Int
        let heads: Int, kvHeads: Int, headDim: Int
        let localHeads: Int, localKVHeads: Int, localHeadDim: Int
        let relativeDim: Int, relativeExtent: Int, window: Int, convolution: Int
        let intermediate: Int, experts: Int, topK: Int, sharedExperts: Int, block: Int
        let localLayers: [Int]
        let eps: Float, routeScale: Float, qClip: Float, relativeClip: Float
        let gateCap: Float, upCap: Float, logitCap: Float, logAlpha: Float
        let logFloor: Int?
        let normalizeValues: Bool, normalizeV: Bool
        let loop: Loop
        enum CodingKeys: String, CodingKey {
            case modelType = "model_type", hidden = "hidden_size", layers = "num_hidden_layers"
            case vocab = "vocab_size", unpaddedVocab = "unpadded_vocab_size"
            case heads = "num_attention_heads", kvHeads = "num_key_value_heads", headDim = "head_dim"
            case localHeads = "swa_num_attention_heads", localKVHeads = "swa_num_key_value_heads"
            case localHeadDim = "swa_head_dim", relativeDim = "d_rel", relativeExtent = "rel_extent"
            case window = "sliding_window_size", convolution = "sconv_kernel_size"
            case intermediate = "intermediate_size", experts = "n_routed_experts", topK = "num_experts_per_tok"
            case sharedExperts = "n_shared_experts", block = "n_layers_per_attn_res_block"
            case localLayers = "local_layer_ids", eps = "rms_norm_eps", routeScale = "route_scale"
            case qClip = "qk_l2_clip_threshold", relativeClip = "rel_l2_clip_threshold"
            case gateCap = "mlp_gate_softcap", upCap = "mlp_up_softcap", logitCap = "final_logit_softcapping"
            case logAlpha = "log_scaling_alpha", logFloor = "log_scaling_n_floor"
            case normalizeValues = "attn_res_normalize_values", normalizeV = "use_value_norm_no_gamma"
            case loop = "loop_config"
        }
        var schedule: [Int] {
            Array(0..<loop.coreStart)
                + Array(repeating: Array(loop.coreStart..<loop.coreEnd), count: loop.passes).flatMap { $0 }
                + Array(loop.coreEnd..<layers)
        }
        func sliding(_ i: Int) -> Bool { localLayers.contains(i) }
    }
    struct Quant: Decodable, Sendable {
        let groupSize: Int, bits: Int, mode: String
        enum CodingKeys: String, CodingKey { case groupSize = "group_size", bits, mode }
    }
    let modelType: String
    let text: Text
    static let embeddingPath = "language_model.model.embed_tokens"
    static let headPath = "language_model.lm_head"
    private static let expertProjections = ["gate_proj", "up_proj", "down_proj"]
    private static let attentionProjections = ["q_proj", "k_proj", "v_proj", "r_proj", "o_proj", "gate_proj"]
    let quantization: [String: Quant]
    public enum ContractError: Error, CustomStringConvertible {
        case invalid(String)
        public var description: String { switch self { case .invalid(let s): "inkling2_loop: \(s)" } }
    }
    enum CodingKeys: String, CodingKey { case modelType = "model_type", text = "text_config", quantization }
    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        modelType = try c.decode(String.self, forKey: .modelType)
        text = try c.decode(Text.self, forKey: .text)
        // The per-module table shares the object with global scalar keys.
        struct Key: CodingKey {
            let stringValue: String
            var intValue: Int? { nil }
            init?(stringValue: String) { self.stringValue = stringValue }
            init?(intValue: Int) { return nil }
        }
        var qs: [String: Quant] = [:]
        if c.contains(.quantization) {
            let q = try c.nestedContainer(keyedBy: Key.self, forKey: .quantization)
            for key in q.allKeys where !["group_size", "bits", "mode"].contains(key.stringValue)
                && !key.stringValue.hasPrefix("vision_tower.") {
                qs[key.stringValue] = try q.decode(Quant.self, forKey: key)
            }
        }
        quantization = qs
        let t = text, l = text.loop
        guard modelType == "inkling2_loop", t.modelType == "inkling2_loop_text",
            t.hidden > 0, t.layers > 0, t.layers <= 128, t.vocab > 0,
            t.unpaddedVocab > 0, t.unpaddedVocab <= t.vocab,
            t.heads > 0, t.kvHeads > 0, t.heads % t.kvHeads == 0,
            t.localHeads > 0, t.localKVHeads > 0, t.localHeads % t.localKVHeads == 0,
            t.headDim > 0, t.localHeadDim > 0, t.relativeDim > 0,
            t.relativeExtent > 0, t.window > 0, t.convolution > 0,
            t.block > 0, t.experts > 0, t.topK > 0, t.topK <= t.experts,
            t.sharedExperts == 0, t.intermediate > 0,
            t.eps.isFinite, t.eps > 0, t.qClip.isFinite, t.qClip > 0,
            t.relativeClip.isFinite, t.relativeClip > 0,
            t.gateCap.isFinite, t.gateCap > 0, t.upCap.isFinite, t.upCap > 0,
            t.logitCap.isFinite, t.logitCap >= 0, t.routeScale.isFinite, t.routeScale > 0,
            t.logAlpha.isFinite, (t.logFloor ?? 1) > 0,
            Set(t.localLayers).count == t.localLayers.count,
            t.localLayers.allSatisfy({ 0 <= $0 && $0 < t.layers }),
            l.coreStart > 0, l.coreStart < l.coreEnd, l.coreEnd <= t.layers,
            l.coreStart % t.block == 0, l.coreEnd % t.block == 0,
            l.passes == 3, !l.variable, l.gateRank > 0
        else { throw ContractError.invalid("unsupported or malformed fixed three-pass text topology") }
        let expectedExperts = Set((0..<t.layers).flatMap { layer in
            Self.expertProjections.map { Self.expertPath(layer: layer, projection: $0) }
        })
        if qs.values.contains(where: { $0.mode == "affine" && $0.bits != 4 }) {
            let expectedAttention = Set((0..<t.layers).flatMap { layer in
                Self.attentionProjections.map { Self.attentionPath(layer: layer, projection: $0) }
            })
            let expected = expectedExperts.union(expectedAttention).union([Self.embeddingPath, Self.headPath])
            guard Set(qs.keys) == expected, t.hidden % 64 == 0, t.intermediate % 64 == 0,
                  ((t.heads % 64) * (t.headDim % 64)) % 64 == 0,
                  ((t.localHeads % 64) * (t.localHeadDim % 64)) % 64 == 0,
                  qs.allSatisfy({ path, q in
                      q.mode == "affine" && q.groupSize == 64 && q.bits == (expectedExperts.contains(path) ? 2 : 8)
                  })
            else { throw ContractError.invalid("incomplete or unsupported affine Q2/Q8 text quantization map") }
            return
        }
        for path in [Self.embeddingPath, Self.headPath] {
            if let q = qs.removeValue(forKey: path) {
                guard q.mode == "affine", q.bits == 4, q.groupSize == 64, t.hidden % 64 == 0 else {
                    throw ContractError.invalid("unsupported vocabulary quantization at \(path)")
                }
            }
        }
        for (path, q) in qs {
            guard path.hasPrefix("language_model.model.layers."), path.contains(".mlp.switch_mlp."),
                ["nvfp4", "mxfp8"].contains(q.mode),
                q.bits == (q.mode == "nvfp4" ? 4 : 8),
                q.groupSize == (q.mode == "nvfp4" ? 16 : 32)
            else { throw ContractError.invalid("unsupported native quantization at \(path)") }
        }
        if !qs.isEmpty {
            guard t.hidden % 32 == 0, t.intermediate % 32 == 0 else {
                throw ContractError.invalid("native expert dimensions must be divisible by 32")
            }
            guard Set(qs.keys) == expectedExperts else { throw ContractError.invalid("incomplete native expert quantization map") }
        }
    }
    func expertQuant(layer: Int, projection: String) -> Quant? {
        quantization[Self.expertPath(layer: layer, projection: projection)]
    }
    func attentionQuant(layer: Int, projection: String) -> Quant? {
        quantization[Self.attentionPath(layer: layer, projection: projection)]
    }
    private static func expertPath(layer: Int, projection: String) -> String {
        "language_model.model.layers.\(layer).mlp.switch_mlp.\(projection)"
    }
    private static func attentionPath(layer: Int, projection: String) -> String {
        "language_model.model.layers.\(layer).self_attn.\(projection)"
    }
}

/// Chronological K/V for one execution visit. The absolute offset includes
/// evicted positions and remains independent for each pass through the loop.
public final class Inkling2VisitCache: BaseKVCache, ActiveKVSpillCache {
#if canImport(Darwin)
    fileprivate var spillHistory: ActiveKVSpillHistory?
#endif
    package var usesActiveKVSpill: Bool {
#if canImport(Darwin)
        spillHistory != nil
#else
        false
#endif
    }
    private var keys: MLXArray?, values: MLXArray?
    private let window: Int?
    // A copied prefix keeps the arithmetic selected for its prefill step.
    fileprivate(set) var sharedDepth = false
    fileprivate var indexedHistory = false
    fileprivate var usesReferenceDecodeRouting = false
    private var backingKeys: MLXArray?
    private var backingValues: MLXArray?
    private var writeIndex = 0
    static let reservedSinkEnabled =
        ProcessInfo.processInfo.environment["VMLX_INKLING_RESERVED_KV_SINK"] == "1"

    public override init() {
        self.window = nil
        super.init()
    }

    init(window: Int) {
        precondition(window > 0)
        self.window = window
        super.init()
    }

    /// Keep the reference router for single-token decode in this request.
    public func useReferenceDecodeRouting() {
        usesReferenceDecodeRouting = true
    }

    var convolutions: [MLXArray?] = Array(repeating: nil, count: 4)
    // Generic chunked prefill evaluates the cache through Evaluatable, not
    // through its serialized state getter. Include every owned backing array.
    public override func innerState() -> [MLXArray] {
#if canImport(Darwin)
        if let spillHistory {
            return spillHistory.residentState + convolutions.compactMap { $0 }
        }
#endif
        return [keys, values].compactMap { $0 } + convolutions.compactMap { $0 }
    }
    override public func update(keys newKeys: MLXArray, values newValues: MLXArray) -> (MLXArray, MLXArray) {
        if indexedHistory {
            let saved = keys?.dim(2) ?? 0
            let incoming = newKeys.dim(2)
            let reserved = Self.reservedSinkEnabled && newKeys.dim(0) == 1 ? 1 : 0
            if backingKeys == nil || writeIndex + incoming + reserved > (backingKeys?.dim(2) ?? 0) {
                let capacity = ((saved + incoming + reserved + 127) / 128) * 128
                func extend(_ history: MLXArray?, like new: MLXArray) -> MLXArray {
                    var shape = new.shape
                    shape[2] = capacity - saved
                    let extra = MLXArray.zeros(shape, dtype: new.dtype)
                    return history.map { concatenated([$0, extra], axis: 2) } ?? extra
                }
                backingKeys = extend(keys, like: newKeys)
                backingValues = extend(values, like: newValues)
                writeIndex = saved
            }
            let start = writeIndex - saved
            let end = writeIndex + incoming
            backingKeys![.ellipsis, writeIndex..<end, 0...] = newKeys
            backingValues![.ellipsis, writeIndex..<end, 0...] = newValues
            let chunkKeys = backingKeys![.ellipsis, start..<end, 0...]
            let chunkValues = backingValues![.ellipsis, start..<end, 0...]
            let retained = window.map { max(start, end - $0) } ?? start
            keys = backingKeys![.ellipsis, retained..<end, 0...]
            values = backingValues![.ellipsis, retained..<end, 0...]
            writeIndex = end
            offset += incoming
            return (chunkKeys, chunkValues)
        }
        let chunkKeys = keys.map { concatenated([$0, newKeys], axis: 2) } ?? newKeys
        let chunkValues = values.map { concatenated([$0, newValues], axis: 2) } ?? newValues
        offset += newKeys.dim(2)
        if let window, chunkKeys.dim(2) > window {
            let start = chunkKeys.dim(2) - window
            keys = contiguous(chunkKeys[0..., 0..., start..., 0...])
            values = contiguous(chunkValues[0..., 0..., start..., 0...])
        } else {
            keys = chunkKeys
            values = chunkValues
        }
        // The first query in a multi-token chunk can still see history that
        // the last query has passed. Evict only from next call's saved state.
        return (chunkKeys, chunkValues)
    }
    /// Borrow the unwritten zero row after this chunk as the attention sink.
    /// The sink stays outside retained history and grows with the backing buffer.
    fileprivate func chunkWithReservedSink(count: Int) -> (MLXArray, MLXArray)? {
        guard Self.reservedSinkEnabled, indexedHistory,
              let backingKeys, let backingValues, backingKeys.dim(0) == 1,
              writeIndex >= count, writeIndex < backingKeys.dim(2)
        else { return nil }
        let rows = (writeIndex - count)..<(writeIndex + 1)
        return (backingKeys[.ellipsis, rows, 0...], backingValues[.ellipsis, rows, 0...])
    }

    override public var state: [MLXArray] {
        get { [keys, values].compactMap { $0 } + convolutions.compactMap { $0 } }
        set {
            // State setters are used by scheduler-owned copy/update, never
            // advertised as a standalone serialized restore contract.
            if newValue.isEmpty || newValue.count == 6 {
                backingKeys = nil
                backingValues = nil
                writeIndex = 0
            }
            if newValue.isEmpty { keys = nil; values = nil; convolutions = Array(repeating: nil, count: 4); offset = 0 }
            else if newValue.count == 6 {
                keys = newValue[0]; values = newValue[1]
                convolutions = newValue.dropFirst(2).map { Optional($0) }
                offset = newValue[0].dim(2)
            }
        }
    }
    override public var metaState: [String] {
        get { ["inkling2-visit-v1", String(offset)] }
        set { if newValue.count == 2, newValue[0] == "inkling2-visit-v1", let n = Int(newValue[1]) { offset = n } }
    }
    override public func copy() -> any KVCache {
        let c = window.map { Inkling2VisitCache(window: $0) } ?? Inkling2VisitCache()
        c.indexedHistory = indexedHistory
        c.sharedDepth = sharedDepth
        c.usesReferenceDecodeRouting = usesReferenceDecodeRouting
        c.keys = keys.map { $0 * 1 }; c.values = values.map { $0 * 1 }
        c.convolutions = convolutions.map { $0.map { $0 * 1 } }; c.offset = offset
        return c
    }
}

private func inklingDepthWeightedMix(_ normalized: MLXArray, query: MLXArray, values: MLXArray) -> MLXArray {
    let width = normalized.dim(-1)
    let scores = matmul(normalized, query.reshaped([-1, width]).T) * Float(pow(Double(width), -0.5))
    let weights = softmax(scores, axis: -2).swappedAxes(-1, -2)
    return matmul(weights, values)
}

private func inklingAttentionResidualEager(_ states: MLXArray, query: MLXArray, normalizeValues: Bool) -> MLXArray {
    let states = states.asType(.float32)
    let normalized = MLXFast.rmsNorm(states, weight: MLXArray.ones([states.dim(-1)]), eps: 1e-6)
    return inklingDepthWeightedMix(normalized, query: query, values: normalizeValues ? normalized : states)
}

/// Keeps normalized saved blocks for one forward pass. Retain the source
/// object alongside its normalized value so its identity cannot be recycled.
final class InklingPrefillDepthCache {
    static let enabled =
        ProcessInfo.processInfo.environment["VMLX_INKLING_PREFILL_DEPTH_REUSE"] == "1"
    private let rows: Int
    private let unit: MLXArray
    private var normalized: [ObjectIdentifier: (source: MLXArray, value: MLXArray)] = [:]

    init(rows: Int, hidden: Int) {
        self.rows = rows
        self.unit = .ones([hidden])
    }

    func mix(_ blocks: [MLXArray], partial: MLXArray, query: MLXArray) -> MLXArray? {
        guard !blocks.isEmpty, partial.dim(1) == rows else { return nil }
        var values = blocks.map { block in
            let key = ObjectIdentifier(block)
            if let cached = normalized[key] { return cached.value }
            let value = normalize(block)
            normalized[key] = (block, value)
            return value
        }
        if Inkling2InferenceKernels.fusedPrefillDepthEnabled,
           let mixed = Inkling2InferenceKernels.fusedPrefillDepth(
                savedNormalized: values, partial: partial, query: query
           ) {
            return mixed
        }
        values.append(normalize(partial))
        let stackedValues = stacked(values, axis: -2)
        return inklingDepthWeightedMix(stackedValues, query: query, values: stackedValues)
    }

    private func normalize(_ state: MLXArray) -> MLXArray {
        MLXFast.rmsNorm(state.asType(.float32), weight: unit, eps: 1e-6)
    }
}


// Opt-in parity/performance experiment matching the authored @mx.compile
// boundary. These stateless closures capture neither weights nor visit caches.
// Keep shape-specific traces: the query reshape contains the hidden dimension.
private let inklingCompileResidual = ProcessInfo.processInfo.environment["VMLX_INKLING_COMPILE_ATTENTION_RESIDUAL"] == "1"
private let inklingCompiledNormalizedResidual = vmlxTrustedCompile { arrays in
    [inklingAttentionResidualEager(arrays[0], query: arrays[1], normalizeValues: true)]
}
private let inklingCompiledRawResidual = vmlxTrustedCompile { arrays in
    [inklingAttentionResidualEager(arrays[0], query: arrays[1], normalizeValues: false)]
}
func inklingAttentionResidual(_ states: MLXArray, query: MLXArray, normalizeValues: Bool, sharedDepth: Bool = false) -> MLXArray {
    if sharedDepth, let mixed = Inkling2InferenceKernels.depthMix(states, query, normalized: normalizeValues) {
        return mixed
    }
    if inklingCompileResidual && Device.defaultDevice().deviceType == .gpu {
        return (normalizeValues ? inklingCompiledNormalizedResidual : inklingCompiledRawResidual)([states, query])[0]
    }
    return inklingAttentionResidualEager(states, query: query, normalizeValues: normalizeValues)
}

func inklingL2Clip(_ x: MLXArray, threshold: Float, scale: MLXArray? = nil) -> MLXArray {
    Inkling2CompiledPrimitives.clip(x, threshold: threshold, scale: scale)
}

private func inklingAttentionResidual(
    _ blocks: [MLXArray], partial: MLXArray, query: MLXArray, normalizeValues: Bool,
    sharedDepth: Bool, depthCache: InklingPrefillDepthCache?
) -> MLXArray {
    if normalizeValues, let mixed = depthCache?.mix(blocks, partial: partial, query: query) { return mixed }
    if sharedDepth, Inkling2InferenceKernels.directDepthMixEnabled,
        let mixed = Inkling2InferenceKernels.depthMix(
            saved: blocks, partial: partial, query: query, normalized: normalizeValues)
    {
        return mixed
    }
    return inklingAttentionResidual(stacked(blocks + [partial], axis: -2), query: query,
        normalizeValues: normalizeValues, sharedDepth: sharedDepth)
}

final class InklingAttentionResidual: Module {
    @ParameterInfo var query: MLXArray
    let normalizeValues: Bool
    init(_ t: Inkling2LoopConfiguration.Text, queries: Int = 1) {
        self.normalizeValues = t.normalizeValues
        _query.wrappedValue = .zeros(queries == 1 ? [t.hidden] : [queries, t.hidden])
        super.init()
    }
    func callAsFunction(
        _ blocks: [MLXArray], _ partial: MLXArray, sharedDepth: Bool = false,
        depthCache: InklingPrefillDepthCache? = nil
    ) -> MLXArray {
        inklingAttentionResidual(blocks, partial: partial, query: query,
            normalizeValues: normalizeValues, sharedDepth: sharedDepth, depthCache: depthCache)
    }
}

private final class InklingControllerProjectionCache {
    var outputPair: MLXArray?
}

final class InklingMessageGate: Module {
    static let pairedProjectionEnabled =
        ProcessInfo.processInfo.environment["VMLX_INKLING_PAIRED_CONTROLLER"] == "1"

    @ModuleInfo(key: "down_proj") var down: Linear
    @ModuleInfo(key: "forget_gate_proj") var forget: Linear
    @ModuleInfo(key: "message_gate_proj") var gain: Linear
    private let projectionCache = InklingControllerProjectionCache()
    let eps: Float
    init(_ t: Inkling2LoopConfiguration.Text) {
        eps = t.eps
        _down.wrappedValue = Linear(2 * t.hidden, t.loop.gateRank, bias: false)
        _forget.wrappedValue = Linear(t.loop.gateRank, t.hidden, bias: false)
        _gain.wrappedValue = Linear(t.loop.gateRank, t.hidden, bias: false)
        super.init()
    }
    var preparedOutputPair: MLXArray? { projectionCache.outputPair }

    func prepareOutputPair() -> MLXArray? {
        guard Self.pairedProjectionEnabled, Device.defaultDevice().deviceType == .gpu,
            down.weight.shape == [64, 4608], down.weight.dtype == .bfloat16,
            forget.weight.shape == [2304, 64], gain.weight.shape == [2304, 64],
            forget.weight.dtype == .bfloat16, gain.weight.dtype == .bfloat16
        else { return nil }
        let pair = concatenated([forget.weight, gain.weight], axis: 0).asType(.float32)
        projectionCache.outputPair = pair
        return pair
    }

    @discardableResult
    override func update(
        parameters: ModuleParameters, verify: Module.VerifyUpdate,
        path: [String] = [], modulePath: [String] = []
    ) throws -> Self {
        projectionCache.outputPair = nil
        return try super.update(parameters: parameters, verify: verify, path: path, modulePath: modulePath)
    }

    func normalized(
        _ hidden: MLXArray, _ message: MLXArray, using norm: RMSNorm, outputType: DType
    ) -> MLXArray? {
        guard Inkling2InferenceKernels.fusedPrefillControllerEnabled,
              Device.defaultDevice().deviceType == .gpu, outputType == .bfloat16,
              hidden.ndim == 3, hidden.dim(0) == 1, [512, 768].contains(hidden.dim(1)),
              hidden.dim(2) == 2304, message.shape == hidden.shape,
              down.weight.dtype == .bfloat16, down.weight.shape == [64, 4608],
              norm.weight.shape == [2304], let pair = projectionCache.outputPair
        else { return nil }

        let h = hidden.asType(.float32)
        let m = message.asType(.float32)
        let input: MLXArray
        if hidden.dim(1) == 768 {
            input = Inkling2InferenceKernels.normalizeControllerInput(h, m, epsilon: eps)
        } else {
            let unit = MLXArray.ones([2304])
            let normalized = MLXFast.rmsNorm(stacked([h, m], axis: -2), weight: unit, eps: eps)
            input = normalized.reshaped([1, hidden.dim(1), 4608]).asType(.bfloat16)
        }
        let hiddenProjection = down(input).asType(.float32)
        let gates = matmul(hiddenProjection, pair.T)
        return Inkling2InferenceKernels.normalizeControllerOutput(
            h, m, gates: gates, weight: norm.weight, epsilon: norm.eps)
    }

    func callAsFunction(_ hidden: MLXArray, _ message: MLXArray) -> MLXArray {
        let h = hidden.asType(.float32), m = message.asType(.float32)
        let width = h.dim(-1)
        let unit = MLXArray.ones([width])
        let input: MLXArray
        if projectionCache.outputPair != nil {
            // RMSNorm still operates independently on both feature rows.
            let rows = stacked([h, m], axis: -2)
            input = MLXFast.rmsNorm(rows, weight: unit, eps: eps)
                .reshaped(Array(h.shape.dropLast()) + [2 * width])
        } else {
            input = concatenated([
                MLXFast.rmsNorm(h, weight: unit, eps: eps),
                MLXFast.rmsNorm(m, weight: unit, eps: eps),
            ], axis: -1)
        }
        let g = down(input.asType(down.weight.dtype)).asType(.float32)
        if let pair = projectionCache.outputPair {
            let gates = tanh(matmul(g, pair.T))
            return (1 - gates[.ellipsis, ..<width]) * h + gates[.ellipsis, width...] * m
        }
        let f = tanh(matmul(g, forget.weight.asType(.float32).T))
        let a = tanh(matmul(g, gain.weight.asType(.float32).T))
        return (1 - f) * h + a * m
    }
}

final class InklingMessageAttention: Module {
    @ParameterInfo var query: MLXArray
    init(_ t: Inkling2LoopConfiguration.Text) {
        _query.wrappedValue = .zeros([t.loop.coreEnd - t.loop.coreStart, 4, t.hidden])
        super.init()
    }
    func callAsFunction(
        _ blocks: [MLXArray], _ partial: MLXArray, layer: Int, sharedDepth: Bool = false,
        depthCache: InklingPrefillDepthCache? = nil
    ) -> MLXArray {
        inklingAttentionResidual(blocks, partial: partial, query: query[layer],
            normalizeValues: true, sharedDepth: sharedDepth, depthCache: depthCache)
    }
}

final class InklingStaticConvolutionWeight: Module {
    @ParameterInfo var weight: MLXArray
    init(channels: Int, kernel: Int) { _weight.wrappedValue = .zeros([channels, kernel, 1]); super.init() }
}
final class InklingShortConvolution: Module {
    @ModuleInfo var conv: InklingStaticConvolutionWeight
    let kernel: Int, index: Int
    init(channels: Int, kernel: Int, index: Int) {
        self.kernel = kernel; self.index = index
        _conv.wrappedValue = InklingStaticConvolutionWeight(channels: channels, kernel: kernel)
        super.init()
    }
    func callAsFunction(
        _ x: MLXArray, _ cache: Inkling2VisitCache?, adding residual: MLXArray? = nil,
        outputType: DType? = nil
    ) -> MLXArray {
        let b = x.dim(0), n = x.dim(1), c = x.dim(2), xf = x.asType(.float32)
        let old = cache?.convolutions[index] ?? .zeros([b, kernel - 1, c])
        let context = concatenated([old, xf], axis: 1)
        cache?.convolutions[index] = context[0..., (context.dim(1) - kernel + 1)..., 0...]
        let useFusedResidual = residual != nil && Inkling2InferenceKernels.fusedConvolutionResidualEnabled
            && b == 1 && n <= InklingPrefillGeometry.rowLimit
        let useFusedConvolution = Inkling2InferenceKernels.fusedShortConvolutionEnabled && b <= 4 && n <= 8
        let useFusedKVConvolution = Inkling2InferenceKernels.fusedKVConvolutionEnabled
            && residual == nil && index < 2 && b == 1 && (9...InklingPrefillGeometry.rowLimit).contains(n)
        let convolved: MLXArray
        if Device.defaultDevice().deviceType == .gpu, x.dtype == .bfloat16,
            kernel == 4, c % 128 == 0, n > 0,
            useFusedResidual || useFusedConvolution || useFusedKVConvolution
        {
            convolved = Inkling2InferenceKernels.virtualShortConvolution(
                state: old, weight: conv.weight, input: x, width: kernel,
                residual: useFusedResidual ? residual : nil,
                outputType: useFusedResidual ? outputType : nil,
                separateTaps: (useFusedResidual || useFusedKVConvolution) && !useFusedConvolution)
            if useFusedResidual { return convolved }
        } else {
            var out = MLXArray.zeros(x.shape)
            for tap in 0..<kernel {
                out = out + context[0..., tap..<(tap+n), 0...] * conv.weight[0..., tap, 0].asType(.float32)
            }
            convolved = ((out + xf) / sqrt(Float(kernel + 1))).asType(x.dtype)
        }
        if let residual {
            return (residual.asType(.float32) + convolved.asType(.float32)).asType(outputType ?? x.dtype)
        }
        return convolved
    }
}
final class InklingDynamicConvolution: Module {
    @ParameterInfo(key: "static_weight") var taps: MLXArray
    @ModuleInfo(key: "weight_proj") var projection: Linear
    let kernel: Int, heads: Int, index: Int
    init(_ t: Inkling2LoopConfiguration.Text, channels: Int, heads: Int, index: Int) {
        kernel = t.convolution; self.heads = heads; self.index = index
        _taps.wrappedValue = .zeros([kernel, channels])
        _projection.wrappedValue = Linear(t.hidden, heads * kernel, bias: false)
        super.init()
    }
    func callAsFunction(_ x: MLXArray, input: MLXArray, cache: Inkling2VisitCache?) -> MLXArray {
        let b = x.dim(0), n = x.dim(1), c = x.dim(2), xf = x.asType(.float32)
        let old = cache?.convolutions[index] ?? .zeros([b, kernel - 1, c])
        let projected = projection(input)
        if Inkling2InferenceKernels.fusedKVConvolutionEnabled, kernel == 4,
            let result = Inkling2InferenceKernels.dynamicKVConvolution(
                x, old: old, taps: taps, projected: projected, heads: heads)
        {
            cache?.convolutions[index] = result[1]
            return result[0]
        }
        let context = concatenated([old, xf], axis: 1)
        cache?.convolutions[index] = context[0..., (context.dim(1) - kernel + 1)..., 0...]
        let dynamic = projected.asType(.float32).reshaped([b,n,heads,1,kernel])
        let weights = taps.T.reshaped([heads,c/heads,kernel]) + dynamic
        var out = MLXArray.zeros([b,n,heads,c/heads])
        for lag in 0..<kernel {
            out = out + context[0..., (kernel-1-lag)..<(kernel-1-lag+n), 0...].reshaped(out.shape) * weights[.ellipsis, lag]
        }
        return ((out.reshaped(x.shape) + xf) / sqrt(Float(2*kernel+1))).asType(x.dtype)
    }
}

private final class InklingDensePrefillWeights {
    struct Projection {
        let source: QuantizedLinear
        let matrix: MLXArray

        init?(_ linear: Linear, native: Bool) {
            guard type(of: linear) == QuantizedLinear.self,
                  let quantized = linear as? QuantizedLinear,
                  quantized.mode == .affine, quantized.bits == 8, quantized.groupSize == 64,
                  quantized.bias == nil, quantized.scales.dtype == .bfloat16,
                  quantized.biases?.dtype == .bfloat16
            else { return nil }
            source = quantized
            let decoded = dequantized(
                quantized.weight, scales: quantized.scales, biases: quantized.biases,
                groupSize: quantized.groupSize, bits: quantized.bits, mode: quantized.mode,
                dtype: .bfloat16)
            guard !native || (decoded.dim(0) % 64 == 0 && decoded.dim(1) % 64 == 0) else { return nil }
            matrix = native ? decoded.asType(.float16) : decoded.T
        }
    }

    var query: Projection?
    var key: Projection?
    var value: Projection?
    var gate: Projection?
    var output: Projection?

    func clear() {
        query = nil
        key = nil
        value = nil
        gate = nil
        output = nil
    }
}

final class InklingAttention: Module {
    private static let densePrefillMode =
        ProcessInfo.processInfo.environment["VMLX_INKLING_DENSE_PREFILL_QGO"]
    static let densePrefillAllLayers = densePrefillMode == "all" || densePrefillMode == "all-mpp"
    static let densePrefillEnabled = densePrefillMode == "1" || densePrefillAllLayers
    static let densePrefillMetal = {
#if os(macOS)
        if #available(macOS 26.2, *) { return densePrefillMode == "all-mpp" }
#endif
        return false
    }()
    static let densePrefillKV =
        densePrefillMetal && ProcessInfo.processInfo.environment["VMLX_INKLING_DENSE_PREFILL_KV"] == "1"
    private let densePrefill = InklingDensePrefillWeights()
    static let skipUnitLogScale =
        ProcessInfo.processInfo.environment["VMLX_INKLING_SKIP_UNIT_LOG_SCALE"] == "1"
    static let relativeBandPrefillEnabled =
        ProcessInfo.processInfo.environment["VMLX_INKLING_RELATIVE_BAND_PREFILL"] == "1"
    static let relativeBandLocalEnabled =
        ProcessInfo.processInfo.environment["VMLX_INKLING_RELATIVE_BAND_LOCAL"] == "1"

    @ModuleInfo(key:"q_proj") var q: Linear
    @ModuleInfo(key:"k_proj") var k: Linear
    @ModuleInfo(key:"v_proj") var v: Linear
    @ModuleInfo(key:"r_proj") var r: Linear
    @ModuleInfo(key:"o_proj") var o: Linear
    @ModuleInfo(key:"gate_proj") var gate: Linear
    @ModuleInfo(key:"sink_proj") var sink: Linear
    @ParameterInfo(key:"q_scale") var qScale: MLXArray
    @ParameterInfo(key:"rel_scale") var relScale: MLXArray
    @ParameterInfo(key:"rel_proj") var relProjection: MLXArray
    @ModuleInfo(key:"k_sconv") var keyConvolution: Module
    @ModuleInfo(key:"v_sconv") var valueConvolution: Module
    let t: Inkling2LoopConfiguration.Text, local: Bool
    let heads: Int, kvHeads: Int, dim: Int, extent: Int
    init(_ c: Inkling2LoopConfiguration, layer: Int) {
        let t = c.text
        self.t=t; local=t.sliding(layer); heads=local ? t.localHeads:t.heads
        kvHeads=local ? t.localKVHeads:t.kvHeads; dim=local ? t.localHeadDim:t.headDim
        extent=local ? t.window:t.relativeExtent
        func projection(_ name: String, input: Int, output: Int) -> Linear {
            guard let quant = c.attentionQuant(layer: layer, projection: name) else {
                return Linear(input, output, bias: false)
            }
            return QuantizedLinear(
                weight: .zeros([output, input * quant.bits / 32], dtype: .uint32),
                scales: .zeros([output, input / quant.groupSize], dtype: .bfloat16),
                biases: .zeros([output, input / quant.groupSize], dtype: .bfloat16),
                groupSize: quant.groupSize, bits: quant.bits)
        }
        _q.wrappedValue = projection("q_proj", input: t.hidden, output: heads * dim)
        _k.wrappedValue = projection("k_proj", input: t.hidden, output: kvHeads * dim)
        _v.wrappedValue = projection("v_proj", input: t.hidden, output: kvHeads * dim)
        _r.wrappedValue = projection("r_proj", input: t.hidden, output: heads * t.relativeDim)
        _o.wrappedValue = projection("o_proj", input: heads * dim, output: t.hidden)
        _gate.wrappedValue = projection("gate_proj", input: t.hidden, output: heads * dim)
        _sink.wrappedValue=Linear(t.hidden,heads,bias:false)
        _qScale.wrappedValue = .ones([heads,dim]); _relScale.wrappedValue = .ones([heads,t.relativeDim])
        _relProjection.wrappedValue = .zeros([t.relativeDim,extent])
        if local {
            _keyConvolution.wrappedValue=InklingShortConvolution(channels:kvHeads*dim,kernel:t.convolution,index:0)
            _valueConvolution.wrappedValue=InklingShortConvolution(channels:kvHeads*dim,kernel:t.convolution,index:1)
        } else {
            _keyConvolution.wrappedValue=InklingDynamicConvolution(t,channels:kvHeads*dim,heads:kvHeads,index:0)
            _valueConvolution.wrappedValue=InklingDynamicConvolution(t,channels:kvHeads*dim,heads:kvHeads,index:1)
        }
        super.init()
    }
    func prepareDensePrefillWeights() {
        guard Self.densePrefillEnabled, Device.defaultDevice().deviceType == .gpu else { return }
        densePrefill.query = .init(q, native: Self.densePrefillMetal)
        densePrefill.gate = .init(gate, native: Self.densePrefillMetal)
        densePrefill.output = .init(o, native: Self.densePrefillMetal)
        if Self.densePrefillKV {
            densePrefill.key = .init(k, native: true)
            densePrefill.value = .init(v, native: true)
        }
        let projections = [densePrefill.query, densePrefill.key, densePrefill.value, densePrefill.gate, densePrefill.output]
        MLX.eval(projections.compactMap { $0?.matrix })
    }

    @discardableResult
    override func update(
        parameters: ModuleParameters, verify: Module.VerifyUpdate,
        path: [String] = [], modulePath: [String] = []
    ) throws -> Self {
        densePrefill.clear()
        return try super.update(parameters: parameters, verify: verify, path: path, modulePath: modulePath)
    }

    private func densePrefillProjection(
        _ input: MLXArray, _ linear: Linear, _ prepared: InklingDensePrefillWeights.Projection?
    ) -> MLXArray? {
        guard let prepared, prepared.source === linear,
              input.dtype == .bfloat16, input.dim(0) == 1, [512, 768].contains(input.dim(1))
        else { return nil }
        if prepared.matrix.dtype == .float16 {
            return Inkling2InferenceKernels.denseHalfPrefillMPP(input, weight: prepared.matrix)
        }
        return matmul(input, prepared.matrix)
    }

    private func normalizedConvolution(
        _ input: MLXArray, source: MLXArray, convolution: Module?,
        isValue: Bool, cache: Inkling2VisitCache?
    ) -> MLXArray? {
        guard Inkling2InferenceKernels.fusedKVConvolutionNormalizationEnabled,
              Inkling2InferenceKernels.fusedKVConvolutionEnabled,
              Device.defaultDevice().deviceType == .gpu,
              dim == 128, kvHeads == 8, !isValue || t.normalizeV,
              input.ndim == 3, input.dim(0) == 1, input.dim(2) == 1024, input.dtype == .bfloat16,
              (1...512).contains(input.dim(1)) || [768, 1024, 2048].contains(input.dim(1))
        else { return nil }

        let index: Int
        let result: [MLXArray]?
        let limit = isValue ? t.eps : t.qClip
        if let layer = convolution as? InklingShortConvolution, layer.kernel == 4 {
            // The large, static V case still favors the native RMS operator.
            guard !isValue || input.dim(1) <= 128 else { return nil }
            index = layer.index
            let history = cache?.convolutions[index] ?? .zeros([1, 3, 1024])
            let separate = input.dim(1) > 8 || !Inkling2InferenceKernels.fusedShortConvolutionEnabled
            result = Inkling2InferenceKernels.normalizedKVConvolution(
                input, old: history, weight: layer.conv.weight, projected: nil,
                separate: separate, isValue: isValue, limit: limit)
        } else if let layer = convolution as? InklingDynamicConvolution, layer.kernel == 4, layer.heads == 8 {
            index = layer.index
            let history = cache?.convolutions[index] ?? .zeros([1, 3, 1024])
            result = Inkling2InferenceKernels.normalizedKVConvolution(
                input, old: history, weight: layer.taps, projected: layer.projection(source),
                separate: true, isValue: isValue, limit: limit)
        } else {
            return nil
        }
        guard let result else { return nil }
        cache?.convolutions[index] = result[1]
        return result[0]
    }

    func callAsFunction(_ x: MLXArray, keyInput: MLXArray, valueInput: MLXArray, cache: Inkling2VisitCache?) throws -> MLXArray {
        let b=x.dim(0), n=x.dim(1), dtype=x.dtype
        let kvRows = keyInput.dim(1)
        let kProjected = densePrefillProjection(keyInput, k, densePrefill.key) ?? k(keyInput)
        let vProjected = densePrefillProjection(valueInput, v, densePrefill.value) ?? v(valueInput)
        let kvShape = [b, kvRows, kvHeads, dim]
        let keyClipped: MLXArray
        if let fusedKey = normalizedConvolution(
            kProjected, source: keyInput, convolution: keyConvolution, isValue: false, cache: cache)
        {
            keyClipped = fusedKey.reshaped(kvShape)
        } else {
            let key = local
                ? (keyConvolution as! InklingShortConvolution)(kProjected, cache)
                : (keyConvolution as! InklingDynamicConvolution)(kProjected, input: keyInput, cache: cache)
            keyClipped = inklingL2Clip(key.reshaped(kvShape), threshold: t.qClip)
        }
        var value: MLXArray
        if let fusedValue = normalizedConvolution(
            vProjected, source: valueInput, convolution: valueConvolution, isValue: true, cache: cache)
        {
            value = fusedValue.reshaped(kvShape)
        } else {
            let val = local
                ? (valueConvolution as! InklingShortConvolution)(vProjected, cache)
                : (valueConvolution as! InklingDynamicConvolution)(vProjected, input: valueInput, cache: cache)
            value = val.reshaped(kvShape)
            if t.normalizeV {
                value = MLXFast.rmsNorm(value.asType(.float32), weight: MLXArray.ones([dim]), eps: t.eps).asType(dtype)
            }
        }
        let queryProjection = densePrefillProjection(x, q, densePrefill.query)
            ?? Inkling2InferenceKernels.q8PrefillMPP(x, projection: q) ?? q(x)
        var query = inklingL2Clip(queryProjection.reshaped([b,n,heads,dim]), threshold: t.qClip, scale: qScale)
        var relative=inklingL2Clip(r(x).reshaped([b,n,heads,t.relativeDim]),threshold:t.relativeClip,scale:relScale)
        let oldOffset=cache?.offset ?? 0
        // For this entire chunk, max(position / floor, 1) is one whenever
        // its final position lies at or below the floor.
        if !local, let floor = t.logFloor, !Self.skipUnitLogScale || oldOffset + kvRows > floor {
            let queryStart = oldOffset + kvRows - n
            let positions=MLXArray(Int32(queryStart+1)..<Int32(queryStart+n+1)).asType(.float32)
            let tau=1+t.logAlpha*log(maximum(positions/Float(floor),1))
            query=(query.asType(.float32)*tau.reshaped([1,n,1,1])).asType(dtype)
            relative=(relative.asType(.float32)*tau.reshaped([1,n,1,1])).asType(dtype)
        }
        query=query.transposed(0,2,1,3)
        let keys=keyClipped.transposed(0,2,1,3)
        value=value.transposed(0,2,1,3)
        let sinks=sink(x).transposed(0,2,1).expandedDimensions(axis:-1)
        let projection = relProjection.asType(dtype)
        var output: MLXArray
#if canImport(Darwin)
        if let cache, let history = cache.spillHistory {
            output = try inklingSpilledAttention(
                queries: query, keys: keys, values: value, relative: relative,
                projection: projection, sinks: sinks, history: history, extent: extent)
            cache.offset = history.count
        } else {
            output = residentAttention(
                query: query, keys: keys, values: value, relative: relative,
                projection: projection, sinks: sinks, cache: cache)
        }
#else
        output = residentAttention(
            query: query, keys: keys, values: value, relative: relative,
            projection: projection, sinks: sinks, cache: cache)
#endif
        output=output.transposed(0,2,1,3).reshaped([b,n,heads*dim])
        let gating = densePrefillProjection(x, gate, densePrefill.gate)
            ?? Inkling2InferenceKernels.q8PrefillMPP(x, projection: gate) ?? gate(x)
        output=(output.asType(.float32)*sigmoid(gating.asType(.float32))).asType(dtype)
        return densePrefillProjection(output, o, densePrefill.output) ?? o(output)
    }

    private func residentAttention(
        query: MLXArray, keys: MLXArray, values: MLXArray, relative: MLXArray,
        projection: MLXArray, sinks: MLXArray, cache: Inkling2VisitCache?
    ) -> MLXArray {
        let (keys, values) = cache?.update(keys: keys, values: values) ?? (keys, values)
        let count = keys.dim(2)
        let keysWithSink: MLXArray
        let valuesWithSink: MLXArray
        if let reserved = cache?.chunkWithReservedSink(count: count) {
            (keysWithSink, valuesWithSink) = reserved
        } else {
            let zero = MLXArray.zeros([query.dim(0), kvHeads, 1, dim], dtype: values.dtype)
            keysWithSink = concatenated([keys, zero], axis: 2)
            valuesWithSink = concatenated([values, zero], axis: 2)
        }
        let scale = 1 / sqrt(Float(dim))
#if os(macOS)
        if Self.relativeBandPrefillEnabled, !local || Self.relativeBandLocalEnabled, dim == 128,
            query.dtype == .bfloat16, query.dim(2) >= 32, Device.defaultDevice().deviceType == .gpu
        {
            let projected = matmul(relative, projection).transposed(0, 2, 1, 3)
            let compactBias = concatenated([projected, sinks], axis: -1).asType(query.dtype)
            return MLX.MLXFast.scaledDotProductAttentionWithRelativeBand(
                queries: query, keys: keysWithSink, values: valuesWithSink, scale: scale,
                bias: compactBias, windowSize: local ? t.window : 0)
        }
#endif
        let window = local ? t.window : 0
#if os(macOS)
        if Inkling2InferenceKernels.fusedDecodeRelativeMaskEnabled,
            let mask = Inkling2InferenceKernels.decodeRelativeMask(
                relative: relative, projection: projection, sinks: sinks, count: count, window: window)
        {
            return MLXFast.scaledDotProductAttention(
                queries: query, keys: keysWithSink, values: valuesWithSink, scale: scale, mask: .array(mask))
        }
#endif
        let mask = inklingBandedMask(
            relative: relative, projection: projection, offset: count - query.dim(2),
            count: count, window: window, extent: extent)
        return MLXFast.scaledDotProductAttention(
            queries: query, keys: keysWithSink, values: valuesWithSink, scale: scale,
            mask: .array(concatenated([mask, sinks], axis: -1)))
    }

}

func inklingBandedMask(relative: MLXArray, projection: MLXArray, offset: Int, count: Int, window: Int, extent: Int) -> MLXArray {
    let n=relative.dim(1), b=relative.dim(0), h=relative.dim(2)
    let projected=matmul(relative,projection).transposed(0,2,1,3)
    if Inkling2InferenceKernels.fusedMaskEnabled, Device.defaultDevice().deviceType == .gpu,
       let mask = Inkling2InferenceKernels.bandedMask(
           projected, count: count, offset: offset, window: window, extent: extent) {
        return mask.asType(relative.dtype)
    }
    let qp=MLXArray(Int32(offset)..<Int32(offset+n)).expandedDimensions(axis:1)
    let kp=MLXArray(Int32(0)..<Int32(count)).expandedDimensions(axis:0)
    let distance=qp-kp
    let indices=broadcast(clip(distance,min:0,max:extent-1).reshaped([1,1,n,count]),to:[b,h,n,count])
    var bias=takeAlong(projected,indices,axis:-1)
    bias=which(distance.reshaped([1,1,n,count]) .>= extent,MLXArray(Float(0)),bias)
    var invalid=distance .< 0
    if window>0 { invalid=invalid | (distance .>= window) }
    return which(invalid.reshaped([1,1,n,count]),MLXArray(Float(-1e30)),bias).asType(relative.dtype)
}

final class InklingExpertProjection: Module {
    @ParameterInfo var weight: MLXArray
    @ParameterInfo var scales: MLXArray?
    @ParameterInfo var biases: MLXArray?
    @ParameterInfo(key:"weight_scale_2") var outer: MLXArray?
    let quant: Inkling2LoopConfiguration.Quant?
    init(input:Int,output:Int,experts:Int,quant:Inkling2LoopConfiguration.Quant?) {
        self.quant=quant
        if let quant {
            _weight.wrappedValue = .zeros([experts,output,input*quant.bits/32],dtype:.uint32)
            let metadataShape = [experts, output, input / quant.groupSize]
            _scales.wrappedValue = .zeros(metadataShape, dtype: quant.mode == "affine" ? .bfloat16 : .uint8)
            if quant.mode == "affine" {
                _biases.wrappedValue = .zeros(metadataShape, dtype: .bfloat16)
            }
            if quant.mode=="nvfp4" { _outer.wrappedValue = .ones([experts],dtype:.float32) }
        } else { _weight.wrappedValue = .zeros([experts,output,input]) }
        super.init()
    }
    func callAsFunction(_ x:MLXArray,_ indices:MLXArray,sortedIndices:Bool = false)->MLXArray {
        guard let quant else { return gatherMM(x,weight.swappedAxes(-1,-2),rhsIndices:indices) }
        if quant.mode == "affine" {
            return gatherQuantizedMM(x, weight, scales: scales!, biases: biases, rhsIndices: indices,
                transpose: true, groupSize: quant.groupSize, bits: quant.bits, mode: .affine,
                sortedIndices: sortedIndices)
        }
        let mode:QuantizationMode=quant.mode=="nvfp4" ? .nvfp4:.mxfp8
        if let outer {
            if Device.defaultDevice().deviceType == .gpu {
                // MLX NVFP4 globalScale is tensor absmax, not the stored
                // post-product multiplier. Fuse it BEFORE BF16 rounding,
                // matching MLX-VLM ScaledQuantizedSwitchLinear exactly.
                return gatherQuantizedMM(x,weight,scales:scales!,biases:nil,rhsIndices:indices,
                    transpose:true,groupSize:quant.groupSize,bits:quant.bits,mode:mode,
                    globalScale:outer.asType(.float32) * 2688,sortedIndices:sortedIndices)
            }
            let y=gatherQuantizedMM(x.asType(.float32),weight,scales:scales!,biases:nil,rhsIndices:indices,
                transpose:true,groupSize:quant.groupSize,bits:quant.bits,mode:mode,sortedIndices:sortedIndices)
            let selected=outer[indices]
            return (y*selected.reshaped(selected.shape+[1,1])).asType(x.dtype)
        }
        return gatherQuantizedMM(x,weight,scales:scales!,biases:nil,rhsIndices:indices,
            transpose:true,groupSize:quant.groupSize,bits:quant.bits,mode:mode,sortedIndices:sortedIndices)
    }
}
final class InklingSwitchMLP:Module {
    @ModuleInfo(key:"gate_proj") var gate:InklingExpertProjection
    @ModuleInfo(key:"up_proj") var up:InklingExpertProjection
    @ModuleInfo(key:"down_proj") var down:InklingExpertProjection
    let t:Inkling2LoopConfiguration.Text
    init(_ c:Inkling2LoopConfiguration,layer:Int) {
        t=c.text
        _gate.wrappedValue=InklingExpertProjection(input:t.hidden,output:t.intermediate,experts:t.experts,quant:c.expertQuant(layer:layer,projection:"gate_proj"))
        _up.wrappedValue=InklingExpertProjection(input:t.hidden,output:t.intermediate,experts:t.experts,quant:c.expertQuant(layer:layer,projection:"up_proj"))
        _down.wrappedValue=InklingExpertProjection(input:t.intermediate,output:t.hidden,experts:t.experts,quant:c.expertQuant(layer:layer,projection:"down_proj"))
        super.init()
    }
    func callAsFunction(_ x:MLXArray,_ indices:MLXArray)->MLXArray {
        let sorted = Inkling2InferenceKernels.sortedExpertPrefillEnabled
            && Device.defaultDevice().deviceType == .gpu
            && x.dim(1) > 8 && indices.size >= 64
        return project(x, indices, sortPrefill: sorted)
    }
    // Match the authored token/expert gather-sort and scatter-unsort boundary.
    // Weights stay in their original packed format. Restore route order before
    // the caller's FP32 weighted sum; selected IDs and scores never change.
    func project(_ x: MLXArray, _ indices: MLXArray, sortPrefill: Bool) -> MLXArray {
        if sortPrefill, Inkling2InferenceKernels.directGroupedPrefillEnabled,
           x.ndim == 3, x.dim(0) == 1, indices.shape == [1, x.dim(1), 8]
        {
            let flat = indices.flattened()
            let order = Inkling2InferenceKernels.histogramGroupedPrefillEnabled ? nil : argSort(flat)
            let routed = order.map { flat[$0] } ?? flat
            if let grouped = Inkling2InferenceKernels.groupedPrefillActivation(
                x, indices: routed, gate: gate, up: up, gateCap: t.gateCap, upCap: t.upCap,
                down: down, routeOrder: order, originalRouteOrder: true)
            {
                return grouped.reshaped(indices.shape + [t.hidden])
            }
        }
        var expanded=x.expandedDimensions(axes:[-2,-3]), selected=indices
        var inverse: MLXArray?
        if sortPrefill {
            if Inkling2InferenceKernels.fusedExpertGatherEnabled,
                let sorted = Inkling2InferenceKernels.sortedExpertGather(input: expanded, indices: indices)
            {
                expanded = sorted.input
                selected = sorted.indices
                inverse = sorted.inverse
            } else {
                let sorted = gatherSort(x: expanded, indices: indices)
                expanded=sorted.0; selected=sorted.1; inverse=sorted.2
            }
        }
        var result: MLXArray
        if sortPrefill, let grouped = Inkling2InferenceKernels.groupedPrefillActivation(
            expanded, indices: selected, gate: gate, up: up, gateCap: t.gateCap, upCap: t.upCap, down: down)
        {
            result = grouped
        } else {
            let act = activation(x, expanded: expanded, indices: selected, sorted: sortPrefill)
            result = down(act, selected, sortedIndices: sortPrefill)
        }
        if let inverse { result=scatterUnsort(x:result,invOrder:inverse,shape:indices.shape) }
        return result.squeezed(axis:-2)
    }

    func decodeActivation(_ x: MLXArray, indices: MLXArray) -> MLXArray {
        activation(x, expanded: x.expandedDimensions(axes: [-2, -3]), indices: indices, sorted: false)
    }

    private func activation(
        _ x: MLXArray, expanded: MLXArray, indices: MLXArray, sorted: Bool
    ) -> MLXArray {
        if sorted, let grouped = Inkling2InferenceKernels.groupedPrefillActivation(
            expanded, indices: indices, gate: gate, up: up, gateCap: t.gateCap, upCap: t.upCap)
        {
            return grouped
        }
        let g: MLXArray, u: MLXArray
        if Inkling2InferenceKernels.pairedExpertDecodeEnabled, !sorted,
           let pair = Inkling2InferenceKernels.pairedExpertProjections(x, indices: indices, gate: gate, up: up) {
            (g, u) = pair
        } else {
            g = gate(expanded, indices, sortedIndices: sorted)
            u = up(expanded, indices, sortedIndices: sorted)
        }
        return Inkling2CompiledPrimitives.activation(g, u, gateCap: t.gateCap, upCap: t.upCap)
    }
}
private final class InklingRouterOperands {
    var matrices: (weight: MLXArray, correction: MLXArray)?
    let gain: MLXArray

    init(gain: Float) { self.gain = MLXArray(gain) }
}

final class InklingMoE:Module {
    private static let prepareRouterEnabled =
        ProcessInfo.processInfo.environment["VMLX_INKLING_RESIDENT_ROUTER"] == "1"
    private let routerOperands: InklingRouterOperands

    @ParameterInfo(key:"gate_weight") var router:MLXArray
    @ParameterInfo(key:"e_score_correction_bias") var correction:MLXArray
    @ModuleInfo(key:"switch_mlp") var experts:InklingSwitchMLP
    let t:Inkling2LoopConfiguration.Text
    private let compiledRoute: @Sendable ([MLXArray]) -> [MLXArray]
    init(_ c:Inkling2LoopConfiguration,layer:Int) {
        t=c.text
        compiledRoute=Inkling2CompiledPrimitives.makeRoute(topK:c.text.topK)
        routerOperands = InklingRouterOperands(gain: c.text.routeScale)
        _router.wrappedValue = .zeros([t.experts,t.hidden]);_correction.wrappedValue = .zeros([t.experts])
        _experts.wrappedValue=InklingSwitchMLP(c,layer:layer);super.init()
    }
    func prepareRouterOperands() -> [MLXArray] {
        guard Self.prepareRouterEnabled, Device.defaultDevice().deviceType == .gpu,
              router.shape == [128, 2304], router.dtype == .bfloat16,
              correction.shape == [128], t.topK == 8
        else { return [] }
        let weight = router.asType(.float32)
        let bias = correction.asType(.float32)
        routerOperands.matrices = (weight, bias)
        return [weight, bias]
    }

    func resetRouterOperands() { routerOperands.matrices = nil }

    func route(_ x: MLXArray, allowFusedDecode: Bool = true) -> (indices: MLXArray, weights: MLXArray) {
        let weight = routerOperands.matrices?.weight ?? router
        let bias = routerOperands.matrices?.correction ?? correction
        let scale = routerOperands.gain
        if (allowFusedDecode || x.dim(1) != 1),
           let route = Inkling2InferenceKernels.fusedRoute(
            x, weight: weight, storedWeight: router, bias: bias, scale: scale, topK: t.topK)
        {
            return route
        }
        let args = [x, weight, bias, scale]
        let routed = Inkling2CompiledPrimitives.useCompiled ? compiledRoute(args)
            : Inkling2CompiledPrimitives.routeEager(args, topK: t.topK)
        return (routed[0], routed[1])
    }

    func routedProjections(_ x: MLXArray, allowFusedDecode: Bool = true) -> (experts: MLXArray, weights: MLXArray) {
        let routed = route(x, allowFusedDecode: allowFusedDecode)
        return (experts(x, routed.indices), routed.weights)
    }
    func callAsFunction(_ x: MLXArray, allowFusedDecode: Bool = true) -> MLXArray {
        let routed = routedProjections(x, allowFusedDecode: allowFusedDecode)
        return Inkling2CompiledPrimitives.combine(routed.experts, routed.weights)
    }
}

private final class InklingAttentionControllerCache {
    var packed: (down: MLXArray, up: MLXArray, individual: [MLXArray])?
}

final class InklingDecoderLayer:Module {
    static let reuseLocalInputNorm =
        ProcessInfo.processInfo.environment["VMLX_INKLING_REUSE_LOCAL_QKV_NORM"] == "1"
    static let batchedControllersEnabled =
        ProcessInfo.processInfo.environment["VMLX_INKLING_BATCHED_ATTENTION_CONTROLLERS"] == "1"
    private let attentionControllerCache = InklingAttentionControllerCache()
    @ModuleInfo(key:"attention_input") var attentionInput:InklingAttentionResidual?
    @ModuleInfo(key:"mlp_input") var mlpInput:InklingAttentionResidual
    @ModuleInfo(key:"self_attn") var attention:InklingAttention
    @ModuleInfo var mlp:InklingMoE
    @ModuleInfo(key:"input_layernorm") var localNorm:RMSNorm?
    @ModuleInfo(key:"q_input_layernorm") var qNorm:RMSNorm?
    @ModuleInfo(key:"k_input_layernorm") var kNorm:RMSNorm?
    @ModuleInfo(key:"v_input_layernorm") var vNorm:RMSNorm?
    @ModuleInfo(key:"post_attention_layernorm") var postNorm:RMSNorm
    @ModuleInfo(key:"attn_sconv") var attnConv:InklingShortConvolution
    @ModuleInfo(key:"mlp_sconv") var mlpConv:InklingShortConvolution
    @ModuleInfo(key:"q_message_gate") var qMessage:InklingMessageGate?
    @ModuleInfo(key:"k_message_gate") var kMessage:InklingMessageGate?
    @ModuleInfo(key:"v_message_gate") var vMessage:InklingMessageGate?
    @ModuleInfo(key:"mlp_message_gate") var mlpMessage:InklingMessageGate?
    let local:Bool,boundary:Bool
    init(_ c:Inkling2LoopConfiguration,layer:Int) {
        let t=c.text;local=t.sliding(layer);boundary=layer%t.block==0
        if layer>0 { _attentionInput.wrappedValue=InklingAttentionResidual(t,queries:local ? 1:3) }
        _mlpInput.wrappedValue=InklingAttentionResidual(t);_attention.wrappedValue=InklingAttention(c,layer:layer)
        _mlp.wrappedValue=InklingMoE(c,layer:layer)
        if local { _localNorm.wrappedValue=RMSNorm(dimensions:t.hidden,eps:t.eps) }
        else { _qNorm.wrappedValue=RMSNorm(dimensions:t.hidden,eps:t.eps);_kNorm.wrappedValue=RMSNorm(dimensions:t.hidden,eps:t.eps);_vNorm.wrappedValue=RMSNorm(dimensions:t.hidden,eps:t.eps) }
        _postNorm.wrappedValue=RMSNorm(dimensions:t.hidden,eps:t.eps)
        _attnConv.wrappedValue=InklingShortConvolution(channels:t.hidden,kernel:t.convolution,index:2)
        _mlpConv.wrappedValue=InklingShortConvolution(channels:t.hidden,kernel:t.convolution,index:3)
        if t.loop.coreStart<=layer && layer<t.loop.coreEnd {
            _qMessage.wrappedValue=InklingMessageGate(t);_kMessage.wrappedValue=InklingMessageGate(t)
            _vMessage.wrappedValue=InklingMessageGate(t);_mlpMessage.wrappedValue=InklingMessageGate(t)
        }
        super.init()
    }
    func prepareAttentionControllers() -> [MLXArray] {
        attentionControllerCache.packed = nil
        guard Self.batchedControllersEnabled, let qMessage, let kMessage, let vMessage,
            let q = qMessage.preparedOutputPair, let k = kMessage.preparedOutputPair,
            let v = vMessage.preparedOutputPair else { return [] }
        let down = stacked([qMessage.down.weight, kMessage.down.weight, vMessage.down.weight])
            .transposed(0, 2, 1)
        let up = stacked([q, k, v]).transposed(0, 2, 1)
        attentionControllerCache.packed = (down, up, [q, k, v])
        return [down, up]
    }

    @discardableResult
    override func update(
        parameters: ModuleParameters, verify: Module.VerifyUpdate,
        path: [String] = [], modulePath: [String] = []
    ) throws -> Self {
        attentionControllerCache.packed = nil
        return try super.update(parameters: parameters, verify: verify, path: path, modulePath: modulePath)
    }

    private func applyAttentionControllers(_ inputs: [MLXArray], messages: MLXArray) -> [MLXArray]? {
        let width = 2304
        guard let packed = attentionControllerCache.packed, let qMessage,
            qMessage.preparedOutputPair === packed.individual[0],
            kMessage?.preparedOutputPair === packed.individual[1],
            vMessage?.preparedOutputPair === packed.individual[2],
            inputs.allSatisfy({ $0.shape == [1, 1, width] }),
            messages.shape == [1, 1, 4, width] else { return nil }

        let hidden = stacked(inputs.map { $0.asType(.float32) }).reshaped([3, 1, width])
        let message = messages[.ellipsis, ..<3, 0...].asType(.float32).reshaped([3, 1, width])
        let normalized = MLXFast.rmsNorm(
            stacked([hidden, message], axis: -2), weight: MLXArray.ones([width]), eps: qMessage.eps
        ).reshaped([3, 1, 2 * width])
        let projected = matmul(normalized.asType(packed.down.dtype), packed.down).asType(.float32)
        let gates = tanh(matmul(projected, packed.up))
        let updated = (1 - gates[.ellipsis, ..<width]) * hidden
            + gates[.ellipsis, width...] * message
        return (0..<3).map { updated[$0].reshaped([1, 1, width]) }
    }

    func callAsFunction(
        _ x: MLXArray, blocks: inout [MLXArray], cache: Inkling2VisitCache?, messages: MLXArray?,
        cacheOnlyTail: Int? = nil, depthCache: InklingPrefillDepthCache? = nil
    ) throws -> MLXArray {
        let mixed = attentionInput?(blocks, x, sharedDepth: cache?.sharedDepth ?? false, depthCache: depthCache)
            ?? x.expandedDimensions(axis: -2)
        var parts=(0..<3).map { mixed[.ellipsis,min($0,mixed.dim(-2)-1),0...] }
        func normalizationLayers() -> [RMSNorm] {
            local ? [localNorm!, localNorm!, localNorm!] : [qNorm!, kNorm!, vNorm!]
        }
        var fusedControllerInputs: [MLXArray]?
        if let messages {
            let controllers = [qMessage!, kMessage!, vMessage!]
            if cacheOnlyTail == nil, Inkling2InferenceKernels.fusedPrefillControllerEnabled {
                let norms = normalizationLayers()
                let merged = (0..<3).compactMap { i in
                    controllers[i].normalized(parts[i], messages[.ellipsis, i, 0...],
                        using: norms[i], outputType: x.dtype)
                }
                if merged.count == 3 { fusedControllerInputs = merged }
            }
            if fusedControllerInputs == nil {
                parts = applyAttentionControllers(parts, messages: messages)
                    ?? zip(parts, controllers).enumerated().map { i, pair in
                        pair.1(pair.0, messages[.ellipsis, i, 0...])
                    }
            }
        }
        func tail(_ rows: MLXArray, count: Int) -> MLXArray {
            rows[0..., (rows.dim(1) - count)..., 0...]
        }

        // All K/V rows are retained. The final convolution needs only its
        // raw MoE history, and the attention convolution needs one more halo.
        let attentionRows = cacheOnlyTail.map { $0 + attnConv.kernel - 1 }
        if let attentionRows { parts[0] = tail(parts[0], count: attentionRows) }
        let normalized: [MLXArray]
        if let fusedControllerInputs {
            normalized = fusedControllerInputs
        } else if Self.reuseLocalInputNorm, local, messages == nil, attentionRows == nil,
           mixed.dim(-2) == 1, let localNorm
        {
            normalized = Array(repeating: localNorm(parts[0]).asType(x.dtype), count: 3)
        } else {
            normalized = zip(parts, normalizationLayers()).map { $0.1($0.0).asType(x.dtype) }
        }
        let a=try attention(normalized[0],keyInput:normalized[1],valueInput:normalized[2],cache:cache)
        let residual: MLXArray
        if boundary {
            residual = attnConv(a, cache).asType(.float32)
            blocks.append(x)
        } else {
            let skip = attentionRows.map { tail(x, count: $0) } ?? x
            residual = attnConv(a, cache, adding: skip, outputType: .float32)
        }
        let mlpResidual = cacheOnlyTail.map { tail(residual, count: $0) } ?? residual
        let mlpBlocks = cacheOnlyTail.map { count in blocks.map { tail($0, count: count) } } ?? blocks
        let mixedExpertInput = mlpInput(mlpBlocks, mlpResidual,
            sharedDepth: cache?.sharedDepth ?? false, depthCache: depthCache)
        let h = mixedExpertInput[.ellipsis, 0, 0...]
        let expertInput: MLXArray
        if let messages, let mlpMessage {
            let message = messages[.ellipsis, 3, 0...]
            expertInput = mlpMessage.normalized(h, message, using: postNorm, outputType: x.dtype)
                ?? postNorm(mlpMessage(h, message)).asType(x.dtype)
        } else {
            expertInput = postNorm(h).asType(x.dtype)
        }
        let allowFusedDecode = cache?.usesReferenceDecodeRouting != true
        if Inkling2InferenceKernels.fusedPrefillExpertTailEnabled,
            Inkling2InferenceKernels.fusedConvolutionResidualEnabled,
            let cache, !cache.usesActiveKVSpill, Device.defaultDevice().deviceType == .gpu,
            [512, 768].contains(expertInput.dim(1)), expertInput.dim(0) == 1, expertInput.dim(2) == 2304,
            expertInput.dtype == .bfloat16, mlp.t.topK == 8, mlpConv.kernel == 4
        {
            let history = cache.convolutions[mlpConv.index] ?? .zeros([1, 3, 2304])
            let routed = mlp.routedProjections(expertInput)
            if let result = Inkling2InferenceKernels.prefillExpertTail(
                routed.experts, scores: routed.weights, history: history,
                weight: mlpConv.conv.weight, residual: mlpResidual)
            {
                cache.convolutions[mlpConv.index] = result[1]
                return result[0]
            }
        }
        if Inkling2InferenceKernels.fusedExpertTailEnabled,
            Inkling2InferenceKernels.fusedConvolutionResidualEnabled,
            let cache, !cache.usesActiveKVSpill,
            Device.defaultDevice().deviceType == .gpu,
            x.shape == [1, 1, 2304], x.dtype == .bfloat16, mlp.t.topK == 8,
            mlpConv.kernel == 4, mlpResidual.dtype == .float32
        {
            let old = cache.convolutions[mlpConv.index] ?? .zeros([1, 3, 2304])
            let convWeight = mlpConv.conv.weight
            if Inkling2InferenceKernels.fusedExpertDownEnabled, mlp.experts.down.quant?.mode == "nvfp4" {
                let routed = mlp.route(expertInput, allowFusedDecode: allowFusedDecode)
                let activation = mlp.experts.decodeActivation(expertInput, indices: routed.indices)
                if let result = Inkling2InferenceKernels.expertDownTail(
                    activation, indices: routed.indices, scores: routed.weights,
                    down: mlp.experts.down, state: old, weight: convWeight, residual: mlpResidual
                ) {
                    cache.convolutions[mlpConv.index] = result[1]
                    return result[0]
                }
            }
            let routed = mlp.routedProjections(expertInput, allowFusedDecode: allowFusedDecode)
            let result = Inkling2InferenceKernels.expertTail(
                routed.experts, scores: routed.weights, state: old,
                weight: convWeight, residual: mlpResidual)
            cache.convolutions[mlpConv.index] = result[1]
            return result[0]
        }
        let mixedExperts = mlp(expertInput, allowFusedDecode: allowFusedDecode)
        return mlpConv(mixedExperts, cache, adding: mlpResidual, outputType: x.dtype)
    }
}
enum InklingPrefillGeometry {
    static let visitsPerSegment = {
        let value = ProcessInfo.processInfo.environment["VMLX_INKLING_SEGMENTED_PREFILL"].flatMap(Int.init) ?? 0
        return (1...8).contains(value) ? value : 0
    }()
    static let rowLimit = visitsPerSegment > 0 ? 2048 : 512
}

final class InklingTextModel:Module {
    private static let submitPrefillHead =
        ProcessInfo.processInfo.environment["VMLX_INKLING_SUBMIT_PREFILL_HEAD"] == "1"
    private static let submitDecodeHead =
        ProcessInfo.processInfo.environment["VMLX_INKLING_DECODE_SUBMIT_HEAD"] == "1"

    @ModuleInfo(key:"embed_tokens") var embed:Embedding
    @ModuleInfo(key:"embed_norm") var embedNorm:RMSNorm
    @ModuleInfo var layers:[InklingDecoderLayer]
    @ModuleInfo(key:"final_input") var finalInput:InklingAttentionResidual
    @ModuleInfo var norm:RMSNorm
    @ModuleInfo(key:"message_input") var messageInput:InklingMessageAttention
    let t:Inkling2LoopConfiguration.Text
    init(_ c:Inkling2LoopConfiguration) {
        t = c.text
        if let q = c.quantization[Inkling2LoopConfiguration.embeddingPath] {
            _embed.wrappedValue = QuantizedEmbedding(
                weight: .zeros([t.vocab, t.hidden * q.bits / 32], dtype: .uint32),
                scales: .zeros([t.vocab, t.hidden / q.groupSize], dtype: .bfloat16),
                biases: .zeros([t.vocab, t.hidden / q.groupSize], dtype: .bfloat16),
                groupSize: q.groupSize, bits: q.bits)
        } else {
            _embed.wrappedValue = Embedding(embeddingCount: t.vocab, dimensions: t.hidden)
        }
        _embedNorm.wrappedValue=RMSNorm(dimensions:t.hidden,eps:t.eps)
        _layers.wrappedValue=(0..<t.layers).map { InklingDecoderLayer(c,layer:$0) }
        _finalInput.wrappedValue=InklingAttentionResidual(t);_norm.wrappedValue=RMSNorm(dimensions:t.hidden,eps:t.eps)
        _messageInput.wrappedValue=InklingMessageAttention(t);super.init()
    }
    func callAsFunction(
        _ input: MLXArray, cache: [KVCache]?, cacheOnly: Bool = false, finalHiddenRows: Int? = nil,
        allowEarlySubmission: Bool = true
    ) throws -> MLXArray {
        let sharedDepth = (cache?.first as? Inkling2VisitCache)?.sharedDepth ?? false
        let rows = input.dim(1)
        let submitHead = allowEarlySubmission && sharedDepth && ((Self.submitDecodeHead && input.size == 1)
            || (Self.submitPrefillHead && rows == 512))
            && Device.defaultDevice().deviceType == .gpu
            && cache?.contains(where: {
                ($0 as? Inkling2VisitCache)?.usesActiveKVSpill == true
            }) == false
        var x=embedNorm(embed(input)),blocks:[MLXArray]=[]
        var preLoop:(MLXArray,[MLXArray])?,previous:([MLXArray],MLXArray)?
        let schedule = t.schedule
        let segmentSize = rows > 512 && sharedDepth && cache?.contains(where: {
            ($0 as? Inkling2VisitCache)?.usesActiveKVSpill == true
        }) == false ? InklingPrefillGeometry.visitsPerSegment : 0
        var pendingCache: [MLXArray] = []
        let depthCache: InklingPrefillDepthCache? = InklingPrefillDepthCache.enabled
            && sharedDepth && t.normalizeValues && (128...InklingPrefillGeometry.rowLimit).contains(rows)
            && Device.defaultDevice().deviceType == .gpu
            ? InklingPrefillDepthCache(rows: rows, hidden: t.hidden) : nil
        for (visit,physical) in schedule.enumerated() {
            if physical==t.loop.coreStart {
                if let saved=preLoop {
                    previous=(Array(blocks.dropFirst(saved.1.count+1)),x)
                    x=saved.0;blocks=saved.1
                } else { preLoop=(x,blocks) }
            }
            let messages:MLXArray?
            if let previous, physical<t.loop.coreEnd {
                messages = messageInput(previous.0, previous.1, layer: physical - t.loop.coreStart,
                    sharedDepth: sharedDepth, depthCache: depthCache)
            } else { messages=nil }
            let lastVisit = visit == schedule.count - 1
            let cacheOnlyTail: Int?
            if lastVisit, cacheOnly || finalHiddenRows != nil {
                // Both ShortConvs need a context halo before the retained
                // hidden rows. The layer keeps every key and value row.
                cacheOnlyTail = (finalHiddenRows ?? 0) + t.convolution - 1
            } else {
                cacheOnlyTail = nil
            }
            let visitCache = cache?[visit] as? Inkling2VisitCache
            x = try layers[physical](
                x, blocks: &blocks, cache: visitCache, messages: messages,
                cacheOnlyTail: cacheOnlyTail, depthCache: depthCache)
            if segmentSize > 0, let visitCache {
                pendingCache.append(contentsOf: visitCache.innerState())
                if (visit + 1).isMultiple(of: segmentSize) || visit == schedule.count - 1 {
                    // Materialize the visit outputs and cache writes so the
                    // next segment can reuse Metal scratch allocations.
                    MLX.eval(pendingCache + [x] + blocks)
                    pendingCache.removeAll(keepingCapacity: true)
                }
            }
            if submitHead && visit == 3 {
                // Commit an initial section while the remaining visit graph
                // is still being built. Evaluation and cache ownership stay
                // on the existing MLX stream.
                MLX.asyncEval(x)
            }
        }
        if cacheOnly { return x }
        let mixed: MLXArray
        if let finalHiddenRows {
            func tail(_ rows: MLXArray) -> MLXArray {
                rows[0..., (rows.dim(1) - finalHiddenRows)..., 0...]
            }
            mixed = finalInput(blocks.map(tail), tail(x), sharedDepth: sharedDepth)
        } else {
            mixed = finalInput(blocks, x, sharedDepth: sharedDepth, depthCache: depthCache)
        }
        return norm(mixed[.ellipsis, 0, 0...]).asType(embedNorm.weight.dtype)
    }
}
final class InklingLanguageModel:Module {
    @ModuleInfo var model:InklingTextModel
    @ModuleInfo(key:"lm_head") var head:Linear
    init(_ c:Inkling2LoopConfiguration) {
        _model.wrappedValue = InklingTextModel(c)
        if let q = c.quantization[Inkling2LoopConfiguration.headPath] {
            let t = c.text
            _head.wrappedValue = QuantizedLinear(
                weight: .zeros([t.vocab, t.hidden * q.bits / 32], dtype: .uint32),
                scales: .zeros([t.vocab, t.hidden / q.groupSize], dtype: .bfloat16),
                biases: .zeros([t.vocab, t.hidden / q.groupSize], dtype: .bfloat16),
                groupSize: q.groupSize, bits: q.bits)
        } else {
            _head.wrappedValue = Linear(c.text.hidden, c.text.vocab, bias: false)
        }
        super.init()
    }
}
private final class InklingHeadProjectionCache {
    var weight: MLXArray?
}
public final class Inkling2LoopModel:Module,LLMModel,KVCacheDimensionProvider,ThrowingWeightSanitizing {
    private static let submitOverlappedHead =
        ProcessInfo.processInfo.environment["VMLX_INKLING_OVERLAP_SUBMIT_HEAD"]
    private static let overlapFinalPrefill =
        ProcessInfo.processInfo.environment["VMLX_INKLING_OVERLAP_FINAL_PREFILL"] == "1"
    private static let overlapPrefill =
        ProcessInfo.processInfo.environment["VMLX_INKLING_OVERLAP_PREFILL"] == "1"
    private static let retainPrefillAllocatorCache =
        ProcessInfo.processInfo.environment["VMLX_INKLING_RETAIN_PREFILL_ALLOCATOR_CACHE"] == "1"
    private static let trimPrefillCacheTail =
        ProcessInfo.processInfo.environment["VMLX_INKLING_TRIM_PREFILL_CACHE_TAIL"] == "1"
    private static let trimPrefillHead =
        ProcessInfo.processInfo.environment["VMLX_INKLING_TRIM_PREFILL_HEAD"] == "1"
    private static let trimPrefillFinalVisit =
        ProcessInfo.processInfo.environment["VMLX_INKLING_TRIM_PREFILL_FINAL_VISIT"] == "1"
    public let alignedVisitPrefixIdentity = UUID()
    public let configuration:Inkling2LoopConfiguration
    private let headProjectionCache = InklingHeadProjectionCache()
#if canImport(Darwin)
    private static let spillColdPageOverride = ProcessInfo.processInfo.environment[
        "VMLX_INKLING_SPILL_COLD_PAGES"].map { max(0, Int($0) ?? 0) }
    public private(set) var activeKVSpillColdPageBudget = spillColdPageOverride ?? 0

    /// Set the server's fallback before requesting spill geometry or creating caches.
    /// A process with an explicit override keeps that value, including zero.
    public func setDefaultActiveKVSpillColdPageBudget(_ pages: Int) {
        activeKVSpillColdPageBudget = Self.spillColdPageOverride ?? max(0, pages)
    }
#endif
    private let boundedLocalKV = ProcessInfo.processInfo.environment["VMLX_INKLING_BOUNDED_LOCAL_KV"] != "0"
    @ModuleInfo(key:"language_model") var language:InklingLanguageModel
    public var preservesCheckpointParameterDTypes: Bool { true }
    public var vocabularySize:Int { configuration.text.unpaddedVocab }
    public var kvHeads:[Int] { configuration.text.schedule.map { configuration.text.sliding($0) ? configuration.text.localKVHeads:configuration.text.kvHeads } }
    public var loraLayers:[Module] { language.model.layers }
    public var cacheStorageDTypeIdentity: String? {
        boundedLocalKV
            ? "inkling2mini-window-\(configuration.text.window)-kv-four-fp32-conv-v1"
            : "inkling2mini-full-kv-four-fp32-conv-v1"
    }
    public var cacheComputationIdentity: String? {
        // Changing query batch size can select another accumulation kernel.
        // Keep serialized prefixes from the two modes separate.
        var identity = Self.trimPrefillCacheTail
            ? "inkling2mini-3pass-ar-float-activations-trim-cache-tail-v1"
            : "inkling2mini-3pass-ar-float-activations-v1"
        if Inkling2InferenceKernels.q8PrefillMPPEnabled { identity += "-q8-mpp" }
        if InklingMessageGate.pairedProjectionEnabled { identity += "-paired-controller" }
        if InklingDecoderLayer.batchedControllersEnabled { identity += "-batched-controllers" }
        if Inkling2InferenceKernels.pairedExpertDecodeEnabled { identity += "-paired-expert" }
        if Inkling2InferenceKernels.fusedPrefillRouterEnabled { identity += "-prefill-router" }
        if Inkling2InferenceKernels.fusedPrefillControllerEnabled { identity += "-prefill-controller" }
        if InklingAttention.densePrefillEnabled {
            identity += InklingAttention.densePrefillAllLayers ? "-dense-prefill-qgo-all" : "-dense-prefill-qgo"
            if InklingAttention.densePrefillMetal { identity += "-mpp" }
            if InklingAttention.densePrefillKV { identity += "-dense-prefill-kv" }
        }
        if let grouped = ProcessInfo.processInfo.environment["VMLX_INKLING_MPP_PREFILL_EXPERTS"],
            ["both", "mx8", "chain", "chain-direct", "chain-hist"].contains(grouped)
        {
            identity += "-grouped-mpp-" + grouped
            if grouped.hasPrefix("chain"), ProcessInfo.processInfo.environment["MLX_INKLING_MPP_HALF_DEQUANT"] == "1" {
                identity += "-half-dequant"
            }
        }
        if ProcessInfo.processInfo.environment["MLX_INKLING_RELATIVE_BAND_64"] == "1" {
            identity += "-relative-band-64"
        }

        if Inkling2InferenceKernels.fusedExpertTailEnabled { identity += "-expert-tail" }
        if Inkling2InferenceKernels.fusedPrefillExpertTailEnabled { identity += "-prefill-expert-tail" }
        if Inkling2InferenceKernels.fusedExpertDownEnabled { identity += "-expert-down" }
        if Inkling2VisitCache.reservedSinkEnabled { identity += "-reserved-sink" }
        if InklingPrefillDepthCache.enabled { identity += "-depth-prefill-reuse" }
        if Inkling2InferenceKernels.fusedPrefillDepthEnabled { identity += "-depth-prefill-fused" }
        if Inkling2InferenceKernels.fusedL2ClipEnabled { identity += "-l2-clip" }
        if Inkling2InferenceKernels.directDepthMixEnabled { identity += "-direct-depth" }
        if Inkling2InferenceKernels.fusedKVConvolutionEnabled { identity += "-kv-conv" }
        if Inkling2InferenceKernels.fusedKVConvolutionNormalizationEnabled { identity += "-kv-conv-norm" }
        if Inkling2InferenceKernels.fusedDecodeRelativeMaskEnabled { identity += "-decode-relative" }
        if Inkling2InferenceKernels.fusedExpertGatherEnabled { identity += "-expert-gather" }
        if Self.trimPrefillFinalVisit { identity += "-trim-final-visit-logits" }
        if Inkling2InferenceKernels.fusedDecodeRouterEnabled {
            identity += "-decode-router"
            if Inkling2InferenceKernels.mixedDecodeRouterEnabled { identity += "-mixed" }
        }
        if InklingAttention.relativeBandPrefillEnabled { identity += "-relative-band" }
        if InklingAttention.relativeBandLocalEnabled { identity += "-local" }
        return identity
    }
    public init(_ configuration:Inkling2LoopConfiguration) {
        self.configuration=configuration;_language.wrappedValue=InklingLanguageModel(configuration);super.init()
    }
    public func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
        precondition(cache?.contains { ($0 as? Inkling2VisitCache)?.usesActiveKVSpill == true } != true,
                     "Inkling SSD KV requires generationForward")
        // The resident path performs no fallible spill I/O.
        return try! forward(inputs, cache: cache)
    }

    public func generationForward(
        _ input: LMInput.Text, cache: [KVCache]?, state: LMOutput.State?
    ) throws -> LMOutput {
        LMOutput(logits: try forward(input.tokens, cache: cache))
    }

    public func prepare(_ input: LMInput, cache: [KVCache], windowSize: Int?) throws -> PrepareResult {
        let text = configuration.text
        let finalLayer = text.layers - 1
        let canTrim = Self.trimPrefillCacheTail && (windowSize ?? 512) >= 32
            && text.convolution == 4 && text.loop.coreEnd <= finalLayer
            && finalLayer % text.block != 0 && !text.sliding(finalLayer)
            && Device.defaultDevice().deviceType == .gpu
            && cache.count == text.schedule.count
            && cache.allSatisfy {
                guard let visit = $0 as? Inkling2VisitCache else { return false }
                return visit.sharedDepth && !visit.usesActiveKVSpill
            }
        let canPipeline = canTrim && windowSize == 512 && (513...2048).contains(input.text.tokens.size)
        let overlap = Self.overlapPrefill && canPipeline
        let retainAllocatorCache = Self.retainPrefillAllocatorCache && canPipeline
        func finalLogits(_ remainder: LMInput.Text, allowEarlySubmission: Bool) throws -> PrepareResult? {
            // Keep 32 hidden rows for the same Q4 tiled matmul.
            guard Self.trimPrefillHead, canTrim,
                  (33...InklingPrefillGeometry.rowLimit).contains(remainder.tokens.size),
                  (cache.first as? Inkling2VisitCache)?.indexedHistory == true,
                  let head = language.head as? QuantizedLinear, head.groupSize == 64, head.bits == 4,
                  head.weight.shape == [201024, 288]
            else { return nil }

            try Task.checkCancellation()
            return .logits(LMOutput(logits: try forward(
                remainder.tokens.expandedDimensions(axis: 0), cache: cache, lastPrefillLogit: true,
                allowEarlySubmission: allowEarlySubmission)))
        }
        let buildRemainder: ((LMInput.Text) throws -> PrepareResult?)?
        if overlap && Self.overlapFinalPrefill {
            buildRemainder = {
                try finalLogits($0, allowEarlySubmission: Self.submitOverlappedHead == "all")
            }
        } else {
            buildRemainder = nil
        }
        let prepared = try prepare(
            input, cache: cache, windowSize: windowSize, clearMetalCache: !retainAllocatorCache,
            overlapCacheEvaluation: overlap, buildRemainder: buildRemainder
        ) { chunk, cache in
            if canTrim {
                // This callback runs only for discarded-logit interior chunks.
                let submitHead = Self.submitOverlappedHead == "all"
                    || (Self.submitOverlappedHead == "first" && cache?.allSatisfy { $0.offset == 0 } == true)
                _ = try language.model(
                    chunk.tokens, cache: cache, cacheOnly: true, allowEarlySubmission: !overlap || submitHead)
            } else {
                _ = try generationForward(chunk, cache: cache, state: nil)
            }
        }
        guard case .tokens(let remainder) = prepared else { return prepared }
        return try finalLogits(remainder, allowEarlySubmission: true) ?? prepared
    }

    private func forward(
        _ inputs: MLXArray, cache: [KVCache]?, lastPrefillLogit: Bool = false,
        allowEarlySubmission: Bool = true
    ) throws -> MLXArray {
        let trimLastVisit = lastPrefillLogit && Self.trimPrefillFinalVisit && inputs.dim(1) >= 128
        let hidden = try language.model(
            inputs, cache: cache, finalHiddenRows: trimLastVisit ? 32 : nil,
            allowEarlySubmission: allowEarlySubmission)
        let headInput = lastPrefillLogit && !trimLastVisit
            ? hidden[0..., (hidden.dim(1) - 32)..., 0...]
            : hidden
        let h = headInput.asType(.float32)
        // The reference retains one FP32 head projection; repeatedly promoting
        // the full vocabulary table would rematerialize ~1.85GB every token.
        var logits: MLXArray
        if let head = language.head as? QuantizedLinear {
            logits = Inkling2InferenceKernels.mixedVocabularyHead(headInput, head: head)
                ?? head(h).asType(.float32)
        } else if Inkling2HeadProjection.enabled && language.model.embedNorm.weight.dtype == .bfloat16
            && Inkling2HeadProjection.supports(h, weight: language.head.weight) {
            // Prefill still uses the authored FP32 matrix path. Release its
            // derived copy when decode can read BF16 storage directly.
            headProjectionCache.weight = nil
            logits = Inkling2HeadProjection.project(h, weight: language.head.weight)
        } else {
            if headProjectionCache.weight == nil {
                headProjectionCache.weight = language.head.weight.asType(.float32)
            }
            logits = matmul(h,headProjectionCache.weight!.T)
        }
        if lastPrefillLogit { logits = logits[0..., (logits.dim(1) - 1)..., 0...] }
        let cap=configuration.text.logitCap
        if cap>0 { logits=tanh(logits/cap)*cap }
        return logits[.ellipsis,0..<vocabularySize]
    }
    /// Convert only fully loaded attention projections in the vocabulary-Q4 profile.
    func prepareAttentionWeightsForInference() {
        guard ProcessInfo.processInfo.environment["VMLX_INKLING_ATTENTION_BITS"] == "8",
              configuration.text.hidden == 2304,
              configuration.quantization[Inkling2LoopConfiguration.embeddingPath]?.bits == 4,
              configuration.quantization[Inkling2LoopConfiguration.headPath]?.bits == 4 else { return }
        let projections: Set<String> = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj"]
        for layer in language.model.layers {
            quantize(model: layer.attention, groupSize: 64, bits: 8, mode: .affine, filter: { name, module in
                guard let linear = module as? Linear, !(linear is QuantizedLinear) else { return false }
                return projections.contains(name) && linear.weight.dtype == .bfloat16
            })
        }
        MLX.eval(self)
        let loop = configuration.text.loop
        let layers = language.model.layers
        let denseLayers = InklingAttention.densePrefillAllLayers
            ? layers[...] : layers[loop.coreStart..<loop.coreEnd]
        for layer in denseLayers {
            layer.attention.prepareDensePrefillWeights()
        }
    }

    func prepareControllerWeightsForInference() {
        MLX.eval(language.model.layers.flatMap { $0.mlp.prepareRouterOperands() })
        guard InklingMessageGate.pairedProjectionEnabled else { return }
        let pairs = language.model.layers.flatMap { layer in
            [layer.qMessage, layer.kMessage, layer.vMessage, layer.mlpMessage]
                .compactMap { $0?.prepareOutputPair() }
        }
        MLX.eval(pairs)
        if InklingDecoderLayer.batchedControllersEnabled {
            MLX.eval(language.model.layers.flatMap { $0.prepareAttentionControllers() })
        }
    }

    @discardableResult
    public override func update(parameters: ModuleParameters, verify: Module.VerifyUpdate,
                                path: [String] = [], modulePath: [String] = []) throws -> Self {
        headProjectionCache.weight = nil
        for layer in language.model.layers { layer.mlp.resetRouterOperands() }
        return try super.update(parameters: parameters, verify: verify, path: path, modulePath: modulePath)
    }
    public func newCache(parameters:GenerateParameters?)->[KVCache] {
        newCache(parameters: parameters, indexedHistory: false)
    }

    /// Allocate visit-local history in blocks when the caller selects long generation.
    public func newCache(parameters: GenerateParameters?, indexedHistory: Bool) -> [KVCache] {
        let sharedDepth = Self.useSharedDepth(policy: Self.depthPolicy, step: parameters?.prefillStepSize)
        return makeVisitCaches(bounded: boundedLocalKV, sharedDepth: sharedDepth, indexedHistory: indexedHistory)
    }

    /// State layout for the tuned resident prefill, with shared depth reductions
    /// and indexed history limited to this request.
    public func newIndexedPrefillCache() -> [KVCache] {
        makeVisitCaches(bounded: boundedLocalKV, sharedDepth: true, indexedHistory: true)
    }

#if canImport(Darwin)
    /// Private live history for an admitted eager request. The caller reserves
    /// the complete request's disk allowance before creating the visit caches.
    public func newSpillCache(
        parameters: GenerateParameters?, directory: URL, pageTokens: Int, byteLimit: Int
    ) throws -> [KVCache] {
        let globalVisits = configuration.text.schedule.filter { !configuration.text.sliding($0) }.count
        guard globalVisits > 0, pageTokens > 0, byteLimit >= globalVisits else {
            throw GenerationFailure(stage: .preparation, cause: "Invalid Inkling SSD KV allowance")
        }
        let sharedDepth = Self.useSharedDepth(policy: Self.depthPolicy, step: parameters?.prefillStepSize)
        return configuration.text.schedule.map { physical in
            if configuration.text.sliding(physical) {
                let visit = Inkling2VisitCache(window: configuration.text.window)
                visit.sharedDepth = sharedDepth
                return visit
            }
            let visit = Inkling2VisitCache()
            visit.sharedDepth = sharedDepth
            visit.spillHistory = ActiveKVSpillHistory(
                directory: directory, pageTokens: pageTokens, byteLimit: byteLimit / globalVisits,
                coldPageBudget: activeKVSpillColdPageBudget)
            return visit
        }
    }
#endif

    private static let depthPolicy = ProcessInfo.processInfo.environment["VMLX_INKLING_DEPTH_MIX"]

    static func useSharedDepth(policy: String?, step: Int?) -> Bool {
        policy == "1" || (policy == "step256" && step == 256)
    }

    func makeVisitCaches(bounded: Bool, sharedDepth: Bool = false, indexedHistory: Bool = false) -> [KVCache] {
        let text = configuration.text
        return text.schedule.map { physical in
            let cache = bounded && text.localLayers.contains(physical)
                ? Inkling2VisitCache(window: text.window) : Inkling2VisitCache()
            cache.indexedHistory = indexedHistory
            cache.sharedDepth = sharedDepth
            return cache
        }
    }
    public func sanitizeWeights(_ weights:[String:MLXArray],metadata:[String:String]) throws ->[String:MLXArray] {
        // mlx-vlm's affine export uses different names for identical loop
        // controller matrices and the FP32 message query bank. The strict
        // shape and dtype checks below still apply to every renamed tensor.
        var aliases: [String: String] = [:]
        if configuration.expertQuant(layer: 0, projection: "gate_proj")?.mode == "affine" {
            aliases["language_model.model.message_queries"] = "language_model.model.message_input.query"
            for layer in configuration.text.loop.coreStart..<configuration.text.loop.coreEnd {
                let prefix = "language_model.model.layers.\(layer)."
                for (source, target) in [("attn", "q"), ("k", "k"), ("v", "v"), ("mlp", "mlp")] {
                    for (tensor, projection) in [("down_weight", "down_proj"), ("forget_weight", "forget_gate_proj"),
                                                 ("gain_weight", "message_gate_proj")] {
                        aliases[prefix + "controllers.\(source).\(tensor)"] =
                            prefix + "\(target)_message_gate.\(projection).weight"
                    }
                }
            }
        }
        let expected=Dictionary(uniqueKeysWithValues:parameters().flattened())
        var out:[String:MLXArray]=[:]
        for (source,value) in weights {
            let key = aliases[source] ?? source
            if key.hasPrefix("vision_tower.") { continue }
            guard out[key] == nil else {
                throw Inkling2LoopConfiguration.ContractError.invalid("duplicate checkpoint tensor \(key)")
            }
            guard let placeholder=expected[key],value.shape==placeholder.shape else {
                throw Inkling2LoopConfiguration.ContractError.invalid("unexpected/malformed checkpoint tensor \(key) \(value.shape)")
            }
            if placeholder.dtype == .uint32 || placeholder.dtype == .uint8 {
                guard value.dtype==placeholder.dtype else { throw Inkling2LoopConfiguration.ContractError.invalid("packed dtype mismatch at \(key)") }
            } else {
                guard value.dtype.isFloatingPoint else { throw Inkling2LoopConfiguration.ContractError.invalid("floating dtype required at \(key)") }
                if placeholder.dtype == .bfloat16 && (key.hasSuffix(".scales") || key.hasSuffix(".biases")) {
                    guard value.dtype == .bfloat16 else {
                        throw Inkling2LoopConfiguration.ContractError.invalid("expected BF16 affine metadata at \(key)")
                    }
                } else if key.hasSuffix(".gate_weight") {
                    // The published Mini checkpoint stores all 24 routers in
                    // BF16. Preserve that storage; InklingMoE promotes the
                    // operands to FP32 for routing, as the reference does.
                    guard value.dtype == .bfloat16 || value.dtype == .float32 else {
                        throw Inkling2LoopConfiguration.ContractError.invalid("BF16/FP32 router required at \(key)")
                    }
                } else if key.hasSuffix("weight_scale_2") || key.hasSuffix(".query") || key.hasSuffix(".e_score_correction_bias") {
                    guard value.dtype == .float32 else { throw Inkling2LoopConfiguration.ContractError.invalid("FP32-sensitive tensor \(key)") }
                }
            }
            out[key]=value
        }
        guard Set(out.keys)==Set(expected.keys) else {
            throw Inkling2LoopConfiguration.ContractError.invalid("missing checkpoint tensors: \(Set(expected.keys).subtracting(out.keys).sorted())")
        }
        return out
    }
}

extension Inkling2LoopModel: AlignedVisitPrefixModel {
    public var alignedVisitPrefixLength: Int { 1024 }
}

#if canImport(Darwin)
extension Inkling2LoopModel: ActiveKVSpillModel {
    public var activeKVSpillGeometry: ActiveKVSpillGeometry? {
        let text = configuration.text
        let local = text.schedule.filter { text.sliding($0) }.count
        let global = text.schedule.count - local
        guard global > 0 else { return nil }
        // Four bytes per element also covers float32 model exports.
        let globalToken = text.kvHeads * text.headDim * 2 * 4
        let localToken = text.localKVHeads * text.localHeadDim * 2 * 4
        // Stage several 128-token attention reductions in one disk read.
        let page = 1024
        let step = 128
        let localBytes = localToken * (text.window + step) * local
        let pageAndStaging = globalToken * page * (global + 6)
        let scoreTile = text.heads * step * page * MemoryLayout<Float>.size * 4
        return ActiveKVSpillGeometry(
            pageTokens: page, prefillStepSize: step, diskBytesPerToken: globalToken * global,
            residentBytesPerToken: activeKVSpillColdPageBudget > 0 ? (globalToken + 128) * global / page : 0,
            fixedResidentBytes: localBytes + pageAndStaging + scoreTile)
    }
}
#endif

#if canImport(Darwin)
extension Inkling2VisitCache: ActiveKVSpillPrefixLayer {
    package var activeKVSpillHistory: ActiveKVSpillHistory? { spillHistory }

    package func prefixCopy(spillHistory: ActiveKVSpillHistory) -> any KVCache {
        let saved = copy() as! Inkling2VisitCache
        saved.spillHistory = spillHistory
        return saved
    }
}
#endif
