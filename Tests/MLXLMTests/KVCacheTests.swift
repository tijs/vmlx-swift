import Foundation
import MLX
import MLXLMCommon
import Testing

private let cacheCreators: [@Sendable () -> any KVCache] = [
    { KVCacheSimple() },
    { RotatingKVCache(maxSize: 32) },
    { QuantizedKVCache() },
    { ChunkedKVCache(chunkSize: 16) },
    { ArraysCache(size: 2) },
    { MambaCache() },
]

@Test("resident KV growth keeps logical rows and surviving values intact")
func testBoundedResidentKVGrowth() {
    let mlxTestLock = lockSerializedMLXTest()
    defer { mlxTestLock.unlock() }

    let cache = KVCacheSimple()
    cache.step = 4
    for row in 0 ..< 20 {
        let keys = MLXArray([Float(row)]).reshaped(1, 1, 1, 1)
        let (liveKeys, _) = cache.update(keys: keys, values: keys)
        #expect(liveKeys.dim(2) == row + 1)
        #expect(liveKeys.asArray(Float.self) == (0 ... row).map(Float.init))
    }

    let expectedCapacity =
        ProcessInfo.processInfo.environment["VMLX_BOUNDED_KV_GROWTH"] == "1" ? 32 : 20
    #expect(cache.innerState().first?.dim(2) == expectedCapacity)
}

@Test("bounded KV growth drops unused reserved rows at aligned offsets",
      .enabled(if: ProcessInfo.processInfo.environment["VMLX_BOUNDED_KV_GROWTH"] == "1"))
func testBoundedKVAlignedChunkGrowth() {
    let mlxTestLock = lockSerializedMLXTest()
    defer { mlxTestLock.unlock() }

    for cache in [KVCacheSimple(), QSAKVCache()] {
        cache.step = 4
        cache.reserveRows(until: 32)
        let prefix = MLXArray((0 ..< 4).map(Float.init)).reshaped(1, 1, 4, 1)
        _ = cache.update(keys: prefix, values: -prefix)
        let chunk = MLXArray((4 ..< 36).map(Float.init)).reshaped(1, 1, 32, 1)
        let (k, v) = cache.update(keys: chunk, values: -chunk)
        #expect(k.asArray(Float.self) == (0 ..< 36).map(Float.init))
        #expect(v.asArray(Float.self) == (0 ..< 36).map { -Float($0) })
        #expect(cache.innerState().prefix(2).map { $0.dim(2) } == [48, 48])
    }
}

@Test(
    .serialized,
    arguments: cacheCreators)
func testCacheSerialization(creator: (() -> any KVCache)) async throws {
    let mlxTestLock = lockSerializedMLXTest()
    defer { mlxTestLock.unlock() }

    let cache = (0 ..< 10).map { _ in creator() }
    let keys = MLXArray.ones([1, 8, 32, 64], dtype: .bfloat16)
    let values = MLXArray.ones([1, 8, 32, 64], dtype: .bfloat16)
    for item in cache {
        switch item {
        case let arrays as ArraysCache:
            arrays[0] = keys
            arrays[1] = values
        case let quantized as QuantizedKVCache:
            _ = quantized.updateQuantized(keys: keys, values: values)
        default:
            _ = item.update(keys: keys, values: values)
        }
    }

    let url = FileManager.default.temporaryDirectory
        .appendingPathComponent(UUID().uuidString)
        .appendingPathExtension("safetensors")

    try savePromptCache(url: url, cache: cache, metadata: [:])
    let (loadedCache, _) = try loadPromptCache(url: url)

    #expect(cache.count == loadedCache.count)
    for (lhs, rhs) in zip(cache, loadedCache) {
        #expect(type(of: lhs) == type(of: rhs))
        #expect(lhs.metaState == rhs.metaState)
        #expect(lhs.state.count == rhs.state.count)
    }
}

/// Verify that copy() produces an independent cache: same type, same state,
/// but mutating the copy does not affect the original.
@Test(
    .serialized,
    arguments: cacheCreators)
func testCacheCopyIsIndependent(creator: (() -> any KVCache)) async throws {
    let mlxTestLock = lockSerializedMLXTest()
    defer { mlxTestLock.unlock() }

    let original = creator()

    let keys = MLXArray.ones([1, 8, 4, 64], dtype: .bfloat16)
    let values = MLXArray.ones([1, 8, 4, 64], dtype: .bfloat16)

    // populate the original
    switch original {
    case let arrays as ArraysCache:
        arrays[0] = keys
        arrays[1] = values
    case let quantized as QuantizedKVCache:
        _ = quantized.updateQuantized(keys: keys, values: values)
    default:
        _ = original.update(keys: keys, values: values)
    }

    let originalOffset = original.offset
    let originalState = original.state
    eval(originalState)
    let originalMeta = original.metaState

    // copy
    let copied = original.copy()

    // same type
    #expect(type(of: original) == type(of: copied))

    // same offset and metadata
    #expect(copied.offset == originalOffset)
    #expect(copied.metaState == originalMeta)

    // same state values
    let copiedState = copied.state
    eval(copiedState)
    #expect(copiedState.count == originalState.count)
    for (origArr, copyArr) in zip(originalState, copiedState) {
        #expect(origArr.shape == copyArr.shape)
        #expect(allClose(origArr, copyArr).item(Bool.self))
    }

    // mutate the copy — push more tokens through it
    let moreKeys = MLXArray.zeros([1, 8, 2, 64], dtype: .bfloat16)
    let moreValues = MLXArray.zeros([1, 8, 2, 64], dtype: .bfloat16)

    switch copied {
    case let arrays as ArraysCache:
        // overwrite slot 0 with a different array
        arrays[0] = moreKeys
    case let quantized as QuantizedKVCache:
        _ = quantized.updateQuantized(keys: moreKeys, values: moreValues)
    default:
        _ = copied.update(keys: moreKeys, values: moreValues)
    }

    // original must be unchanged
    #expect(original.offset == originalOffset)
    #expect(original.metaState == originalMeta)
    let currentState = original.state
    eval(currentState)
    #expect(currentState.count == originalState.count)
    for (origArr, savedArr) in zip(currentState, originalState) {
        #expect(origArr.shape == savedArr.shape)
        #expect(allClose(origArr, savedArr).item(Bool.self))
    }
}

/// copy() on an empty (unpopulated) cache must not crash.
@Test(
    .serialized,
    arguments: cacheCreators)
func testCacheCopyOnEmptyCache(creator: (() -> any KVCache)) async throws {
    let mlxTestLock = lockSerializedMLXTest()
    defer { mlxTestLock.unlock() }

    let empty = creator()
    let copied = empty.copy()

    #expect(type(of: empty) == type(of: copied))
    #expect(copied.offset == 0)
    #expect(copied.state.count == empty.state.count)
}

/// qwen4_exp co-hosts PLE state in one GDN cache. Warm-prefix snapshots and
/// v2 cache restores must not collapse its six-slot topology to the occupied
/// persistent prefix, otherwise PLE prefetch traps on slot 2.
@Test func testExtendedMambaCopyAndRestorePreserveSlotTopology() async throws {
    let mlxTestLock = lockSerializedMLXTest()
    defer { mlxTestLock.unlock() }

    let source = MambaCache(slots: 6)
    for index in 0 ..< 4 {
        source[index] = MLXArray([Int32(index + 1)])
    }

    let copied = source.copy() as! MambaCache
    #expect(copied.slotCount == 6)
    #expect(copied.state.count == 4)
    #expect(copied[2]?.item(Int32.self) == 3)
    #expect(copied[4] == nil)
    #expect(copied[5] == nil)

    let restored = MambaCache(slots: 6)
    restored.state = source.state.map { $0[.ellipsis] }
    #expect(restored.slotCount == 6)
    #expect(restored[2]?.item(Int32.self) == 3)
    #expect(restored[4] == nil)
    #expect(restored[5] == nil)

    // The exact crash payload: a plain recurrent restore carries only TWO
    // arrays (conv + ssm state). The old setter replaced the backing array
    // with that payload, shrinking six slots to two, and the next PLE
    // prefetch trapped reading slot 2. A two-array restore must keep the
    // declared topology, answer nil for the PLE companion slots, and accept
    // late writes into them.
    let twoArrayRestore = MambaCache(slots: 6)
    twoArrayRestore.state = [MLXArray([Int32(11)]), MLXArray([Int32(22)])]
    #expect(twoArrayRestore.slotCount == 6)
    #expect(twoArrayRestore[0]?.item(Int32.self) == 11)
    #expect(twoArrayRestore[1]?.item(Int32.self) == 22)
    #expect(twoArrayRestore[2] == nil)
    #expect(twoArrayRestore[3] == nil)
    twoArrayRestore[2] = MLXArray([Int32(33)])
    twoArrayRestore[3] = MLXArray([Int32(44)])
    #expect(twoArrayRestore[2]?.item(Int32.self) == 33)
    #expect(twoArrayRestore[3]?.item(Int32.self) == 44)
}

/// CacheList.copy() produces independent sub-caches.
@Test
func testCacheListCopyIsIndependent() async throws {
    let mlxTestLock = lockSerializedMLXTest()
    defer { mlxTestLock.unlock() }

    let sub1 = KVCacheSimple()
    let sub2 = RotatingKVCache(maxSize: 32)
    let composite = CacheList(sub1, sub2)

    let keys = MLXArray.ones([1, 8, 4, 64], dtype: .bfloat16)
    let values = MLXArray.ones([1, 8, 4, 64], dtype: .bfloat16)
    _ = sub1.update(keys: keys, values: values)
    _ = sub2.update(keys: keys, values: values)

    // snapshot original state — eval to materialize before copy
    let originalState = composite.state
    eval(originalState)
    let originalOffset0 = sub1.offset
    let originalOffset1 = sub2.offset

    let copied = composite.copy()

    #expect(copied is CacheList)
    let copiedState = copied.state
    eval(copiedState)
    #expect(copiedState.count == originalState.count)
    for (orig, copy) in zip(originalState, copiedState) {
        #expect(orig.shape == copy.shape)
        #expect(allClose(orig, copy).item(Bool.self))
    }

    // mutate inside the copy
    let copiedList = copied as! CacheList
    _ = copiedList[0].update(
        keys: MLXArray.zeros([1, 8, 2, 64], dtype: .bfloat16),
        values: MLXArray.zeros([1, 8, 2, 64], dtype: .bfloat16)
    )

    // originals unchanged
    #expect(sub1.offset == originalOffset0)
    #expect(sub2.offset == originalOffset1)
    let currentState = composite.state
    eval(currentState)
    #expect(currentState.count == originalState.count)
    for (orig, saved) in zip(currentState, originalState) {
        #expect(orig.shape == saved.shape)
        #expect(allClose(orig, saved).item(Bool.self))
    }
}

private func makeQuantizedAttentionInputs(dtype: DType = .float16) -> (
    queries: MLXArray, keys: MLXArray, values: MLXArray,
    quantizedKeys: (MLXArray, MLXArray, MLXArray?),
    quantizedValues: (MLXArray, MLXArray, MLXArray?)
) {
    let headDimension = 32
    let sequenceLength = 4
    let queries = MLXArray.zeros([1, 1, sequenceLength, headDimension], dtype: dtype)
    let keys = MLXArray(0 ..< sequenceLength * headDimension)
        .reshaped([1, 1, sequenceLength, headDimension]).asType(dtype)
    var valueData = [Float](repeating: 0, count: sequenceLength * headDimension)
    for index in 0 ..< sequenceLength {
        valueData[index * headDimension + index] = 1
    }
    let values = MLXArray(valueData, [1, 1, sequenceLength, headDimension]).asType(dtype)
    let cache = QuantizedKVCache(groupSize: 32, bits: 8)
    let (quantizedKeys, quantizedValues) = cache.updateQuantized(keys: keys, values: values)
    return (
        queries, keys, values,
        quantizedKeys,
        quantizedValues
    )
}

private func additiveMask(_ mask: MLXArray, dtype: DType) -> MLXArray {
    MLX.where(
        mask, MLXArray(0, dtype: dtype),
        MLXArray(dtype.finfo!.min, dtype: dtype))
}

@Test(.serialized)
func testQuantizedAttentionCausalMaskMatchesReference() {
    let mlxTestLock = lockSerializedMLXTest()
    defer { mlxTestLock.unlock() }

    let input = makeQuantizedAttentionInputs()
    let scale = 1 / sqrt(Float(input.queries.dim(-1)))
    let output = quantizedScaledDotProductAttention(
        queries: input.queries,
        quantizedKeys: input.quantizedKeys,
        quantizedValues: input.quantizedValues,
        scale: scale,
        mask: .causal,
        groupSize: 32,
        bits: 8)
    let reference = MLXFast.scaledDotProductAttention(
        queries: input.queries,
        keys: input.keys,
        values: input.values,
        scale: scale,
        mask: .causal)
    eval(output, reference)

    #expect(output[0, 0, 0, 1 ..< 4].abs().max().item(Float.self) < 1e-3)
    #expect(allClose(output, reference, rtol: 0.05, atol: 0.01).item(Bool.self))
}

@Test(.serialized, arguments: [DType.float16, DType.bfloat16])
func testQuantizedAttentionBooleanArrayMaskMatchesReference(dtype: DType) {
    let mlxTestLock = lockSerializedMLXTest()
    defer { mlxTestLock.unlock() }

    let input = makeQuantizedAttentionInputs(dtype: dtype)
    let scale = 1 / sqrt(Float(input.queries.dim(-1)))
    let mask = MLXArray([
        true, false, false, false,
        true, true, false, false,
        true, true, true, false,
        true, true, true, true,
    ], [1, 1, 4, 4])
    let output = quantizedScaledDotProductAttention(
        queries: input.queries,
        quantizedKeys: input.quantizedKeys,
        quantizedValues: input.quantizedValues,
        scale: scale,
        mask: .array(mask),
        groupSize: 32,
        bits: 8)
    let reference = MLXFast.scaledDotProductAttention(
        queries: input.queries,
        keys: input.keys,
        values: input.values,
        scale: scale,
        mask: .array(additiveMask(mask, dtype: input.queries.dtype)))
    eval(output, reference)

    // Masked-position weight must sit at the 8-bit dequantization noise floor
    // (one affine quantum ~= 1/255), not at the ~0.25 softmax mass the old
    // positive fill produced; bf16 values carry a full quantum of noise.
    let maskedTolerance: Float = dtype == .bfloat16 ? 5e-3 : 1e-3
    #expect(output[0, 0, 0, 1 ..< 4].abs().max().item(Float.self) < maskedTolerance)
    #expect(allClose(output, reference, rtol: 0.05, atol: 0.01).item(Bool.self))
}

@Test(.serialized)
func testQuantizedAttentionFullyMaskedRowIsFinite() {
    let mlxTestLock = lockSerializedMLXTest()
    defer { mlxTestLock.unlock() }

    let input = makeQuantizedAttentionInputs()
    let output = quantizedScaledDotProductAttention(
        queries: input.queries,
        quantizedKeys: input.quantizedKeys,
        quantizedValues: input.quantizedValues,
        scale: 1 / sqrt(Float(input.queries.dim(-1))),
        mask: .array(MLXArray.zeros([1, 1, 4, 4], dtype: .bool)),
        groupSize: 32,
        bits: 8)
    eval(output)

    #expect(isFinite(output).all().item(Bool.self))
}

@Test(.serialized)
func testQuantizedAttentionAdditiveMaskMatchesReference() {
    let mlxTestLock = lockSerializedMLXTest()
    defer { mlxTestLock.unlock() }

    let input = makeQuantizedAttentionInputs()
    let scale = 1 / sqrt(Float(input.queries.dim(-1)))
    let booleanMask = MLXArray([
        true, false, false, false,
        true, true, false, false,
        true, true, true, false,
        true, true, true, true,
    ], [1, 1, 4, 4])
    let mask = additiveMask(booleanMask, dtype: input.queries.dtype)
    let output = quantizedScaledDotProductAttention(
        queries: input.queries,
        quantizedKeys: input.quantizedKeys,
        quantizedValues: input.quantizedValues,
        scale: scale,
        mask: .array(mask),
        groupSize: 32,
        bits: 8)
    let reference = MLXFast.scaledDotProductAttention(
        queries: input.queries,
        keys: input.keys,
        values: input.values,
        scale: scale,
        mask: .array(mask))
    eval(output, reference)

    #expect(allClose(output, reference, rtol: 0.05, atol: 0.01).item(Bool.self))
}

@Test("compacting a ring keeps sink rows and trimming a wrapped ring does not rewind it")
func testWrappedRingWithKeptPrefix() {
    let lock = lockSerializedMLXTest()
    defer { lock.unlock() }
    let ring = RotatingKVCache(maxSize: 8, keep: 2, step: 4)
    let rows = MLXArray(0..<12).reshaped(1, 1, 12, 1)
    _ = ring.update(keys: rows, values: rows)
    ring.compactToWindow()
    #expect(ring.state[0].asArray(Int32.self) == [0, 1, 6, 7, 8, 9, 10, 11])
    #expect(!ring.isTrimmable && ring.trim(10) == 0 && ring.offset == 12)
}
