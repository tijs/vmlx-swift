// Copyright 2026 Osaurus AI. All rights reserved.
// SPDX-License-Identifier: MIT

import Foundation
import MLX
import SQLite3
import Testing

@testable import MLXLLM
@testable import MLXLMCommon
@testable import MLXVLM

/// Regression tests for production Sentry engine and disk-cache crashes:
/// - APPLE-MACOS-388 / APPLE-MACOS-2Z7: SQLite WAL `-shm` mmap SIGBUS (`walIndexTryHdr`)
/// - APPLE-MACOS-4YF: div-by-zero in `Inkling2Kernels.routerTopK` / `HyV4FlashKernels.routerTopK`
/// - APPLE-MACOS-4W0: `precondition` trap in `NaiveN05FlashMath.rotary` on error husks
/// - APPLE-MACOS-36B: `Array._checkSubscript` / slice bounds in `Qwen3VLVision.Attention`
@Suite("Sentry engine and cache crash regressions", .serialized)
struct SentryEngineCacheSafetyTests {

    private static func queryString(_ db: OpaquePointer?, _ sql: String) -> String? {
        guard let db else { return nil }
        var stmt: OpaquePointer?
        guard sqlite3_prepare_v2(db, sql, -1, &stmt, nil) == SQLITE_OK else { return nil }
        defer { sqlite3_finalize(stmt) }
        guard sqlite3_step(stmt) == SQLITE_ROW, let cstr = sqlite3_column_text(stmt, 0) else {
            return nil
        }
        return String(cString: cstr)
    }

    @Test("DiskCache uses TRUNCATE journal mode with no -shm mmap file (APPLE-MACOS-388 / 2Z7)")
    func diskCacheAvoidsWALSharedMemoryMmap() throws {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("sentry-388-truncate-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        let cache = DiskCache(cacheDir: dir, maxSizeBytes: 64 * 1024 * 1024, modelKey: "test-model")
        let key = MLXArray.zeros([1, 2, 4, 8], type: Float16.self)
        let val = MLXArray.zeros([1, 2, 4, 8], type: Float16.self)
        cache.store(tokens: [1, 2, 3, 4], arrays: ["k0": key, "v0": val])

        let dbPath = dir.appendingPathComponent("cache_index.db").path
        #expect(FileManager.default.fileExists(atPath: dbPath))
        #expect(!FileManager.default.fileExists(atPath: dbPath + "-shm"))
        #expect(!FileManager.default.fileExists(atPath: dbPath + "-wal"))

        // SQLite persists only WAL vs rollback-journal in the DB header (a fresh
        // read-only handle reports "delete" for any rollback-journal DB).
        var db: OpaquePointer?
        try #require(sqlite3_open_v2(dbPath, &db, SQLITE_OPEN_READONLY, nil) == SQLITE_OK)
        defer { sqlite3_close(db) }
        let mode = Self.queryString(db, "PRAGMA journal_mode")?.lowercased()
        #expect(mode != "wal")
    }

    @Test("DiskCache cleanly converts legacy WAL index to TRUNCATE preserving rows (APPLE-MACOS-388)")
    func diskCacheMigratesLegacyWALToTruncate() throws {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("sentry-388-migrate-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        let dbPath = dir.appendingPathComponent("cache_index.db").path
        do {
            var db: OpaquePointer?
            try #require(sqlite3_open(dbPath, &db) == SQLITE_OK)
            defer { sqlite3_close(db) }
            try #require(
                sqlite3_exec(
                    db,
                    """
                    PRAGMA journal_mode=WAL;
                    CREATE TABLE cache_entries (
                        hash TEXT PRIMARY KEY,
                        token_count INTEGER NOT NULL,
                        file_size INTEGER NOT NULL,
                        created_at REAL DEFAULT (julianday('now')),
                        last_accessed REAL DEFAULT (julianday('now')),
                        access_count INTEGER DEFAULT 1
                    );
                    INSERT INTO cache_entries (hash, token_count, file_size)
                    VALUES ('0123456789abcdef0123456789abcdef', 128, 4096);
                    """,
                    nil, nil, nil) == SQLITE_OK)
        }

        // Opening via DiskCache checkpoints the WAL and transitions out of WAL
        // mode (eliminating `-shm` and `-wal` files while preserving all rows).
        var cache: DiskCache? = DiskCache(
            cacheDir: dir, maxSizeBytes: 64 * 1024 * 1024, modelKey: "test-model")
        #expect(cache != nil)
        cache = nil

        #expect(!FileManager.default.fileExists(atPath: dbPath + "-shm"))
        #expect(!FileManager.default.fileExists(atPath: dbPath + "-wal"))
        var db: OpaquePointer?
        try #require(sqlite3_open_v2(dbPath, &db, SQLITE_OPEN_READONLY, nil) == SQLITE_OK)
        defer { sqlite3_close(db) }
        let mode = Self.queryString(db, "PRAGMA journal_mode")?.lowercased()
        #expect(mode != "wal")
        let count = Self.queryString(db, "SELECT COUNT(*) FROM cache_entries")
        #expect(count == "1")
    }

    @Test("Inkling2Kernels and HyV4FlashKernels routerTopK guard empty/rank-0 arrays (APPLE-MACOS-4YF)")
    func routerTopKGuardsEmptyAndScalarInputs() {
        let scalar = MLXArray(Float(0))
        let zeroLast = MLXArray.zeros([1, 0], type: Float.self)
        let validW = MLXArray.zeros([128, 2304], type: Float.self)
        let validBias = MLXArray.zeros([128], type: Float.self)

        #expect(
            Inkling2Kernels.routerTopK(
                scalar, gateWeight: validW, bias: validBias, topK: 8, routeScale: 1.0) == nil)
        #expect(
            Inkling2Kernels.routerTopK(
                zeroLast, gateWeight: validW, bias: validBias, topK: 8, routeScale: 1.0) == nil)
        #expect(
            Inkling2Kernels.routerTopK(
                MLXArray.zeros([1, 2304], type: Float.self),
                gateWeight: scalar, bias: validBias, topK: 8, routeScale: 1.0) == nil)

        let hyScalar = HyV4FlashKernels.routerTopK(
            scalar, gateWeight: validW, bias: validBias, topK: 8)
        #expect(hyScalar.indices.ndim == 0)
        let hyZero = HyV4FlashKernels.routerTopK(
            zeroLast, gateWeight: validW, bias: validBias, topK: 8)
        #expect(hyZero.indices.shape == [1, 0])
    }

    @Test("NaiveN05FlashMath.rotary returns invalid/short arrays without precondition trap (APPLE-MACOS-4W0)")
    func naiveN05RotaryGuardsShortAndScalarInputs() {
        let positions = MLXArray([Int32(0)])
        let scalar = MLXArray(Float(0))
        let outScalar = NaiveN05FlashMath.rotary(
            scalar, positions: positions, dimensions: 64, theta: 10_000.0)
        #expect(outScalar.ndim == 0)

        let tooShort = MLXArray.zeros([1, 2, 1, 16], type: Float.self)
        let outShort = NaiveN05FlashMath.rotary(
            tooShort, positions: positions, dimensions: 64, theta: 10_000.0)
        #expect(outShort.shape == [1, 2, 1, 16])
    }

    @Test("Qwen3VLVision.Attention guards empty inputs and out-of-bounds cuSeqlens (APPLE-MACOS-36B)")
    func qwen3VLVisionAttentionGuardsEmptyAndBadSeqlens() {
        let attn = Qwen3VLVision.Attention(dim: 16, numHeads: 2)
        let freqs = MLXArray.zeros([4, 4], type: Float.self)

        // Empty / scalar input returns cleanly without subscript trap.
        let scalar = MLXArray(Float(0))
        let outScalar = attn(scalar, cuSeqlens: MLXArray([Int32(0)]), rotaryPosEmb: freqs)
        #expect(outScalar.ndim == 0)

        let emptySeq = MLXArray.zeros([0, 16], type: Float.self)
        let outEmpty = attn(emptySeq, cuSeqlens: MLXArray([Int32(0)]), rotaryPosEmb: freqs)
        #expect(outEmpty.shape == [0, 16])

        // Valid input with reversed / out-of-range cuSeqlens does not trap.
        let x = MLXArray.zeros([4, 16], type: Float.self)
        let badSeqlens = MLXArray([Int32(-2), Int32(3), Int32(1), Int32(99)])
        let outValid = attn(x, cuSeqlens: badSeqlens, rotaryPosEmb: freqs)
        eval(outValid)
        #expect(outValid.shape == [4, 16])
    }

    @Test("Q8KVAppend handles simultaneous non-contiguous keys and values (APPLE-MACOS-514/51C/51D/517)")
    func q8KVAppendHandlesNonContiguousKeysAndValues() throws {
        // Trigger both ensure_contig copies in Q8KVAppendPrimitive::eval_gpu
        // across both group sizes (64, 32) and dtypes (bfloat16, float16).
        // Previously std::vector<array> temps reallocated on the second push_back,
        // leaving `const array& keys` dangling and crashing in `keys.shape(0)`.
        for groupSize in [64, 32] {
            for dtype in [DType.bfloat16, DType.float16] {
                let cache = QuantizedKVCache(groupSize: groupSize, bits: 8, mode: .affine)
                let B = 1
                let H = 4
                let D = 128

                // Step 1: prefill with transposed (non-contiguous) K and V.
                let rawK1 = MLXRandom.normal([B, 6, H, D]).asType(dtype)
                let rawV1 = MLXRandom.normal([B, 6, H, D]).asType(dtype)
                let k1 = rawK1.transposed(0, 2, 1, 3)  // [1, 4, 6, 128], non-contiguous
                let v1 = rawV1.transposed(0, 2, 1, 3)  // [1, 4, 6, 128], non-contiguous
                let (qk1, qv1) = cache.updateQuantized(keys: k1, values: v1)
                eval(qk1.0, qk1.1, qv1.0, qv1.1)
                #expect(cache.offset == 6)

                // Step 2: multi-row append (e.g. DFlash2 verify) with sliced + transposed K and V.
                let rawK2 = MLXRandom.normal([B, 8, H, D]).asType(dtype)
                let rawV2 = MLXRandom.normal([B, 8, H, D]).asType(dtype)
                let k2 = rawK2[0..., 2 ..< 6, 0..., 0...].transposed(0, 2, 1, 3)
                let v2 = rawV2[0..., 1 ..< 5, 0..., 0...].transposed(0, 2, 1, 3)
                let (qk2, qv2) = cache.updateQuantized(keys: k2, values: v2)
                eval(qk2.0, qk2.1, qv2.0, qv2.1)
                #expect(cache.offset == 10)

                // Step 3: single-token decode with transposed K and V.
                let k3 = MLXRandom.normal([B, 1, H, D]).asType(dtype).transposed(0, 2, 1, 3)
                let v3 = MLXRandom.normal([B, 1, H, D]).asType(dtype).transposed(0, 2, 1, 3)
                let (qk3, qv3) = cache.updateQuantized(keys: k3, values: v3)
                eval(qk3.0, qk3.1, qv3.0, qv3.1)
                #expect(cache.offset == 11)

                // Verify dequantized cache contents match the concatenated source K/V.
                let deqK = dequantized(
                    qk3.0, scales: qk3.1, biases: qk3.2,
                    groupSize: groupSize, bits: 8, mode: .affine, dtype: dtype)
                let deqV = dequantized(
                    qv3.0, scales: qv3.1, biases: qv3.2,
                    groupSize: groupSize, bits: 8, mode: .affine, dtype: dtype)
                let refK = concatenated([k1, k2, k3], axis: 2)
                let refV = concatenated([v1, v2, v3], axis: 2)
                let maxErrK = abs(deqK.asType(.float32) - refK.asType(.float32)).max().item(Float.self)
                let maxErrV = abs(deqV.asType(.float32) - refV.asType(.float32)).max().item(Float.self)
                #expect(maxErrK < 0.05)
                #expect(maxErrV < 0.05)
            }
        }
    }
}
