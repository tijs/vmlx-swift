#if canImport(CryptoKit) && canImport(Darwin)
import CryptoKit
import Foundation
import MLX
import MLXLMCommon

/// Experimental resident-only immutable cartridge. No scheduler or public API uses it.
/// The trusted receipt lives outside the payload. This is not a portable Hive GKV2 file.
enum InklingVisitCartridge {
    enum Failure: Error { case incompatible, malformed, tooLarge }
    static let maxBytes = 256 << 20
    struct Identity: Equatable {
        let model, tokenizer, template, precision, computation, owner: String
        let tokens: [Int32]
        var metadata: [String: String] {
            var le = tokens.map(\.littleEndian)
            let hash = le.withUnsafeMutableBytes { digest(Data($0)) }
            return ["format":"mei-inkling-resident-v1", "model":model, "tokenizer":tokenizer,
                    "template":template, "precision":precision, "computation":computation,
                    "owner":owner, "token-sha256-le-i32":hash, "offset":String(tokens.count)]
        }
    }
    struct Receipt { let identity: Identity; let sha256: String; let size: Int }
    static func digest(_ data: Data) -> String { SHA256.hash(data: data).map { String(format:"%02x",$0) }.joined() }

    static func capture(_ cache: [KVCache], identity: Identity) throws -> (Data, Receipt) {
        guard cache.count == 48, !identity.tokens.isEmpty, identity.tokens.count <= 4096,
              identity.metadata.values.allSatisfy({ !$0.isEmpty }), identity.tokens.allSatisfy({$0 >= 0}) else { throw Failure.incompatible }
        var arrays: [String: MLXArray] = [:], metadata = identity.metadata, total = 0
        for (i, layer) in cache.enumerated() {
            try Task.checkCancellation()
            guard let visit = layer as? Inkling2VisitCache, !visit.usesActiveKVSpill,
                  visit.offset == identity.tokens.count, visit.state.count == 6 else { throw Failure.incompatible }
            metadata["policy.\(i)"] = visit.cartridgePolicy
            for (j, value) in visit.state.enumerated() {
                guard value.nbytes > 0, value.nbytes <= maxBytes - total else { throw Failure.tooLarge }
                arrays["v\(i).\(j)"] = contiguous(value); total += value.nbytes
            }
        }
        let data = try saveToData(arrays: arrays, metadata: metadata)
        guard data.count <= maxBytes else { throw Failure.tooLarge }
        return (data, Receipt(identity:identity, sha256:digest(data), size:data.count))
    }

    /// Use a newly allocated cache from the same model/policy. No mutation until the
    /// complete file, all visit policies and all 288 arrays have been verified.
    static func mount(_ data: Data, receipt: Receipt, expected: Identity, fresh: [KVCache]) throws {
        try Task.checkCancellation()
        guard expected == receipt.identity, fresh.count == 48, data.count == receipt.size,
              (1...maxBytes).contains(data.count), digest(data) == receipt.sha256 else { throw Failure.incompatible }
        let (arrays, metadata) = try loadArraysAndMetadata(data: data)
        var wanted = expected.metadata
        guard arrays.count == 288 else { throw Failure.malformed }
        var visits: [(Inkling2VisitCache, [MLXArray])] = []
        for (i, layer) in fresh.enumerated() {
            guard let visit = layer as? Inkling2VisitCache, visit.offset == 0, visit.state.isEmpty,
                  !visit.usesActiveKVSpill else { throw Failure.incompatible }
            wanted["policy.\(i)"] = visit.cartridgePolicy
            let state = (0..<6).compactMap { arrays["v\(i).\($0)"] }
            guard state.count == 6, state[0].ndim == 4, state[0].shape == state[1].shape,
                  state[0].dim(0) == 1, (1...expected.tokens.count).contains(state[0].dim(2)),
                  state.dropFirst(2).allSatisfy({ $0.ndim == 3 && $0.dim(0) == 1 && $0.dtype == .float32 }) else { throw Failure.malformed }
            visits.append((visit, state))
        }
        guard metadata == wanted else { throw Failure.incompatible }
        try Task.checkCancellation()
        for (visit, state) in visits {
            visit.state = state; visit.metaState = ["inkling2-visit-v1", String(expected.tokens.count)]
        }
    }

    /// Publish under a fresh name in a caller-owned private directory; never replace an existing cartridge.
    static func publish(_ data: Data, to url: URL) throws {
        guard (1...maxBytes).contains(data.count) else { throw Failure.tooLarge }
        let temp = url.deletingLastPathComponent().appendingPathComponent(".partial-" + UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: temp) }
        try data.write(to: temp, options: .withoutOverwriting)
        try FileManager.default.setAttributes([.posixPermissions:0o400], ofItemAtPath: temp.path)
        try Task.checkCancellation()
        try FileManager.default.linkItem(at: temp, to: url)
    }

    static func read(_ url: URL, receipt: Receipt) throws -> Data {
        guard (1...maxBytes).contains(receipt.size) else { throw Failure.tooLarge }
        let handle = try FileHandle(forReadingFrom: url); defer { try? handle.close() }
        guard try handle.seekToEnd() == UInt64(receipt.size) else { throw Failure.malformed }
        try handle.seek(toOffset: 0)
        var data = Data(); data.reserveCapacity(receipt.size)
        while data.count < receipt.size {
            try Task.checkCancellation()
            guard let part = try handle.read(upToCount:min(1 << 20, receipt.size - data.count)), !part.isEmpty else { throw Failure.malformed }
            data.append(part)
        }
        return data // digest checked by mount before parsing
    }
}
#endif
