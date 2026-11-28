#if canImport(Darwin)
import Foundation

/// Fixed query and storage geometry for eager, single-sequence native KV.
public struct ActiveKVSpillGeometry: Sendable {
    public let pageTokens: Int
    public let prefillStepSize: Int
    public let diskBytesPerToken: Int
    public let residentBytesPerToken: Int
    public let fixedResidentBytes: Int

    package init(
        pageTokens: Int, prefillStepSize: Int, diskBytesPerToken: Int,
        residentBytesPerToken: Int, fixedResidentBytes: Int
    ) {
        self.pageTokens = pageTokens
        self.prefillStepSize = prefillStepSize
        self.diskBytesPerToken = diskBytesPerToken
        self.residentBytesPerToken = residentBytesPerToken
        self.fixedResidentBytes = fixedResidentBytes
    }

    package static func causal(
        layers: Int, queryHeads: Int, kvHeads: Int, headDimension: Int, companionBytes: Int,
        residentBytesPerToken: Int = 0, usesNativeAttention: Bool = false
    ) -> Self? {
        guard layers > 0 else { return nil }
        let page = 1024
        let step = 128
        let layerToken = kvHeads * headDimension * 2 * MemoryLayout<Float>.size
        let staging = layerToken * page * (layers + 6)
        let reduction = queryHeads * step * (page * 4 + headDimension * 2)
            * MemoryLayout<Float>.size
        // Paged operands, their contiguous copies and native work buffers
        // coexist for one full-attention layer. Charge the explicit prefill
        // mask at the same conservative four-byte width.
        let nativeStagingPerToken = usesNativeAttention ? layerToken * 4 + step * 4 : 0
        return Self(
            pageTokens: page, prefillStepSize: step, diskBytesPerToken: layerToken * layers,
            residentBytesPerToken: residentBytesPerToken + nativeStagingPerToken,
            fixedResidentBytes: companionBytes + staging + reduction)
    }

    /// Round up so every layer can finish its final page within the allowance.
    public func diskBytes(forTokens tokens: Int) -> Int? {
        guard tokens > 0 else { return nil }
        let pages = (tokens - 1) / pageTokens + 1
        let (pageBytes, pageOverflow) = pageTokens.multipliedReportingOverflow(by: diskBytesPerToken)
        let (bytes, overflow) = pages.multipliedReportingOverflow(by: pageBytes)
        return pageOverflow || overflow ? nil : bytes
    }

    /// Live history and staging only. Callers reserve model weights and
    /// non-attention workspace independently.
    public func residentBytes(forTokens tokens: Int) -> Int? {
        guard tokens > 0 else { return nil }
        let (growing, growthOverflow) = tokens.multipliedReportingOverflow(by: residentBytesPerToken)
        let (bytes, overflow) = fixedResidentBytes.addingReportingOverflow(growing)
        return growthOverflow || overflow ? nil : bytes
    }
}

public protocol ActiveKVSpillModel: LanguageModel {
    var activeKVSpillGeometry: ActiveKVSpillGeometry? { get }
    var supportsActiveKVSpillMedia: Bool { get }

    func newSpillCache(
        parameters: GenerateParameters?, directory: URL, pageTokens: Int, byteLimit: Int
    ) throws -> [KVCache]
}
extension ActiveKVSpillModel {
    public var supportsActiveKVSpillMedia: Bool { false }
}
#endif
