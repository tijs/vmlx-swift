#if canImport(Darwin)
import MLX

/// Per-head component bounds on a cold page. The dot-product upper bound picks
/// the maximum key component for positive query channels and the minimum for
/// negative channels. A page is shared by all query heads once it is read.
struct ActiveKVSpillKeyBounds {
    let heads: Int
    let width: Int
    private let lower: [Float]
    private let upper: [Float]

    init(keys: MLXArray) {
        heads = keys.dim(1)
        width = keys.dim(3)
        lower = min(keys, axis: 2).asType(.float32).asArray(Float.self)
        upper = max(keys, axis: 2).asType(.float32).asArray(Float.self)
    }

    func appendBounds(to values: inout [Float]) {
        values.append(contentsOf: lower)
        values.append(contentsOf: upper)
    }

    var residentBytes: Int {
        (lower.count + upper.count) * MemoryLayout<Float>.size + MemoryLayout<Self>.stride
    }

    func score(_ query: [Float], group: Int) -> Float {
        var best = -Float.infinity
        for head in 0..<(heads * group) {
            let queryStart = head * width
            let keyStart = head / group * width
            var dot: Float = 0
            var magnitude: Float = 0
            for channel in 0..<width {
                let value = query[queryStart + channel]
                let index = keyStart + channel
                dot += value * (value >= 0 ? upper[index] : lower[index])
                magnitude += abs(value)
            }
            if !dot.isFinite { return .nan }
            if magnitude > 0 { best = Swift.max(best, dot / magnitude) }
        }
        return best
    }
}
#endif
