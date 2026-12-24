import MLX
@testable import MLXLMCommon
import Testing

@Suite("Glimmer draft rollback")
struct GlimmerDraftWindowTests {
    @Test(arguments: [0, 1, 3])
    func retainedRowsAndMaskAfterRejection(accepted: Int) {
        let cache = DraftWindowCache(window: 4)
        func append(_ rows: [Int32]) -> MLXArray {
            let input = MLXArray(rows).reshaped(1, 1, rows.count, 1)
            return cache.update(keys: input, values: input).0
        }
        _ = append([0, 1, 2, 3])
        _ = append([4, 5, 6])
        #expect(cache.trim(3 - accepted) == 3 - accepted)
        #expect(cache.offset == 4 + accepted)
        guard case .array(let mask) = cache.makeMask(n: 2, windowSize: 4, returnArray: false) else {
            Issue.record("Each verifier query must see exactly its window")
            return
        }
        let visible = mask.asType(.int32).asArray(Int32.self)
        #expect(visible == [1, 1, 1, 1, 0, 0, 1, 1, 1, 1])
        let actual = append([99]).asArray(Int32.self)
        #expect(actual == ((1 + accepted)..<(4 + accepted)).map { Int32($0) } + [99])
    }
}
