import MLX
@testable import MLXLMCommon
import XCTest

final class MeiSSMRetentionTests: XCTestCase {
    func testDeniedRetentionStillReturnsIndependentSnapshot() {
        let budget = RetainedCacheBudget(limit: 0)
        let cache = SSMStateCache(maxEntries: 1, modelKey: "test", retainedBudget: budget)
        let live = MLXArray([Float(7)])
        let saved = cache.store(ssmStates: [live], tokens: [1], boundary: 1, persistToDisk: false)
        live[0] = MLXArray(Float(8))
        XCTAssertEqual(saved.map { $0.item(Float.self) }, [7])
        XCTAssertNil(cache.fetch(tokens: [1], boundary: 1))
        XCTAssertEqual(budget.residentBytes, 0)
    }
}
