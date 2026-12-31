import MLX
@testable import MLXLMCommon
import XCTest

final class MeiSSMRetentionTests: XCTestCase {
    func testDeniedRetentionStillReturnsIndependentSnapshot() {
        MLXMetalTestLock.withLock {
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

    func testPressureTrimReleasesBudgetForEvictedCuts() {
        MLXMetalTestLock.withLock {
            let budget = RetainedCacheBudget(limit: nil)
            let cache = SSMStateCache(maxEntries: 4, modelKey: "trim", retainedBudget: budget)
            let state = [MLXArray([Float(7)])]
            let charge = RetainedCacheBudget.storageCharge(state)
            for token in 1...3 {
                cache.store(ssmStates: state, tokens: [token], boundary: 1, persistToDisk: false)
            }
            XCTAssertEqual(budget.residentBytes, 3 * charge)
            cache.trimToLatest()
            XCTAssertTrue(cache.contains(tokens: [3], boundary: 1))
            XCTAssertEqual(cache.snapshotStats().residentBytes, charge)
            XCTAssertEqual(budget.residentBytes, charge)
            cache.clear()
            XCTAssertEqual(budget.residentBytes, 0)
        }
    }

    func testDiskHydrationHonorsHeadroomAndSharedAdmission() throws {
        try MLXMetalTestLock.withLock {
            let dir = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
            defer { try? FileManager.default.removeItem(at: dir) }
            let disk = try SSMCompanionDiskStore(cacheDir: dir, modelKey: "restore", maxBytes: 1 << 24)
            let budget = RetainedCacheBudget(limit: nil)
            let cache = SSMStateCache(maxEntries: 4, modelKey: "restore", retainedBudget: budget,
                                      headroomBudget: { 1 })
            cache.diskStore = disk
            for i in 1...3 {
                cache.store(ssmStates: [MLXArray([Float(i)])], tokens: [i], boundary: 1)
            }
            cache.clear()
            for i in 1...3 {
                let restored = try XCTUnwrap(cache.fetch(tokens: [i], boundary: 1))
                XCTAssertEqual(restored[0].item(Float.self), Float(i))
                XCTAssertTrue(cache.contains(tokens: [i], boundary: 1))
                XCTAssertEqual(cache.residentEntryCount, 1)
                XCTAssertEqual(budget.residentBytes, RetainedCacheBudget.storageCharge(restored))
            }
            cache.clear()
            let charge = RetainedCacheBudget.storageCharge([MLXArray([Float(1)])])
            let shared = RetainedCacheBudget(limit: charge)
            let competing = shared.makeAccount()
            XCTAssertTrue(competing.reserve(charge))
            let reader = SSMStateCache(maxEntries: 4, modelKey: "restore", retainedBudget: shared)
            reader.diskStore = disk
            XCTAssertNotNil(reader.fetch(tokens: [1], boundary: 1))
            XCTAssertEqual(reader.residentEntryCount, 0)
            XCTAssertEqual(shared.residentBytes, charge)
            competing.releaseAll()
            XCTAssertNotNil(reader.fetch(tokens: [1], boundary: 1))
            XCTAssertEqual(reader.residentEntryCount, 1)
            XCTAssertEqual(shared.residentBytes, charge)
            reader.clear()
            XCTAssertEqual(shared.residentBytes, 0)
        }
    }
}
