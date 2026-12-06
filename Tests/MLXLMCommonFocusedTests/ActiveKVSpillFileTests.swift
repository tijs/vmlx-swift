#if canImport(Darwin)
import Foundation
import MLX
import XCTest
@testable import MLXLMCommon

final class ActiveKVSpillFileTests: XCTestCase {
    func testRoundTripAndRollbackReuseDiskSlot() throws {
        try withDirectory { directory in
            let store = try ActiveKVSpillFile(directory: directory, pageBytes: 4096, byteLimit: 8193)
            let original = Data(repeating: 0x17, count: store.pageBytes)
            let discarded = Data(repeating: 0x85, count: store.pageBytes)
            let replacement = Data(repeating: 0x34, count: store.pageBytes)
            XCTAssertEqual(try original.withUnsafeBytes(store.append), 0)
            XCTAssertEqual(try discarded.withUnsafeBytes(store.append), 1)
            XCTAssertThrowsError(try replacement.withUnsafeBytes(store.append)) {
                XCTAssertEqual($0 as? ActiveKVSpillFile.Failure, .capacityExceeded)
            }
            XCTAssertEqual(store.pageCount, 2)
            try store.truncate(toPageCount: 1)
            var page = Data(count: store.pageBytes)
            XCTAssertThrowsError(try page.withUnsafeMutableBytes { try store.read(page: 1, into: $0) }) {
                XCTAssertEqual($0 as? ActiveKVSpillFile.Failure, .invalidPage)
            }
            XCTAssertEqual(try replacement.withUnsafeBytes(store.append), 1)
            try page.withUnsafeMutableBytes { try store.read(page: 1, into: $0) }
            XCTAssertEqual(page, replacement)
            try page.withUnsafeMutableBytes { try store.read(page: 0, into: $0) }
            XCTAssertEqual(page, original)
            XCTAssertTrue(try FileManager.default.contentsOfDirectory(atPath: directory.path).isEmpty)
        }
    }

    func testInvalidInputsLeaveCommittedPagesUntouched() throws {
        try withDirectory { directory in
            XCTAssertThrowsError(try ActiveKVSpillFile(directory: directory, pageBytes: 0, byteLimit: 4096))
            XCTAssertThrowsError(try ActiveKVSpillFile(directory: directory, pageBytes: 4096, byteLimit: 4095))
            let store = try ActiveKVSpillFile(directory: directory, pageBytes: 4096, byteLimit: 8192)
            XCTAssertThrowsError(try store.truncate(toPageCount: 1))
            XCTAssertThrowsError(try Data(count: 4095).withUnsafeBytes(store.append))
            XCTAssertEqual(store.pageCount, 0)
            var page = Data(count: store.pageBytes)
            XCTAssertThrowsError(try page.withUnsafeMutableBytes { try store.read(page: -1, into: $0) })
            XCTAssertThrowsError(try ActiveKVSpillFile(
                directory: directory.appendingPathComponent("missing"), pageBytes: 4096, byteLimit: 4096
            )) {
                guard case .systemCall("mkstemp", _) = $0 as? ActiveKVSpillFile.Failure else {
                    return XCTFail("Expected a file creation error, got \($0)")
                }
            }
        }
    }

    func testConcurrentAppendsCommitDistinctWholePages() throws {
        try withDirectory { directory in
            let pageBytes = 4096
            let count = 16
            let store = try ActiveKVSpillFile(directory: directory, pageBytes: pageBytes, byteLimit: count * pageBytes)
            DispatchQueue.concurrentPerform(iterations: count) { index in
                let source = Data(repeating: UInt8(index), count: pageBytes)
                do {
                    _ = try source.withUnsafeBytes(store.append)
                } catch {
                    XCTFail("Unexpected append error: \(error)")
                }
            }
            XCTAssertEqual(store.pageCount, count)
            var markers = Set<UInt8>()
            var page = Data(count: pageBytes)
            for index in 0..<count {
                try page.withUnsafeMutableBytes { try store.read(page: index, into: $0) }
                let marker = try XCTUnwrap(page.first)
                XCTAssertEqual(page, Data(repeating: marker, count: pageBytes))
                markers.insert(marker)
            }
            XCTAssertEqual(markers, Set((0..<count).map(UInt8.init)))
        }
    }

    func testCancelledAppendPublishesNoPage() async throws {
        let store = try ActiveKVSpillFile(
            directory: FileManager.default.temporaryDirectory, pageBytes: 4096, byteLimit: 4096)
        let task = Task {
            withUnsafeCurrentTask { $0?.cancel() }
            return try Data(count: store.pageBytes).withUnsafeBytes(store.append)
        }
        do {
            _ = try await task.value
            XCTFail("Cancelled append succeeded")
        } catch is CancellationError {
            XCTAssertEqual(store.pageCount, 0)
        }
    }

    func testForkedHistoryChargesInheritedPagesWithoutOverwritingThem() throws {
        try withDirectory { directory in
            try Device.withDefaultDevice(.cpu) {
                let pageBytes = 2 * 2 * MemoryLayout<Float>.size
                let original = ActiveKVSpillHistory(
                    directory: directory, pageTokens: 2, byteLimit: 3 * pageBytes)
                func append(_ values: [Float], to history: ActiveKVSpillHistory) throws {
                    let tile = MLXArray(values, [1, 1, values.count, 1])
                    try history.append(keys: tile, values: -tile)
                }
                func read(_ history: ActiveKVSpillHistory, pages: IndexSet) throws -> [Float] {
                    var keys: [Float] = []
                    try history.forEachTile(selectedPages: pages) { _, tile, _ in
                        keys.append(contentsOf: tile.asArray(Float.self))
                    }
                    return keys
                }

                try append([1, 2], to: original)
                let smallerQuota = ActiveKVSpillHistory(
                    directory: directory, pageTokens: 2, byteLimit: 2 * pageBytes)
                let fork = try XCTUnwrap(original.fork(into: smallerQuota))
                XCTAssertEqual(fork.storedBytes, pageBytes)
                XCTAssertEqual(fork.bytesWritten, 0)
                try append([3, 4], to: original)
                try append([5, 6], to: fork)
                XCTAssertEqual(try read(original, pages: IndexSet(0..<2)), [1, 2, 3, 4])
                XCTAssertEqual(try read(fork, pages: IndexSet(0..<2)), [1, 2, 5, 6])
                XCTAssertThrowsError(try append([7, 8], to: fork)) {
                    XCTAssertEqual($0 as? ActiveKVSpillFile.Failure, .capacityExceeded)
                }
                XCTAssertEqual(fork.bytesWritten, UInt64(pageBytes))
                XCTAssertEqual(try read(original, pages: IndexSet(integer: 0)), [1, 2])
            }
        }
    }

    func testPageSelectionReadsStrongColdKeyAndRetainsFirstRecentAndTail() throws {
        try withDirectory { directory in
            try Device.withDefaultDevice(.cpu) {
                let history = ActiveKVSpillHistory(
                    directory: directory, pageTokens: 2, byteLimit: 256, coldPageBudget: 1)
                let keys = MLXArray([0, 0, 1, 1, 10, 9, 2, 2, 0] as [Float], [1, 1, 9, 1])
                try history.append(keys: keys, values: keys)
                let dense = ActiveKVSpillHistory(directory: directory, pageTokens: 2, byteLimit: 256)
                XCTAssertNil(history.fork(into: dense))
                let fork = try XCTUnwrap(history.fork())
                let query = MLXArray([Float(1)], [1, 1, 1, 1])
                XCTAssertNil(try fork.selectPages(query: query, recentTokens: 2))
                fork.beginDecode()
                let restored = try XCTUnwrap(fork.fork())
                XCTAssertNil(try restored.selectPages(query: query, recentTokens: 2))
                let reversed = try fork.selectPages(query: -query, recentTokens: 2)
                XCTAssertEqual(reversed, IndexSet([0, 1, 3, 4]))
                let selected = try fork.selectPages(query: query, recentTokens: 2)
                XCTAssertEqual(selected, IndexSet([0, 2, 3, 4]))
                var ranges: [Range<Int>] = []
                try fork.forEachTile(selectedPages: selected) { range, _, _ in ranges.append(range) }
                XCTAssertEqual(ranges, [0..<2, 4..<6, 6..<8, 8..<9])
                XCTAssertEqual(fork.bytesRead, 48)
                let wider = ActiveKVSpillHistory(
                    directory: directory, pageTokens: 2, byteLimit: 256, coldPageBudget: 4)
                XCTAssertNil(fork.fork(into: wider))
                try wider.append(keys: keys, values: keys)
                wider.beginDecode()
                XCTAssertNil(try wider.selectPages(query: query, recentTokens: 2))
            }
        }
    }

    func testGroupedSelectorTiesNearTiesAndDenseFallback() throws {
        try withDirectory { directory in
            try Device.withDefaultDevice(.cpu) {
                // Two KV heads, two query heads per KV head. Candidate pages
                // 1 and 2 tie on head 1; page 3 differs by exactly one ULP.
                let a: [Float] = [0, 0, 0, 0, 0, 0, 0]
                let b: [Float] = [0, -4, -4, -Float(4).nextUp, 0, 0, 0]
                let keys = MLXArray(a + b, [1, 2, 7, 1])
                let h = ActiveKVSpillHistory(directory: directory, pageTokens: 1,
                    byteLimit: 1024, coldPageBudget: 1)
                try h.append(keys: keys, values: keys)
                let q = MLXArray([0, 0, 0, -1] as [Float], [1, 4, 1, 1])
                h.beginDecode()
                // firstRecent = 3 or 4, respectively. Page 7 designates the tail.
                XCTAssertEqual(try h.selectPages(query: q, recentTokens: 3), IndexSet([0, 1, 3, 4, 5, 6, 7]))
                XCTAssertEqual(try h.selectPages(query: q, recentTokens: 2), IndexSet([0, 3, 4, 5, 6, 7]))
                XCTAssertNil(try h.selectPages(query: q, recentTokens: 6))
                XCTAssertNil(try h.selectPages(query: q * 0, recentTokens: 2))
                XCTAssertNil(try h.selectPages(query: q * Float.nan, recentTokens: 2))
                XCTAssertNil(try h.selectPages(query: MLXArray.ones([1, 3, 1, 1]), recentTokens: 2))
                XCTAssertNil(try h.selectPages(query: MLXArray.ones([1, 4, 2, 1]), recentTokens: 2))
            }
        }
    }

    func testMetalRankingMatchesCPUIncludingCutoffTies() throws {
        try Device.withDefaultDevice(.gpu) {
            let query = MLXArray((0..<24*128).map { Float(($0 % 9) - 4) }, [1, 24, 1, 128])
            let values = query.asArray(Float.self)
            var bounds = [ActiveKVSpillKeyBounds]()
            for page in 0..<38 {
                // Repeated rows deliberately put exact ties at the cutoff.
                let k = (0..<8*2*128).map { Float((($0 + page % 7) % 29) - 14) }
                bounds.append(ActiveKVSpillKeyBounds(keys: MLXArray(k, [1, 8, 2, 128])))
            }
            let index = ActiveKVSpillMetalIndex(bounds: bounds)
            let oracle = bounds.dropFirst().map { $0.score(values, group: 3) }
            let scores = try withError { index.scores(query: query, firstRecent: 38).asArray(Float.self) }
            XCTAssertEqual(scores, oracle)
            for budget in [1, 8, 24, 32] {
                let expected = oracle.indices.sorted {
                    oracle[$0] == oracle[$1] ? $0 < $1 : oracle[$0] > oracle[$1]
                }.prefix(budget).map { Int32($0 + 1) }
                let ids = try withError { index.rankedIDs(query: query, firstRecent: 38,
                    budget: budget).asArray(Int32.self) }
                XCTAssertEqual(ids, expected)
            }
            for invalid in [query * 0, query * Float.nan] {
                let ids = try withError { index.rankedIDs(query: invalid, firstRecent: 38,
                    budget: 1).asArray(Int32.self) }
                XCTAssertEqual(ids, [0])
            }
        }
    }

    private func withDirectory(_ body: (URL) throws -> Void) throws {
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: false)
        defer { try? FileManager.default.removeItem(at: directory) }
        try body(directory)
    }
}
#endif
