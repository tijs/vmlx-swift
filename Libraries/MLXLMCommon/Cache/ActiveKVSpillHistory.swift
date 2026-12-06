#if canImport(Darwin)
import Foundation
import MLX

/// Chronological full-attention history for one layer or visit. Each complete
/// page is written once. A partial page stays in RAM, ready for the next append.
/// A failed append invalidates the generation that owns this history.
package final class ActiveKVSpillHistory {
    private let directory: URL
    package let pageTokens: Int
    private let byteLimit: Int
    private let coldPageBudget: Int
    private var decodeSelectionEnabled = false
    private var keyBounds: [ActiveKVSpillKeyBounds] = []
    private static let selectorMode = ProcessInfo.processInfo.environment["VMLX_INKLING_SPILL_SELECTOR"]
    private var metalIndex: ActiveKVSpillMetalIndex?
    private var farSlabReported = false
    private var shadowDecisions = 0
    private var shadowMismatches = 0
    private var file: ActiveKVSpillFile?
    private var sealed: [ActiveKVSpillFile] = []
    private var sealedPageCount = 0
    private var inheritedBytes = 0
    private var layout: Layout?
    private var tail: (keys: MLXArray, values: MLXArray)?
    package private(set) var count = 0
    package private(set) var bytesRead: UInt64 = 0
    package private(set) var bytesWritten: UInt64 = 0

    private struct Layout: Equatable {
        var keyShape: [Int]
        var valueShape: [Int]
        var keyType: DType
        var valueType: DType
        var keyBytes: Int
        var valueBytes: Int
    }

    package init(
        directory: URL, pageTokens: Int, byteLimit: Int,
        coldPageBudget: Int = 0
    ) {
        precondition(pageTokens > 0 && byteLimit > 0)
        self.directory = directory
        self.pageTokens = pageTokens
        self.byteLimit = byteLimit
        self.coldPageBudget = max(0, coldPageBudget)
    }

    package func append(keys: MLXArray, values: MLXArray) throws {
        try Task.checkCancellation()
        guard keys.ndim == 4, values.ndim == 4,
              keys.dim(2) > 0, keys.dim(2) == values.dim(2) else {
            throw ActiveKVSpillFile.Failure.invalidGeometry
        }
        let tokens = keys.dim(2)
        var keyShape = keys.shape
        var valueShape = values.shape
        keyShape[2] = pageTokens
        valueShape[2] = pageTokens
        let (keyBytes, keyOverflow) = (keys.nbytes / tokens).multipliedReportingOverflow(by: pageTokens)
        let (valueBytes, valueOverflow) = (values.nbytes / tokens).multipliedReportingOverflow(by: pageTokens)
        let (pageBytes, pageOverflow) = keyBytes.addingReportingOverflow(valueBytes)
        guard !keyOverflow, !valueOverflow, !pageOverflow, pageBytes > 0 else {
            throw ActiveKVSpillFile.Failure.invalidGeometry
        }
        let layout = Layout(
            keyShape: keyShape, valueShape: valueShape, keyType: keys.dtype,
            valueType: values.dtype, keyBytes: keyBytes, valueBytes: valueBytes)
        if let existing = self.layout, existing != layout {
            throw ActiveKVSpillFile.Failure.invalidGeometry
        }
        self.layout = layout

        let joinedKeys = tail.map { concatenated([$0.keys, keys], axis: 2) } ?? keys
        let joinedValues = tail.map { concatenated([$0.values, values], axis: 2) } ?? values
        let rows = joinedKeys.dim(2)
        var start = 0
        if rows >= pageTokens {
            if file == nil {
                file = try ActiveKVSpillFile(directory: directory, pageBytes: pageBytes,
                                                  byteLimit: byteLimit - inheritedBytes)
            }
            guard let file else { throw ActiveKVSpillFile.Failure.invalidGeometry }
            while rows - start >= pageTokens {
                try Task.checkCancellation()
                let end = start + pageTokens
                try withError { error in
                    let pageKeys = joinedKeys[.ellipsis, start..<end, 0...]
                    var bytes = pageKeys.asData().data
                    try error.check()
                    bytes.append(joinedValues[.ellipsis, start..<end, 0...].asData().data)
                    try error.check()
                    let bounds = coldPageBudget > 0 ? ActiveKVSpillKeyBounds(keys: pageKeys) : nil
                    try error.check()
                    _ = try bytes.withUnsafeBytes(file.append)
                    if let bounds { keyBounds.append(bounds) }
                    bytesWritten += UInt64(pageBytes)
                }
                start = end
            }
        }
        if start == rows {
            tail = nil
        } else {
            try withError {
                let nextKeys = contiguous(joinedKeys[.ellipsis, start..., 0...])
                let nextValues = contiguous(joinedValues[.ellipsis, start..., 0...])
                eval(nextKeys, nextValues)
                tail = (nextKeys, nextValues)
            }
        }
        count += tokens
    }

    /// Prefix restores start in prefill again, even if the source fork decoded.
    func beginDecode() {
        decodeSelectionEnabled = coldPageBudget > 0
    }

    /// Select cold pages for single-token attention, keeping the sink-adjacent
    /// first page, every page overlapping the relative-bias window, and the tail.
    package func selectPages(
        query: MLXArray, recentTokens: Int
    ) throws -> IndexSet? {
        let pages = keyBounds.count
        let firstRecent = max(1, (max(0, count - recentTokens - 1)) / pageTokens)
        guard decodeSelectionEnabled, coldPageBudget > 0, recentTokens > 0,
              firstRecent <= pages, firstRecent - 1 > coldPageBudget,
              query.dim(0) == 1, query.dim(2) == 1,
              let bounds = keyBounds.first,
              query.dim(1) % bounds.heads == 0, query.dim(3) == bounds.width else { return nil }

        // All modes intentionally retain full-history prefill and recent pages.
        func selected(_ ids: [Int]) -> IndexSet {
            var set = IndexSet(integersIn: firstRecent..<(pages + 1))
            set.insert(0)
            ids.forEach { set.insert($0) }
            return set
        }
        let useDevice = Self.selectorMode != nil && coldPageBudget <= 32
            && Device.defaultDevice().deviceType == .gpu
        if useDevice && Self.selectorMode == "metal" {
            do {
                if metalIndex?.pageCount != pages { metalIndex = ActiveKVSpillMetalIndex(bounds: keyBounds) }
                let ids = try withError { metalIndex!.rankedIDs(query: query, firstRecent: firstRecent,
                    budget: coldPageBudget).asArray(Int32.self).map(Int.init) }
                guard ids.allSatisfy({ (1..<firstRecent).contains($0) }),
                      Set(ids).count == coldPageBudget else { return nil }
                shadowDecisions += 1
                if shadowDecisions == 1 {
                    RuntimeDiagnostics.write(Data("[Inkling] spill-metal active: compact page IDs\n".utf8))
                }
                return selected(ids)
            } catch {
                // No I/O has occurred. The original host implementation remains usable.
                RuntimeDiagnostics.write(Data("[Inkling] spill-metal CPU fallback: \(error)\n".utf8))
            }
        }
        let values = try withError { query.asType(.float32).asArray(Float.self) }
        guard values.allSatisfy(\.isFinite) else { return nil }
        let queryHeads = query.dim(1)
        let group = queryHeads / bounds.heads
        let ranked = (1..<firstRecent).map { (page: $0, score: keyBounds[$0].score(values, group: group)) }
        guard ranked.allSatisfy({ $0.score.isFinite }) else { return nil }
        let best = ranked.sorted {
            $0.score == $1.score ? $0.page < $1.page : $0.score > $1.score
        }.prefix(coldPageBudget)
        if useDevice && Self.selectorMode == "shadow" {
            // Never use shadow results for serving or let a kernel failure break the CPU control.
            do {
                if metalIndex?.pageCount != pages { metalIndex = ActiveKVSpillMetalIndex(bounds: keyBounds) }
                let scores = try withError { metalIndex!.scores(query: query, firstRecent: firstRecent).asArray(Float.self) }
                let ids = try withError { metalIndex!.rankedIDs(query: query, firstRecent: firstRecent,
                    budget: coldPageBudget).asArray(Int32.self).map(Int.init) }
                let matched = scores.allSatisfy(\.isFinite) && ids == best.map(\.page)
                shadowDecisions += 1
                if !matched { shadowMismatches += 1 }
                if shadowDecisions == 1 || shadowDecisions % 64 == 0 || !matched {
                    let error = zip(scores, ranked).map { abs($0 - $1.score) }.max() ?? 0
                    RuntimeDiagnostics.write(Data("[Inkling] spill-shadow n=\(shadowDecisions) mismatches=\(shadowMismatches) maxScoreError=\(error)\n".utf8))
                }
            } catch {
                RuntimeDiagnostics.write(Data("[Inkling] spill-shadow error=\(error)\n".utf8))
            }
        }
        return selected(best.map(\.page))
    }

    /// Stream selected, complete pages whose last token has zero relative bias
    /// into a bounded native K/V slab. Returns the pages still to be visited
    /// by forEachTile (including the partial tail). No slots survive the call.
    /// A slab has shape [slots, 2, heads, pageTokens, width]; starts are the
    /// original absolute positions, not positions in the compact buffer.
    package func forEachFarSlab(
        selectedPages: IndexSet, recentTokens: Int,
        _ consume: ([Int], MLXArray) throws -> Void
    ) throws -> IndexSet {
        guard let layout, layout.keyShape == layout.valueShape,
              layout.keyShape[0] == 1, layout.keyType == layout.valueType,
              recentTokens > 0 else { return selectedPages }
        let pageBytes = layout.keyBytes + layout.valueBytes
        let capacity = min(4, (16 << 20) / pageBytes)
        let farEnd = max(0, count - recentTokens) / pageTokens
        guard capacity > 0, farEnd > 0 else { return selectedPages }
        var remaining = selectedPages
        var pageBase = 0
        for segment in sealed + (file.map { [$0] } ?? []) {
            let segmentEnd = pageBase + segment.pageCount
            let end = min(segmentEnd, farEnd)
            guard pageBase < end else { break }
            var pages = selectedPages.intersection(IndexSet(integersIn: pageBase..<end)).makeIterator()
            while let first = pages.next() {
                var ids = [first]
                while ids.count < capacity, let next = pages.next() { ids.append(next) }
                var bytes = Data(count: ids.count * pageBytes)
                try bytes.withUnsafeMutableBytes { (buffer: UnsafeMutableRawBufferPointer) in
                    for (slot, page) in ids.enumerated() {
                        let range = (slot * pageBytes)..<((slot + 1) * pageBytes)
                        try segment.read(page: page - pageBase,
                                         into: UnsafeMutableRawBufferPointer(rebasing: buffer[range]))
                        bytesRead += UInt64(pageBytes)
                    }
                }
                let shape = [ids.count, 2] + Array(layout.keyShape.dropFirst())
                try consume(ids.map { $0 * pageTokens }, MLXArray(bytes, shape, dtype: layout.keyType))
                if !farSlabReported {
                    farSlabReported = true
                    RuntimeDiagnostics.write(Data("[Inkling] spill-far-slab active: slots=\(ids.count) bytes=\(bytes.count)\n".utf8))
                }
                for page in ids { remaining.remove(page) }
            }
            pageBase = segmentEnd
        }
        return remaining
    }

    /// The consumer must evaluate anything it needs from this tile before it
    /// returns. Ranges use absolute key positions, including the resident tail.
    package func forEachTile(
        selectedPages: IndexSet? = nil,
        _ consume: (Range<Int>, MLXArray, MLXArray) throws -> Void
    ) throws {
        let filePages = sealedPageCount + (file?.pageCount ?? 0)
        if let layout, filePages > 0 {
            var bytes = Data(count: layout.keyBytes + layout.valueBytes)
            var pageBase = 0
            let files = sealed + (file.map { [$0] } ?? [])
            for segment in files {
                let segmentEnd = pageBase + segment.pageCount
                let readable = IndexSet(integersIn: pageBase..<segmentEnd)
                for page in selectedPages.map({ $0.intersection(readable) }) ?? readable {
                    try bytes.withUnsafeMutableBytes { try segment.read(page: page - pageBase, into: $0) }
                    bytesRead += UInt64(segment.pageBytes)
                    let keys = MLXArray(bytes.prefix(layout.keyBytes), layout.keyShape, dtype: layout.keyType)
                    let values = MLXArray(bytes.suffix(layout.valueBytes), layout.valueShape, dtype: layout.valueType)
                    let start = page * pageTokens
                    try consume(start..<(start + pageTokens), keys, values)
                }
                pageBase = segmentEnd
            }
        }
        if let tail, selectedPages?.contains(filePages) != false {
            try Task.checkCancellation()
            try consume((count - tail.keys.dim(2))..<count, tail.keys, tail.values)
        }
    }

    /// Split at an exact request boundary. Full pages become immutable for
    /// both branches; subsequent appends never mutate a shared descriptor.
    /// The bound limits descriptors even for indefinitely extended chats.
    package func fork(into empty: ActiveKVSpillHistory? = nil) -> ActiveKVSpillHistory? {
        guard (empty == nil || empty?.count == 0),
              (empty == nil || (empty?.pageTokens == pageTokens && empty?.coldPageBudget == coldPageBudget)),
              sealed.count + (file == nil ? 0 : 1) <= 8 else { return nil }
        let target = ActiveKVSpillHistory(
            directory: empty?.directory ?? directory,
            pageTokens: pageTokens, byteLimit: empty?.byteLimit ?? byteLimit,
            coldPageBudget: coldPageBudget)
        let currentBytes = file.map { $0.pageCount * $0.pageBytes } ?? 0
        let totalBytes = inheritedBytes + currentBytes
        guard totalBytes <= target.byteLimit else { return nil }
        if let file {
            if file.pageCount > 0 {
                sealed.append(file)
                sealedPageCount += file.pageCount
                inheritedBytes = totalBytes
            }
            self.file = nil
        }
        target.sealed = sealed
        target.sealedPageCount = sealedPageCount
        target.inheritedBytes = totalBytes
        target.layout = layout
        target.keyBounds = keyBounds
        target.count = count
        target.tail = tail
        return target
    }

    var keyBoundBytes: Int {
        keyBounds.reduce(metalIndex?.packed.nbytes ?? 0) { $0 + $1.residentBytes }
    }

    package var storedBytes: Int {
        inheritedBytes + (file.map { $0.pageCount * $0.pageBytes } ?? 0)
    }

    /// Only the tail is resident in the model cache. Never rebuild full history
    /// through KVCache.state, snapshot copies, or generic cache quantization.
    package var residentState: [MLXArray] {
        tail.map { [$0.keys, $0.values] } ?? []
    }
}
#endif
