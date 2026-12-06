#if canImport(Darwin)
import MLX

/// Immutable per-history view of host FP32 bounds. Rebuilt only after another
/// page is sealed. A fork constructs its own index on demand.
struct ActiveKVSpillMetalIndex {
    let packed: MLXArray
    let pageCount: Int
    private let heads: Int
    private let width: Int

    init(bounds: [ActiveKVSpillKeyBounds]) {
        let first = bounds[0]
        heads = first.heads
        width = first.width
        pageCount = bounds.count
        var values: [Float] = []
        values.reserveCapacity(pageCount * 2 * heads * width)
        for page in bounds { page.appendBounds(to: &values) }
        packed = MLXArray(values, [pageCount, 2, heads, width])
    }

    private static let kernel = MLXFast.metalKernel(
        name: "inkling_spill_page_head_scores_v1", inputNames: ["q", "bounds"],
        outputNames: ["scores"], source: """
            #pragma clang fp contract(off)
            #pragma clang fp reassociate(off)
            const uint i = thread_position_in_grid.x;
            const uint qHeads = q_shape[1], width = bounds_shape[3], heads = bounds_shape[2];
            const uint page = i / qHeads + 1, head = i % qHeads;
            const uint base = (page * 2 * heads + head / (qHeads / heads)) * width;
            float dot = 0.0f, magnitude = 0.0f;
            for (uint c = 0; c < width; ++c) {
                float x = q[head * width + c];
                dot += x * bounds[base + (x >= 0.0f ? heads * width : 0u) + c];
                magnitude += metal::abs(x);
            }
            // +inf poisons the page max and requires full-history fallback.
            // A zero head is ignored (-inf), as in the CPU scorer.
            scores[i] = (as_type<uint>(dot) & 0x7fffffffu) >= 0x7f800000u
                ? as_type<float>(0x7f800000u) : magnitude > 0.0f
                ? metal::precise::divide(dot, magnitude) : as_type<float>(0xff800000u);
            """)

    // One writer, bounded by the released 24-page budget (max 32 here).
    // Deterministic insertion in page order: exact ties retain the lower ID.
    // Only K integers cross back to the file reader. A zero is the invalid
    // sentinel; real candidates start at page 1. No unordered atomic top-k.
    private static let ranking = MLXFast.metalKernel(
        name: "inkling_spill_rank_v1", inputNames: ["s"], outputNames: ["ids"], source: """
            int pages[K]; float values[K]; int used = 0;
            for (int i = 0; i < s_shape[0]; ++i) {
                float x = s[i];
                if ((as_type<uint>(x) & 0x7fffffffu) >= 0x7f800000u) {
                    for (int j = 0; j < K; ++j) ids[j] = 0;
                    return;
                }
                int j = used;
                while (j > 0 && x > values[j - 1]) {
                    if (j < K) { pages[j] = pages[j - 1]; values[j] = values[j - 1]; }
                    --j;
                }
                if (j < K) { pages[j] = i + 1; values[j] = x; }
                if (used < K) ++used;
            }
            for (int j = 0; j < K; ++j) ids[j] = pages[j];
            """)

    func rankedIDs(query: MLXArray, firstRecent: Int, budget: Int) -> MLXArray {
        precondition((1...32).contains(budget) && budget < firstRecent)
        return Self.ranking([scores(query: query, firstRecent: firstRecent)],
            template: [("K", budget)], grid: (1, 1, 1), threadGroup: (1, 1, 1),
            outputShapes: [[budget]], outputDTypes: [.int32])[0]
    }

    func scores(query: MLXArray, firstRecent: Int) -> MLXArray {
        let rows = firstRecent - 1
        let qHeads = query.dim(1)
        let headScores = Self.kernel([query.asType(.float32), packed],
            grid: (rows * qHeads, 1, 1), threadGroup: (32, 1, 1),
            outputShapes: [[rows, qHeads]], outputDTypes: [.float32])[0]
        return max(headScores, axis: 1)
    }
}
#endif
