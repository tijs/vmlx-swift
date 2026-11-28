#if canImport(Darwin)
import MLX

/// Full causal attention for a single sequence. RoPE and projection dtype
/// policy belong to the model and must be applied before appending keys.
package final class ActiveKVCausalAttention: BaseKVCache, ActiveKVSpillPrefixLayer {
    package let activeKVSpillHistory: ActiveKVSpillHistory?
    private let usesNativeAttention: Bool

    package init(history: ActiveKVSpillHistory, usesNativeAttention: Bool = false) {
        self.activeKVSpillHistory = history
        self.usesNativeAttention = usesNativeAttention
        super.init()
        offset = history.count
    }

    package var usesActiveKVSpill: Bool { true }

    override package func innerState() -> [MLXArray] {
        activeKVSpillHistory?.residentState ?? []
    }

    package func prefixCopy(spillHistory: ActiveKVSpillHistory) -> any KVCache {
        ActiveKVCausalAttention(history: spillHistory, usesNativeAttention: usesNativeAttention)
    }

    package func attention(
        queries: MLXArray, keys: MLXArray, values: MLXArray, scale: Float
    ) throws -> MLXArray {
        guard let history = activeKVSpillHistory, queries.dim(0) == 1,
              keys.dim(0) == 1, values.dim(0) == 1,
              keys.dim(1) > 0, queries.dim(1).isMultiple(of: keys.dim(1)),
              keys.dim(1) == values.dim(1), queries.dim(2) == keys.dim(2),
              queries.dim(3) == keys.dim(3) else {
            throw ActiveKVSpillFile.Failure.invalidGeometry
        }

        let start = history.count
        try history.append(keys: keys, values: values)
        offset = history.count
        if usesNativeAttention {
            return try nativeAttention(queries, scale: scale, start: start, history: history)
        }
        return try withError { error in
            let heads = queries.dim(1)
            let kvHeads = keys.dim(1)
            let rows = queries.dim(2)
            let width = queries.dim(3)
            let valueWidth = values.dim(3)
            let rowShape = [1, kvHeads, heads / kvHeads, rows]
            let query = queries.asType(.float32).reshaped(rowShape + [width]) * scale
            let queryPositions = MLXArray(start..<offset).expandedDimensions(axis: 1)
            var accumulator = KVTileSoftmax(rowShape: rowShape, valueWidth: valueWidth)
            try history.forEachTile { range, tileKeys, tileValues in
                let tile = tileKeys.asType(.float32).expandedDimensions(axis: 2)
                let logits = matmul(query, tile.swappedAxes(-1, -2))
                let scores: MLXArray
                if range.upperBound <= start + 1 {
                    scores = logits
                } else {
                    let visible = queryPositions .>= MLXArray(range)
                    scores = MLX.where(visible, logits, MLXArray(-Float.infinity))
                }
                accumulator.accumulate(scores: scores, values: tileValues.expandedDimensions(axis: 2))
                accumulator.materialize()
                try error.check()
            }
            return accumulator.output(dtype: queries.dtype).reshaped(1, heads, rows, valueWidth)
        }
    }

    /// Materialize one layer at a time. The projection and mask reach the same
    /// native attention function as resident inference. Evaluating here keeps
    /// its staged tensors from escaping into the next layer's lazy graph.
    private func nativeAttention(
        _ queries: MLXArray, scale: Float, start: Int, history: ActiveKVSpillHistory
    ) throws -> MLXArray {
        try withError { error in
            var allKeys: [MLXArray] = []
            var allValues: [MLXArray] = []
            try history.forEachTile { _, keys, values in
                eval(keys, values)
                try error.check()
                allKeys.append(keys)
                allValues.append(values)
            }
            let rows = queries.dim(2)
            let mask: MLXFast.ScaledDotProductAttentionMaskMode
            if rows == 1 {
                mask = .none
            } else if start == 0 {
                mask = .causal
            } else {
                mask = .array(createCausalMask(n: rows, offset: start))
            }
            let output = MLXFast.scaledDotProductAttention(
                queries: queries, keys: concatenated(allKeys, axis: 2),
                values: concatenated(allValues, axis: 2), scale: scale, mask: mask)
            eval(output)
            try error.check()
            return output
        }
    }
}
#endif
