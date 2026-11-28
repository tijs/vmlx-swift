#if canImport(Darwin)
import MLX

/// Full causal attention for a single sequence. RoPE and projection dtype
/// policy belong to the model and must be applied before appending keys.
package final class ActiveKVCausalAttention: BaseKVCache, ActiveKVSpillPrefixLayer {
    package let activeKVSpillHistory: ActiveKVSpillHistory?

    package init(history: ActiveKVSpillHistory) {
        self.activeKVSpillHistory = history
        super.init()
        offset = history.count
    }

    package var usesActiveKVSpill: Bool { true }

    override package func innerState() -> [MLXArray] {
        activeKVSpillHistory?.residentState ?? []
    }

    package func prefixCopy(spillHistory: ActiveKVSpillHistory) -> any KVCache {
        ActiveKVCausalAttention(history: spillHistory)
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
}
#endif
