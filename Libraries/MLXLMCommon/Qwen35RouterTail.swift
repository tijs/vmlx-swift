// Copyright © 2026 Osaurus AI. All rights reserved.
// SPDX-License-Identifier: MIT
import Foundation
import MLX

// MARK: - Fused MoE router tail (softmax + top-k + normalize, one dispatch)
//
// After the router gemv, `routerSelection` ran precise softmax, argPartition (a full GPU merge sort),
// takeAlong, sum and divide: five latency-bound dispatches per MoE layer, 1.8 ms of a 48-layer Ornith
// 122B decode step for 75 MB of router weights. This kernel does the tail in one threadgroup per row
// and reproduces the op chain bit for bit:
// - softmax: MLX `softmax_single_row` (block kernel) with its thread layout (N_READS = 4 consecutive
//   values per thread, E/4 threads), fast::exp, simd/threadgroup reductions and T(ld * (1/sum));
// - selection: argPartition is a stable ascending argsort, so `[kth...]` holds the top-k in ascending
//   (value, index) order; picking the max (bf16 bits << 16 | index) key k times and writing the picks
//   back to front gives the same indices in the same slot order (slot order matters: the routed
//   reduction sums routes in slot order);
// - normalization: MLX's T-accumulated slot-order sum of the selected T values, then T(v / sum).
private let routerTailKernel: MLXFast.MLXFastKernel = {
    let source = """
        auto row = threadgroup_position_in_grid.y;
        auto lid = thread_position_in_threadgroup.x;
        auto lane = thread_index_in_simdgroup;
        auto sg = simdgroup_index_in_threadgroup;
        constexpr int N_READS = 4;
        threadgroup float local_max[32];
        threadgroup float local_normalizer[32];
        threadgroup uint keys[E];
        threadgroup uint picks[K];

        float ld[N_READS];
        const device T* in = logits + row * E + lid * N_READS;
        for (int i = 0; i < N_READS; i++) {
          ld[i] = (lid * N_READS + i) < E ? float(in[i]) : Limits<float>::min;
        }
        if (sg == 0) {
          local_max[lane] = Limits<float>::min;
          local_normalizer[lane] = 0;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float maxval = Limits<float>::finite_min;
        for (int i = 0; i < N_READS; i++) {
          maxval = (maxval < ld[i]) ? ld[i] : maxval;
        }
        maxval = simd_max(maxval);
        if (lane == 0) { local_max[sg] = maxval; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0) {
          maxval = simd_max(local_max[lane]);
          if (lane == 0) { local_max[0] = maxval; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        maxval = local_max[0];
        float normalizer = 0;
        for (int i = 0; i < N_READS; i++) {
          float exp_x = fast::exp(ld[i] - maxval);
          ld[i] = exp_x;
          normalizer += exp_x;
        }
        normalizer = simd_sum(normalizer);
        if (lane == 0) { local_normalizer[sg] = normalizer; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0) {
          normalizer = simd_sum(local_normalizer[lane]);
          if (lane == 0) { local_normalizer[0] = normalizer; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        normalizer = 1 / local_normalizer[0];
        for (int i = 0; i < N_READS; i++) {
          int e = lid * N_READS + i;
          if (e < E) {
            T p = T(ld[i] * normalizer);
            keys[e] = (uint(as_type<ushort>(p)) << 16) | uint(e);
          }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Top-K by repeated max over (value bits, index); probabilities are >= 0 so their bf16/f16
        // bit patterns order like the values. Simdgroup 0 selects.
        if (sg == 0) {
          for (int k = 0; k < K; k++) {
            uint best = 0;
            for (int e = lane; e < E; e += 32) { best = max(best, keys[e]); }
            best = simd_max(best);
            if (lane == 0) {
              picks[K - 1 - k] = best;
              keys[best & 0xFFFF] = 0;
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
          }
          if (lane == 0) {
            // MLX `sum` over a short BF16 row (row_reduce_small): a T accumulator, slot order, each add
            // rounded to T.
            T sum = T(0);
            for (int k = 0; k < K; k++) { sum = as_type<T>(ushort(picks[k] >> 16)) + sum; }
            for (int k = 0; k < K; k++) {
              T v = as_type<T>(ushort(picks[k] >> 16));
              indices[row * K + k] = picks[k] & 0xFFFF;
              scores[row * K + k] = NORM ? T(v / sum) : v;
            }
          }
        }
        """
    return MLXFast.metalKernel(
        name: "qwen35_router_tail", inputNames: ["logits"], outputNames: ["indices", "scores"],
        source: source)
}()

package enum Qwen35RouterTail {
    static let enabled = ProcessInfo.processInfo.environment["VMLX_QWEN35_ROUTER_TAIL"] != "0"

    /// `logits` [..., E] (BF16/F16, E % 4 == 0, E <= 4096) -> (indices [..., K] uint32, scores [..., K]).
    package static func call(_ logits: MLXArray, topK: Int, normalize: Bool) -> (MLXArray, MLXArray)? {
        let e = logits.dim(-1)
        guard enabled, logits.dtype == .bfloat16 || logits.dtype == .float16,
            e % 4 == 0, e <= 4096, e >= 32, (1 ... 32).contains(topK), topK <= e
        else { return nil }
        let rows = logits.size / e
        let threads = ((e / 4 + 31) / 32) * 32
        let leading = Array(logits.shape.dropLast())
        let out = routerTailKernel(
            [logits],
            template: [("T", logits.dtype), ("E", e), ("K", topK), ("NORM", normalize)],
            grid: (threads, rows, 1), threadGroup: (threads, 1, 1),
            outputShapes: [leading + [topK], leading + [topK]],
            outputDTypes: [.uint32, logits.dtype])
        return (out[0], out[1])
    }
}
