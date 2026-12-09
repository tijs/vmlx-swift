#pragma once

#include <stdbool.h>
#include "mlx/c/array.h"
#include "mlx/c/stream.h"

#ifdef __cplusplus
extern "C" {
#endif

/// Borrows a cached Metal pipeline from the active MLX device.
void* vmlx_inkling_paged_prefill_pipeline(bool align_query, bool align_keys);

/// Reuses the resident Metal vector reduction on paged first-pass state.
int vmlx_inkling_paged_vector_merge(
    mlx_array* result, mlx_array partials, mlx_array sums, mlx_array maxima,
    mlx_stream stream);

/// Runs grouped MPP gate/up and optional down projection on sorted Inkling routes.
int vmlx_inkling_mpp_gate_up(
    mlx_array* result, mlx_array input, mlx_array ids,
    mlx_array gate_weight, mlx_array up_weight, mlx_array gate_scales, mlx_array up_scales,
    mlx_array gate_outer, mlx_array up_outer, mlx_array down_weight, mlx_array down_scales,
    mlx_array down_outer, mlx_array route_order, bool nvfp4, bool chain, mlx_stream stream);

/// Uses a projected relative bias and a trailing zero K/V sink.
int vmlx_inkling_relative_band_attention(
    mlx_array* result, mlx_array queries, mlx_array keys, mlx_array values,
    float scale, mlx_array bias, int window_size, mlx_stream stream);

#ifdef __cplusplus
}
#endif
