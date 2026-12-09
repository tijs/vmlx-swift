#include "vmlx_inkling_metal.h"
#include "mlx/c/error.h"

#ifdef _METAL_
#include "vmlx_inkling_mpp_source.h"
#include <TargetConditionals.h>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <string_view>
#include "mlx/ops.h"
#include "mlx/backend/metal/device.h"
#include "mlx/backend/metal/jit/includes.h"
#include "mlx/c/private/array.h"
#include "mlx/c/private/stream.h"
#include "mlx/fast.h"
#include "mlx/primitives.h"

void* vmlx_inkling_paged_prefill_pipeline(bool align_query, bool align_keys) {
  using namespace mlx::core;
  try {
    auto& device = metal::device(Device::gpu);
    bool mask = true;
    bool no = false;
    int window = -1;
    const metal::MTLFCList constants = {
        {&align_query, MTL::DataType::DataTypeBool, 200},
        {&align_keys, MTL::DataType::DataTypeBool, 201},
        {&mask, MTL::DataType::DataTypeBool, 300},
        {&no, MTL::DataType::DataTypeBool, 301},
        {&no, MTL::DataType::DataTypeBool, 302},
        {&no, MTL::DataType::DataTypeBool, 303},
        {&window, MTL::DataType::DataTypeInt, 304},
    };
    const std::string name = "inkling_paged_steel_bf16";
    const auto cache_key =
        name + (align_query ? "_q_aligned" : "_q_tail") +
        (align_keys ? "_k_aligned" : "_k_tail");
    // Use the same compiler configuration as resident STEEL attention.
    auto* library = device.get_library(name, [] {
      std::string source = metal::utils();
      source += "\n#define VMLX_PAGED_STEEL_ATTENTION\n";
      source += metal::steel_attention();
      source += R"(
instantiate_kernel("inkling_paged_steel_bf16", attention, bfloat16_t,
                   32, 16, 128, 128, 4, 1, bfloat16_t, float);
)";
      return source;
    });
    return device.get_kernel(name, library, cache_key, constants);
  } catch (const std::exception& error) {
    mlx_error(error.what());
    return nullptr;
  }
}
namespace {
using namespace mlx::core;

class InklingPagedVectorMerge final : public UnaryPrimitive {
 public:
  using UnaryPrimitive::UnaryPrimitive;

  const char* name() const override {
    return "InklingPagedVectorMerge";
  }

  void eval_cpu(const std::vector<array>&, array&) override {
    throw std::runtime_error("Inkling paged vector reduction requires Metal");
  }

  void eval_gpu(const std::vector<array>& inputs, array& out) override {
    if (!inputs[0].flags().row_contiguous || !inputs[1].flags().row_contiguous ||
        !inputs[2].flags().row_contiguous) {
      throw std::invalid_argument("Inkling paged vector state must be contiguous");
    }
    const auto& s = stream();
    auto& device = metal::device(s.device);
    auto& encoder = metal::get_command_encoder(s);
    out.set_data(allocator::malloc(out.nbytes()));
    encoder.set_compute_pipeline_state(
        device.get_kernel("sdpa_vector_2pass_2_bfloat16_t_128"));
    encoder.set_input_array(inputs[0], 0);
    encoder.set_input_array(inputs[1], 1);
    encoder.set_input_array(inputs[2], 2);
    encoder.set_output_array(out, 3);
    encoder.set_bytes(inputs[0].shape(2), 4);
    encoder.dispatch_threadgroups(
        MTL::Size(out.shape(1), out.shape(2), 1), MTL::Size(1024, 1, 1));
  }
};
} // namespace

int vmlx_inkling_paged_vector_merge(
    mlx_array* result, mlx_array partials, mlx_array sums, mlx_array maxima,
    mlx_stream stream) {
  using namespace mlx::core;
  try {
    const auto& p = mlx_array_get_(partials);
    const auto& s = mlx_array_get_(sums);
    const auto& m = mlx_array_get_(maxima);
    if (p.ndim() != 4 || p.shape(3) != 128 || p.dtype() != bfloat16 ||
        p.shape(2) <= 0 || p.shape(2) % 32 != 0) {
      throw std::invalid_argument("Invalid Inkling paged vector partials");
    }
    const Shape reduction_shape{p.shape(0), p.shape(1), p.shape(2)};
    if (s.shape() != reduction_shape || m.shape() != reduction_shape ||
        s.dtype() != float32 || m.dtype() != float32) {
      throw std::invalid_argument("Invalid Inkling paged vector reduction state");
    }
    mlx_array_set_(*result, array(
        {1, p.shape(0), p.shape(1), p.shape(3)}, bfloat16,
        std::make_shared<InklingPagedVectorMerge>(mlx_stream_get_(stream)),
        {p, s, m}));
    return 0;
  } catch (const std::exception& error) {
    mlx_error(error.what());
    return 1;
  }
}
int vmlx_inkling_relative_band_attention(
    mlx_array* result, mlx_array queries, mlx_array keys, mlx_array values,
    float scale, mlx_array bias, int window_size, mlx_stream stream) {
  using namespace mlx::core;
  try {
    mlx_array_set_(*result, fast::scaled_dot_product_attention(
        mlx_array_get_(queries), mlx_array_get_(keys), mlx_array_get_(values),
        scale, window_size > 0 ? window_size : -1, "relative_banded",
        mlx_array_get_(bias), std::nullopt, true, mlx_stream_get_(stream)));
    return 0;
  } catch (const std::exception& error) {
    mlx_error(error.what());
    return 1;
  }
}
namespace {
using namespace mlx::core;

constexpr std::array<int, 5> mpp_rows{128, 64, 32, 16, 8};
constexpr std::array<int, 5> min_active{113, 49, 17, 9, 1};
constexpr int expert_count = 128;
constexpr int model_width = 2304;
constexpr int expert_width = 1152;

struct InklingMPPPipelines {
  MTL::ComputePipelineState* plan;
  MTL::ComputePipelineState* pad;
  MTL::ComputePipelineState* histogram;
  std::array<MTL::ComputePipelineState*, 5> project;
  std::array<MTL::ComputePipelineState*, 5> down;
};

const InklingMPPPipelines* inkling_mpp_pipelines(bool nvfp4, bool chain, bool direct, bool histogram) {
  const auto load = [](int codec, bool groupedDown, bool ordered = false, bool unsorted = false)
      -> std::optional<InklingMPPPipelines> {
    try {
      auto& device = metal::device(Device::gpu);
      auto* library = device.get_library("vmlx_inkling_mpp", [] {
        return std::string(inklingMPPSource);
      });
      const char* plan = unsorted ? "inkling_plan_histogram_mpp_routes" : "inkling_plan_mpp_routes";
      const char* pad = unsorted ? "inkling_pack_histogram_mpp_routes"
          : ordered ? "inkling_pack_ordered_mpp_routes" : "inkling_pad_mpp_routes";
      InklingMPPPipelines pipelines{
          device.get_kernel(plan, library),
          device.get_kernel(pad, library),
          unsorted ? device.get_kernel("inkling_histogram_mpp_routes", library) : nullptr,
          {},
          {}};
      for (size_t i = 0; i < mpp_rows.size(); ++i) {
        const auto shape = std::to_string(codec) + "_" + std::to_string(mpp_rows[i]);
        const std::string prefix = groupedDown ? "inkling_padded_" : "inkling_mpp_";
        pipelines.project[i] = device.get_kernel(prefix + shape, library);
        if (groupedDown) {
          const std::string prefix = unsorted ? "inkling_hist_down_"
              : ordered ? "inkling_ordered_down_" : "inkling_down_";
          pipelines.down[i] = device.get_kernel(prefix + shape, library);
        }
      }
      return pipelines;
    } catch (const std::exception& error) {
      std::fprintf(stderr, "[Inkling] grouped MPP unavailable: %s\n", error.what());
      return std::nullopt;
    }
  };
  if (chain && nvfp4) {
    static const bool half_dequant = [] {
      const auto* value = std::getenv("MLX_INKLING_MPP_HALF_DEQUANT");
      return value && std::string_view(value) == "1";
    }();
    if (histogram) {
      static const auto pipelines = load(half_dequant ? 17 : 15, true, false, true);
      return pipelines ? &*pipelines : nullptr;
    }
    if (half_dequant) {
      if (direct) {
        static const auto pipelines = load(17, true, true);
        return pipelines ? &*pipelines : nullptr;
      }
      static const auto pipelines = load(17, true);
      return pipelines ? &*pipelines : nullptr;
    }
    if (direct) {
      static const auto pipelines = load(15, true, true);
      return pipelines ? &*pipelines : nullptr;
    }
    static const auto pipelines = load(15, true);
    return pipelines ? &*pipelines : nullptr;
  }
  if (chain) {
    if (histogram) {
      static const auto pipelines = load(16, true, false, true);
      return pipelines ? &*pipelines : nullptr;
    }
    if (direct) {
      static const auto pipelines = load(16, true, true);
      return pipelines ? &*pipelines : nullptr;
    }
    static const auto pipelines = load(16, true);
    return pipelines ? &*pipelines : nullptr;
  }
  if (nvfp4) {
    static const auto pipelines = load(15, false);
    return pipelines ? &*pipelines : nullptr;
  }
  static const auto pipelines = load(16, false);
  return pipelines ? &*pipelines : nullptr;
}

class InklingMPPGateUp final : public UnaryPrimitive {
 public:
  InklingMPPGateUp(Stream stream, const InklingMPPPipelines* pipelines)
      : UnaryPrimitive(stream), pipelines_(pipelines) {}

  const char* name() const override {
    return "InklingMPPGateUp";
  }

  void eval_cpu(const std::vector<array>&, array&) override {
    throw std::runtime_error("Inkling grouped MPP requires Metal");
  }

  void eval_gpu(const std::vector<array>& input, array& out) override {
    const auto& x = input[0];
    const auto& ids = input[1];
    const int routes = ids.size();
    const int padded_rows = routes + 15 * expert_count;

    std::array<uint32_t, 5> offsets{};
    int capacity = 0;
    for (size_t i = 0; i < mpp_rows.size(); ++i) {
      offsets[i] = capacity;
      const int max_tiles = routes / min_active[i];
      capacity += i == 0 ? max_tiles : std::min(expert_count, max_tiles);
    }

    const bool chain = input.size() >= 11;
    const bool direct = input.size() == 12;
    const bool histogram = pipelines_->histogram != nullptr;
    auto& e = metal::get_command_encoder(stream());
    auto tiles = array({capacity, 4}, int32, nullptr, {});
    auto bounds = array({expert_count + 1, 2}, uint32, nullptr, {});
    auto indirect = array({static_cast<int>(mpp_rows.size()), 3}, uint32, nullptr, {});
    auto padded = array({padded_rows, model_width}, float16, nullptr, {});
    for (auto* temp : {&tiles, &bounds, &indirect, &padded, &out}) {
      temp->set_data(allocator::malloc(temp->nbytes()));
    }

    std::vector<array> routing;
    constexpr int routes_per_block = 256;
    const int blocks = (routes + routes_per_block - 1) / routes_per_block;
    if (histogram) {
      routing.push_back(array({blocks, expert_count}, uint32, nullptr, {}));
      routing.push_back(array({routes}, uint32, nullptr, {}));
      routing.push_back(array({padded_rows}, uint32, nullptr, {}));
      for (auto& temp : routing) temp.set_data(allocator::malloc(temp.nbytes()));
      e.set_compute_pipeline_state(pipelines_->histogram);
      e.set_input_array(ids, 0);
      e.set_output_array(routing[0], 1);
      e.set_output_array(routing[1], 2);
      e.set_bytes(routes, 3);
      e.dispatch_threadgroups({static_cast<size_t>(blocks), 1, 1}, {routes_per_block, 1, 1});
    }
    e.set_compute_pipeline_state(pipelines_->plan);
    if (histogram) {
      e.set_output_array(routing[0], 0);
    } else {
      e.set_input_array(ids, 0);
    }
    e.set_output_array(tiles, 1);
    e.set_output_array(indirect, 2);
    e.set_output_array(bounds, 3);
    e.set_bytes(histogram ? blocks : routes, 4);
    e.set_bytes(offsets, 5);
    e.dispatch_threadgroups({1, 1, 1}, {expert_count, 1, 1});

    e.set_compute_pipeline_state(pipelines_->pad);
    e.set_input_array(x, 0);
    if (histogram) {
      e.set_input_array(ids, 1);
      e.set_input_array(routing[0], 2);
      e.set_input_array(routing[1], 3);
      e.set_input_array(bounds, 4);
      e.set_output_array(padded, 5);
      e.set_output_array(routing[2], 6);
      e.set_bytes(routes, 7);
    } else {
      e.set_input_array(bounds, 1);
      e.set_output_array(padded, 2);
      if (direct) e.set_input_array(input[11], 3);
    }
    e.dispatch_threadgroups({static_cast<size_t>(padded_rows), 1, 1}, {128, 1, 1});

    auto hidden = array({padded_rows, expert_width}, float16, nullptr, {});
    if (chain) hidden.set_data(allocator::malloc(hidden.nbytes()));
    {
      auto disjointOutputs = e.start_concurrent();
      for (size_t i = 0; i < mpp_rows.size(); ++i) {
        e.set_compute_pipeline_state(pipelines_->project[i]);
        e.set_input_array(input[2], 0);
        e.set_input_array(input[3], 1);
        e.set_input_array(padded, 2);
        e.set_output_array(chain ? hidden : out, 3);
        e.set_input_array(tiles, 4, offsets[i] * 4 * sizeof(uint32_t));
        e.set_input_array(input[4], 5);
        e.set_input_array(input[5], 6);
        e.set_input_array(input[6], 7);
        e.set_input_array(input[7], 8);
        // Track the argument buffer as an input in MLX's hazard ledger.
        e.set_input_array(indirect, 9);
        e.dispatch_threadgroups_indirect(
            static_cast<const MTL::Buffer*>(indirect.buffer().ptr()),
            i * 3 * sizeof(uint32_t), {mpp_rows[i] <= 32 ? 64u : 128u, 1, 1});
      }
    }
    if (chain) {
      auto disjointOutputs = e.start_concurrent();
      for (size_t i = 0; i < mpp_rows.size(); ++i) {
        e.set_compute_pipeline_state(pipelines_->down[i]);
        e.set_input_array(input[8], 0);
        e.set_input_array(input[9], 1);
        e.set_input_array(input[10], 2);
        e.set_input_array(hidden, 3);
        e.set_output_array(out, 4);
        e.set_input_array(tiles, 5, offsets[i] * 4 * sizeof(uint32_t));
        if (histogram) {
          e.set_input_array(routing[2], 6);
        } else if (direct) {
          e.set_input_array(input[11], 6);
        }
        e.set_input_array(indirect, 9);
        e.dispatch_threadgroups_indirect(
            static_cast<const MTL::Buffer*>(indirect.buffer().ptr()),
            i * 3 * sizeof(uint32_t), {mpp_rows[i] <= 32 ? 64u : 128u, 1, 1});
      }
      e.add_temporary(std::move(hidden));
    }
    e.add_temporaries({std::move(tiles), std::move(bounds), std::move(indirect), std::move(padded)});
    if (histogram) e.add_temporaries(std::move(routing));
  }

 private:
  const InklingMPPPipelines* pipelines_;
};
}  // namespace

int vmlx_inkling_mpp_gate_up(
    mlx_array* result, mlx_array x, mlx_array ids,
    mlx_array gate_weight, mlx_array up_weight, mlx_array gate_scales, mlx_array up_scales,
    mlx_array gate_outer, mlx_array up_outer, mlx_array down_weight, mlx_array down_scales,
    mlx_array down_outer, mlx_array route_order, bool nvfp4, bool chain, mlx_stream stream) {
#if TARGET_OS_OSX
  if (__builtin_available(macOS 26.2, *)) {
    using namespace mlx::core;
    const auto s = mlx_stream_get_(stream);
    if (s.device != Device::gpu) return 1;
    const int routes = mlx_array_get_(ids).size();
    const auto& order = mlx_array_get_(route_order);
    const bool direct = chain && order.size() == routes && order.dtype() == uint32;
    // Unsorted routing takes the original token rows, one for each eight routes.
    const bool histogram = chain && !direct &&
        mlx_array_get_(x).size() * 8 == static_cast<size_t>(routes) * model_width;
    const auto* pipelines = inkling_mpp_pipelines(nvfp4, chain, direct, histogram);
    if (!pipelines) return 1;
    if (histogram) {
      static const bool reportedHistogram = [] {
        std::fprintf(stderr, "[Inkling] grouped MPP route histogram active\n");
        return true;
      }();
      (void)reportedHistogram;
    }
    if (direct) {
      static const bool reportedDirect = [] {
        std::fprintf(stderr, "[Inkling] grouped MPP direct route packing active\n");
        return true;
      }();
      (void)reportedDirect;
    }
    if (chain) {
      static const bool reportedChain = [] {
        std::fprintf(stderr, "[Inkling] grouped MPP gate/up plus down active\n");
        return true;
      }();
      (void)reportedChain;
    }
    const auto report = [](const char* codec) {
      std::fprintf(stderr, "[Inkling] grouped MPP %s active\n", codec);
      return true;
    };
    if (nvfp4) {
      static const bool reported = report("NVFP4");
      (void)reported;
    } else {
      static const bool reported = report("MXFP8");
      (void)reported;
    }
    std::vector<array> inputs;
    const auto append = [&](const array& input) {
      // Loaded packed banks already have the layout required by the shader.
      if (input.status() == array::Status::available && input.flags().row_contiguous) {
        inputs.push_back(input);
      } else {
        inputs.push_back(contiguous(input, false, s));
      }
    };
    for (auto a : {x, ids, gate_weight, up_weight, gate_scales, up_scales, gate_outer, up_outer}) {
      append(mlx_array_get_(a));
    }
    if (chain) {
      for (auto a : {down_weight, down_scales, down_outer}) append(mlx_array_get_(a));
    }
    if (direct) append(order);
    mlx_array_set_(*result, array(
        {routes, 1, chain ? model_width : expert_width}, bfloat16,
        std::make_shared<InklingMPPGateUp>(s, pipelines), std::move(inputs)));
    return 0;
  }
#endif
  return 1;
}

#else
void* vmlx_inkling_paged_prefill_pipeline(bool, bool) {
  return nullptr;
}

int vmlx_inkling_paged_vector_merge(
    mlx_array*, mlx_array, mlx_array, mlx_array, mlx_stream) {
  mlx_error("Inkling paged vector reduction requires Metal");
  return 1;
}

int vmlx_inkling_relative_band_attention(
    mlx_array*, mlx_array, mlx_array, mlx_array, float, mlx_array, int,
    mlx_stream) {
  mlx_error("Inkling relative-band attention requires Metal");
  return 1;
}

int vmlx_inkling_mpp_gate_up(
    mlx_array*, mlx_array, mlx_array, mlx_array, mlx_array, mlx_array, mlx_array,
    mlx_array, mlx_array, mlx_array, mlx_array, mlx_array, mlx_array, bool, bool, mlx_stream) {
  return 1;
}
#endif
