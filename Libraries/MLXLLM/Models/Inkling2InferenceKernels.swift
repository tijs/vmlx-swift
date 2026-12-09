// Copyright © 2026. Apache-2.0.
// Adapted from the pinned MLX-VLM inkling2/kernels.py; see INKLING2_SOURCE.md.
import Foundation
import MLX
import MLXFast
import MLXNN

/// Small stateless inference kernels. Visit-local state remains owned by the
/// caller; none of these kernels retains or mutates a cache object.
enum Inkling2InferenceKernels {
    static let fusedPrefillControllerEnabled =
        ProcessInfo.processInfo.environment["VMLX_INKLING_FUSED_PREFILL_CONTROLLER"] == "1"

    private static let controllerInputNormalization = MLXFast.metalKernel(
        name: "vmlx_inkling2_controller_input_norm",
        inputNames: ["hidden", "message", "epsilon"], outputNames: ["output"],
        source: """
            const uint job = threadgroup_position_in_grid.x;
            const uint row = job / 2;
            const uint side = job % 2;
            const uint column = thread_position_in_threadgroup.x * 4;
            device const float* source = side == 0 ? hidden + row * hidden_strides[1]
                                                  : message + row * message_strides[1];
            float sums[4];
            float sum = 0.0f;
            for (uint i = 0; i < 4; ++i) {
                sums[i] = source[column+i];
                sum += sums[i] * sums[i];
            }
            threadgroup float groupSums[32];
            threadgroup float inverse[1];
            if (simdgroup_index_in_threadgroup == 0) {
                groupSums[thread_index_in_simdgroup] = 0.0f;
            }
            const float simd = simd_sum(sum);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (thread_index_in_simdgroup == 0) {
                groupSums[simdgroup_index_in_threadgroup] = simd;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (simdgroup_index_in_threadgroup == 0) {
                const float total = simd_sum(groupSums[thread_index_in_simdgroup]);
                if (thread_index_in_simdgroup == 0) {
                    inverse[0] = precise::rsqrt(total / 2304.0f + epsilon);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint i = 0; i < 4; ++i) {
                output[job * 2304 + column + i] = bfloat(sums[i] * inverse[0]);
            }
            """, ensureRowContiguous: false)

    private static let controllerOutputNormalization = MLXFast.metalKernel(
        name: "vmlx_inkling2_controller_output_norm",
        inputNames: ["hidden", "message", "gates", "weight", "epsilon"], outputNames: ["output"],
        source: """
            const uint row = threadgroup_position_in_grid.x;
            const uint column = thread_position_in_threadgroup.x * 4;
            float sums[4];
            float sum = 0.0f;
            for (uint i = 0; i < 4; ++i) {
                const uint col = column + i;
                const float f = precise::tanh(gates[row * 4608 + col]);
                const float m = precise::tanh(gates[row * 4608 + 2304 + col]);
                {
                    #pragma clang fp contract(off)
                    const float forget = (1.0f - f) * hidden[row * hidden_strides[1] + col];
                    const float gain = m * message[row * message_strides[1] + col];
                    sums[i] = forget + gain;
                }
                sum += sums[i] * sums[i];
            }
            threadgroup float groupSums[32];
            threadgroup float inverse[1];
            if (simdgroup_index_in_threadgroup == 0) {
                groupSums[thread_index_in_simdgroup] = 0.0f;
            }
            const float simd = simd_sum(sum);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (thread_index_in_simdgroup == 0) {
                groupSums[simdgroup_index_in_threadgroup] = simd;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (simdgroup_index_in_threadgroup == 0) {
                const float total = simd_sum(groupSums[thread_index_in_simdgroup]);
                if (thread_index_in_simdgroup == 0) {
                    inverse[0] = precise::rsqrt(total / 2304.0f + epsilon);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint i = 0; i < 4; ++i) {
                const uint col = column + i;
                output[row * 2304 + col] = bfloat(weight[col] * (sums[i] * inverse[0]));
            }
            """, ensureRowContiguous: false)

    static func normalizeControllerInput(
        _ hidden: MLXArray, _ message: MLXArray, epsilon: Float
    ) -> MLXArray {
        let rows = hidden.dim(1), threads = 576
        return controllerInputNormalization(
            [hidden, message, MLXArray(epsilon)],
            grid: (threads * rows * 2, 1, 1), threadGroup: (threads, 1, 1),
            outputShapes: [[1, rows, 4608]], outputDTypes: [.bfloat16])[0]
    }

    static func normalizeControllerOutput(
        _ hidden: MLXArray, _ message: MLXArray, gates: MLXArray, weight: MLXArray, epsilon: Float
    ) -> MLXArray {
        let threads = 576
        return controllerOutputNormalization(
            [hidden, message, gates, weight.asType(.float32), MLXArray(epsilon)],
            grid: (threads * hidden.dim(1), 1, 1), threadGroup: (threads, 1, 1),
            outputShapes: [hidden.shape], outputDTypes: [.bfloat16])[0]
    }

    static let fusedPrefillRouterEnabled =
        ProcessInfo.processInfo.environment["VMLX_INKLING_FUSED_PREFILL_ROUTER"] == "1"

    private static let fusedPrefillRouterKernel = MLXFast.metalKernel(
        name: "vmlx_inkling2_prefill_router",
        inputNames: ["logits", "bias", "scale"], outputNames: ["selected", "weights"],
        source: """
            const uint lane = thread_index_in_simdgroup;
            const uint row = threadgroup_position_in_grid.x * 4 + simdgroup_index_in_threadgroup;
            if (row >= logits_shape[0]) return;

            float4 probability, corrected;
            const uint4 indices = lane + uint4(0, 32, 64, 96);
            for (uint i = 0; i < 4; ++i) {
                const float input = logits[row * 128 + indices[i]];
                const float low = 1.0f / (1.0f + precise::exp(abs(input)));
                probability[i] = input < 0.0f ? low : 1.0f - low;
                corrected[i] = probability[i] + bias[indices[i]];
            }

            uint picked = 0;
            float pickedWeight = 0.0f;
            for (uint rank = 0; rank < 8; ++rank) {
                const float best = simd_max(max(max(corrected.x, corrected.y), max(corrected.z, corrected.w)));
                const uint4 tied = select(uint4(128u), indices, corrected == best);
                const uint expert = simd_min(min(min(tied.x, tied.y), min(tied.z, tied.w)));
                const float score = simd_shuffle(probability[(expert >> 5) & 3], ushort(expert & 31u));
                if (lane == rank) {
                    picked = expert;
                    pickedWeight = score;
                }
                corrected = select(corrected, float4(-INFINITY), indices == expert);
            }
            const float total = (simd_sum(pickedWeight) + 1e-20f);
            if (lane < 8) {
                selected[row * 8 + lane] = picked;
                weights[row * 8 + lane] = (pickedWeight / total) * scale;
            }
            """)

    static let fusedDecodeRouterEnabled =
        ProcessInfo.processInfo.environment["VMLX_INKLING_FUSED_DECODE_ROUTER"] == "1"

    static let mixedDecodeRouterEnabled =
        ProcessInfo.processInfo.environment["VMLX_INKLING_MIXED_DECODE_ROUTER"] == "1"

    private static let mixedDecodeRouterKernel = MLXFast.metalKernel(
        name: "vmlx_inkling2_decode_router_scores",
        inputNames: ["x", "wgt"], outputNames: ["logits"],
        source: """
            constexpr uint Rows = 8;
            constexpr uint Values = 4;
            const uint lane = thread_index_in_simdgroup;
            const uint row = threadgroup_position_in_grid.x * Rows + simdgroup_index_in_threadgroup;
            constexpr uint channels = 2304;
            const device bfloat *w = wgt + row * channels;
            float partial[Values] = {};
            for (uint col = lane * Values; col < channels; col += 32 * Values) {
                for (uint i = 0; i < Values; ++i) {
                    partial[i] += float(w[col + i]) * float(x[col + i]);
                }
            }
            float total = 0;
            for (uint i = 0; i < Values; ++i) total += partial[i];
            total = simd_sum(total);
            if (lane == 0) logits[row] = total;
            """)

    private static func mixedDecodeRouterScores(_ input: MLXArray, _ weight: MLXArray) -> MLXArray? {
        guard mixedDecodeRouterEnabled, input.shape == [1, 1, 2304], input.dtype == .bfloat16,
              weight.shape == [128, 2304], weight.dtype == .bfloat16
        else { return nil }

        return mixedDecodeRouterKernel(
            [input, weight], grid: (128 * 32, 1, 1), threadGroup: (256, 1, 1),
            outputShapes: [[1, 128]], outputDTypes: [.float32])[0]
    }

    static func fusedRoute(
        _ input: MLXArray, weight: MLXArray, storedWeight: MLXArray,
        bias: MLXArray, scale: MLXArray, topK: Int
    ) -> (indices: MLXArray, weights: MLXArray)? {
        guard (fusedPrefillRouterEnabled || fusedDecodeRouterEnabled), input.ndim == 3,
              input.dim(0) == 1, input.dim(2) == 2304, topK == 8,
              weight.shape == [128, 2304], bias.shape == [128],
              Device.defaultDevice().deviceType == .gpu
        else { return nil }

        let rows = input.dim(1)
        guard rows == 1 ? fusedDecodeRouterEnabled
            : fusedPrefillRouterEnabled && [512, 768].contains(rows) else { return nil }
        let logits = mixedDecodeRouterScores(input, storedWeight)
            ?? matmul(input.asType(.float32), weight.asType(.float32).T).reshaped(rows, 128)
        let shape = [1, rows, 8]
        let result = fusedPrefillRouterKernel(
            [logits, bias.asType(.float32), scale],
            grid: (128 * ((rows + 3) / 4), 1, 1), threadGroup: (128, 1, 1),
            outputShapes: [shape, shape], outputDTypes: [.uint32, .float32])
        return (result[0], result[1])
    }

    static let sortedExpertPrefillEnabled =
        ProcessInfo.processInfo.environment["VMLX_INKLING_SORT_EXPERT_PREFILL"] == "1"

    static let fusedShortConvolutionEnabled =
        ProcessInfo.processInfo.environment["VMLX_INKLING_FUSED_SHORT_CONV"] == "1"

    static let fusedConvolutionResidualEnabled =
        ProcessInfo.processInfo.environment["VMLX_INKLING_FUSED_CONV_RESIDUAL"] == "1"

    static let fusedMaskEnabled =
        ProcessInfo.processInfo.environment["VMLX_INKLING_FUSED_MASK"] == "1"

    private static let groupedMPPPrefill =
        ProcessInfo.processInfo.environment["VMLX_INKLING_MPP_PREFILL_EXPERTS"]

    static var histogramGroupedPrefillEnabled: Bool { groupedMPPPrefill == "chain-hist" }
    static var directGroupedPrefillEnabled: Bool {
        groupedMPPPrefill == "chain-direct" || histogramGroupedPrefillEnabled
    }

    static func groupedPrefillActivation(
        _ input: MLXArray, indices: MLXArray, gate: InklingExpertProjection,
        up: InklingExpertProjection, gateCap: Float, upCap: Float,
        down: InklingExpertProjection? = nil, routeOrder: MLXArray? = nil,
        originalRouteOrder: Bool = false
    ) -> MLXArray? {
        guard let mode = gate.quant?.mode, up.quant?.mode == mode,
              (down != nil && (groupedMPPPrefill == "chain"
                  || (directGroupedPrefillEnabled && originalRouteOrder)))
                  || (down == nil && (groupedMPPPrefill == "both" || (groupedMPPPrefill == "mx8" && mode == "mxfp8"))),
              gateCap == 4, upCap == 25,
              Device.defaultDevice().deviceType == .gpu,
              indices.ndim == 1, indices.dtype == .uint32,
              (down == nil ? 4096...8192 : 4096...16384).contains(indices.size),
              input.dtype == .bfloat16, input.dim(-1) == 2304,
              input.size * (originalRouteOrder ? 8 : 1) == indices.size * 2304,
              mode == "nvfp4" || mode == "mxfp8",
              let gateScales = gate.scales, let upScales = up.scales,
              gateScales.dtype == .uint8, upScales.dtype == .uint8,
              gate.biases == nil, up.biases == nil
        else { return nil }

        if let routeOrder {
            guard routeOrder.shape == indices.shape, routeOrder.dtype == .uint32 else { return nil }
        }
        let nvfp4 = mode == "nvfp4"
        let groupSize = nvfp4 ? 16 : 32
        let bits = nvfp4 ? 4 : 8
        guard gate.quant?.groupSize == groupSize, up.quant?.groupSize == groupSize,
              gate.quant?.bits == bits, up.quant?.bits == bits,
              gate.weight.dtype == .uint32, up.weight.dtype == .uint32,
              gate.weight.shape == [128, 1152, 2304 * bits / 32], up.weight.shape == gate.weight.shape,
              gateScales.shape == [128, 1152, 2304 / groupSize], upScales.shape == gateScales.shape
        else { return nil }
        if nvfp4 {
            guard gate.outer?.shape == [128], up.outer?.shape == [128],
                  gate.outer?.dtype == .float32, up.outer?.dtype == .float32
            else { return nil }
        } else {
            guard gate.outer == nil, up.outer == nil else { return nil }
        }
        if let down {
            guard down.quant?.mode == mode, down.quant?.groupSize == groupSize, down.quant?.bits == bits,
                  down.weight.dtype == .uint32, down.weight.shape == [128, 2304, 1152 * bits / 32],
                  down.scales?.dtype == .uint8, down.scales?.shape == [128, 2304, 1152 / groupSize],
                  down.biases == nil
            else { return nil }
            if nvfp4 {
                guard down.outer?.shape == [128], down.outer?.dtype == .float32 else { return nil }
            } else {
                guard down.outer == nil else { return nil }
            }
        }
        return MLXFast.inklingGroupedGateUp(
            input: input, indices: indices, gate: gate.weight, up: up.weight,
            gateScales: gateScales, upScales: upScales,
            gateOuter: gate.outer, upOuter: up.outer, nvfp4: nvfp4,
            down: down?.weight, downScales: down?.scales, downOuter: down?.outer, routeOrder: routeOrder)
    }

    static let pairedExpertDecodeEnabled =
        ProcessInfo.processInfo.environment["VMLX_INKLING_PAIRED_EXPERT"] == "1"

    private static let expertGateUp = MLXFast.metalKernel(
        name: "vmlx_inkling2_nvfp4_gate_up", inputNames: [
            "x", "ids", "gw", "gs", "go", "uw", "us", "uo"
        ], outputNames: ["gateOut", "upOut"],
        source: """
            // Four output rows share each input load across the two projections.
            uint lane = thread_position_in_grid.x % 32;
            uint firstRow = (thread_position_in_grid.x / 32) * 4;
            uint route = thread_position_in_grid.y;
            uint expert = ids[route];
            float g[4] = {}, u[4] = {};
            for (uint k = lane * 8; k < K; k += 256) {
                float v[8];
                for (uint j = 0; j < 8; ++j) v[j] = float(x[k+j]);
                for (uint row = 0; row < 4; ++row) {
                    uint base = expert * N + firstRow + row;
                    uint gp = gw[base * (K/8) + k/8], up = uw[base * (K/8) + k/8];
                    // NVFP4 stores E4M3 block scales and E2M1 weight nibbles.
                    float gScale = float(as_type<half>(ushort(uint(gs[base * (K/16) + k/16]) << 7))) * 256.f;
                    float uScale = float(as_type<half>(ushort(uint(us[base * (K/16) + k/16]) << 7))) * 256.f;
                    float gd = 0, ud = 0;
                    for (uint halfword = 0; halfword < 2; ++halfword) {
                        float ga = 0, ua = 0;
                        for (uint j = 0; j < 4; ++j) {
                            float gv = float(as_type<half>(ushort((gp & 7) << 9))) * 16384.f;
                            float uv = float(as_type<half>(ushort((up & 7) << 9))) * 16384.f;
                            ga += v[halfword*4+j] * ((gp & 8) ? -gv : gv);
                            ua += v[halfword*4+j] * ((up & 8) ? -uv : uv);
                            gp >>= 4; up >>= 4;
                        }
                        gd += ga; ud += ua;
                    }
                    // Round each scaled block before adding it, as in the native kernel.
                    {
                        #pragma clang fp contract(off)
                        g[row] += gd * gScale;
                        u[row] += ud * uScale;
                    }
                }
            }
            for (uint row = 0; row < 4; ++row) {
                float gv = simd_sum(g[row]), uv = simd_sum(u[row]);
                if (lane == 0) {
                    // The native outer scale is applied before the BF16 store.
                    gv = float(T(gv * ((go[expert] * 2688.f) / 2688.f)));
                    uv = float(T(uv * ((uo[expert] * 2688.f) / 2688.f)));
                    gateOut[route*N + firstRow + row] = T(gv);
                    upOut[route*N + firstRow + row] = T(uv);
                }
            }
            """)

    /// Single-token Inkling NVFP4 projections. Leave activation and routing to
    /// their existing operators so their rounding rules stay identical.
    static func pairedExpertProjections(
        _ input: MLXArray, indices: MLXArray, gate: InklingExpertProjection, up: InklingExpertProjection
    ) -> (MLXArray, MLXArray)? {
        let rows = 1152, width = 2304, experts = 128, routes = 8
        guard Device.defaultDevice().deviceType == .gpu,
              input.shape == [1, 1, width], input.dtype == .bfloat16,
              indices.shape == [1, 1, routes], indices.dtype == .uint32,
              gate.quant?.mode == "nvfp4", up.quant?.mode == "nvfp4",
              gate.quant?.groupSize == 16, up.quant?.groupSize == 16,
              let gs = gate.scales, let us = up.scales, let go = gate.outer, let uo = up.outer,
              gate.weight.shape == [experts, rows, width / 8], up.weight.shape == gate.weight.shape,
              gate.weight.dtype == .uint32, up.weight.dtype == .uint32,
              gs.shape == [experts, rows, width / 16], us.shape == gs.shape,
              gs.dtype == .uint8, us.dtype == .uint8,
              go.shape == [experts], uo.shape == go.shape, go.dtype == .float32, uo.dtype == .float32
        else { return nil }
        let shape = [1, 1, routes, 1, rows]
        let projections = expertGateUp(
            [input, indices, gate.weight, gs, go, up.weight, us, uo],
            template: [("K", width), ("N", rows), ("T", input.dtype)],
            grid: (rows * 8, routes, 1), threadGroup: (256, 1, 1),
            outputShapes: [shape, shape], outputDTypes: [input.dtype, input.dtype])
        return (projections[0], projections[1])
    }

    static let fusedPrefillExpertTailEnabled =
        ProcessInfo.processInfo.environment["VMLX_INKLING_FUSED_PREFILL_EXPERT_TAIL"] == "1"

    private static let prefillExpertTailKernel = MLXFast.metalKernel(
        name: "vmlx_inkling2_prefill_expert_tail",
        inputNames: ["state", "weight", "experts", "probabilities", "residual", "divisor"],
        outputNames: ["output", "next_state"],
        source: """
            #pragma clang fp contract(off)
            const uint col = threadgroup_position_in_grid.x * 128 + thread_index_in_threadgroup;
            const int first = threadgroup_position_in_grid.y * Rows;
            const int count = experts_shape[1];
            if (col >= experts_shape[3] || first >= count) return;
            float history[3];
            for (int tap = 0; tap < 3; ++tap) {
                const int row = first + tap - 3;
                history[tap] = row < 0
                    ? state[(row + 3) * state_strides[1] + col * state_strides[2]]
                    : route_sum(experts, probabilities, row, col, experts_strides, probabilities_strides);
            }
            float taps[4];
            for (int tap = 0; tap < 4; ++tap) {
                taps[tap] = weight[col * weight_strides[0] + tap * weight_strides[1]];
            }
            constexpr uint channels = 2304;
            for (int t = first; t < min(first + Rows, count); ++t) {
                const float current = route_sum(experts, probabilities, t, col, experts_strides, probabilities_strides);
                float conv = 0.0f;
                conv += history[0] * taps[0];
                conv += history[1] * taps[1];
                conv += history[2] * taps[2];
                conv += current * taps[3];
                const float projected = float(bfloat((conv + current) / divisor));
                output[t * channels + col] = bfloat(residual[t * residual_strides[1] + col * residual_strides[2]] + projected);
                if (t >= count - 3) next_state[(t - count + 3) * channels + col] = current;
                history[0] = history[1];
                history[1] = history[2];
                history[2] = current;
            }
            """,
        header: """
            inline float route_sum(device const bfloat* experts, device const float* probabilities, int row, uint col,
            const constant long* es, const constant long* ps) {
            #pragma clang fp contract(off)
            float sum = 0.0f;
            for (uint route = 0; route < 8; ++route) {
                const float contribution = float(experts[row * es[1] + route * es[2] + col * es[3]])
                    * probabilities[row * ps[1] + route * ps[2]];
                sum += contribution;
            }
            return float(bfloat(sum));
            }
            """, ensureRowContiguous: false)

    static func prefillExpertTail(
        _ experts: MLXArray, scores: MLXArray, history: MLXArray, weight: MLXArray, residual: MLXArray
    ) -> [MLXArray]? {
        let rows = residual.dim(1), width = 2304
        guard [512, 768].contains(rows),
              experts.dtype == .bfloat16, experts.shape == [1, rows, 8, width],
              scores.dtype == .float32, scores.shape == [1, rows, 8],
              history.dtype == .float32, history.shape == [1, 3, width],
              weight.shape == [width, 4, 1],
              residual.dtype == .float32, residual.shape == [1, rows, width]
        else { return nil }

        let tile = rows == 512 ? 32 : 16
        return prefillExpertTailKernel(
            [history, weight.asType(.float32), experts, scores, residual, MLXArray(sqrt(Float(5)))],
            template: [("Rows", tile)],
            grid: (width, (rows + tile - 1) / tile, 1), threadGroup: (128, 1, 1),
            outputShapes: [[1, rows, width], [1, 3, width]], outputDTypes: [.bfloat16, .float32])
    }

    static let fusedExpertTailEnabled =
        ProcessInfo.processInfo.environment["VMLX_INKLING_FUSED_EXPERT_TAIL"] == "1"

    private static let expertTailKernel = MLXFast.metalKernel(
        name: "vmlx_inkling2_expert_tail",
        inputNames: ["experts", "scores", "state", "weight", "residual", "divisor"],
        outputNames: ["out", "nextState"],
        source: """
            uint c = thread_position_in_grid.x;
            uint channels = experts_shape[3];
            if (c >= channels) return;
            float mixed = 0;
            for (int k = 0; k < experts_shape[2]; ++k) {
                volatile float weighted = float(experts[k * experts_strides[2] + c * experts_strides[3]])
                         * float(scores[k * scores_strides[2]]);
                mixed += weighted;
            }
            mixed = float(T(mixed));
            float value = 0;
            for (int tap = 0; tap < 3; ++tap) {
                float old = state[tap * state_strides[1] + c * state_strides[2]];
                volatile float product = old * float(weight[c * weight_strides[0] + tap * weight_strides[1]]);
                value += product;
                if (tap > 0) nextState[(tap - 1) * channels + c] = old;
            }
            nextState[2 * channels + c] = mixed;
            volatile float last = mixed * float(weight[c * weight_strides[0] + 3 * weight_strides[1]]);
            value += last;
            float conv = float(T((value + mixed) / divisor));
            out[c] = T(residual[c * residual_strides[2]] + conv);
            """,
        ensureRowContiguous: false)

    static func expertTail(_ experts: MLXArray, scores: MLXArray, state: MLXArray,
                           weight: MLXArray, residual: MLXArray) -> [MLXArray] {
        expertTailKernel(
            [experts, scores, state, weight, residual, MLXArray(sqrt(Float(5)))],
            template: [("T", experts.dtype)],
            grid: (residual.size, 1, 1), threadGroup: (128, 1, 1),
            outputShapes: [residual.shape, state.shape], outputDTypes: [experts.dtype, .float32])
    }

    static let fusedExpertDownEnabled =
        ProcessInfo.processInfo.environment["VMLX_INKLING_FUSED_EXPERT_DOWN"] == "1"

    private static let expertDownTailKernel = {
        FileHandle.standardError.write(Data("[inkling-trial] fused NVFP4 down tail active\n".utf8))
        return MLXFast.metalKernel(
        name: "vmlx_inkling2_nvfp4_expert_down_tail",
        inputNames: [
            "activation", "routes", "down_weight", "down_scales", "down_outer",
            "state", "weight", "probabilities", "residual", "divisor",
        ],
        outputNames: ["output", "next_state"],
        source: """
            constexpr uint channels = 2304;
            constexpr uint hidden = 1152;
            constexpr uint rows = 4;
            const uint lane = thread_index_in_simdgroup;
            const uint route = simdgroup_index_in_threadgroup;
            const uint firstRow = threadgroup_position_in_grid.x * rows;
            const uint expert = routes[route];
            // The Metal wrapper guarantees row-contiguous activation and routing inputs.
            const device bfloat* a = activation + route * hidden;
            threadgroup bfloat down[8][rows];
            float sum[rows] = {};
            for (uint k = lane * 8; k < hidden; k += 256) {
                float value[8];
                for (uint i = 0; i < 8; ++i) value[i] = float(a[k + i]);
                for (uint row = 0; row < rows; ++row) {
                    const uint weightRow = expert * channels + firstRow + row;
                    uint packed = down_weight[weightRow * (hidden / 8) + k / 8];
                    const uint code = down_scales[weightRow * (hidden / 16) + k / 16];
                    const float scale = float(as_type<half>(ushort(code << 7))) * 256.f;
                    float dot = 0.f;
                    for (uint word = 0; word < 2; ++word) {
                        float partial = 0.f;
                        for (uint j = 0; j < 4; ++j) {
                            const float n = float(as_type<half>(ushort((packed & 7) << 9))) * 16384.f;
                            partial += value[word * 4 + j] * ((packed & 8) ? -n : n);
                            packed >>= 4;
                        }
                        dot += partial;
                    }
                    {
                        #pragma clang fp contract(off)
                        sum[row] += dot * scale;
                    }
                }
            }

            const float outerScale = (down_outer[expert] * 2688.f) / 2688.f;
            for (uint i = 0; i < rows; ++i) {
                const float total = simd_sum(sum[i]);
                if (lane == 0) down[route][i] = bfloat(total * outerScale);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (route != 0 || lane >= rows) return;
            const uint column = firstRow + lane;
            float combined = 0.f;
            {
                #pragma clang fp contract(off)
                for (uint i = 0; i < 8; ++i) {
                    combined += float(down[i][lane]) * probabilities[i];
                }
            }
            const float x = float(bfloat(combined));
            float result = 0.f;
            {
                #pragma clang fp contract(off)
                const uint weightRow = column * weight_strides[0];
                for (uint tap = 0; tap < 3; ++tap) {
                    const float previous = state[tap * channels + column];
                    result += previous * weight[weightRow + tap * weight_strides[1]];
                    if (tap > 0) next_state[(tap - 1) * channels + column] = previous;
                }
                result += x * weight[weightRow + 3 * weight_strides[1]];
            }
            next_state[2 * channels + column] = x;
            output[column] = bfloat(float(residual[column]) + float(bfloat((result + x) / divisor)));
            """)
    }()

    /// Fuse the singleton NVFP4 down projection with its weighted tail while
    /// retaining the BF16 stores at the projection and mixture boundaries.
    static func expertDownTail(
        _ activation: MLXArray, indices: MLXArray, scores: MLXArray,
        down: InklingExpertProjection, state: MLXArray, weight: MLXArray, residual: MLXArray
    ) -> [MLXArray]? {
        let width = 2304, hidden = 1152, experts = 128, routes = 8
        guard activation.shape == [1, 1, routes, 1, hidden], activation.dtype == .bfloat16,
              indices.shape == [1, 1, routes], indices.dtype == .uint32,
              scores.shape == indices.shape, scores.dtype == .float32,
              down.quant?.mode == "nvfp4", down.quant?.groupSize == 16,
              down.weight.shape == [experts, width, hidden / 8], down.weight.dtype == .uint32,
              let scales = down.scales, scales.shape == [experts, width, hidden / 16], scales.dtype == .uint8,
              let outer = down.outer, outer.shape == [experts], outer.dtype == .float32,
              state.shape == [1, 3, width], state.dtype == .float32,
              weight.shape == [width, 4, 1],
              residual.shape == [1, 1, width], residual.dtype == .float32
        else { return nil }

        return expertDownTailKernel(
            [activation, indices, down.weight, scales, outer, state, weight, scores, residual,
             MLXArray(sqrt(Float(5)))],
            grid: (256 * (width / 4), 1, 1), threadGroup: (256, 1, 1),
            outputShapes: [residual.shape, state.shape], outputDTypes: [.bfloat16, .float32])
    }

    static let fusedL2ClipEnabled =
        ProcessInfo.processInfo.environment["VMLX_INKLING_FUSED_L2_CLIP"] == "1"

    private static let l2ClipKernel = MLXFast.metalKernel(
        name: "vmlx_inkling2_fused_l2_clip",
        inputNames: ["activation", "scale", "threshold"], outputNames: ["output"],
        source: """
            // Match the compiled clip's separate FP32 multiply and reduction.
            #pragma clang fp contract(off)
            const uint lane = thread_index_in_simdgroup;
            const uint row = thread_position_in_grid.x / 32;
            const uint rows = activation_shape[0] * activation_shape[1];
            if (row >= rows) return;
            const uint head = row % activation_shape[1];
            const uint xoff = row * D;
            const uint soff = head * D;
            float total = 0.f;
            float values[4] = {};
            if constexpr (D == 128) {
                for (uint j = 0; j < 4; ++j) {
                    const uint i = lane * 4 + j;
                    values[j] = float(activation[xoff + i]);
                    if (HasScale) values[j] *= float(scale[soff + i]);
                    total += values[j] * values[j];
                }
                total = simd_sum(total);
            } else {
                if (lane == 0) {
                    for (uint i = 0; i < D; ++i) {
                        float value = float(activation[xoff + i]);
                        if (HasScale) value *= float(scale[soff + i]);
                        total += value * value;
                    }
                }
                total = simd_broadcast(total, 0);
            }
            const float coefficient = threshold / (metal::precise::sqrt(total) + 1e-6f);
            const float limit = (metal::isnan(coefficient) || coefficient < 1.f) ? coefficient : 1.f;
            if constexpr (D == 128) {
                for (uint j = 0; j < 4; ++j) {
                    output[xoff + lane * 4 + j] = bfloat(values[j] * limit);
                }
            } else if (lane < D) {
                float value = float(activation[xoff + lane]);
                if (HasScale) value *= float(scale[soff + lane]);
                output[xoff + lane] = bfloat(value * limit);
            }
            """)

    static func fusedL2Clip(_ x: MLXArray, threshold: Float, scale: MLXArray?) -> MLXArray? {
        guard Device.defaultDevice().deviceType == .gpu, x.dtype == .bfloat16,
            x.ndim == 4, x.dim(0) == 1, x.dim(1) > 0 else { return nil }
        let rows = x.dim(1), heads = x.dim(2), dimension = x.dim(3)
        guard (dimension == 128 && (heads == 8 || heads == 24))
            || (dimension == 16 && heads == 24 && rows <= 128) else { return nil }
        if let scale, scale.shape != [heads, dimension] { return nil }

        let activation = x.reshaped([rows, heads, dimension])
        // Each threadgroup handles four 32-lane reductions.
        let groups = (rows * heads + 3) / 4
        return l2ClipKernel(
            [activation, scale ?? activation, MLXArray(threshold)],
            template: [("D", dimension), ("HasScale", scale == nil ? 0 : 1)],
            grid: (groups * 128, 1, 1), threadGroup: (128, 1, 1),
            outputShapes: [x.shape], outputDTypes: [.bfloat16])[0]
    }

    static let fusedKVConvolutionEnabled =
        ProcessInfo.processInfo.environment["VMLX_INKLING_FUSED_KV_CONV"] == "1"

    private static let dynamicKVConvolutionKernel = MLXFast.metalKernel(
        name: "vmlx_inkling2_dynamic_kv_convolution",
        inputNames: ["x", "old", "taps", "projected"], outputNames: ["out", "next"],
        source: """
            uint i = thread_position_in_grid.x;
            uint c = i % C, t = (i / C) % N, b = i / (C * N);
            uint head = c / (C / HEADS);
            float sum = 0;
            for (int lag = 0; lag < 4; ++lag) {
                int time = int(t) - lag;
                float value = time < 0 ? old[(b * 3 + uint(3 + time)) * C + c]
                                       : float(x[(b * N + uint(time)) * C + c]);
                float weight = float(taps[lag * C + c]) + float(projected[((b * N + t) * HEADS + head) * 4 + lag]);
                volatile float product = value * weight;
                sum += product;
            }
            out[i] = T(metal::precise::divide(sum + float(x[i]), 3.0f));
            if (t == 0) {
                for (int j = 0; j < 3; ++j) {
                    int time = N - 3 + j;
                    next[(b * 3 + j) * C + c] = time < 0 ? old[(b * 3 + uint(3 + time)) * C + c]
                                                         : float(x[(b * N + uint(time)) * C + c]);
                }
            }
            """)

    static func dynamicKVConvolution(
        _ x: MLXArray, old: MLXArray, taps: MLXArray, projected: MLXArray, heads: Int
    ) -> [MLXArray]? {
        guard Device.defaultDevice().deviceType == .gpu, x.ndim == 3, x.dtype == .bfloat16,
            projected.dtype == .bfloat16, old.dtype == .float32, heads > 0 else { return nil }
        let batch = x.dim(0), rows = x.dim(1), width = x.dim(2)
        guard batch == 1, (1...InklingPrefillGeometry.rowLimit).contains(rows), width > 0, width.isMultiple(of: heads),
            old.shape == [batch, 3, width], taps.shape == [4, width],
            projected.shape == [batch, rows, heads * 4] else { return nil }
        return dynamicKVConvolutionKernel(
            [x, old, taps, projected], template: [("T", x.dtype), ("C", width), ("N", rows), ("HEADS", heads)],
            grid: (x.size, 1, 1), threadGroup: (min(256, x.size), 1, 1),
            outputShapes: [x.shape, old.shape], outputDTypes: [x.dtype, .float32])
    }

    static let fusedKVConvolutionNormalizationEnabled =
        ProcessInfo.processInfo.environment["VMLX_INKLING_FUSED_KV_CONV_NORM"] == "1"

    private static let normalizedKVConvolutionKernel = MLXFast.metalKernel(
        name: "vmlx_inkling2_kv_convolution_norm",
        inputNames: ["x", "old", "taps", "projected", "limit"],
        outputNames: ["out", "next"],
        source: """
            const uint index = thread_position_in_grid.x / 32;
            const uint row = index / HEADS;
            if (row >= N) return;
            const uint head = index % HEADS;
            const uint lane = thread_index_in_simdgroup;
            const uint channel = head * 128 + lane * 4;
            float values[4], sum = 0.f;
            for (uint j = 0; j < 4; ++j) {
                values[j] = short_value<Dynamic, Separate>(x, old, taps, projected, row, head, channel + j, C, HEADS);
                if constexpr (RMS) {
                    sum += values[j] * values[j];
                } else {
                    #pragma clang fp contract(off)
                    sum += values[j] * values[j];
                }
            }
            sum = simd_sum(sum);
            float scale;
            if constexpr (RMS) {
                scale = metal::precise::rsqrt(sum / 128.0f + limit);
            } else {
                const float coefficient = limit / (metal::precise::sqrt(sum) + 1e-6f);
                scale = (metal::isnan(coefficient) || coefficient < 1.f) ? coefficient : 1.f;
            }
            for (uint j = 0; j < 4; ++j) {
                const uint c = channel + j;
                out[row * C + c] = bfloat(values[j] * scale);
                if (row == 0) save_history(x, old, next, c, N, C);
            }
            """,
        header: """
            template <bool Dynamic, bool Separate, typename W>
            inline float short_value(const device bfloat* x, const device float* old,
                                     const device W* weight, const device bfloat* projected,
                                     uint row, uint head, uint c, uint width, uint heads) {
                float sum = 0.f;
                for (int tap = 0; tap < 4; ++tap) {
                    const int time = int(row) - (Dynamic ? tap : 3 - tap);
                    const float input = time < 0 ? old[uint(3 + time) * width + c]
                                                 : float(x[uint(time) * width + c]);
                    float w = float(weight[Dynamic ? tap * width + c : c * 4 + tap]);
                    if constexpr (Dynamic) w += float(projected[(row * heads + head) * 4 + tap]);
                    if constexpr (Dynamic || Separate) {
                        volatile float product = input * w;
                        sum += product;
                    } else {
                        sum += input * w;
                    }
                }
                const float divisor = Dynamic ? 3.f : 2.2360679774997896964f;
                return float(bfloat(metal::precise::divide(sum + float(x[row * width + c]), divisor)));
            }
            inline void save_history(const device bfloat* x, const device float* old, device float* next,
                                     uint c, int rows, uint width) {
                for (int j = 0; j < 3; ++j) {
                    const int time = rows - 3 + j;
                    next[j * width + c] = time < 0 ? old[uint(3 + time) * width + c]
                                                   : float(x[uint(time) * width + c]);
                }
            }
            """)

    static func normalizedKVConvolution(
        _ x: MLXArray, old: MLXArray, weight: MLXArray, projected: MLXArray?,
        separate: Bool, isValue: Bool, limit: Float
    ) -> [MLXArray]? {
        let rows = x.dim(1), width = 1024, heads = 8
        guard old.shape == [1, 3, width], old.dtype == .float32 else { return nil }
        if let projected {
            guard weight.shape == [4, width], projected.shape == [1, rows, heads * 4],
                  projected.dtype == .bfloat16 else { return nil }
        } else {
            guard weight.shape == [width, 4, 1] else { return nil }
        }
        return normalizedKVConvolutionKernel(
            [x, old, weight, projected ?? x, MLXArray(limit)],
            template: [("C", width), ("N", rows), ("HEADS", heads),
                       ("Dynamic", projected == nil ? 0 : 1), ("Separate", separate ? 1 : 0),
                       ("RMS", isValue ? 1 : 0)],
            grid: (((rows * heads + 3) / 4) * 128, 1, 1), threadGroup: (128, 1, 1),
            outputShapes: [x.shape, old.shape], outputDTypes: [.bfloat16, .float32])
    }

    static let fusedDecodeRelativeMaskEnabled =
        ProcessInfo.processInfo.environment["VMLX_INKLING_FUSED_DECODE_RELATIVE_MASK"] == "1"

    private static let decodeRelativeMaskKernel = MLXFast.metalKernel(
        name: "vmlx_inkling2_decode_relative_mask",
        inputNames: ["relative", "projection", "sink", "key_count"], outputNames: ["output"],
        source: """
            const uint i = thread_position_in_grid.x;
            const uint head = i / (key_count + 1);
            const int key = i % (key_count + 1);
            if (head >= relative_shape[0]) return;
            if (key == key_count) {
                output[i] = sink[head];
                return;
            }
            const int distance = key_count - 1 - key;
            const int width = projection_shape[1];
            if (Window > 0 && distance >= Window) {
                output[i] = bfloat(-1e30f);
                return;
            }
            float score = 0.f;
            if (distance < width) {
                for (int j = 0; j < 16; ++j) {
                    score = fma(float(relative[head * 16 + j]), float(projection[j * width + distance]), score);
                }
            }
            output[i] = bfloat(score);
            """)

    static func decodeRelativeMask(
        relative: MLXArray, projection: MLXArray, sinks: MLXArray, count: Int, window: Int
    ) -> MLXArray? {
        guard Device.defaultDevice().deviceType == .gpu, (1...8192).contains(count),
            relative.shape == [1, 1, 24, 16], relative.dtype == .bfloat16,
            projection.ndim == 2, projection.dim(0) == 16, projection.dtype == .bfloat16,
            sinks.shape == [1, 24, 1, 1], sinks.dtype == .bfloat16,
            window == 0 || window == 1024 else { return nil }

        let width = count + 1
        let groups = (24 * width + 255) / 256
        return decodeRelativeMaskKernel(
            [relative.reshaped([24, 16]), projection, sinks.reshaped([24, 1]), MLXArray(Int32(count))],
            template: [("Window", window)],
            grid: (groups * 256, 1, 1), threadGroup: (256, 1, 1),
            outputShapes: [[1, 24, 1, width]], outputDTypes: [.bfloat16])[0]
    }

    static let fusedExpertGatherEnabled =
        ProcessInfo.processInfo.environment["VMLX_INKLING_FUSED_EXPERT_GATHER"] == "1"

    private static let expertGatherKernel = MLXFast.metalKernel(
        name: "vmlx_inkling2_expert_gather",
        inputNames: ["input", "routes", "order"], outputNames: ["sorted_input", "sorted_routes", "inverse"],
        source: """
            const uint slot = threadgroup_position_in_grid.x;
            const uint lane = thread_position_in_threadgroup.x;
            const uint stride = threads_per_threadgroup.x;
            const uint original = order[slot];
            const uint width = input_shape[2];
            const uint source_row = original / 8;
            for (uint col = lane; col < width; col += stride) {
                sorted_input[slot * width + col] = input[source_row * width + col];
            }
            if (lane == 0) {
                sorted_routes[slot] = routes[original];
                inverse[original] = slot;
            }
            """)

    static func sortedExpertGather(
        input: MLXArray, indices: MLXArray
    ) -> (input: MLXArray, indices: MLXArray, inverse: MLXArray)? {
        guard Device.defaultDevice().deviceType == .gpu, input.ndim == 5, input.dim(0) == 1,
            input.dtype == .bfloat16, input.dim(1) > 0, input.dim(1) <= 512,
            input.dim(2) == 1, input.dim(3) == 1, input.dim(4) == 2304,
            indices.shape == [1, input.dim(1), 8], indices.dtype == .uint32 else { return nil }

        let routes = indices.flattened()
        let order = argSort(routes)
        let count = routes.size
        let result = expertGatherKernel(
            [input.reshaped(input.dim(1), 1, 2304), routes, order],
            grid: (128 * count, 1, 1), threadGroup: (128, 1, 1),
            outputShapes: [[count, 1, 2304], [count], [count]],
            outputDTypes: [.bfloat16, routes.dtype, order.dtype])
        return (result[0], result[1], result[2])
    }

    private static let mixedVocabularyHeadEnabled =
        ProcessInfo.processInfo.environment["VMLX_INKLING_MIXED_Q4_HEAD"] == "1"

    private static let mixedVocabularyHeadKernel = MLXFast.metalKernel(
        name: "vmlx_inkling2_vocab_q4_mixed",
        inputNames: ["hidden", "weights", "scales", "biases"],
        outputNames: ["output"],
        source: """
            const uint lane = thread_index_in_simdgroup;
            const uint group = simdgroup_index_in_threadgroup;
            const uint firstRow = threadgroup_position_in_grid.x * 8 + group * 4;
            constexpr uint width = 2304;
            constexpr uint packedWidth = width / 8;
            constexpr uint groupsPerRow = width / 64;
            constexpr uint Values = 8;
            constexpr uint step = Values * 32;
            float sum[4] = {0.0f};
            for (uint base = 0; base < width; base += step) {
                const uint col = base + lane * Values;
                if (col >= width) break;
                float activation[Values];
                float activationSum = 0.0f;
                for (uint i = 0; i < Values; i += 4) {
                    const float a = float(hidden[col + i]);
                    const float b = float(hidden[col + i + 1]);
                    const float c = float(hidden[col + i + 2]);
                    const float d = float(hidden[col + i + 3]);
                    activationSum += a + b + c + d;
                    activation[i] = a;
                    activation[i + 1] = b / 16.0f;
                    activation[i + 2] = c / 256.0f;
                    activation[i + 3] = d / 4096.0f;
                }
                for (uint row = 0; row < 4; ++row) {
                    const uint pos = (firstRow + row) * packedWidth + col / 8;
                    const uint m = (firstRow + row) * groupsPerRow + col / 64;
                    const device ushort* packed = reinterpret_cast<const device ushort*>(weights + pos);
                    float dot = 0.0f;
                    for (uint i = 0; i < Values / 4; ++i) {
                        const ushort q = packed[i];
                        dot += activation[4 * i] * (q & 0x000f) + activation[4 * i + 1] * (q & 0x00f0)
                            + activation[4 * i + 2] * (q & 0x0f00) + activation[4 * i + 3] * (q & 0xf000);
                    }
                    sum[row] += float(scales[m]) * dot + activationSum * float(biases[m]);
                }
            }
            for (uint row = 0; row < 4; ++row) {
                const float total = simd_sum(sum[row]);
                if (lane == 0) output[firstRow + row] = total;
            }
            """)

    static func mixedVocabularyHead(_ input: MLXArray, head: QuantizedLinear) -> MLXArray? {
        guard mixedVocabularyHeadEnabled, Device.defaultDevice().deviceType == .gpu,
              input.shape == [1, 1, 2304], input.dtype == .bfloat16,
              head.mode == .affine, head.groupSize == 64, head.bits == 4,
              head.weight.shape == [201024, 288], head.weight.dtype == .uint32,
              head.scales.shape == [201024, 36], head.scales.dtype == .bfloat16,
              head.bias == nil, head.globalScale == nil,
              let biases = head.biases, biases.shape == [201024, 36], biases.dtype == .bfloat16
        else { return nil }

        // Match the standard eight-value Q4 reduction and convert scales and
        // biases when read, avoiding whole-tensor conversions on every token.
        return mixedVocabularyHeadKernel(
            [input, head.weight, head.scales, biases],
            grid: (201024 * 8, 1, 1), threadGroup: (64, 1, 1),
            outputShapes: [[1, 1, 201024]], outputDTypes: [.float32])[0]
    }

    static let q8PrefillMPPEnabled =
        ProcessInfo.processInfo.environment["VMLX_INKLING_Q8_PREFILL_MPP"] == "1"

    private static let q8PrefillMPPKernel = MLXFast.metalKernel(
        name: "vmlx_inkling2_q8_prefill_mpp",
        inputNames: ["activation", "weight"], outputNames: ["output"],
        source: """
            using Matrix = dextents<int, 2>;
            const int rows = activation_shape[0];
            const int inner = activation_shape[1];
            const int columns = weight_shape[0];
            tensor<device half, Matrix, tensor_inline> a(
                const_cast<device half*>(activation), Matrix(inner, rows));
            tensor<device half, Matrix, tensor_inline> b(
                const_cast<device half*>(weight), Matrix(inner, columns));
            tensor<device float, Matrix, tensor_inline> c(output, Matrix(columns, rows));
            constexpr auto desc = matmul2d_descriptor(64, 64, dynamic_length_v<int>, false, true, false);
            matmul2d<desc, execution_simdgroups<4>> multiply;
            const int x = int(threadgroup_position_in_grid.x) * 64;
            const int y = int(threadgroup_position_in_grid.y) * 64;
            auto left = a.slice(0, y);
            auto right = b.slice(0, x);
            auto result = c.slice(x, y);
            multiply.run(left, right, result);
            """,
        header: """
            #include <metal_tensor>
            #include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
            using namespace mpp::tensor_ops;
            """)

    static func q8PrefillMPP(_ input: MLXArray, projection: Linear) -> MLXArray? {
#if os(macOS)
        guard #available(macOS 26, *), q8PrefillMPPEnabled,
            Device.defaultDevice().deviceType == .gpu,
            input.ndim == 3, input.dim(0) == 1, input.dtype == .bfloat16,
            let packed = projection as? QuantizedLinear,
            packed.mode == .affine, packed.bits == 8, packed.groupSize == 64,
            packed.bias == nil, let biases = packed.biases,
            packed.scales.dtype == .bfloat16, biases.dtype == .bfloat16
        else { return nil }
        let rows = input.dim(1)
        let (columns, inner) = packed.shape
        guard rows == 384 || rows == 512, columns == 3072, inner == 2304,
            input.dim(2) == inner else { return nil }
        let weight = dequantized(
            packed.weight, scales: packed.scales, biases: biases,
            groupSize: 64, bits: 8, dtype: .bfloat16
        ).asType(.float16)
        return denseHalfPrefillMPP(input, weight: weight)
#else
        return nil
#endif
    }

    static func denseHalfPrefillMPP(_ input: MLXArray, weight: MLXArray) -> MLXArray {
        let rows = input.dim(1), inner = input.dim(2), columns = weight.dim(0)
        let result = q8PrefillMPPKernel(
            [input.reshaped(rows, inner).asType(.float16), weight],
            grid: (128 * (columns / 64), rows / 64, 1),
            threadGroup: (128, 1, 1), outputShapes: [[rows, columns]], outputDTypes: [.float32]
        )[0]
        return result.reshaped(1, rows, columns).asType(.bfloat16)
    }

    // Keep the projection matmul intact. Map each query/key pair to its
    // trained bias in one dispatch without materializing an index tensor.
    private static let maskKernel = MLXFast.metalKernel(
        name: "vmlx_inkling2_banded_mask",
        inputNames: ["projected", "parameters"], outputNames: ["out"],
        source: """
            uint i = thread_position_in_grid.x;
            int count = parameters[0], offset = parameters[1], window = parameters[2];
            int n = projected_shape[2], heads = projected_shape[1];
            int extent = projected_shape[3];
            uint row = i / count;
            uint batchHead = row / n;
            if (batchHead >= uint(projected_shape[0] * heads)) return;
            int q = row % n;
            int distance = offset + q - int(i % count);
            if (distance < 0 || (window > 0 && distance >= window)) {
                out[i] = T(-1e30f);
            } else if (distance >= extent) {
                out[i] = T(0);
            } else {
                out[i] = projected[(batchHead / heads) * projected_strides[0]
                    + (batchHead % heads) * projected_strides[1]
                    + q * projected_strides[2] + distance * projected_strides[3]];
            }
            """, ensureRowContiguous: false)

    static func bandedMask(
        _ projected: MLXArray, count: Int, offset: Int, window: Int, extent: Int
    ) -> MLXArray? {
        // The shader uses 32-bit indices for the grid and the signed relative distance.
        guard projected.ndim == 4, extent > 0, projected.dim(3) == extent,
              (1...8192).contains(count),
              (0...Int(Int32.max)).contains(window), offset >= 0,
              offset <= Int(Int32.max) - projected.dim(2) else { return nil }
        let rows = projected.size / extent
        guard rows > 0, rows <= Int(Int32.max) / count else { return nil }
        let shape = Array(projected.shape.prefix(3)) + [count]
        return maskKernel(
            [projected, MLXArray([Int32(count), Int32(offset), Int32(window)])],
            template: [("T", projected.dtype)], grid: (rows * count, 1, 1),
            threadGroup: (256, 1, 1), outputShapes: [shape], outputDTypes: [projected.dtype])[0]
    }


    // One group per depth state. All learned queries share its squared norm
    // and the same state reads. The number of queries is a small model constant.
    static let fusedPrefillDepthEnabled =
        ProcessInfo.processInfo.environment["VMLX_INKLING_FUSED_PREFILL_DEPTH"] == "1"

    private static let fusedPrefillDepthKernel = MLXFast.metalKernel(
        name: "vmlx_inkling2_fused_prefill_depth",
        inputNames: ["current", "saved0", "saved1", "saved2", "saved3", "queries"],
        outputNames: ["out"],
        source: """
            const uint tid = thread_position_in_threadgroup.x;
            const uint lane = thread_index_in_simdgroup;
            const uint sg = simdgroup_index_in_threadgroup;
            const uint row = threadgroup_position_in_grid.x;
            threadgroup float partials[S][Q + 1][8];
            threadgroup float factors[Q][S];

            const auto state_value = [&](uint s, uint i) -> float {
                if (s == S - 1) return float(current[row * current_strides[1] + i * current_strides[2]]);
                if (s == 0) return float(saved0[row * saved0_strides[1] + i * saved0_strides[2]]);
                if (s == 1) return float(saved1[row * saved1_strides[1] + i * saved1_strides[2]]);
                if (s == 2) return float(saved2[row * saved2_strides[1] + i * saved2_strides[2]]);
                return float(saved3[row * saved3_strides[1] + i * saved3_strides[2]]);
            };

            for (uint s = 0; s < S; ++s) {
                float sums[Q + 1] = {};
                for (uint i = tid; i < H; i += 256) {
                    const float x = state_value(s, i);
                    const bool normalize = s == S - 1;
                    if (normalize) sums[Q] += x * x;
                    for (uint q = 0; q < Q; ++q) sums[q] += x * queries[q * H + i];
                }
                for (uint q = 0; q <= Q; ++q) {
                    const float v = simd_sum(sums[q]);
                    if (lane == 0) partials[s][q][sg] = v;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg < Q) {
                const uint q = sg;
                float score = -INFINITY;
                float norm = 1.0f;
                if (lane < S) {
                    float total = 0, dot = 0;
                    for (uint i = 0; i < 8; ++i) {
                        total += partials[lane][Q][i];
                        dot += partials[lane][q][i];
                    }
                    if (lane == S - 1) norm = rsqrt(total / float(H) + 1e-6f);
                    score = dot * norm * rsqrt(float(H));
                }
                const float top = simd_max(score);
                const float e = exp(score - top);
                const float sum = simd_sum(e);
                if (lane < S) factors[q][lane] = e / sum * norm;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint i = tid; i < H; i += 256) {
                float output[Q] = {};
                for (uint s = 0; s < S; ++s) {
                    const float x = state_value(s, i);
                    for (uint q = 0; q < Q; ++q) output[q] += x * factors[q][s];
                }
                for (uint q = 0; q < Q; ++q) out[(row * Q + q) * H + i] = output[q];
            }
            """,
        ensureRowContiguous: false)

    static func fusedPrefillDepth(
        savedNormalized: [MLXArray], partial: MLXArray, query: MLXArray
    ) -> MLXArray? {
        let hidden = 2304
        guard (1...4).contains(savedNormalized.count), partial.ndim == 3,
              partial.dim(0) == 1, partial.dim(2) == hidden,
              (128...InklingPrefillGeometry.rowLimit).contains(partial.dim(1)),
              partial.dtype == .float32 || partial.dtype == .bfloat16,
              savedNormalized.allSatisfy({ $0.shape == partial.shape && $0.dtype == .float32 }),
              query.dtype == .float32
        else { return nil }

        let rows = partial.dim(1)
        let queries = query.size / hidden
        guard [1, 3, 4].contains(queries), query.size == queries * hidden else { return nil }

        let states = [partial] + savedNormalized + Array(repeating: partial, count: 4 - savedNormalized.count)
        return fusedPrefillDepthKernel(
            states + [query.contiguous()],
            template: [("H", hidden), ("S", savedNormalized.count + 1), ("Q", queries)],
            grid: (256 * rows, 1, 1), threadGroup: (256, 1, 1),
            outputShapes: [[1, rows, queries, hidden]], outputDTypes: [.float32])[0]
    }

    static let directDepthMixEnabled =
        ProcessInfo.processInfo.environment["VMLX_INKLING_DIRECT_DEPTH_MIX"] == "1"

    private static let depthScoreDirect = MLXFast.metalKernel(
        name: "vmlx_inkling2_depthScore_direct",
        inputNames: ["current", "saved0", "saved1", "saved2", "saved3", "queries"],
        outputNames: ["scores", "norms"],
        source: """
            const auto state_value = [&](uint n, uint i) -> float {
                if (n == S - 1) return float(current[i * current_strides[2]]);
                if (n == 0) return float(saved0[i * saved0_strides[2]]);
                if (n == 1) return float(saved1[i * saved1_strides[2]]);
                if (n == 2) return float(saved2[i * saved2_strides[2]]);
                return float(saved3[i * saved3_strides[2]]);
            };

                    uint lane = thread_position_in_threadgroup.x;
                    uint row = threadgroup_position_in_grid.x;
                    float sums[Q + 1] = {};
                    for (uint i = lane; i < H; i += 256) {
                        float x = state_value(row, i);
                        sums[Q] += x * x;
                        for (uint q = 0; q < Q; q++) {
                            sums[q] += x * float(queries[q * H + i]);
                        }
                    }
                    threadgroup float scratch[(Q + 1) * 8];
                    for (uint q = 0; q <= Q; q++) {
                        float sum = simd_sum(sums[q]);
                        if (lane % 32 == 0) scratch[q * 8 + lane / 32] = sum;
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (lane < 32) {
                        float norm = simd_sum(lane < 8 ? scratch[Q * 8 + lane] : 0.0f);
                        float inverse = rsqrt(norm / float(H) + 1e-6f);
                        if (lane == 0) norms[row] = inverse;
                        for (uint q = 0; q < Q; q++) {
                            float value = simd_sum(lane < 8 ? scratch[q * 8 + lane] : 0.0f);
                            if (lane == 0) scores[row * Q + q] = value * inverse * rsqrt(float(H));
                        }
                    }

            """,
        ensureRowContiguous: false)

    private static let depthMergeDirect = MLXFast.metalKernel(
        name: "vmlx_inkling2_depthMerge_direct",
        inputNames: ["current", "saved0", "saved1", "saved2", "saved3", "scores", "norms"],
        outputNames: ["out"],
        source: """
            const auto state_value = [&](uint n, uint i) -> float {
                if (n == S - 1) return float(current[i * current_strides[2]]);
                if (n == 0) return float(saved0[i * saved0_strides[2]]);
                if (n == 1) return float(saved1[i * saved1_strides[2]]);
                if (n == 2) return float(saved2[i * saved2_strides[2]]);
                return float(saved3[i * saved3_strides[2]]);
            };

                    uint x = thread_position_in_grid.x;
                    uint q = threadgroup_position_in_grid.y;
                    uint lane = thread_position_in_threadgroup.x;
                    threadgroup float factors[32];
                    if (lane < 32) {
                        float score = lane < S ? scores[lane * Q + q] : -INFINITY;
                        float maximum = simd_max(score);
                        float weight = exp(score - maximum);
                        float total = simd_sum(weight);
                        if (lane < S) factors[lane] = weight / total * (NORMALIZED ? norms[lane] : 1.0f);
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    float sum = 0;
                    for (uint i = 0; i < S; i++) sum += state_value(i, x) * factors[i];
                    out[q * H + x] = sum;

            """,
        ensureRowContiguous: false)

    // Saved block values are already available as individual arrays. Bind them
    // directly so a single-token visit does not copy them into a temporary stack.
    static func depthMix(
        saved: [MLXArray], partial: MLXArray, query: MLXArray, normalized: Bool
    ) -> MLXArray? {
        let width = 2304
        guard Device.defaultDevice().deviceType == .gpu, (1...4).contains(saved.count),
            partial.shape == [1, 1, width], partial.dtype == .bfloat16 || partial.dtype == .float32,
            saved.allSatisfy({
                $0.shape == partial.shape && ($0.dtype == .bfloat16 || $0.dtype == .float32)
            }) else { return nil }
        let queries = query.size / width
        guard [1, 3, 4].contains(queries), query.size == width * queries else { return nil }

        let depth = saved.count + 1
        let states = [partial] + saved + Array(repeating: partial, count: 4 - saved.count)
        let parameters = [("H", width), ("Q", queries), ("S", depth)]
        let scores = depthScoreDirect(
            states + [query.contiguous()], template: parameters,
            grid: (256 * depth, 1, 1), threadGroup: (256, 1, 1),
            outputShapes: [[depth, queries], [depth]], outputDTypes: [.float32, .float32])
        return depthMergeDirect(
            states + scores, template: parameters + [("NORMALIZED", normalized ? 1 : 0)],
            grid: (width, queries, 1), threadGroup: (256, 1, 1),
            outputShapes: [[1, 1, queries, width]], outputDTypes: [.float32])[0]
    }

    private static let depthScore = MLXFast.metalKernel(
        name: "mei_inkling_depth_scores",
        inputNames: ["states", "queries"], outputNames: ["scores", "norms"],
        source: """
            uint lane = thread_position_in_threadgroup.x;
            uint row = threadgroup_position_in_grid.x;
            float sums[Q + 1] = {};
            for (uint i = lane; i < H; i += 256) {
                float x = float(states[row * H + i]);
                sums[Q] += x * x;
                for (uint q = 0; q < Q; q++) {
                    sums[q] += x * float(queries[q * H + i]);
                }
            }
            threadgroup float scratch[(Q + 1) * 8];
            for (uint q = 0; q <= Q; q++) {
                float sum = simd_sum(sums[q]);
                if (lane % 32 == 0) scratch[q * 8 + lane / 32] = sum;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (lane < 32) {
                float norm = simd_sum(lane < 8 ? scratch[Q * 8 + lane] : 0.0f);
                float inverse = rsqrt(norm / float(H) + 1e-6f);
                if (lane == 0) norms[row] = inverse;
                for (uint q = 0; q < Q; q++) {
                    float value = simd_sum(lane < 8 ? scratch[q * 8 + lane] : 0.0f);
                    if (lane == 0) scores[row * Q + q] = value * inverse * rsqrt(float(H));
                }
            }
            """)

    private static let depthMerge = MLXFast.metalKernel(
        name: "mei_inkling_depth_merge",
        inputNames: ["states", "scores", "norms"], outputNames: ["out"],
        source: """
            uint x = thread_position_in_grid.x;
            uint q = threadgroup_position_in_grid.y;
            uint lane = thread_position_in_threadgroup.x;
            threadgroup float factors[32];
            if (lane < 32) {
                float score = lane < S ? scores[lane * Q + q] : -INFINITY;
                float maximum = simd_max(score);
                float weight = exp(score - maximum);
                float total = simd_sum(weight);
                if (lane < S) factors[lane] = weight / total * (NORMALIZED ? norms[lane] : 1.0f);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float sum = 0;
            for (uint i = 0; i < S; i++) sum += float(states[i * H + x]) * factors[i];
            out[q * H + x] = sum;
            """)

    static func depthMix(_ states: MLXArray, _ query: MLXArray, normalized: Bool) -> MLXArray? {
        guard Device.defaultDevice().deviceType == .gpu,
              states.ndim == 4, states.dim(0) == 1, states.dim(1) == 1,
              (1...32).contains(states.dim(2)), states.dim(3) == 2304 else { return nil }
        let width = states.dim(3)
        let depth = states.dim(2)
        let queries = query.size / width
        guard [1, 3, 4].contains(queries), query.size == width * queries else { return nil }
        let partial = depthScore(
            [states, query], template: [("H", width), ("Q", queries)],
            grid: (256 * depth, 1, 1), threadGroup: (256, 1, 1),
            outputShapes: [[depth, queries], [depth]], outputDTypes: [.float32, .float32])
        return depthMerge(
            [states, partial[0], partial[1]],
            template: [("H", width), ("Q", queries), ("S", depth), ("NORMALIZED", normalized ? 1 : 0)],
            grid: (width, queries, 1), threadGroup: (256, 1, 1),
            outputShapes: [[1, 1, queries, width]], outputDTypes: [.float32])[0]
    }

    // Cmlx's custom-kernel CompileOptions default to MathMode::Safe, matching
    // the authored kernel's explicit math_mode=safe. Preserve tap order and
    // FP32 intermediates before the final cast to the input dtype.
    private static let shortConvolutionKernel = MLXFast.metalKernel(
        name: "vmlx_inkling2_virtual_short_convolution",
        inputNames: ["state", "weight", "x", "divisor", "residual"],
        outputNames: ["out"],
        source: """
            uint i = thread_position_in_grid.x;
            int B = x_shape[0], L = x_shape[1], C = x_shape[2];
            if (i >= B * L * C) return;
            int c = i % C, t = (i / C) % L, b = i / (C * L);
            float value = 0;
            for (int j = 0; j < W; ++j) {
                int p = t + j - W + 1;
                float xv = p < 0
                    ? float(state[b * state_strides[0] + (p + W - 1) * state_strides[1]
                                  + c * state_strides[2]])
                    : float(x[b * x_strides[0] + p * x_strides[1] + c * x_strides[2]]);
                float w = weight[c * weight_strides[0] + j * weight_strides[1]];
                if (SEPARATE_TAPS) {
                    // The eager prefill tap multiply and add are separate MLX kernels.
                    #pragma clang fp contract(off)
                    value = value + xv * w;
                } else {
                    value = value + xv * w;
                }
            }
            T convolved = T((value + float(x[b * x_strides[0] + t * x_strides[1]
                                               + c * x_strides[2]])) / divisor);
            if (ADD_RESIDUAL) {
                // ShortConv rounds to BF16 before the residual is added in FP32.
                float skip = float(residual[b * residual_strides[0] + t * residual_strides[1]
                                            + c * residual_strides[2]]);
                out[i] = O(skip + float(convolved));
            } else {
                out[i] = O(convolved);
            }
            """,
        ensureRowContiguous: false)

    static func virtualShortConvolution(
        state: MLXArray, weight: MLXArray, input: MLXArray, width: Int,
        residual: MLXArray? = nil, outputType: DType? = nil, separateTaps: Bool = false
    ) -> MLXArray {
        let dtype = outputType ?? input.dtype
        return shortConvolutionKernel(
            [state, weight, input, MLXArray(Float(sqrt(Double(width + 1)))), residual ?? input],
            template: [("T", input.dtype), ("O", dtype), ("W", width),
                       ("ADD_RESIDUAL", residual == nil ? 0 : 1),
                       ("SEPARATE_TAPS", separateTaps ? 1 : 0)],
            grid: (input.size, 1, 1), threadGroup: (256, 1, 1),
            outputShapes: [input.shape], outputDTypes: [dtype])[0]
    }
}
