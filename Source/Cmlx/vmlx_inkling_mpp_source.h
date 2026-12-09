/*
MIT License

Copyright (c) 2026 Niko1221 and the Strata contributors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
*/
#pragma once

inline constexpr char inklingMPPSource[] = R"metal(

#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

constant float kMppE4M3[256] = {
    0.0f, 0.001953125f, 0.00390625f, 0.005859375f, 0.0078125f, 0.009765625f, 0.01171875f, 0.013671875f,
    0.015625f, 0.017578125f, 0.01953125f, 0.021484375f, 0.0234375f, 0.025390625f, 0.02734375f, 0.029296875f,
    0.03125f, 0.03515625f, 0.0390625f, 0.04296875f, 0.046875f, 0.05078125f, 0.0546875f, 0.05859375f,
    0.0625f, 0.0703125f, 0.078125f, 0.0859375f, 0.09375f, 0.1015625f, 0.109375f, 0.1171875f,
    0.125f, 0.140625f, 0.15625f, 0.171875f, 0.1875f, 0.203125f, 0.21875f, 0.234375f,
    0.25f, 0.28125f, 0.3125f, 0.34375f, 0.375f, 0.40625f, 0.4375f, 0.46875f,
    0.5f, 0.5625f, 0.625f, 0.6875f, 0.75f, 0.8125f, 0.875f, 0.9375f,
    1.0f, 1.125f, 1.25f, 1.375f, 1.5f, 1.625f, 1.75f, 1.875f,
    2.0f, 2.25f, 2.5f, 2.75f, 3.0f, 3.25f, 3.5f, 3.75f,
    4.0f, 4.5f, 5.0f, 5.5f, 6.0f, 6.5f, 7.0f, 7.5f,
    8.0f, 9.0f, 10.0f, 11.0f, 12.0f, 13.0f, 14.0f, 15.0f,
    16.0f, 18.0f, 20.0f, 22.0f, 24.0f, 26.0f, 28.0f, 30.0f,
    32.0f, 36.0f, 40.0f, 44.0f, 48.0f, 52.0f, 56.0f, 60.0f,
    64.0f, 72.0f, 80.0f, 88.0f, 96.0f, 104.0f, 112.0f, 120.0f,
    128.0f, 144.0f, 160.0f, 176.0f, 192.0f, 208.0f, 224.0f, 240.0f,
    256.0f, 288.0f, 320.0f, 352.0f, 384.0f, 416.0f, 448.0f, 0.0f,
    -0.0f, -0.001953125f, -0.00390625f, -0.005859375f, -0.0078125f, -0.009765625f, -0.01171875f, -0.013671875f,
    -0.015625f, -0.017578125f, -0.01953125f, -0.021484375f, -0.0234375f, -0.025390625f, -0.02734375f, -0.029296875f,
    -0.03125f, -0.03515625f, -0.0390625f, -0.04296875f, -0.046875f, -0.05078125f, -0.0546875f, -0.05859375f,
    -0.0625f, -0.0703125f, -0.078125f, -0.0859375f, -0.09375f, -0.1015625f, -0.109375f, -0.1171875f,
    -0.125f, -0.140625f, -0.15625f, -0.171875f, -0.1875f, -0.203125f, -0.21875f, -0.234375f,
    -0.25f, -0.28125f, -0.3125f, -0.34375f, -0.375f, -0.40625f, -0.4375f, -0.46875f,
    -0.5f, -0.5625f, -0.625f, -0.6875f, -0.75f, -0.8125f, -0.875f, -0.9375f,
    -1.0f, -1.125f, -1.25f, -1.375f, -1.5f, -1.625f, -1.75f, -1.875f,
    -2.0f, -2.25f, -2.5f, -2.75f, -3.0f, -3.25f, -3.5f, -3.75f,
    -4.0f, -4.5f, -5.0f, -5.5f, -6.0f, -6.5f, -7.0f, -7.5f,
    -8.0f, -9.0f, -10.0f, -11.0f, -12.0f, -13.0f, -14.0f, -15.0f,
    -16.0f, -18.0f, -20.0f, -22.0f, -24.0f, -26.0f, -28.0f, -30.0f,
    -32.0f, -36.0f, -40.0f, -44.0f, -48.0f, -52.0f, -56.0f, -60.0f,
    -64.0f, -72.0f, -80.0f, -88.0f, -96.0f, -104.0f, -112.0f, -120.0f,
    -128.0f, -144.0f, -160.0f, -176.0f, -192.0f, -208.0f, -224.0f, -240.0f,
    -256.0f, -288.0f, -320.0f, -352.0f, -384.0f, -416.0f, -448.0f, 0.0f,
};

static inline float mpp_e4m3_to_f32(uint c) {
    return kMppE4M3[c & 255u];
}

static inline float mpp_ue8m0_to_f32(uint e) {
    if (e == 0u) return 5.877471754111438e-39f;
    if (e == 255u) return 0.0f;
    return as_type<float>(e << 23);
}

static inline half2 mpp_e2m1_pair(uint x) {
    return as_type<half2>(((x & 0x00070007u) << 9) | ((x & 0x00080008u) << 12));
}

template <bool RoundBF16>
static inline void mpp_dec_sf4_8(uint w, float sc14, threadgroup half4* dst) {
    const half2 h04 = mpp_e2m1_pair(w);
    const half2 h15 = mpp_e2m1_pair(w >> 4);
    const half2 h26 = mpp_e2m1_pair(w >> 8);
    const half2 h37 = mpp_e2m1_pair(w >> 12);
    if constexpr (RoundBF16) {
        dst[0] = half4(bfloat4(float4(h04.x, h15.x, h26.x, h37.x) * sc14));
        dst[1] = half4(bfloat4(float4(h04.y, h15.y, h26.y, h37.y) * sc14));
    } else {
        dst[0] = half4(float4(h04.x, h15.x, h26.x, h37.x) * sc14);
        dst[1] = half4(float4(h04.y, h15.y, h26.y, h37.y) * sc14);
    }
}

template <bool RoundBF16>
static inline void mpp_dec_sf4_32(device const uchar* p_base, device const uchar* s_base, float outer,
                                  int row_pbytes, int row_sbytes, int gn, int k0, int half_idx, threadgroup half4* dst) {
    const int blk = (k0 >> 4) + half_idx * 2;
    const float sc0 = (mpp_e4m3_to_f32(s_base[(size_t)gn * row_sbytes + blk + 0]) * outer) * 16384.0f;
    const float sc1 = (mpp_e4m3_to_f32(s_base[(size_t)gn * row_sbytes + blk + 1]) * outer) * 16384.0f;
    const uint4 pk = *((device const uint4*)(p_base + (size_t)gn * row_pbytes + (size_t)blk * 8));
    mpp_dec_sf4_8<RoundBF16>(pk.x, sc0, dst + 0);
    mpp_dec_sf4_8<RoundBF16>(pk.y, sc0, dst + 2);
    mpp_dec_sf4_8<RoundBF16>(pk.z, sc1, dst + 4);
    mpp_dec_sf4_8<RoundBF16>(pk.w, sc1, dst + 6);
}

static inline void mpp_dec_mx8_32(device const uchar* w_base, device const uchar* s_base,
                                  int row_wbytes, int row_sbytes, int gn, int k0, int half_idx, threadgroup half4* dst) {
    const int col = k0 + half_idx * 32;
    const float sc = mpp_ue8m0_to_f32(s_base[(size_t)gn * row_sbytes + (col >> 5)]);
    device const uint4* wp = (device const uint4*)(w_base + (size_t)gn * row_wbytes + col);
    const uint4 a = wp[0], b = wp[1];
    dst[0] = half4(float4(mpp_e4m3_to_f32(a.x & 255u), mpp_e4m3_to_f32((a.x >> 8) & 255u), mpp_e4m3_to_f32((a.x >> 16) & 255u), mpp_e4m3_to_f32(a.x >> 24)) * sc);
    dst[1] = half4(float4(mpp_e4m3_to_f32(a.y & 255u), mpp_e4m3_to_f32((a.y >> 8) & 255u), mpp_e4m3_to_f32((a.y >> 16) & 255u), mpp_e4m3_to_f32(a.y >> 24)) * sc);
    dst[2] = half4(float4(mpp_e4m3_to_f32(a.z & 255u), mpp_e4m3_to_f32((a.z >> 8) & 255u), mpp_e4m3_to_f32((a.z >> 16) & 255u), mpp_e4m3_to_f32(a.z >> 24)) * sc);
    dst[3] = half4(float4(mpp_e4m3_to_f32(a.w & 255u), mpp_e4m3_to_f32((a.w >> 8) & 255u), mpp_e4m3_to_f32((a.w >> 16) & 255u), mpp_e4m3_to_f32(a.w >> 24)) * sc);
    dst[4] = half4(float4(mpp_e4m3_to_f32(b.x & 255u), mpp_e4m3_to_f32((b.x >> 8) & 255u), mpp_e4m3_to_f32((b.x >> 16) & 255u), mpp_e4m3_to_f32(b.x >> 24)) * sc);
    dst[5] = half4(float4(mpp_e4m3_to_f32(b.y & 255u), mpp_e4m3_to_f32((b.y >> 8) & 255u), mpp_e4m3_to_f32((b.y >> 16) & 255u), mpp_e4m3_to_f32(b.y >> 24)) * sc);
    dst[6] = half4(float4(mpp_e4m3_to_f32(b.z & 255u), mpp_e4m3_to_f32((b.z >> 8) & 255u), mpp_e4m3_to_f32((b.z >> 16) & 255u), mpp_e4m3_to_f32(b.z >> 24)) * sc);
    dst[7] = half4(float4(mpp_e4m3_to_f32(b.w & 255u), mpp_e4m3_to_f32((b.w >> 8) & 255u), mpp_e4m3_to_f32((b.w >> 16) & 255u), mpp_e4m3_to_f32(b.w >> 24)) * sc);
}

// The caller has already sorted the routes by expert. The plan retains each
// expert's active row range and pads only its final tile for the matrix load.
constant constexpr uint inkExpertCount = 128;
constant constexpr uint inkExpertWidth = 2304;
constant constexpr uint inkExpertTileRows[5] = {128, 64, 32, 16, 8};
constant constexpr uint inkExpertTileThreshold[5] = {112, 48, 16, 8, 0};

kernel void inkling_plan_mpp_routes(
    device const uint* indices [[buffer(0)]],
    device int4* tiles [[buffer(1)]],
    device uint* indirect [[buffer(2)]],
    device uint2* rowBounds [[buffer(3)]],
    constant uint& routes [[buffer(4)]],
    constant uint* bucketOffsets [[buffer(5)]],
    uint expert [[thread_position_in_threadgroup]]) {
    threadgroup uint starts[inkExpertCount + 1];

    uint low = 0, high = routes;
    while (low < high) {
        uint middle = low + (high - low) / 2;
        if (indices[middle] < expert) low = middle + 1;
        else high = middle;
    }
    starts[expert] = low;
    if (expert == 0) starts[inkExpertCount] = routes;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (expert != 0) return;

    uint padded = 0;
    uint tileCounts[5] = {};
    for (uint e = 0; e < inkExpertCount; ++e) {
        uint original = starts[e];
        rowBounds[e] = uint2(original, padded);
        uint remaining = starts[e + 1] - original;
        for (uint bucket = 0; bucket < 5; ++bucket) {
            uint size = inkExpertTileRows[bucket];
            while (remaining > inkExpertTileThreshold[bucket]) {
                uint active = min(remaining, size);
                tiles[bucketOffsets[bucket] + tileCounts[bucket]++] = int4(e, padded, active, original);
                original += active;
                padded += size;
                remaining -= active;
            }
        }
    }
    rowBounds[inkExpertCount] = uint2(routes, padded);
    for (uint bucket = 0; bucket < 5; ++bucket) {
        indirect[bucket * 3] = tileCounts[bucket];
        indirect[bucket * 3 + 1] = 36;
        indirect[bucket * 3 + 2] = 1;
    }
}

kernel void inkling_pad_mpp_routes(
    device const bfloat4* input [[buffer(0)]],
    device const uint2* bounds [[buffer(1)]],
    device half4* padded [[buffer(2)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]]) {
    if (row >= bounds[inkExpertCount].y) return;
    uint lo = 0, hi = inkExpertCount;
    while (lo < hi) {
        uint mid = lo + (hi - lo) / 2;
        if (bounds[mid + 1].y <= row) lo = mid + 1;
        else hi = mid;
    }
    uint original = bounds[lo].x + row - bounds[lo].y;
    bool active = original < bounds[lo + 1].x;
    constexpr uint columns = inkExpertWidth / 4;
    for (uint column = tid; column < columns; column += 128) {
        padded[row * columns + column] =
            active ? half4(input[original * columns + column]) : half4(0.0h);
    }
}

inline bfloat mpp_mei_act(float g, float u) {
    g = float(bfloat(g));
    u = float(bfloat(u));
    float y = 1.0f / (1.0f + precise::exp(abs(g)));
    float sig = g < 0.0f ? y : 1.0f - y;
    return bfloat(precise::tanh(g / 4.0f) * 4.0f * sig *
                       precise::tanh(u / 25.0f) * 25.0f);
}

template <int CODEC, int TM, int NTILE, int SG = 4>
kernel void inkling_mpp_gate_up(
    device const uchar* gateWeights    [[buffer(0)]],
    device const uchar* upWeights      [[buffer(1)]],
    device half* XS                    [[buffer(2)]],
    device bfloat* HS                    [[buffer(3)]],
    device const int4* tiles           [[buffer(4)]],
    device const uchar* gateScales     [[buffer(5)]],
    device const uchar* upScales       [[buffer(6)]],
    device const float* gateOuter      [[buffer(7)]],
    device const float* upOuter        [[buffer(8)]],
    uint2 tg  [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]]) {
    constexpr int TN = 64, TK = 64, NTH = SG * 32;
    constexpr int W_HALVES = TN * TK;       // 64*64 = 8 KB
    constexpr int O_HALVES = 2 * TM * TN;   // 16 KB (TM=64) / 8 KB (TM=32) / 4 KB (TM=16)
    constexpr int S_HALVES = W_HALVES > O_HALVES ? W_HALVES : O_HALVES;
    threadgroup half sMem[S_HALVES];

    const int4 tl = tiles[tg.x];
    const int e = tl.x, row0 = tl.y, count = tl.z, outputRow = tl.w;
    const int n0 = int(tg.y) * TN;
    constexpr bool NVFP4 = (CODEC == 15 || CODEC == 17);
    const int br = SG == 2 ? int(tid) : int(tid >> 1);
    const int hi = SG == 2 ? 0 : int(tid & 1u);
    const int fused = n0 + br;
    const bool isUp = (fused & 1) != 0;
    const int row = e * 1152 + fused / 2;
    const device uchar* weights = isUp ? upWeights : gateWeights;
    const device uchar* scales = isUp ? upScales : gateScales;
    const float outer = NVFP4 ? ((isUp ? upOuter[e] : gateOuter[e]) * 2688.0f) / 2688.0f : 0.0f;

    tensor<device half, dextents<int32_t, 2>, tensor_inline> tX(XS, dextents<int32_t, 2>(2304, 1 << 24));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tB(sMem, dextents<int32_t, 2>(TK, TN));
    constexpr auto desc = matmul2d_descriptor(TM, TN, TK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<SG>> op;
    auto tA0 = tX.template slice<TK, TM>(0, row0);
    auto acc0 = op.template get_destination_cooperative_tensor<decltype(tA0), decltype(tB), float>();
    auto acc1 = op.template get_destination_cooperative_tensor<decltype(tA0), decltype(tB), float>();
    for (uint16_t i = 0; i < acc0.get_capacity(); ++i) {
        if (acc0.is_valid_element(i)) {
            acc0[i] = 0.0f;
            if constexpr (NTILE == 2) acc1[i] = 0.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int k0 = 0; k0 < 2304; k0 += TK) {
        threadgroup half4* dest = reinterpret_cast<threadgroup half4*>(sMem + br * TK + hi * 32);
        if constexpr (NVFP4) {
            mpp_dec_sf4_32<CODEC != 17>(weights, scales, outer, 1152, 144, row, k0, hi, dest);
            if constexpr (SG == 2) mpp_dec_sf4_32<CODEC != 17>(weights, scales, outer, 1152, 144, row, k0, 1, dest + 8);
        } else {
            mpp_dec_mx8_32(weights, scales, 2304, 72, row, k0, hi, dest);
            if constexpr (SG == 2) mpp_dec_mx8_32(weights, scales, 2304, 72, row, k0, 1, dest + 8);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto mA0 = tX.template slice<TK, TM>(k0, row0);
        op.run(mA0, tB, acc0);
        if constexpr (NTILE == 2) {
            auto mA1 = tX.template slice<TK, TM>(k0, row0 + TM);
            op.run(mA1, tB, acc1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float* ot = reinterpret_cast<threadgroup float*>(sMem);
    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tO(ot, dextents<int32_t, 2>(TN, TM));
    constexpr int PAIRS = TM * 32;
    const int fbase = n0 >> 1;

    acc0.store(tO);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int idx = int(tid); idx < PAIRS; idx += NTH) {
        const int m = idx >> 5, f = idx & 31;
        if (m >= count) continue;
        const float g = ot[m * TN + 2 * f], u = ot[m * TN + 2 * f + 1];

        HS[(size_t)(outputRow + m) * 1152 + fbase + f] = mpp_mei_act(g, u);
    }
    if constexpr (NTILE == 2) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        acc1.store(tO);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int idx = int(tid); idx < PAIRS; idx += NTH) {
            const int m = idx >> 5, f = idx & 31;
            if (m + TM >= count) continue;
            const float g = ot[m * TN + 2 * f], u = ot[m * TN + 2 * f + 1];

            HS[(size_t)(outputRow + TM + m) * 1152 + fbase + f] = mpp_mei_act(g, u);
        }
    }
}

template [[host_name("inkling_mpp_15_128")]] kernel decltype(inkling_mpp_gate_up<15, 64, 2, 4>) inkling_mpp_gate_up<15, 64, 2, 4>;
template [[host_name("inkling_mpp_15_64")]] kernel decltype(inkling_mpp_gate_up<15, 64, 1, 4>) inkling_mpp_gate_up<15, 64, 1, 4>;
template [[host_name("inkling_mpp_15_32")]] kernel decltype(inkling_mpp_gate_up<15, 32, 1, 2>) inkling_mpp_gate_up<15, 32, 1, 2>;
template [[host_name("inkling_mpp_15_16")]] kernel decltype(inkling_mpp_gate_up<15, 16, 1, 2>) inkling_mpp_gate_up<15, 16, 1, 2>;
template [[host_name("inkling_mpp_15_8")]] kernel decltype(inkling_mpp_gate_up<15, 8, 1, 2>) inkling_mpp_gate_up<15, 8, 1, 2>;
template [[host_name("inkling_mpp_16_128")]] kernel decltype(inkling_mpp_gate_up<16, 64, 2, 4>) inkling_mpp_gate_up<16, 64, 2, 4>;
template [[host_name("inkling_mpp_16_64")]] kernel decltype(inkling_mpp_gate_up<16, 64, 1, 4>) inkling_mpp_gate_up<16, 64, 1, 4>;
template [[host_name("inkling_mpp_16_32")]] kernel decltype(inkling_mpp_gate_up<16, 32, 1, 2>) inkling_mpp_gate_up<16, 32, 1, 2>;
template [[host_name("inkling_mpp_16_16")]] kernel decltype(inkling_mpp_gate_up<16, 16, 1, 2>) inkling_mpp_gate_up<16, 16, 1, 2>;
template [[host_name("inkling_mpp_16_8")]] kernel decltype(inkling_mpp_gate_up<16, 8, 1, 2>) inkling_mpp_gate_up<16, 8, 1, 2>;

template <int CODEC, int TM, int NTILE, int SG = 4>
kernel void inkling_mpp_gate_up_padded(
    device const uchar* gateWeights    [[buffer(0)]],
    device const uchar* upWeights      [[buffer(1)]],
    device half* XS                    [[buffer(2)]],
    device half* HS                    [[buffer(3)]],
    device const int4* tiles           [[buffer(4)]],
    device const uchar* gateScales     [[buffer(5)]],
    device const uchar* upScales       [[buffer(6)]],
    device const float* gateOuter      [[buffer(7)]],
    device const float* upOuter        [[buffer(8)]],
    uint2 tg  [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]]) {
    constexpr int TN = 64, TK = 64, NTH = SG * 32;
    constexpr int W_HALVES = TN * TK;       // 64*64 = 8 KB
    constexpr int O_HALVES = 2 * TM * TN;   // 16 KB (TM=64) / 8 KB (TM=32) / 4 KB (TM=16)
    constexpr int S_HALVES = W_HALVES > O_HALVES ? W_HALVES : O_HALVES;
    threadgroup half sMem[S_HALVES];

    const int4 tl = tiles[tg.x];
    const int e = tl.x, row0 = tl.y, count = tl.z;
    const int n0 = int(tg.y) * TN;
    constexpr bool NVFP4 = (CODEC == 15 || CODEC == 17);
    const int br = SG == 2 ? int(tid) : int(tid >> 1);
    const int hi = SG == 2 ? 0 : int(tid & 1u);
    const int fused = n0 + br;
    const bool isUp = (fused & 1) != 0;
    const int row = e * 1152 + fused / 2;
    const device uchar* weights = isUp ? upWeights : gateWeights;
    const device uchar* scales = isUp ? upScales : gateScales;
    const float outer = NVFP4 ? ((isUp ? upOuter[e] : gateOuter[e]) * 2688.0f) / 2688.0f : 0.0f;

    tensor<device half, dextents<int32_t, 2>, tensor_inline> tX(XS, dextents<int32_t, 2>(2304, 1 << 24));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tB(sMem, dextents<int32_t, 2>(TK, TN));
    constexpr auto desc = matmul2d_descriptor(TM, TN, TK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<SG>> op;
    auto tA0 = tX.template slice<TK, TM>(0, row0);
    auto acc0 = op.template get_destination_cooperative_tensor<decltype(tA0), decltype(tB), float>();
    auto acc1 = op.template get_destination_cooperative_tensor<decltype(tA0), decltype(tB), float>();
    for (uint16_t i = 0; i < acc0.get_capacity(); ++i) {
        if (acc0.is_valid_element(i)) {
            acc0[i] = 0.0f;
            if constexpr (NTILE == 2) acc1[i] = 0.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int k0 = 0; k0 < 2304; k0 += TK) {
        threadgroup half4* dest = reinterpret_cast<threadgroup half4*>(sMem + br * TK + hi * 32);
        if constexpr (NVFP4) {
            mpp_dec_sf4_32<CODEC != 17>(weights, scales, outer, 1152, 144, row, k0, hi, dest);
            if constexpr (SG == 2) mpp_dec_sf4_32<CODEC != 17>(weights, scales, outer, 1152, 144, row, k0, 1, dest + 8);
        } else {
            mpp_dec_mx8_32(weights, scales, 2304, 72, row, k0, hi, dest);
            if constexpr (SG == 2) mpp_dec_mx8_32(weights, scales, 2304, 72, row, k0, 1, dest + 8);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto mA0 = tX.template slice<TK, TM>(k0, row0);
        op.run(mA0, tB, acc0);
        if constexpr (NTILE == 2) {
            auto mA1 = tX.template slice<TK, TM>(k0, row0 + TM);
            op.run(mA1, tB, acc1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float* ot = reinterpret_cast<threadgroup float*>(sMem);
    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tO(ot, dextents<int32_t, 2>(TN, TM));
    constexpr int PAIRS = TM * 32;
    const int fbase = n0 >> 1;

    acc0.store(tO);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int idx = int(tid); idx < PAIRS; idx += NTH) {
        const int m = idx >> 5, f = idx & 31;
        const float g = ot[m * TN + 2 * f], u = ot[m * TN + 2 * f + 1];

        HS[(size_t)(row0 + m) * 1152 + fbase + f] = m < count ? half(mpp_mei_act(g, u)) : 0.0h;
    }
    if constexpr (NTILE == 2) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        acc1.store(tO);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int idx = int(tid); idx < PAIRS; idx += NTH) {
            const int m = idx >> 5, f = idx & 31;
            const float g = ot[m * TN + 2 * f], u = ot[m * TN + 2 * f + 1];

            HS[(size_t)(row0 + TM + m) * 1152 + fbase + f] = m + TM < count ? half(mpp_mei_act(g, u)) : 0.0h;
        }
    }
}

template [[host_name("inkling_padded_15_128")]] kernel decltype(inkling_mpp_gate_up_padded<15, 64, 2, 4>) inkling_mpp_gate_up_padded<15, 64, 2, 4>;
template [[host_name("inkling_padded_15_64")]] kernel decltype(inkling_mpp_gate_up_padded<15, 64, 1, 4>) inkling_mpp_gate_up_padded<15, 64, 1, 4>;
template [[host_name("inkling_padded_15_32")]] kernel decltype(inkling_mpp_gate_up_padded<15, 32, 1, 2>) inkling_mpp_gate_up_padded<15, 32, 1, 2>;
template [[host_name("inkling_padded_15_16")]] kernel decltype(inkling_mpp_gate_up_padded<15, 16, 1, 2>) inkling_mpp_gate_up_padded<15, 16, 1, 2>;
template [[host_name("inkling_padded_15_8")]] kernel decltype(inkling_mpp_gate_up_padded<15, 8, 1, 2>) inkling_mpp_gate_up_padded<15, 8, 1, 2>;
template [[host_name("inkling_padded_16_128")]] kernel decltype(inkling_mpp_gate_up_padded<16, 64, 2, 4>) inkling_mpp_gate_up_padded<16, 64, 2, 4>;
template [[host_name("inkling_padded_16_64")]] kernel decltype(inkling_mpp_gate_up_padded<16, 64, 1, 4>) inkling_mpp_gate_up_padded<16, 64, 1, 4>;
template [[host_name("inkling_padded_16_32")]] kernel decltype(inkling_mpp_gate_up_padded<16, 32, 1, 2>) inkling_mpp_gate_up_padded<16, 32, 1, 2>;
template [[host_name("inkling_padded_16_16")]] kernel decltype(inkling_mpp_gate_up_padded<16, 16, 1, 2>) inkling_mpp_gate_up_padded<16, 16, 1, 2>;
template [[host_name("inkling_padded_16_8")]] kernel decltype(inkling_mpp_gate_up_padded<16, 8, 1, 2>) inkling_mpp_gate_up_padded<16, 8, 1, 2>;
template <int CODEC, int TM, int NTILE, int SG = 4>
kernel void inkling_mpp_down(
    device const uchar* downWeight [[buffer(0)]],
    device const uchar* downScale  [[buffer(1)]],
    device const float* downOuter  [[buffer(2)]],
    device half* HS                [[buffer(3)]],
    device bfloat* YE              [[buffer(4)]],
    device const int4* tiles       [[buffer(5)]],
    uint2 tg  [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]]) {
    constexpr int TN = 64, TK = 64;
    threadgroup half sB[TN * TK];

    const int4 tl = tiles[tg.x];
    const int e = tl.x, row0 = tl.y;
    const int d0 = int(tg.y) * TN;
    const float outer = (CODEC == 15 || CODEC == 17) ? (downOuter[e] * 2688.0f) / 2688.0f : 0.0f;
    const int br = SG == 2 ? int(tid) : int(tid >> 1);
    const int hi = SG == 2 ? 0 : int(tid & 1u);
    const int row = e * 2304 + d0 + br;

    tensor<device half,  dextents<int32_t, 2>, tensor_inline> tH(HS, dextents<int32_t, 2>(1152, 1 << 24));

    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tB(sB, dextents<int32_t, 2>(TK, TN));
    constexpr auto desc = matmul2d_descriptor(TM, TN, TK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<SG>> op;
    auto tA0 = tH.template slice<TK, TM>(0, row0);
    auto acc0 = op.template get_destination_cooperative_tensor<decltype(tA0), decltype(tB), float>();
    auto acc1 = op.template get_destination_cooperative_tensor<decltype(tA0), decltype(tB), float>();
    for (uint16_t i = 0; i < acc0.get_capacity(); ++i) {
        if (acc0.is_valid_element(i)) {
            acc0[i] = 0.0f;
            if constexpr (NTILE == 2) acc1[i] = 0.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int k0 = 0; k0 < 1152; k0 += TK) {
        threadgroup half4* dest = reinterpret_cast<threadgroup half4*>(sB + br * TK + hi * 32);
        if constexpr ((CODEC == 15 || CODEC == 17)) {
            mpp_dec_sf4_32<CODEC != 17>(downWeight, downScale, outer, 576, 72, row, k0, hi, dest);
            if constexpr (SG == 2) mpp_dec_sf4_32<CODEC != 17>(downWeight, downScale, outer, 576, 72, row, k0, 1, dest + 8);
        } else {
            mpp_dec_mx8_32(downWeight, downScale, 1152, 36, row, k0, hi, dest);
            if constexpr (SG == 2) mpp_dec_mx8_32(downWeight, downScale, 1152, 36, row, k0, 1, dest + 8);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto mA0 = tH.template slice<TK, TM>(k0, row0);
        op.run(mA0, tB, acc0);
        if constexpr (NTILE == 2) {
            auto mA1 = tH.template slice<TK, TM>(k0, row0 + TM);
            op.run(mA1, tB, acc1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint16_t i = 0; i < acc0.get_capacity(); ++i) {
        if (!acc0.is_valid_element(i)) continue;
        const auto xy = acc0.get_multidimensional_index(i);
        const int col = d0 + int(xy[0]);
        const int m = int(xy[1]);
        if (m < tl.z) YE[(size_t)(tl.w + m) * 2304 + col] = bfloat(acc0[i]);
        if constexpr (NTILE == 2) {
            if (m + TM < tl.z) YE[(size_t)(tl.w + TM + m) * 2304 + col] = bfloat(acc1[i]);
        }
    }
}

template [[host_name("inkling_down_15_128")]] kernel decltype(inkling_mpp_down<15, 64, 2, 4>) inkling_mpp_down<15, 64, 2, 4>;
template [[host_name("inkling_down_15_64")]] kernel decltype(inkling_mpp_down<15, 64, 1, 4>) inkling_mpp_down<15, 64, 1, 4>;
template [[host_name("inkling_down_15_32")]] kernel decltype(inkling_mpp_down<15, 32, 1, 2>) inkling_mpp_down<15, 32, 1, 2>;
template [[host_name("inkling_down_15_16")]] kernel decltype(inkling_mpp_down<15, 16, 1, 2>) inkling_mpp_down<15, 16, 1, 2>;
template [[host_name("inkling_down_15_8")]] kernel decltype(inkling_mpp_down<15, 8, 1, 2>) inkling_mpp_down<15, 8, 1, 2>;
template [[host_name("inkling_down_16_128")]] kernel decltype(inkling_mpp_down<16, 64, 2, 4>) inkling_mpp_down<16, 64, 2, 4>;
template [[host_name("inkling_down_16_64")]] kernel decltype(inkling_mpp_down<16, 64, 1, 4>) inkling_mpp_down<16, 64, 1, 4>;
template [[host_name("inkling_down_16_32")]] kernel decltype(inkling_mpp_down<16, 32, 1, 2>) inkling_mpp_down<16, 32, 1, 2>;
template [[host_name("inkling_down_16_16")]] kernel decltype(inkling_mpp_down<16, 16, 1, 2>) inkling_mpp_down<16, 16, 1, 2>;
template [[host_name("inkling_down_16_8")]] kernel decltype(inkling_mpp_down<16, 8, 1, 2>) inkling_mpp_down<16, 8, 1, 2>;

template [[host_name("inkling_padded_17_128")]] kernel decltype(inkling_mpp_gate_up_padded<17, 64, 2, 4>) inkling_mpp_gate_up_padded<17, 64, 2, 4>;
template [[host_name("inkling_padded_17_64")]] kernel decltype(inkling_mpp_gate_up_padded<17, 64, 1, 4>) inkling_mpp_gate_up_padded<17, 64, 1, 4>;
template [[host_name("inkling_padded_17_32")]] kernel decltype(inkling_mpp_gate_up_padded<17, 32, 1, 2>) inkling_mpp_gate_up_padded<17, 32, 1, 2>;
template [[host_name("inkling_padded_17_16")]] kernel decltype(inkling_mpp_gate_up_padded<17, 16, 1, 2>) inkling_mpp_gate_up_padded<17, 16, 1, 2>;
template [[host_name("inkling_padded_17_8")]] kernel decltype(inkling_mpp_gate_up_padded<17, 8, 1, 2>) inkling_mpp_gate_up_padded<17, 8, 1, 2>;
template [[host_name("inkling_down_17_128")]] kernel decltype(inkling_mpp_down<17, 64, 2, 4>) inkling_mpp_down<17, 64, 2, 4>;
template [[host_name("inkling_down_17_64")]] kernel decltype(inkling_mpp_down<17, 64, 1, 4>) inkling_mpp_down<17, 64, 1, 4>;
template [[host_name("inkling_down_17_32")]] kernel decltype(inkling_mpp_down<17, 32, 1, 2>) inkling_mpp_down<17, 32, 1, 2>;
template [[host_name("inkling_down_17_16")]] kernel decltype(inkling_mpp_down<17, 16, 1, 2>) inkling_mpp_down<17, 16, 1, 2>;
template [[host_name("inkling_down_17_8")]] kernel decltype(inkling_mpp_down<17, 8, 1, 2>) inkling_mpp_down<17, 8, 1, 2>;

kernel void inkling_pack_ordered_mpp_routes(
    device const bfloat4* input [[buffer(0)]],
    device const uint2* bounds [[buffer(1)]],
    device half4* padded [[buffer(2)]],
    device const uint* order [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]]) {
    if (row >= bounds[inkExpertCount].y) return;
    uint lo = 0, hi = inkExpertCount;
    while (lo < hi) {
        uint mid = lo + (hi - lo) / 2;
        if (bounds[mid + 1].y <= row) lo = mid + 1;
        else hi = mid;
    }
    uint original = bounds[lo].x + row - bounds[lo].y;
    bool active = original < bounds[lo + 1].x;
    constexpr uint columns = inkExpertWidth / 4;
    for (uint column = tid; column < columns; column += 128) {
        padded[row * columns + column] =
            active ? half4(input[(order[original] >> 3) * columns + column]) : half4(0.0h);
    }
}

template <int CODEC, int TM, int NTILE, int SG = 4>
kernel void inkling_mpp_ordered_down(
    device const uchar* downWeight [[buffer(0)]],
    device const uchar* downScale  [[buffer(1)]],
    device const float* downOuter  [[buffer(2)]],
    device half* HS                [[buffer(3)]],
    device bfloat* YE              [[buffer(4)]],
    device const int4* tiles       [[buffer(5)]],
    device const uint* order      [[buffer(6)]],
    uint2 tg  [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]]) {
    constexpr int TN = 64, TK = 64;
    threadgroup half sB[TN * TK];

    const int4 tl = tiles[tg.x];
    const int e = tl.x, row0 = tl.y;
    const int d0 = int(tg.y) * TN;
    const float outer = (CODEC == 15 || CODEC == 17) ? (downOuter[e] * 2688.0f) / 2688.0f : 0.0f;
    const int br = SG == 2 ? int(tid) : int(tid >> 1);
    const int hi = SG == 2 ? 0 : int(tid & 1u);
    const int row = e * 2304 + d0 + br;

    tensor<device half,  dextents<int32_t, 2>, tensor_inline> tH(HS, dextents<int32_t, 2>(1152, 1 << 24));

    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tB(sB, dextents<int32_t, 2>(TK, TN));
    constexpr auto desc = matmul2d_descriptor(TM, TN, TK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<SG>> op;
    auto tA0 = tH.template slice<TK, TM>(0, row0);
    auto acc0 = op.template get_destination_cooperative_tensor<decltype(tA0), decltype(tB), float>();
    auto acc1 = op.template get_destination_cooperative_tensor<decltype(tA0), decltype(tB), float>();
    for (uint16_t i = 0; i < acc0.get_capacity(); ++i) {
        if (acc0.is_valid_element(i)) {
            acc0[i] = 0.0f;
            if constexpr (NTILE == 2) acc1[i] = 0.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int k0 = 0; k0 < 1152; k0 += TK) {
        threadgroup half4* dest = reinterpret_cast<threadgroup half4*>(sB + br * TK + hi * 32);
        if constexpr ((CODEC == 15 || CODEC == 17)) {
            mpp_dec_sf4_32<CODEC != 17>(downWeight, downScale, outer, 576, 72, row, k0, hi, dest);
            if constexpr (SG == 2) mpp_dec_sf4_32<CODEC != 17>(downWeight, downScale, outer, 576, 72, row, k0, 1, dest + 8);
        } else {
            mpp_dec_mx8_32(downWeight, downScale, 1152, 36, row, k0, hi, dest);
            if constexpr (SG == 2) mpp_dec_mx8_32(downWeight, downScale, 1152, 36, row, k0, 1, dest + 8);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto mA0 = tH.template slice<TK, TM>(k0, row0);
        op.run(mA0, tB, acc0);
        if constexpr (NTILE == 2) {
            auto mA1 = tH.template slice<TK, TM>(k0, row0 + TM);
            op.run(mA1, tB, acc1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint16_t i = 0; i < acc0.get_capacity(); ++i) {
        if (!acc0.is_valid_element(i)) continue;
        const auto xy = acc0.get_multidimensional_index(i);
        const int col = d0 + int(xy[0]);
        const int m = int(xy[1]);
        if (m < tl.z) YE[(size_t)order[tl.w + m] * 2304 + col] = bfloat(acc0[i]);
        if constexpr (NTILE == 2) {
            if (m + TM < tl.z) YE[(size_t)order[tl.w + TM + m] * 2304 + col] = bfloat(acc1[i]);
        }
    }
}

template [[host_name("inkling_ordered_down_15_128")]] kernel decltype(inkling_mpp_ordered_down<15, 64, 2, 4>) inkling_mpp_ordered_down<15, 64, 2, 4>;
template [[host_name("inkling_ordered_down_15_64")]] kernel decltype(inkling_mpp_ordered_down<15, 64, 1, 4>) inkling_mpp_ordered_down<15, 64, 1, 4>;
template [[host_name("inkling_ordered_down_15_32")]] kernel decltype(inkling_mpp_ordered_down<15, 32, 1, 2>) inkling_mpp_ordered_down<15, 32, 1, 2>;
template [[host_name("inkling_ordered_down_15_16")]] kernel decltype(inkling_mpp_ordered_down<15, 16, 1, 2>) inkling_mpp_ordered_down<15, 16, 1, 2>;
template [[host_name("inkling_ordered_down_15_8")]] kernel decltype(inkling_mpp_ordered_down<15, 8, 1, 2>) inkling_mpp_ordered_down<15, 8, 1, 2>;
template [[host_name("inkling_ordered_down_16_128")]] kernel decltype(inkling_mpp_ordered_down<16, 64, 2, 4>) inkling_mpp_ordered_down<16, 64, 2, 4>;
template [[host_name("inkling_ordered_down_16_64")]] kernel decltype(inkling_mpp_ordered_down<16, 64, 1, 4>) inkling_mpp_ordered_down<16, 64, 1, 4>;
template [[host_name("inkling_ordered_down_16_32")]] kernel decltype(inkling_mpp_ordered_down<16, 32, 1, 2>) inkling_mpp_ordered_down<16, 32, 1, 2>;
template [[host_name("inkling_ordered_down_16_16")]] kernel decltype(inkling_mpp_ordered_down<16, 16, 1, 2>) inkling_mpp_ordered_down<16, 16, 1, 2>;
template [[host_name("inkling_ordered_down_16_8")]] kernel decltype(inkling_mpp_ordered_down<16, 8, 1, 2>) inkling_mpp_ordered_down<16, 8, 1, 2>;
template [[host_name("inkling_ordered_down_17_128")]] kernel decltype(inkling_mpp_ordered_down<17, 64, 2, 4>) inkling_mpp_ordered_down<17, 64, 2, 4>;
template [[host_name("inkling_ordered_down_17_64")]] kernel decltype(inkling_mpp_ordered_down<17, 64, 1, 4>) inkling_mpp_ordered_down<17, 64, 1, 4>;
template [[host_name("inkling_ordered_down_17_32")]] kernel decltype(inkling_mpp_ordered_down<17, 32, 1, 2>) inkling_mpp_ordered_down<17, 32, 1, 2>;
template [[host_name("inkling_ordered_down_17_16")]] kernel decltype(inkling_mpp_ordered_down<17, 16, 1, 2>) inkling_mpp_ordered_down<17, 16, 1, 2>;
template [[host_name("inkling_ordered_down_17_8")]] kernel decltype(inkling_mpp_ordered_down<17, 8, 1, 2>) inkling_mpp_ordered_down<17, 8, 1, 2>;

// Build a histogram and destination ordinal together at 256 routes per group.
kernel void inkling_histogram_mpp_routes(
    device const uint* indices [[buffer(0)]],
    device uint* blockCounts [[buffer(1)]],
    device uint* routeOrdinals [[buffer(2)]],
    constant uint& routes [[buffer(3)]],
    uint block [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup atomic_uint counts[inkExpertCount];
    if (tid < inkExpertCount) atomic_store_explicit(counts + tid, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint route = block * 256 + tid;
    if (route < routes) {
        routeOrdinals[route] = atomic_fetch_add_explicit(counts + indices[route], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < inkExpertCount) {
        blockCounts[block * inkExpertCount + tid] = atomic_load_explicit(counts + tid, memory_order_relaxed);
    }
}

kernel void inkling_plan_histogram_mpp_routes(
    device uint* counts [[buffer(0)]],
    device int4* tiles [[buffer(1)]],
    device uint* indirect [[buffer(2)]],
    device uint2* rowBounds [[buffer(3)]],
    constant uint& blocks [[buffer(4)]],
    constant uint* bucketOffsets [[buffer(5)]],
    uint expert [[thread_position_in_threadgroup]]) {
    threadgroup uint countsByExpert[inkExpertCount];
    uint total = 0;
    for (uint block = 0; block < blocks; ++block) {
        uint address = block * inkExpertCount + expert;
        uint count = counts[address];
        counts[address] = total;
        total += count;
    }
    countsByExpert[expert] = total;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (expert != 0) return;

    uint unpadded = 0, padded = 0;
    uint tileCounts[5] = {};
    for (uint e = 0; e < inkExpertCount; ++e) {
        rowBounds[e] = uint2(unpadded, padded);
        uint remaining = countsByExpert[e];
        unpadded += remaining;
        for (uint bucket = 0; bucket < 5; ++bucket) {
            uint size = inkExpertTileRows[bucket];
            while (remaining > inkExpertTileThreshold[bucket]) {
                uint active = min(remaining, size);
                tiles[bucketOffsets[bucket] + tileCounts[bucket]++] = int4(e, padded, active, 0);
                padded += size;
                remaining -= active;
            }
        }
    }
    rowBounds[inkExpertCount] = uint2(unpadded, padded);
    for (uint bucket = 0; bucket < 5; ++bucket) {
        indirect[bucket * 3] = tileCounts[bucket];
        indirect[bucket * 3 + 1] = 36;
        indirect[bucket * 3 + 2] = 1;
    }
}

kernel void inkling_pack_histogram_mpp_routes(
    device const bfloat4* input [[buffer(0)]],
    device const uint* indices [[buffer(1)]],
    device const uint* blockOffsets [[buffer(2)]],
    device const uint* routeOrdinals [[buffer(3)]],
    device const uint2* bounds [[buffer(4)]],
    device half4* padded [[buffer(5)]],
    device uint* originalRoutes [[buffer(6)]],
    constant uint& routes [[buffer(7)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]]) {
    constexpr uint columns = inkExpertWidth / 4;
    if (row < routes) {
        uint expert = indices[row];
        uint dest = bounds[expert].y + blockOffsets[(row / 256) * inkExpertCount + expert]
                  + routeOrdinals[row];
        if (tid == 0) originalRoutes[dest] = row;
        uint token = row / 8;
        for (uint col = tid; col < columns; col += 128) {
            padded[dest * columns + col] = half4(input[token * columns + col]);
        }
    } else {
        uint expert = (row - routes) / 15;
        uint padding = (row - routes) % 15;
        uint start = bounds[expert].y + bounds[expert + 1].x - bounds[expert].x;
        uint dest = start + padding;
        if (dest < bounds[expert + 1].y) {
            for (uint col = tid; col < columns; col += 128) padded[dest * columns + col] = half4(0.0h);
        }
    }
}

template <int CODEC, int TM, int NTILE, int SG = 4>
kernel void inkling_mpp_hist_down(
    device const uchar* downWeight [[buffer(0)]],
    device const uchar* downScale  [[buffer(1)]],
    device const float* downOuter  [[buffer(2)]],
    device half* HS                [[buffer(3)]],
    device bfloat* YE              [[buffer(4)]],
    device const int4* tiles       [[buffer(5)]],
    device const uint* order      [[buffer(6)]],
    uint2 tg  [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]]) {
    constexpr int TN = 64, TK = 64;
    threadgroup half sB[TN * TK];

    const int4 tl = tiles[tg.x];
    const int e = tl.x, row0 = tl.y;
    const int d0 = int(tg.y) * TN;
    const float outer = (CODEC == 15 || CODEC == 17) ? (downOuter[e] * 2688.0f) / 2688.0f : 0.0f;
    const int br = SG == 2 ? int(tid) : int(tid >> 1);
    const int hi = SG == 2 ? 0 : int(tid & 1u);
    const int row = e * 2304 + d0 + br;

    tensor<device half,  dextents<int32_t, 2>, tensor_inline> tH(HS, dextents<int32_t, 2>(1152, 1 << 24));

    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tB(sB, dextents<int32_t, 2>(TK, TN));
    constexpr auto desc = matmul2d_descriptor(TM, TN, TK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<SG>> op;
    auto tA0 = tH.template slice<TK, TM>(0, row0);
    auto acc0 = op.template get_destination_cooperative_tensor<decltype(tA0), decltype(tB), float>();
    auto acc1 = op.template get_destination_cooperative_tensor<decltype(tA0), decltype(tB), float>();
    for (uint16_t i = 0; i < acc0.get_capacity(); ++i) {
        if (acc0.is_valid_element(i)) {
            acc0[i] = 0.0f;
            if constexpr (NTILE == 2) acc1[i] = 0.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int k0 = 0; k0 < 1152; k0 += TK) {
        threadgroup half4* dest = reinterpret_cast<threadgroup half4*>(sB + br * TK + hi * 32);
        if constexpr ((CODEC == 15 || CODEC == 17)) {
            mpp_dec_sf4_32<CODEC != 17>(downWeight, downScale, outer, 576, 72, row, k0, hi, dest);
            if constexpr (SG == 2) mpp_dec_sf4_32<CODEC != 17>(downWeight, downScale, outer, 576, 72, row, k0, 1, dest + 8);
        } else {
            mpp_dec_mx8_32(downWeight, downScale, 1152, 36, row, k0, hi, dest);
            if constexpr (SG == 2) mpp_dec_mx8_32(downWeight, downScale, 1152, 36, row, k0, 1, dest + 8);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto mA0 = tH.template slice<TK, TM>(k0, row0);
        op.run(mA0, tB, acc0);
        if constexpr (NTILE == 2) {
            auto mA1 = tH.template slice<TK, TM>(k0, row0 + TM);
            op.run(mA1, tB, acc1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint16_t i = 0; i < acc0.get_capacity(); ++i) {
        if (!acc0.is_valid_element(i)) continue;
        const auto xy = acc0.get_multidimensional_index(i);
        const int col = d0 + int(xy[0]);
        const int m = int(xy[1]);
        if (m < tl.z) YE[(size_t)order[row0 + m] * 2304 + col] = bfloat(acc0[i]);
        if constexpr (NTILE == 2) {
            if (m + TM < tl.z) YE[(size_t)order[row0 + TM + m] * 2304 + col] = bfloat(acc1[i]);
        }
    }
}

template [[host_name("inkling_hist_down_15_128")]] kernel decltype(inkling_mpp_hist_down<15, 64, 2, 4>) inkling_mpp_hist_down<15, 64, 2, 4>;
template [[host_name("inkling_hist_down_15_64")]] kernel decltype(inkling_mpp_hist_down<15, 64, 1, 4>) inkling_mpp_hist_down<15, 64, 1, 4>;
template [[host_name("inkling_hist_down_15_32")]] kernel decltype(inkling_mpp_hist_down<15, 32, 1, 2>) inkling_mpp_hist_down<15, 32, 1, 2>;
template [[host_name("inkling_hist_down_15_16")]] kernel decltype(inkling_mpp_hist_down<15, 16, 1, 2>) inkling_mpp_hist_down<15, 16, 1, 2>;
template [[host_name("inkling_hist_down_15_8")]] kernel decltype(inkling_mpp_hist_down<15, 8, 1, 2>) inkling_mpp_hist_down<15, 8, 1, 2>;
template [[host_name("inkling_hist_down_16_128")]] kernel decltype(inkling_mpp_hist_down<16, 64, 2, 4>) inkling_mpp_hist_down<16, 64, 2, 4>;
template [[host_name("inkling_hist_down_16_64")]] kernel decltype(inkling_mpp_hist_down<16, 64, 1, 4>) inkling_mpp_hist_down<16, 64, 1, 4>;
template [[host_name("inkling_hist_down_16_32")]] kernel decltype(inkling_mpp_hist_down<16, 32, 1, 2>) inkling_mpp_hist_down<16, 32, 1, 2>;
template [[host_name("inkling_hist_down_16_16")]] kernel decltype(inkling_mpp_hist_down<16, 16, 1, 2>) inkling_mpp_hist_down<16, 16, 1, 2>;
template [[host_name("inkling_hist_down_16_8")]] kernel decltype(inkling_mpp_hist_down<16, 8, 1, 2>) inkling_mpp_hist_down<16, 8, 1, 2>;
template [[host_name("inkling_hist_down_17_128")]] kernel decltype(inkling_mpp_hist_down<17, 64, 2, 4>) inkling_mpp_hist_down<17, 64, 2, 4>;
template [[host_name("inkling_hist_down_17_64")]] kernel decltype(inkling_mpp_hist_down<17, 64, 1, 4>) inkling_mpp_hist_down<17, 64, 1, 4>;
template [[host_name("inkling_hist_down_17_32")]] kernel decltype(inkling_mpp_hist_down<17, 32, 1, 2>) inkling_mpp_hist_down<17, 32, 1, 2>;
template [[host_name("inkling_hist_down_17_16")]] kernel decltype(inkling_mpp_hist_down<17, 16, 1, 2>) inkling_mpp_hist_down<17, 16, 1, 2>;
template [[host_name("inkling_hist_down_17_8")]] kernel decltype(inkling_mpp_hist_down<17, 8, 1, 2>) inkling_mpp_hist_down<17, 8, 1, 2>;
)metal";
