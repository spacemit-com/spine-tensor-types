// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

// Sample 4: Mixed FP8 (E4M3 x E5M2) Coarse Block-Scale GEMM & W4A16 (uint4x2_t Q4_0 AoS) GEMM
//   Part A: fp8_e4m3_t A (tile 16x32, group 1x128) x fp8_e5m2_t B (tile 32x32, group 128x128) -> fp32 C
//   Part B: fp16_t A (tile 1x32) x uint4x2_t Q4_0 AoS B (18B ScaleFirst tile, group 1x32) -> fp32 C

#include "tensor_types.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

using namespace mlir::speir;

namespace {

#define CHECK(cond)                                                              \
    do {                                                                         \
        if (!(cond)) {                                                           \
            std::fprintf(stderr, "CHECK failed at %s:%d: %s\n",                  \
                         __FILE__, __LINE__, #cond);                             \
            std::abort();                                                        \
        }                                                                        \
    } while (0)

void * alloc_aligned(size_t align, size_t bytes) {
    const size_t sz = std::max(align, detail::align_up(bytes, align));
    void * p = std::aligned_alloc(align, sz);
    CHECK(p != nullptr);
    std::memset(p, 0, sz);
    return p;
}

// Simple normal-number FP8 decode helpers for sample verification
float decode_fp8_e4m3(fp8_e4m3_t v) {
    const int sign = (v.bits >> 7) & 1;
    const int exp  = (v.bits >> 3) & 0xF;
    const int mant = v.bits & 0x7;
    if (exp == 0 && mant == 0) return 0.0f;
    const float val = (exp == 0)
        ? std::ldexp(static_cast<float>(mant) / 8.0f, -6)
        : std::ldexp(1.0f + static_cast<float>(mant) / 8.0f, exp - 7);
    return sign ? -val : val;
}

float decode_fp8_e5m2(fp8_e5m2_t v) {
    const int sign = (v.bits >> 7) & 1;
    const int exp  = (v.bits >> 2) & 0x1F;
    const int mant = v.bits & 0x3;
    if (exp == 0 && mant == 0) return 0.0f;
    const float val = (exp == 0)
        ? std::ldexp(static_cast<float>(mant) / 4.0f, -14)
        : std::ldexp(1.0f + static_cast<float>(mant) / 4.0f, exp - 15);
    return sign ? -val : val;
}

// ============================================================================
// Part A: Mixed FP8 (fp8_e4m3_t x fp8_e5m2_t) Coarse Block-Scale GEMM (SoA)
// ============================================================================
using FP8A_E4M3 = BlockScaledPtr<
    ConstPackedPtr<fp8_e4m3_t, Tile2D<16, 32>, RowMajor>, // 16x32 data tile
    ConstPackedPtr<float,      Tile2D<16, 1>,  RowMajor>, // 1x128 group -> 4 K-tiles share 1 scale per row
    1, 128
>;
using FP8B_E5M2 = BlockScaledPtr<
    ConstPackedPtr<fp8_e5m2_t, Tile2D<32, 32>, RowMajor>, // 32x32 data tile
    ConstPackedPtr<float,      Tile2D<1, 1>,   RowMajor>, // 128x128 group -> 4x4 tiles share 1 scalar scale
    128, 128
>;
using OutC_16x32 = PackedPtr<float, Tile2D<16, 32>, RowMajor>;

static_assert(FP8A_E4M3::scale_div_r == 1 && FP8A_E4M3::scale_div_c == 4);
static_assert(FP8B_E5M2::scale_div_r == 4 && FP8B_E5M2::scale_div_c == 4);

void gemm_kernel_fp8_e4m3_e5m2(
    FP8A_E4M3 a,
    FP8B_E5M2 b,
    OutC_16x32 c,
    size_t mc,
    size_t nc,
    size_t kc
) {
    static_assert(FP8A_E4M3::tile_c == FP8B_E5M2::tile_c); // K tile = 32
    static_assert(FP8A_E4M3::tile_r == OutC_16x32::tile_r); // M tile = 16
    static_assert(FP8B_E5M2::tile_r == OutC_16x32::tile_c); // N tile = 32

    for (size_t mi = 0; mi < mc; ++mi) {
        for (size_t ni = 0; ni < nc; ++ni) {
            float acc[16][32] = {};

            for (size_t ki = 0; ki < kc; ++ki) {
                const fp8_e4m3_t * __restrict__ a_tile = a.data_tile_ptr(mi, ki, mc, kc);
                const fp8_e5m2_t * __restrict__ b_tile = b.data_tile_ptr(ni, ki, nc, kc);

                // Automatic coarse-grained scale lookup:
                //   a_scales: indexed by (mi, ki / 4) -> 16 row scales
                //   b_scale:  indexed by (ni / 4, ki / 4) -> 1 shared block scale
                const float * __restrict__ a_scales = a.scale_tile_ptr(mi, ki, mc, kc);
                const float                b_scale  = *b.scale_tile_ptr(ni, ki, nc, kc);

                for (size_t m = 0; m < 16; ++m) {
                    const float combined_scale = a_scales[m] * b_scale;
                    for (size_t n = 0; n < 32; ++n) {
                        float dot = 0.0f;
                        for (size_t k = 0; k < 32; ++k) {
                            dot += decode_fp8_e4m3(a_tile[m * 32 + k]) *
                                   decode_fp8_e5m2(b_tile[n * 32 + k]);
                        }
                        acc[m][n] += dot * combined_scale;
                    }
                }
            }

            float * __restrict__ c_tile = c.tile_ptr(mi, ni, mc, nc);
            for (size_t m = 0; m < 16; ++m) {
                for (size_t n = 0; n < 32; ++n) {
                    c_tile[m * 32 + n] = acc[m][n];
                }
            }
        }
    }
}

void run_fp8_e4m3_e5m2_sample() {
    constexpr size_t M = 32, N = 128, K = 128;
    const TileGrid ag = FP8A_E4M3::tile_grid(M, K);
    const TileGrid bg = FP8B_E5M2::tile_grid(N, K);
    const size_t mc = ag.rows, nc = bg.rows, kc = ag.cols;

    std::vector<fp8_e4m3_t> a_src(M * K);
    std::vector<fp8_e5m2_t> b_src(N * K);
    std::vector<float>      a_scales(M * 1); // K=128 -> 1 scale group per row
    std::vector<float>      b_scales(1 * 1); // 128x128 -> 1 block scale

    // Use simple normal encodings: E4M3 0x38 = 1.0, 0x3C = 1.5; E5M2 0x3C = 1.0, 0x40 = 2.0
    const uint8_t e4m3_vals[4] = { 0x38, 0x3C, 0xB8, 0x40 };
    const uint8_t e5m2_vals[4] = { 0x3C, 0x40, 0xBC, 0x38 };
    for (size_t i = 0; i < a_src.size(); ++i) a_src[i] = fp8_e4m3_t{ e4m3_vals[i % 4] };
    for (size_t i = 0; i < b_src.size(); ++i) b_src[i] = fp8_e5m2_t{ e5m2_vals[i % 4] };
    for (size_t r = 0; r < M; ++r) a_scales[r] = 0.25f * static_cast<float>((r % 4) + 1);
    b_scales[0] = 0.5f;

    const auto a_req = FP8A_E4M3::required_bytes(M, K);
    const auto b_req = FP8B_E5M2::required_bytes(N, K);
    void * a_d_buf = alloc_aligned(64, a_req.data_bytes);
    void * a_s_buf = alloc_aligned(64, a_req.scale_bytes);
    void * b_d_buf = alloc_aligned(64, b_req.data_bytes);
    void * b_s_buf = alloc_aligned(64, b_req.scale_bytes);
    void * c_buf   = alloc_aligned(64, OutC_16x32::required_bytes(M, N));

    auto a_d = PackedPtr<fp8_e4m3_t, Tile2D<16, 32>>::from_raw(a_d_buf);
    auto a_s = PackedPtr<float,      Tile2D<16, 1>>::from_raw(a_s_buf);
    auto b_d = PackedPtr<fp8_e5m2_t, Tile2D<32, 32>>::from_raw(b_d_buf);
    auto b_s = PackedPtr<float,      Tile2D<1, 1>>::from_raw(b_s_buf);
    auto c   = OutC_16x32::from_raw(c_buf);

    pack_matrix_ref(a_src.data(), M, K, K, a_d);
    pack_matrix_ref(a_scales.data(), M, 1, 1, a_s);
    pack_matrix_ref(b_src.data(), N, K, K, b_d);
    pack_matrix_ref(b_scales.data(), 1, 1, 1, b_s);

    gemm_kernel_fp8_e4m3_e5m2(FP8A_E4M3(a_d, a_s), FP8B_E5M2(b_d, b_s), c, mc, nc, kc);

    std::vector<float> c_dst(M * N);
    unpack_matrix_ref(c, M, N, N, c_dst.data());

    for (size_t m = 0; m < M; ++m) {
        for (size_t n = 0; n < N; ++n) {
            float ref = 0.0f;
            for (size_t k = 0; k < K; ++k) {
                ref += decode_fp8_e4m3(a_src[m * K + k]) * a_scales[m] *
                       decode_fp8_e5m2(b_src[n * K + k]) * b_scales[0];
            }
            CHECK(std::fabs(c_dst[m * N + n] - ref) < 1e-2f);
        }
    }

    std::free(a_d_buf); std::free(a_s_buf);
    std::free(b_d_buf); std::free(b_s_buf);
    std::free(c_buf);
    std::printf("[PASS] gemm_fp8_e4m3_e5m2 (%zux%zux%zu)\n", M, N, K);
}

// ============================================================================
// Part B: W4A16 GEMM (fp16_t A x uint4x2_t AoS Q4_0 18B B -> fp32 C)
// ============================================================================
using Q4_0_Spec = ScaledTileSpec<
    uint4x2_t, Tile2D<1, 16>, // 16 storage bytes = 32 logical 4-bit weights (pack_factor = 2)
    fp16_t,    Tile2D<1, 1>,  // 1 fp16 scale per 1x32 group
    1, 32, alignof(fp16_t), TileOrder::ScaleFirst
>;
static_assert(Q4_0_Spec::tile_bytes == 18 && Q4_0_Spec::tile_c == 32);

using W4A16_A = ConstPackedPtr<fp16_t, Tile2D<1, 32>, RowMajor>; // safe default alignof(fp16_t) == 2
using W4A16_B = ConstScaledTilePtr<Q4_0_Spec, RowMajor>;
using W4A16_C = PackedPtr<float, Tile2D<1, 1>, RowMajor>;        // safe default alignof(float) == 4

void gemm_kernel_w4a16_q4_0(W4A16_A a, W4A16_B b, W4A16_C c, size_t M, size_t N, size_t kc) {
    // Logical K matches seamlessly: fp16_t tile_c (32) == uint4x2_t logical tile_c (16 * 2 = 32)
    static_assert(W4A16_A::tile_c == W4A16_B::tile_c);

    for (size_t m = 0; m < M; ++m) {
        for (size_t n = 0; n < N; ++n) {
            float acc = 0.0f;
            for (size_t ki = 0; ki < kc; ++ki) {
                const fp16_t *    a_vec = a.tile_ptr(m, ki, M, kc);
                const uint4x2_t * b_q4  = b.data_tile_ptr(n, ki, N, kc);
                const float       b_s   = static_cast<float>(*b.scale_tile_ptr(n, ki, N, kc));

                float dot = 0.0f;
                for (size_t j = 0; j < 16; ++j) {
                    const int q0 = static_cast<int>(b_q4[j].low()) - 8;
                    const int q1 = static_cast<int>(b_q4[j].high()) - 8;
                    dot += static_cast<float>(a_vec[2 * j + 0]) * static_cast<float>(q0) +
                           static_cast<float>(a_vec[2 * j + 1]) * static_cast<float>(q1);
                }
                acc += dot * b_s;
            }
            *c.tile_ptr(m, n, M, N) = acc;
        }
    }
}

void run_w4a16_q4_0_sample() {
    constexpr size_t M = 8, N = 16, K = 64;
    constexpr size_t kc = K / 32;

    std::vector<fp16_t> a_src(M * K);
    for (size_t i = 0; i < a_src.size(); ++i) a_src[i] = fp16_t(static_cast<float>(static_cast<int>(i % 5) - 2) * 0.5f);

    void * b_buf = alloc_aligned(64, W4A16_B::required_bytes(N, K));
    void * c_buf = alloc_aligned(64, W4A16_C::required_bytes(M, N));

    auto b_mut = ScaledTilePtr<Q4_0_Spec, RowMajor>::from_raw(b_buf);
    for (size_t n = 0; n < N; ++n) {
        for (size_t ki = 0; ki < kc; ++ki) {
            *b_mut.scale_tile_ptr(n, ki, N, kc) = fp16_t(0.25f * static_cast<float>((n + ki) % 3 + 1));
            uint4x2_t * qs = b_mut.data_tile_ptr(n, ki, N, kc);
            for (size_t j = 0; j < 16; ++j) {
                uint8_t lo = static_cast<uint8_t>((n + j) % 16);
                uint8_t hi = static_cast<uint8_t>((n + j + 5) % 16);
                qs[j] = uint4x2_t::pack(lo, hi);
            }
        }
    }

    W4A16_A a_ptr(a_src.data());
    auto c_ptr = W4A16_C::from_raw(c_buf);
    gemm_kernel_w4a16_q4_0(a_ptr, b_mut, c_ptr, M, N, kc);

    // Reference check
    for (size_t m = 0; m < M; ++m) {
        for (size_t n = 0; n < N; ++n) {
            float ref = 0.0f;
            for (size_t ki = 0; ki < kc; ++ki) {
                const float s = 0.25f * static_cast<float>((n + ki) % 3 + 1);
                for (size_t j = 0; j < 16; ++j) {
                    const int q0 = static_cast<int>((n + j) % 16) - 8;
                    const int q1 = static_cast<int>((n + j + 5) % 16) - 8;
                    ref += (static_cast<float>(a_src[m * K + ki * 32 + 2 * j + 0]) * q0 +
                            static_cast<float>(a_src[m * K + ki * 32 + 2 * j + 1]) * q1) * s;
                }
            }
            CHECK(std::fabs(*c_ptr.tile_ptr(m, n, M, N) - ref) < 1e-2f);
        }
    }

    std::free(b_buf);
    std::free(c_buf);
    std::printf("[PASS] gemm_w4a16_q4_0 (%zux%zux%zu)\n", M, N, K);
}

} // namespace

int main() {
    run_fp8_e4m3_e5m2_sample();
    run_w4a16_q4_0_sample();
    return 0;
}
