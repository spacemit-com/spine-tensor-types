// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

// Sample 5: Asymmetric Quantization (Q4_1 / AWQ) & Two-Level Scaling (NVFP4 + Super-Block)
//   Part A: Asymmetric W4A16 GEMM (fp16_t A x uint4x2_t Q4_1 B -> fp32 C)
//           One templated kernel runs on BOTH AoS (20B ScaleFirst) and SoA (AsymBlockScaledPtr)
//   Part B: NVFP4 Two-Level GEMM (fp16_t A x GlobalScaledPtr<int4x2_t + fp8_e4m3_t + float>)
//   Part C: Hierarchical Super-Block W4A16 GEMM (sub 1x32 uint8_t + super 1x256 fp16_t)
//           One templated kernel runs on BOTH AoS (138B ScaleFirst) and SoA (TwoLevelBlockScaledPtr)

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

// ============================================================================
// Part A: Asymmetric W4A16 GEMM (Q4_1: w = q * scale + min, group = 1x32)
// ============================================================================
using Q4_1_AoS_Spec = AsymScaledTileSpec<
    uint4x2_t, Tile2D<1, 16>,
    fp16_t,    Tile2D<1, 1>,
    fp16_t,    Tile2D<1, 1>,
    1, 32, alignof(fp16_t), TileOrder::ScaleFirst
>;
static_assert(Q4_1_AoS_Spec::tile_bytes == 20 && Q4_1_AoS_Spec::tile_c == 32);

using Q4_1_AoS = ConstAsymScaledTilePtr<Q4_1_AoS_Spec, RowMajor>;
using Q4_1_SoA = AsymBlockScaledPtr<
    ConstPackedPtr<uint4x2_t, Tile2D<1, 16>, RowMajor>,
    ConstPackedPtr<fp16_t,    Tile2D<1, 1>,  RowMajor>,
    ConstPackedPtr<fp16_t,    Tile2D<1, 1>,  RowMajor>,
    1, 32
>;

using AsymA = ConstPackedPtr<fp16_t, Tile2D<1, 32>, RowMajor>;
using OutC  = PackedPtr<float, Tile2D<1, 1>, RowMajor>;

// Unified kernel for SoA & AoS asymmetric quantized weights
template <typename AsymWeight>
void gemm_kernel_w4a16_asym(AsymA a, AsymWeight b, OutC c, size_t M, size_t N, size_t kc) {
    static_assert(AsymA::tile_c == AsymWeight::tile_c); // 32 == 32 logical K

    for (size_t m = 0; m < M; ++m) {
        for (size_t n = 0; n < N; ++n) {
            float acc = 0.0f;
            for (size_t ki = 0; ki < kc; ++ki) {
                const fp16_t *    a_vec = a.tile_ptr(m, ki, M, kc);
                const uint4x2_t * b_q4  = b.data_tile_ptr(n, ki, N, kc);
                const float       b_s   = static_cast<float>(*b.scale_tile_ptr(n, ki, N, kc));
                const float       b_min = static_cast<float>(*b.zp_tile_ptr(n, ki, N, kc));

                float dot_q = 0.0f;
                float sum_a = 0.0f;
                for (size_t j = 0; j < 16; ++j) {
                    const float a0 = static_cast<float>(a_vec[2 * j + 0]);
                    const float a1 = static_cast<float>(a_vec[2 * j + 1]);
                    dot_q += a0 * static_cast<float>(b_q4[j].low()) +
                             a1 * static_cast<float>(b_q4[j].high());
                    sum_a += a0 + a1;
                }
                acc += dot_q * b_s + sum_a * b_min;
            }
            *c.tile_ptr(m, n, M, N) = acc;
        }
    }
}

void run_asym_q4_1_sample() {
    constexpr size_t M = 6, N = 12, K = 64;
    constexpr size_t kc = K / 32;

    std::vector<fp16_t> a_src(M * K);
    for (size_t i = 0; i < a_src.size(); ++i) a_src[i] = fp16_t(static_cast<float>(static_cast<int>(i % 7) - 3) * 0.25f);

    // Allocate AoS and SoA weight buffers via required_bytes()
    void * b_aos_buf = alloc_aligned(64, Q4_1_AoS::required_bytes(N, K));
    const auto soa_req = Q4_1_SoA::required_bytes(N, K);
    void * b_soa_d = alloc_aligned(64, soa_req.data_bytes);
    void * b_soa_s = alloc_aligned(64, soa_req.scale_bytes);
    void * b_soa_z = alloc_aligned(64, soa_req.zp_bytes);
    void * c_aos_buf = alloc_aligned(64, OutC::required_bytes(M, N));
    void * c_soa_buf = alloc_aligned(64, OutC::required_bytes(M, N));

    auto b_aos_mut = AsymScaledTilePtr<Q4_1_AoS_Spec>::from_raw(b_aos_buf);
    auto b_d_mut   = PackedPtr<uint4x2_t, Tile2D<1, 16>>::from_raw(b_soa_d);
    auto b_s_mut   = PackedPtr<fp16_t,    Tile2D<1, 1>>::from_raw(b_soa_s);
    auto b_z_mut   = PackedPtr<fp16_t,    Tile2D<1, 1>>::from_raw(b_soa_z);

    for (size_t n = 0; n < N; ++n) {
        for (size_t ki = 0; ki < kc; ++ki) {
            const fp16_t sc = static_cast<fp16_t>(0.125f * static_cast<float>((n + ki) % 4 + 1));
            const fp16_t mn = static_cast<fp16_t>(-0.25f * static_cast<float>((n * 2 + ki) % 3 + 1));
            *b_aos_mut.scale_tile_ptr(n, ki, N, kc) = sc;
            *b_aos_mut.zp_tile_ptr(n, ki, N, kc)    = mn;
            *b_s_mut.tile_ptr(n, ki, N, kc)         = sc;
            *b_z_mut.tile_ptr(n, ki, N, kc)         = mn;

            uint4x2_t * aq = b_aos_mut.data_tile_ptr(n, ki, N, kc);
            uint4x2_t * sq = b_d_mut.tile_ptr(n, ki, N, kc);
            for (size_t j = 0; j < 16; ++j) {
                const uint4x2_t p = uint4x2_t::pack(static_cast<uint8_t>((n + j) % 16),
                                                    static_cast<uint8_t>((n + j + 3) % 16));
                aq[j] = p;
                sq[j] = p;
            }
        }
    }

    AsymA a_ptr(a_src.data());
    auto c_aos = OutC::from_raw(c_aos_buf);
    auto c_soa = OutC::from_raw(c_soa_buf);

    gemm_kernel_w4a16_asym(a_ptr, Q4_1_AoS(b_aos_mut), c_aos, M, N, kc);
    gemm_kernel_w4a16_asym(a_ptr, Q4_1_SoA(b_d_mut, b_s_mut, b_z_mut), c_soa, M, N, kc);

    for (size_t m = 0; m < M; ++m) {
        for (size_t n = 0; n < N; ++n) {
            float ref = 0.0f;
            for (size_t ki = 0; ki < kc; ++ki) {
                const float sc = 0.125f * static_cast<float>((n + ki) % 4 + 1);
                const float mn = -0.25f * static_cast<float>((n * 2 + ki) % 3 + 1);
                for (size_t j = 0; j < 16; ++j) {
                    const float w0 = static_cast<float>((n + j) % 16) * sc + mn;
                    const float w1 = static_cast<float>((n + j + 3) % 16) * sc + mn;
                    ref += static_cast<float>(a_src[m * K + ki * 32 + 2 * j + 0]) * w0 +
                           static_cast<float>(a_src[m * K + ki * 32 + 2 * j + 1]) * w1;
                }
            }
            CHECK(std::fabs(*c_aos.tile_ptr(m, n, M, N) - ref) < 1e-2f);
            CHECK(std::fabs(*c_soa.tile_ptr(m, n, M, N) - ref) < 1e-2f);
        }
    }

    std::free(b_aos_buf); std::free(b_soa_d); std::free(b_soa_s); std::free(b_soa_z);
    std::free(c_aos_buf); std::free(c_soa_buf);
    std::printf("[PASS] gemm_w4a16_asym_q4_1 SoA & AoS (%zux%zux%zu)\n", M, N, K);
}

// ============================================================================
// Part B: NVFP4 Two-Level GEMM (Per-16 FP8 E4M3 + Per-Tensor Global FP32)
// ============================================================================
using NVFP4_Weight = GlobalScaledPtr<
    BlockScaledPtr<
        ConstPackedPtr<int4x2_t,   Tile2D<1, 8>, RowMajor>, // 8 bytes = 16 logical 4-bit weights
        ConstPackedPtr<fp8_e4m3_t, Tile2D<1, 1>, RowMajor>, // 1 FP8 scale per 1x16 group
        1, 16
    >,
    float
>;
using NVFP4_A = ConstPackedPtr<fp16_t, Tile2D<1, 16>, RowMajor>;

void gemm_kernel_nvfp4(NVFP4_A a, NVFP4_Weight b, OutC c, size_t M, size_t N, size_t kc) {
    static_assert(NVFP4_A::tile_c == NVFP4_Weight::tile_c); // 16 == 16 logical K

    for (size_t m = 0; m < M; ++m) {
        for (size_t n = 0; n < N; ++n) {
            float acc = 0.0f;
            for (size_t ki = 0; ki < kc; ++ki) {
                const fp16_t *   a_vec = a.tile_ptr(m, ki, M, kc);
                const int4x2_t * b_q4  = b.data_tile_ptr(n, ki, N, kc);
                const float      s_loc = decode_fp8_e4m3(*b.scale_tile_ptr(n, ki, N, kc));

                float dot = 0.0f;
                for (size_t j = 0; j < 8; ++j) {
                    dot += static_cast<float>(a_vec[2 * j + 0]) * static_cast<float>(b_q4[j].low()) +
                           static_cast<float>(a_vec[2 * j + 1]) * static_cast<float>(b_q4[j].high());
                }
                acc += dot * s_loc;
            }
            // Apply second-level per-tensor global scale once at epilogue
            *c.tile_ptr(m, n, M, N) = acc * b.global_scale;
        }
    }
}

void run_nvfp4_sample() {
    constexpr size_t M = 4, N = 8, K = 64;
    constexpr size_t kc = K / 16;
    constexpr float global_scale = 0.0625f;

    std::vector<fp16_t> a_src(M * K);
    for (size_t i = 0; i < a_src.size(); ++i) a_src[i] = fp16_t(static_cast<float>(static_cast<int>(i % 5) - 2) * 0.5f);

    const auto w_req = NVFP4_Weight::required_bytes(N, K);
    void * w_d_buf = alloc_aligned(64, w_req.data_bytes);
    void * w_s_buf = alloc_aligned(64, w_req.scale_bytes);
    void * c_buf   = alloc_aligned(64, OutC::required_bytes(M, N));

    auto w_d = PackedPtr<int4x2_t,   Tile2D<1, 8>>::from_raw(w_d_buf);
    auto w_s = PackedPtr<fp8_e4m3_t, Tile2D<1, 1>>::from_raw(w_s_buf);
    const uint8_t fp8_scales[4] = { 0x38, 0x3C, 0x40, 0x34 }; // 1.0, 1.5, 2.0, 0.75

    for (size_t n = 0; n < N; ++n) {
        for (size_t ki = 0; ki < kc; ++ki) {
            *w_s.tile_ptr(n, ki, N, kc) = fp8_e4m3_t{ fp8_scales[(n + ki) % 4] };
            int4x2_t * q = w_d.tile_ptr(n, ki, N, kc);
            for (size_t j = 0; j < 8; ++j) {
                q[j] = int4x2_t::pack(static_cast<int8_t>(((n + j) % 15) - 7),
                                      static_cast<int8_t>(((n + j + 4) % 15) - 7));
            }
        }
    }

    NVFP4_A a_ptr(a_src.data());
    NVFP4_Weight b_ptr(NVFP4_Weight::inner_ptr_t(w_d, w_s), global_scale);
    auto c_ptr = OutC::from_raw(c_buf);
    gemm_kernel_nvfp4(a_ptr, b_ptr, c_ptr, M, N, kc);

    for (size_t m = 0; m < M; ++m) {
        for (size_t n = 0; n < N; ++n) {
            float ref = 0.0f;
            for (size_t ki = 0; ki < kc; ++ki) {
                const float sl = decode_fp8_e4m3(fp8_e4m3_t{ fp8_scales[(n + ki) % 4] });
                for (size_t j = 0; j < 8; ++j) {
                    const int q0 = static_cast<int>((n + j) % 15) - 7;
                    const int q1 = static_cast<int>((n + j + 4) % 15) - 7;
                    ref += (static_cast<float>(a_src[m * K + ki * 16 + 2 * j + 0]) * q0 +
                            static_cast<float>(a_src[m * K + ki * 16 + 2 * j + 1]) * q1) * sl;
                }
            }
            ref *= global_scale;
            CHECK(std::fabs(*c_ptr.tile_ptr(m, n, M, N) - ref) < 1e-2f);
        }
    }

    std::free(w_d_buf); std::free(w_s_buf); std::free(c_buf);
    std::printf("[PASS] gemm_nvfp4_global_scale (%zux%zux%zu)\n", M, N, K);
}

// ============================================================================
// Part C: Hierarchical Two-Level Super-Block GEMM (Sub 1x32 + Super 1x256)
//         One templated kernel runs on BOTH AoS (138B) and SoA (3 pointers)
// ============================================================================
using SuperBlock_AoS_Spec = TwoLevelScaledTileSpec<
    int4x2_t, TileLayout<R<1>, C<8>, C<16>>, // 8 sub-blocks x 16 bytes = 256 logical 4-bit weights
    uint8_t,  Tile2D<1, 8>,                  // 8 uint8 sub-scales (1 per 32)
    fp16_t,   Tile2D<1, 1>,                  // 1 fp16 super-scale (1 per 256)
    1, 32, 1, 256,
    alignof(fp16_t), TileOrder::ScaleFirst
>;
static_assert(SuperBlock_AoS_Spec::tile_bytes == 138 && SuperBlock_AoS_Spec::tile_c == 256);

using SuperBlock_AoS = ConstTwoLevelScaledTilePtr<SuperBlock_AoS_Spec, RowMajor>;
using SuperBlock_SoA = TwoLevelBlockScaledPtr<
    ConstPackedPtr<int4x2_t, TileLayout<R<1>, C<8>, C<16>>, RowMajor>,
    ConstPackedPtr<uint8_t,  Tile2D<1, 8>,                  RowMajor>,
    ConstPackedPtr<fp16_t,   Tile2D<1, 1>,                  RowMajor>,
    1, 32, 1, 256
>;
using SuperA = ConstPackedPtr<fp16_t, TileLayout<R<1>, C<8>, C<32>>, RowMajor>;

template <typename TwoLevelWeight>
void gemm_kernel_super_block(SuperA a, TwoLevelWeight b, OutC c, size_t M, size_t N, size_t super_kc) {
    static_assert(SuperA::tile_c == TwoLevelWeight::tile_c); // 256 == 256

    for (size_t m = 0; m < M; ++m) {
        for (size_t n = 0; n < N; ++n) {
            float acc = 0.0f;
            for (size_t sb = 0; sb < super_kc; ++sb) {
                const float     super_s = static_cast<float>(*b.super_scale_tile_ptr(n, sb, N, super_kc));
                const uint8_t * sub_s   = b.sub_scale_tile_ptr(n, sb, N, super_kc);

                float sb_acc = 0.0f;
                for (size_t g8 = 0; g8 < 8; ++g8) {
                    const fp16_t *   a_sub = a.subtile_ptr(m, sb, M, super_kc, 0, g8);
                    const int4x2_t * b_sub = b.data_subtile_ptr(n, sb, N, super_kc, 0, g8);
                    float dot = 0.0f;
                    for (size_t j = 0; j < 16; ++j) {
                        dot += static_cast<float>(a_sub[2 * j + 0]) * static_cast<float>(b_sub[j].low()) +
                               static_cast<float>(a_sub[2 * j + 1]) * static_cast<float>(b_sub[j].high());
                    }
                    sb_acc += dot * static_cast<float>(sub_s[g8]);
                }
                acc += sb_acc * super_s;
            }
            *c.tile_ptr(m, n, M, N) = acc;
        }
    }
}

void run_super_block_sample() {
    constexpr size_t M = 4, N = 8, K = 512; // 2 super-blocks of 256 along K
    constexpr size_t super_kc = K / 256;

    std::vector<fp16_t> a_src(M * K);
    for (size_t i = 0; i < a_src.size(); ++i) a_src[i] = fp16_t(static_cast<float>(static_cast<int>(i % 7) - 3) * 0.125f);

    void * b_aos_buf = alloc_aligned(64, SuperBlock_AoS::required_bytes(N, K));
    const auto soa_req = SuperBlock_SoA::required_bytes(N, K);
    void * b_soa_d   = alloc_aligned(64, soa_req.data_bytes);
    void * b_soa_sub = alloc_aligned(64, soa_req.sub_scale_bytes);
    void * b_soa_sup = alloc_aligned(64, soa_req.super_scale_bytes);
    void * c_aos_buf = alloc_aligned(64, OutC::required_bytes(M, N));
    void * c_soa_buf = alloc_aligned(64, OutC::required_bytes(M, N));

    auto b_aos_mut = TwoLevelScaledTilePtr<SuperBlock_AoS_Spec>::from_raw(b_aos_buf);
    auto b_d_mut   = PackedPtr<int4x2_t, Tile2D<1, 128>>::from_raw(b_soa_d);
    auto b_sub_mut = PackedPtr<uint8_t,  Tile2D<1, 8>>::from_raw(b_soa_sub);
    auto b_sup_mut = PackedPtr<fp16_t,   Tile2D<1, 1>>::from_raw(b_soa_sup);

    for (size_t n = 0; n < N; ++n) {
        for (size_t sb = 0; sb < super_kc; ++sb) {
            const fp16_t sup_s = static_cast<fp16_t>(0.0625f * static_cast<float>((n + sb) % 4 + 1));
            *b_aos_mut.super_scale_tile_ptr(n, sb, N, super_kc) = sup_s;
            *b_sup_mut.tile_ptr(n, sb, N, super_kc)             = sup_s;

            uint8_t *  a_sub = b_aos_mut.sub_scale_tile_ptr(n, sb, N, super_kc);
            uint8_t *  s_sub = b_sub_mut.tile_ptr(n, sb, N, super_kc);
            int4x2_t * a_q   = b_aos_mut.data_tile_ptr(n, sb, N, super_kc);
            int4x2_t * s_q   = b_d_mut.tile_ptr(n, sb, N, super_kc);

            for (size_t g8 = 0; g8 < 8; ++g8) {
                const uint8_t sv = static_cast<uint8_t>((n + sb + g8) % 5 + 1);
                a_sub[g8] = sv;
                s_sub[g8] = sv;
                for (size_t j = 0; j < 16; ++j) {
                    const int4x2_t p = int4x2_t::pack(static_cast<int8_t>(((n + g8 + j) % 15) - 7),
                                                      static_cast<int8_t>(((n + g8 + j + 5) % 15) - 7));
                    a_q[g8 * 16 + j] = p;
                    s_q[g8 * 16 + j] = p;
                }
            }
        }
    }

    // Flat Tile2D<1, 256> implicitly coalesces to TileLayout<R<1>, C<8>, C<32>>!
    ConstPackedPtr<fp16_t, Tile2D<1, 256>> a_flat(a_src.data());
    auto c_aos = OutC::from_raw(c_aos_buf);
    auto c_soa = OutC::from_raw(c_soa_buf);

    // Flat Tile2D<1, 128> SoA data also implicitly coalesces into TileLayout<R<1>, C<8>, C<16>>!
    gemm_kernel_super_block(a_flat, SuperBlock_AoS(b_aos_mut), c_aos, M, N, super_kc);
    gemm_kernel_super_block(a_flat, SuperBlock_SoA(b_d_mut, b_sub_mut, b_sup_mut), c_soa, M, N, super_kc);

    for (size_t m = 0; m < M; ++m) {
        for (size_t n = 0; n < N; ++n) {
            float ref = 0.0f;
            for (size_t sb = 0; sb < super_kc; ++sb) {
                const float sup_s = 0.0625f * static_cast<float>((n + sb) % 4 + 1);
                for (size_t g8 = 0; g8 < 8; ++g8) {
                    const float sv = static_cast<float>((n + sb + g8) % 5 + 1);
                    for (size_t j = 0; j < 16; ++j) {
                        const int q0 = static_cast<int>((n + g8 + j) % 15) - 7;
                        const int q1 = static_cast<int>((n + g8 + j + 5) % 15) - 7;
                        const size_t k_base = sb * 256 + g8 * 32 + 2 * j;
                        ref += (static_cast<float>(a_src[m * K + k_base + 0]) * q0 +
                                static_cast<float>(a_src[m * K + k_base + 1]) * q1) * sv * sup_s;
                    }
                }
            }
            CHECK(std::fabs(*c_aos.tile_ptr(m, n, M, N) - ref) < 1e-1f);
            CHECK(std::fabs(*c_soa.tile_ptr(m, n, M, N) - ref) < 1e-1f);
        }
    }

    std::free(b_aos_buf); std::free(b_soa_d); std::free(b_soa_sub); std::free(b_soa_sup);
    std::free(c_aos_buf); std::free(c_soa_buf);
    std::printf("[PASS] gemm_super_block_two_level SoA & AoS (%zux%zux%zu)\n", M, N, K);
}

} // namespace

int main() {
    run_asym_q4_1_sample();
    run_nvfp4_sample();
    run_super_block_sample();
    return 0;
}
