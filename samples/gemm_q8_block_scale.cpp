// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

// Sample 3: INT8 x INT8 -> FP32 Block-Scaled GEMM (group = 1x32, fp16_t scale)
//   Demonstrates ONE templated micro-kernel seamlessly running on BOTH:
//   - SoA (BlockScaledPtr): separate int8 data [mc, kc, 4, 8, 32] + fp16 scale [mc, kc, 1, 32]
//   - AoS (ScaledTilePtr):  interleaved 1088B tile [data | scale] (TileOrder::DataFirst)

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

using Q8DataLayout  = TileLayout<C<4>, C<8>, R<32>>; // [4(K_hi), 8(K_lo), 32(M/N)]
using Q8ScaleLayout = TileLayout<C<1>, R<32>>;       // [1, 32] -> 1 scale per 1x32 group
using OutC_32x32    = AlignedPackedPtr<float, Tile2D<32, 32>, 64, RowMajor>;

// SoA layout types
using Q8_SoA = BlockScaledPtr<
    ConstAlignedPackedPtr<int8_t, Q8DataLayout,  64, RowMajor>,
    ConstAlignedPackedPtr<fp16_t, Q8ScaleLayout, 64, RowMajor>,
    1, 32
>;

// AoS layout types (1024B int8 + 64B fp16 = 1088B per tile, 64B aligned)
using Q8_AoS_Spec = AlignedScaledTileSpec<
    int8_t, Q8DataLayout,
    fp16_t, Q8ScaleLayout,
    1, 32, 64, TileOrder::DataFirst
>;
using Q8_AoS = ConstScaledTilePtr<Q8_AoS_Spec, RowMajor>;

// Unified kernel: works identically for SoA (BlockScaledPtr) and AoS (ScaledTilePtr)
template <typename Q8MatrixA, typename Q8MatrixB>
void gemm_kernel_q8_block_scale(
    Q8MatrixA a,
    Q8MatrixB b,
    OutC_32x32 c,
    size_t mc,
    size_t nc,
    size_t kc
) {
    static_assert(Q8MatrixA::tile_r == 32 && Q8MatrixA::tile_c == 32);
    static_assert(Q8MatrixB::tile_r == 32 && Q8MatrixB::tile_c == 32);
    static_assert(Q8MatrixA::group_r == 1 && Q8MatrixA::group_c == 32);
    static_assert(Q8MatrixB::group_r == 1 && Q8MatrixB::group_c == 32);

    for (size_t mi = 0; mi < mc; ++mi) {
        for (size_t ni = 0; ni < nc; ++ni) {
            float acc[32][32] = {};

            for (size_t ki = 0; ki < kc; ++ki) {
                const fp16_t * __restrict__ a_scales = a.scale_tile_ptr(mi, ki, mc, kc);
                const fp16_t * __restrict__ b_scales = b.scale_tile_ptr(ni, ki, nc, kc);

                int32_t tile_dot[32][32] = {};
                for (size_t k4 = 0; k4 < 4; ++k4) {
                    const int8_t * __restrict__ a_8x32 = a.data_subtile_ptr(mi, ki, mc, kc, k4);
                    const int8_t * __restrict__ b_8x32 = b.data_subtile_ptr(ni, ki, nc, kc, k4);
                    for (size_t k8 = 0; k8 < 8; ++k8) {
                        const int8_t * a_vec = a_8x32 + k8 * 32;
                        const int8_t * b_vec = b_8x32 + k8 * 32;
                        for (size_t m = 0; m < 32; ++m) {
                            const int32_t av = a_vec[m];
                            for (size_t n = 0; n < 32; ++n) {
                                tile_dot[m][n] += av * static_cast<int32_t>(b_vec[n]);
                            }
                        }
                    }
                }

                // Apply 1x32 block scales once per K-tile
                for (size_t m = 0; m < 32; ++m) {
                    const float sa = static_cast<float>(a_scales[m]);
                    for (size_t n = 0; n < 32; ++n) {
                        const float sb = static_cast<float>(b_scales[n]);
                        acc[m][n] += static_cast<float>(tile_dot[m][n]) * sa * sb;
                    }
                }
            }

            float * __restrict__ c_tile = c.tile_ptr(mi, ni, mc, nc);
            for (size_t m = 0; m < 32; ++m) {
                for (size_t n = 0; n < 32; ++n) {
                    c_tile[m * 32 + n] = acc[m][n];
                }
            }
        }
    }
}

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

} // namespace

int main() {
    constexpr size_t M = 64, N = 64, K = 64;
    constexpr size_t mc = M / 32, nc = N / 32, kc = K / 32;

    // Ground-truth quantized int8 arrays + per-(1x32) fp16 scales
    std::vector<int8_t> a_q(M * K), b_q(N * K);
    std::vector<fp16_t> a_s(M * kc), b_s(N * kc);

    for (size_t r = 0; r < M; ++r) {
        for (size_t ki = 0; ki < kc; ++ki) a_s[r * kc + ki] = fp16_t(0.125f * static_cast<float>((r + ki) % 4 + 1));
        for (size_t k = 0; k < K; ++k) a_q[r * K + k] = static_cast<int8_t>(((r * 7 + k * 3) % 15) - 7);
    }
    for (size_t r = 0; r < N; ++r) {
        for (size_t ki = 0; ki < kc; ++ki) b_s[r * kc + ki] = fp16_t(0.25f * static_cast<float>((r + ki) % 3 + 1));
        for (size_t k = 0; k < K; ++k) b_q[r * K + k] = static_cast<int8_t>(((r * 5 + k * 11) % 13) - 6);
    }

    // 1. Pack SoA buffers
    const auto a_soa_req = Q8_SoA::required_bytes(M, K);
    const auto b_soa_req = Q8_SoA::required_bytes(N, K);
    void * a_soa_d = alloc_aligned(64, a_soa_req.data_bytes);
    void * a_soa_s = alloc_aligned(64, a_soa_req.scale_bytes);
    void * b_soa_d = alloc_aligned(64, b_soa_req.data_bytes);
    void * b_soa_s = alloc_aligned(64, b_soa_req.scale_bytes);

    auto a_d_ptr = AlignedPackedPtr<int8_t, Q8DataLayout,  64>::from_raw(a_soa_d);
    auto a_s_ptr = AlignedPackedPtr<fp16_t, Q8ScaleLayout, 64>::from_raw(a_soa_s);
    auto b_d_ptr = AlignedPackedPtr<int8_t, Q8DataLayout,  64>::from_raw(b_soa_d);
    auto b_s_ptr = AlignedPackedPtr<fp16_t, Q8ScaleLayout, 64>::from_raw(b_soa_s);

    pack_matrix_ref(a_q.data(), M, K, K, a_d_ptr);
    pack_matrix_ref(a_s.data(), M, kc, kc, a_s_ptr);
    pack_matrix_ref(b_q.data(), N, K, K, b_d_ptr);
    pack_matrix_ref(b_s.data(), N, kc, kc, b_s_ptr);

    // 2. Pack AoS buffers (interleaved [data | scale] per tile)
    void * a_aos_buf = alloc_aligned(64, Q8_AoS::required_bytes(M, K));
    void * b_aos_buf = alloc_aligned(64, Q8_AoS::required_bytes(N, K));
    auto a_aos_mut = ScaledTilePtr<Q8_AoS_Spec>::from_raw(a_aos_buf);
    auto b_aos_mut = ScaledTilePtr<Q8_AoS_Spec>::from_raw(b_aos_buf);

    for (size_t mi = 0; mi < mc; ++mi) {
        for (size_t ki = 0; ki < kc; ++ki) {
            std::memcpy(a_aos_mut.data_tile_ptr(mi, ki, mc, kc), a_d_ptr.tile_ptr(mi, ki, mc, kc), Q8_AoS_Spec::data_bytes);
            std::memcpy(a_aos_mut.scale_tile_ptr(mi, ki, mc, kc), a_s_ptr.tile_ptr(mi, ki, mc, kc), Q8_AoS_Spec::scale_bytes);
        }
    }
    for (size_t ni = 0; ni < nc; ++ni) {
        for (size_t ki = 0; ki < kc; ++ki) {
            std::memcpy(b_aos_mut.data_tile_ptr(ni, ki, nc, kc), b_d_ptr.tile_ptr(ni, ki, nc, kc), Q8_AoS_Spec::data_bytes);
            std::memcpy(b_aos_mut.scale_tile_ptr(ni, ki, nc, kc), b_s_ptr.tile_ptr(ni, ki, nc, kc), Q8_AoS_Spec::scale_bytes);
        }
    }

    // 3. Run the SAME kernel on SoA and AoS (and even mixed SoA A x AoS B!)
    void * c_soa_buf = alloc_aligned(64, OutC_32x32::required_bytes(M, N));
    void * c_aos_buf = alloc_aligned(64, OutC_32x32::required_bytes(M, N));
    auto c_soa = OutC_32x32::from_raw(c_soa_buf);
    auto c_aos = OutC_32x32::from_raw(c_aos_buf);

    Q8_SoA a_soa_view(a_d_ptr, a_s_ptr);
    Q8_SoA b_soa_view(b_d_ptr, b_s_ptr);
    Q8_AoS a_aos_view = a_aos_mut;
    Q8_AoS b_aos_view = b_aos_mut;

    gemm_kernel_q8_block_scale(a_soa_view, b_soa_view, c_soa, mc, nc, kc);
    gemm_kernel_q8_block_scale(a_aos_view, b_aos_view, c_aos, mc, nc, kc);

    std::vector<float> out_soa(M * N), out_aos(M * N);
    unpack_matrix_ref(c_soa, M, N, N, out_soa.data());
    unpack_matrix_ref(c_aos, M, N, N, out_aos.data());

    // Reference verification
    for (size_t m = 0; m < M; ++m) {
        for (size_t n = 0; n < N; ++n) {
            float ref = 0.0f;
            for (size_t k = 0; k < K; ++k) {
                const float va = static_cast<float>(a_q[m * K + k]) * static_cast<float>(a_s[m * kc + (k / 32)]);
                const float vb = static_cast<float>(b_q[n * K + k]) * static_cast<float>(b_s[n * kc + (k / 32)]);
                ref += va * vb;
            }
            CHECK(std::fabs(out_soa[m * N + n] - ref) < 1e-3f);
            CHECK(std::fabs(out_aos[m * N + n] - ref) < 1e-3f);
        }
    }

    std::free(a_soa_d); std::free(a_soa_s);
    std::free(b_soa_d); std::free(b_soa_s);
    std::free(a_aos_buf); std::free(b_aos_buf);
    std::free(c_soa_buf); std::free(c_aos_buf);
    std::printf("[PASS] gemm_q8_block_scale SoA & AoS (%zux%zux%zu)\n", M, N, K);
    return 0;
}
