// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

// Sample 2: FP16 GEMM with [mc, kc, kb, mb] (kb = 32, mb = 32 -> internal [4, 8, 32])
//   Demonstrates:
//   - Packing A & B using flat equivalent layout TileLayout<C<32>, R<32>>
//   - Zero-cost compile-time Coalesce implicit conversion into TileLayout<C<4>, C<8>, R<32>>
//   - Sub-tile stepping over k4 in [0, 4) and k8 in [0, 8) inside the micro-kernel

#include "tensor_types.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

using namespace mlir::speir;

namespace {

// Kernel-facing folded views: [mc, kc, 4, 8, 32] & [nc, kc, 4, 8, 32]
using F16A_4x8x32 = ConstAlignedPackedPtr<fp16_t, TileLayout<C<4>, C<8>, R<32>>, 64, RowMajor>;
using F16B_4x8x32 = ConstAlignedPackedPtr<fp16_t, TileLayout<C<4>, C<8>, R<32>>, 64, RowMajor>;
using F16C_32x32  = AlignedPackedPtr<fp16_t,      Tile2D<32, 32>,                64, RowMajor>;

void gemm_kernel_f16_4x8x32(
    F16A_4x8x32 a,
    F16B_4x8x32 b,
    F16C_32x32 c,
    size_t mc,
    size_t nc,
    size_t kc
) {
    static_assert(F16A_4x8x32::tile_c == F16B_4x8x32::tile_c); // kb = 32
    static_assert(F16A_4x8x32::tile_r == F16C_32x32::tile_r);  // mb = 32
    static_assert(F16B_4x8x32::tile_r == F16C_32x32::tile_c);  // nb = 32

    for (size_t mi = 0; mi < mc; ++mi) {
        for (size_t ni = 0; ni < nc; ++ni) {
            float acc[32][32] = {};

            for (size_t ki = 0; ki < kc; ++ki) {
                // Outer K-step: 4 micro-panels of [8(K), 32(M/N)]
                for (size_t k4 = 0; k4 < 4; ++k4) {
                    const fp16_t * __restrict__ a_8x32 = a.subtile_ptr(mi, ki, mc, kc, k4);
                    const fp16_t * __restrict__ b_8x32 = b.subtile_ptr(ni, ki, nc, kc, k4);

                    // Inner K-step: outer product of contiguous length-32 M/N vectors
                    for (size_t k8 = 0; k8 < 8; ++k8) {
                        const fp16_t * a_vec = a_8x32 + k8 * 32;
                        const fp16_t * b_vec = b_8x32 + k8 * 32;
                        for (size_t m = 0; m < 32; ++m) {
                            const float av = static_cast<float>(a_vec[m]);
                            for (size_t n = 0; n < 32; ++n) {
                                acc[m][n] += av * static_cast<float>(b_vec[n]);
                            }
                        }
                    }
                }
            }

            fp16_t * __restrict__ c_tile = c.tile_ptr(mi, ni, mc, nc);
            for (size_t m = 0; m < 32; ++m) {
                for (size_t n = 0; n < 32; ++n) {
                    c_tile[m * 32 + n] = fp16_t(acc[m][n]);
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
    constexpr size_t M = 45, N = 39, K = 70;
    const TileGrid a_grid = F16A_4x8x32::tile_grid(M, K);
    const TileGrid b_grid = F16B_4x8x32::tile_grid(N, K);
    const size_t mc = a_grid.rows, nc = b_grid.rows, kc = a_grid.cols;

    std::vector<fp16_t> a_src(M * K);
    std::vector<fp16_t> b_src(N * K);
    for (size_t i = 0; i < a_src.size(); ++i) a_src[i] = fp16_t(static_cast<float>(static_cast<int>(i % 9) - 4) * 0.125f);
    for (size_t i = 0; i < b_src.size(); ++i) b_src[i] = fp16_t(static_cast<float>(static_cast<int>(i % 5) - 2) * 0.25f);

    void * a_buf = alloc_aligned(64, F16A_4x8x32::required_bytes(M, K));
    void * b_buf = alloc_aligned(64, F16B_4x8x32::required_bytes(N, K));
    void * c_buf = alloc_aligned(64, F16C_32x32::required_bytes(M, N));

    // Pack producer uses the simpler flat layout TileLayout<C<32>, R<32>>
    auto a_flat = AlignedPackedPtr<fp16_t, TileLayout<C<32>, R<32>>, 64, RowMajor>::from_raw(a_buf);
    auto b_flat = AlignedPackedPtr<fp16_t, TileLayout<C<32>, R<32>>, 64, RowMajor>::from_raw(b_buf);
    auto c      = F16C_32x32::from_raw(c_buf);

    pack_matrix_ref(a_src.data(), M, K, K, a_flat);
    pack_matrix_ref(b_src.data(), N, K, K, b_flat);

    // Compile-time Coalesce proves TileLayout<C<32>, R<32>> == TileLayout<C<4>, C<8>, R<32>>:
    // zero-cost implicit conversion directly into the folded kernel!
    gemm_kernel_f16_4x8x32(a_flat, b_flat, c, mc, nc, kc);

    std::vector<fp16_t> c_dst(M * N);
    unpack_matrix_ref(c, M, N, N, c_dst.data());

    for (size_t m = 0; m < M; ++m) {
        for (size_t n = 0; n < N; ++n) {
            float ref = 0.0f;
            for (size_t k = 0; k < K; ++k) {
                ref += static_cast<float>(a_src[m * K + k]) * static_cast<float>(b_src[n * K + k]);
            }
            const float got = static_cast<float>(c_dst[m * N + n]);
            CHECK(std::fabs(got - static_cast<float>(fp16_t(ref))) < 1e-2f);
        }
    }

    std::free(a_buf);
    std::free(b_buf);
    std::free(c_buf);
    std::printf("[PASS] gemm_f16_4x8x32 (%zux%zux%zu)\n", M, N, K);
    return 0;
}
