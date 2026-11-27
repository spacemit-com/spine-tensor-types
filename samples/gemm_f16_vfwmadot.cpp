// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

// Sample 1: FP16 x FP16 -> FP16 GEMM (C[M, N] = A[M, K] * B[N, K]^T)
//   - A: [mc, kc, 16, 8]          (2D row-major tile)
//   - B: [nc, kc, 4, 32, 2]       (VNNI / K-interleaved tile)
//   - C: [mc, nc, 2, 4, 8, 8]     (2-level folded output tile)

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

using F16A = ConstAlignedPackedPtr<fp16_t, TileLayout<R<16>, C<8>>,            64, RowMajor>;
using F16B = ConstAlignedPackedPtr<fp16_t, TileLayout<C<4>, R<32>, C<2>>,      64, RowMajor>;
using F16C = AlignedPackedPtr<fp16_t,      TileLayout<R<2>, C<4>, R<8>, C<8>>, 64, RowMajor>;

void gemm_kernel_f16f16f16_vfwmadot(
    F16A in,
    F16B weight,
    F16C out,
    size_t mc,
    size_t nc,
    size_t kc
) {
    // Compile-time logical tile dimension cross-checks across different folding ranks
    static_assert(F16A::tile_c == F16B::tile_c, "K tile mismatch"); // 8  == 4 * 2
    static_assert(F16A::tile_r == F16C::tile_r, "M tile mismatch"); // 16 == 2 * 8
    static_assert(F16B::tile_r == F16C::tile_c, "N tile mismatch"); // 32 == 4 * 8

    for (size_t mi = 0; mi < mc; ++mi) {
        for (size_t ni = 0; ni < nc; ++ni) {
            float acc[16][32] = {};

            for (size_t ki = 0; ki < kc; ++ki) {
                const fp16_t * __restrict__ a_tile = in.tile_ptr(mi, ki, mc, kc);

                // Step over B's 4 K-interleaved panels: each panel is [32(N), 2(K)]
                for (size_t k4 = 0; k4 < 4; ++k4) {
                    const fp16_t * __restrict__ b_panel = weight.subtile_ptr(ni, ki, nc, kc, k4);
                    for (size_t m = 0; m < 16; ++m) {
                        const float a0 = static_cast<float>(a_tile[m * 8 + k4 * 2 + 0]);
                        const float a1 = static_cast<float>(a_tile[m * 8 + k4 * 2 + 1]);
                        for (size_t n = 0; n < 32; ++n) {
                            const float b0 = static_cast<float>(b_panel[n * 2 + 0]);
                            const float b1 = static_cast<float>(b_panel[n * 2 + 1]);
                            acc[m][n] += a0 * b0 + a1 * b1;
                        }
                    }
                }
            }

            // Store into C's 2-level folded [2, 4, 8, 8] output sub-tiles
            for (size_t r2 = 0; r2 < 2; ++r2) {
                for (size_t c4 = 0; c4 < 4; ++c4) {
                    fp16_t * __restrict__ c_8x8 = out.subtile_ptr(mi, ni, mc, nc, r2, c4);
                    for (size_t r8 = 0; r8 < 8; ++r8) {
                        for (size_t c8 = 0; c8 < 8; ++c8) {
                            c_8x8[r8 * 8 + c8] = fp16_t(acc[r2 * 8 + r8][c4 * 8 + c8]);
                        }
                    }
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
    constexpr size_t M = 29, N = 50, K = 20;
    const TileGrid a_grid = F16A::tile_grid(M, K);
    const TileGrid b_grid = F16B::tile_grid(N, K);
    const size_t mc = a_grid.rows, nc = b_grid.rows, kc = a_grid.cols;

    std::vector<fp16_t> a_src(M * K);
    std::vector<fp16_t> b_src(N * K);
    for (size_t i = 0; i < a_src.size(); ++i) a_src[i] = fp16_t(static_cast<float>(static_cast<int>(i % 7) - 3) * 0.25f);
    for (size_t i = 0; i < b_src.size(); ++i) b_src[i] = fp16_t(static_cast<float>(static_cast<int>(i % 5) - 2) * 0.5f);

    void * a_buf = alloc_aligned(64, F16A::required_bytes(M, K));
    void * b_buf = alloc_aligned(64, F16B::required_bytes(N, K));
    void * c_buf = alloc_aligned(64, F16C::required_bytes(M, N));

    auto a_mut = AlignedPackedPtr<fp16_t, F16A::inner_tile, 64, F16A::outer_layout>::from_raw(a_buf);
    auto b_mut = AlignedPackedPtr<fp16_t, F16B::inner_tile, 64, F16B::outer_layout>::from_raw(b_buf);
    auto c     = F16C::from_raw(c_buf);

    pack_matrix_ref(a_src.data(), M, K, K, a_mut);
    pack_matrix_ref(b_src.data(), N, K, K, b_mut);

    // Implicit mutable -> const conversion
    gemm_kernel_f16f16f16_vfwmadot(a_mut, b_mut, c, mc, nc, kc);

    std::vector<fp16_t> c_dst(M * N);
    unpack_matrix_ref(c, M, N, N, c_dst.data());

    // Reference verification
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
    std::printf("[PASS] gemm_f16_vfwmadot (%zux%zux%zu)\n", M, N, K);
    return 0;
}
