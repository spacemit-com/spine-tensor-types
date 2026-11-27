// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "tensor_types.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <type_traits>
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

// C++17 standard aligned buffer (std::aligned_alloc requires size % align == 0 and size > 0)
struct AlignedBuffer {
    void * ptr = nullptr;
    size_t size = 0;

    AlignedBuffer(size_t align, size_t bytes)
        : size(std::max(align, detail::align_up(bytes, align))) {
        ptr = std::aligned_alloc(align, size);
        CHECK(ptr != nullptr);
        std::memset(ptr, 0, size);
    }

    ~AlignedBuffer() { std::free(ptr); }

    AlignedBuffer(const AlignedBuffer &) = delete;
    AlignedBuffer & operator=(const AlignedBuffer &) = delete;
};

// ============================================================================
// 1. Compile-Time Type System Assertions
// ============================================================================

// Data types & sub-byte packed types
static_assert(std::is_same_v<fp16_t, ::_spe_fp16_>);
static_assert(std::is_same_v<bf16_t, ::_spe_bf16_>);
static_assert(std::is_same_v<uint4x2_t, ::uint4x2_t>);
static_assert(std::is_same_v<int4x2_t, ::int4x2_t>);
static_assert(ElemTraits<fp16_t>::pack_factor == 1);
static_assert(ElemTraits<int8_t>::pack_factor == 1);
static_assert(ElemTraits<uint4x2_t>::pack_factor == 2 && ElemTraits<uint4x2_t>::bits == 4);
static_assert(ElemTraits<int4x2_t>::pack_factor == 2 && ElemTraits<int4x2_t>::bits == 4);
static_assert(ElemTraits<const int4x2_t>::pack_factor == 2);
static_assert(ElemTraits<fp8_e4m3_t>::pack_factor == 1 && ElemTraits<fp8_e5m2_t>::pack_factor == 1);
static_assert(!std::is_same_v<fp8_e4m3_t, fp8_e5m2_t>);
static_assert(!std::is_convertible_v<PackedPtr<fp8_e4m3_t, Tile2D<16, 32>>, ConstPackedPtr<fp8_e5m2_t, Tile2D<16, 32>>>);

// Compile-time int4x2_t / uint4x2_t bit packing & two's-complement sign extension
static_assert(int4x2_t::pack(-8, 7).low() == -8 && int4x2_t::pack(-8, 7).high() == 7);
static_assert(int4x2_t::pack(-1, -5).low() == -1 && int4x2_t::pack(-1, -5).high() == -5);
static_assert(int4x2_t::pack(0, 3).low() == 0 && int4x2_t::pack(0, 3).high() == 3);
static_assert(static_cast<int8_t>(int4x2_t(-8)) == -8);
static_assert(static_cast<int8_t>(int4x2_t(-1)) == -1);
static_assert(static_cast<int8_t>(int4x2_t(7)) == 7);
static_assert(uint4x2_t::pack(3, 15).low() == 3 && uint4x2_t::pack(3, 15).high() == 15);
static_assert(uint4x2_t::from_bits(0xA5).low() == 5 && uint4x2_t::from_bits(0xA5).high() == 10);

// Multi-level folded TileLayout: [16, 32] -> [2, 4, 8, 8]
using Folded_2x4x8x8 = TileLayout<R<2>, C<4>, R<8>, C<8>>;
static_assert(Folded_2x4x8x8::tile_r == 16 && Folded_2x4x8x8::tile_c == 32 && Folded_2x4x8x8::tile_elems == 512);
static_assert(Folded_2x4x8x8::sub_offset(1, 2) == (1 * 4 + 2) * 64);
static_assert(Folded_2x4x8x8::logical_offset(10, 19) == (((1 * 4 + 2) * 8 + 2) * 8 + 3));

// [mc, kc, kb, mb] with kb=32, mb=32 folded as [4, 8, 32]
using KbMb_4x8x32 = TileLayout<C<4>, C<8>, R<32>>;
static_assert(KbMb_4x8x32::tile_r == 32 && KbMb_4x8x32::tile_c == 32 && KbMb_4x8x32::tile_elems == 1024);
static_assert(KbMb_4x8x32::sub_offset(2) == 2 * 8 * 32);
static_assert(KbMb_4x8x32::sub_offset(2, 3) == (2 * 8 + 3) * 32);
static_assert(KbMb_4x8x32::logical_offset(5, 19) == (19 * 32 + 5));

// Coalesce & layout equivalence
static_assert(is_layout_equivalent_v<TileLayout<C<4>, C<8>, R<32>>, TileLayout<C<32>, R<32>>>);
static_assert(is_layout_equivalent_v<TileLayout<C<2>, C<2>, C<8>, R<4>, R<8>>, TileLayout<C<32>, R<32>>>);
static_assert(is_layout_equivalent_v<TileLayout<C<4>, R<1>, C<8>, R<32>>, TileLayout<C<32>, R<32>>>);
static_assert(is_layout_equivalent_v<TileLayout<R<1>, C<1>>, TileLayout<C<1>, R<1>>>);
static_assert(!is_layout_equivalent_v<TileLayout<C<4>, R<32>, C<8>>, TileLayout<C<32>, R<32>>>);
static_assert(!is_layout_equivalent_v<Folded_2x4x8x8, Tile2D<16, 32>>);

// Safe default alignment (alignof(T)) + explicit aligned aliases
using DefaultPtrF16 = PackedPtr<fp16_t, TileLayout<C<32>, R<32>>>;
using AlignedPtrF16 = AlignedPackedPtr<fp16_t, TileLayout<C<32>, R<32>>, 64>;
using ConstAlignedF16 = ConstAlignedPackedPtr<fp16_t, KbMb_4x8x32, 64>;
static_assert(DefaultPtrF16::alignment == alignof(fp16_t));
static_assert(AlignedPtrF16::alignment == 64);
static_assert(ConstAlignedF16::alignment == 64);
static_assert(std::is_convertible_v<AlignedPtrF16, DefaultPtrF16>);     // 64B -> 2B ok
static_assert(!std::is_convertible_v<DefaultPtrF16, AlignedPtrF16>);    // 2B -> 64B disallowed
static_assert(std::is_convertible_v<AlignedPtrF16, ConstAlignedF16>);   // mutable -> const & coalesced layout

// Zero-overhead PackedPtr & convertibility
using PtrFlat  = PackedPtr<fp16_t, TileLayout<C<32>, R<32>>, RowMajor, 64>;
using CPtrFold = ConstPackedPtr<fp16_t, KbMb_4x8x32, RowMajor, 64>;
using CPtr32   = ConstPackedPtr<fp16_t, KbMb_4x8x32, RowMajor, 32>;
using CPtrBad  = ConstPackedPtr<fp16_t, TileLayout<C<4>, R<32>, C<8>>, RowMajor, 64>;
using CPtrCol  = ConstPackedPtr<fp16_t, KbMb_4x8x32, ColMajor, 64>;

static_assert(sizeof(PtrFlat) == sizeof(void *) && std::is_trivially_copyable_v<PtrFlat>);
static_assert(std::is_convertible_v<PtrFlat, CPtrFold>);    // mutable -> const & equivalent layout
static_assert(std::is_convertible_v<PtrFlat, CPtr32>);      // 64B align -> 32B align
static_assert(!std::is_convertible_v<CPtrFold, PtrFlat>);   // cannot drop const
static_assert(!std::is_convertible_v<CPtr32, CPtrFold>);    // cannot strengthen alignment implicitly
static_assert(!std::is_convertible_v<PtrFlat, CPtrBad>);    // non-equivalent inner layout
static_assert(!std::is_convertible_v<PtrFlat, CPtrCol>);    // different outer layout

// Unified storage_tile_* vs logical_tile_* / tile_* on PackedPtr<int4x2_t, ...>
using PackedQ4_C = PackedPtr<int4x2_t, TileLayout<C<4>, C<4>, R<32>>, RowMajor, alignof(int4x2_t), Axis::C>;
using PackedQ4_R = PackedPtr<int4x2_t, TileLayout<C<32>, R<16>>,      RowMajor, alignof(int4x2_t), Axis::R>;
static_assert(PackedQ4_C::storage_tile_r == 32 && PackedQ4_C::storage_tile_c == 16);
static_assert(PackedQ4_C::logical_tile_r == 32 && PackedQ4_C::logical_tile_c == 32);
static_assert(PackedQ4_C::tile_r == 32 && PackedQ4_C::tile_c == 32);
static_assert(PackedQ4_R::storage_tile_r == 16 && PackedQ4_R::storage_tile_c == 32);
static_assert(PackedQ4_R::logical_tile_r == 32 && PackedQ4_R::logical_tile_c == 32);
static_assert(PackedQ4_C::tile_grid(64, 64) == TileGrid{2, 2});
static_assert(PackedQ4_C::required_bytes(64, 64) == 4 * 512);

// SoA BlockScaledPtr: INT8 (1x32), INT4 (int4x2_t 1x32), and coarse FP8 (128x128)
using Q8A_SoA = BlockScaledPtr<
    ConstAlignedPackedPtr<int8_t, TileLayout<C<4>, C<8>, R<32>>, 64, RowMajor>,
    ConstAlignedPackedPtr<fp16_t, TileLayout<C<1>, R<32>>,       64, RowMajor>,
    1, 32
>;
using Q8A_SoA_Flat = BlockScaledPtr<
    AlignedPackedPtr<int8_t, TileLayout<C<32>, R<32>>, 64, RowMajor>,
    AlignedPackedPtr<fp16_t, TileLayout<R<32>>,        64, RowMajor>,
    1, 32
>;
static_assert(sizeof(Q8A_SoA) == 2 * sizeof(void *) && std::is_trivially_copyable_v<Q8A_SoA>);
static_assert(std::is_convertible_v<Q8A_SoA_Flat, Q8A_SoA>);
static_assert(Q8A_SoA::required_bytes(64, 64).data_bytes == 4 * 1024);
static_assert(Q8A_SoA::required_bytes(64, 64).scale_bytes == 4 * 64);

using Q4A_SoA = BlockScaledPtr<
    ConstPackedPtr<int4x2_t, TileLayout<C<4>, C<4>, R<32>>, RowMajor>,
    ConstPackedPtr<fp16_t,   TileLayout<C<1>, R<32>>,       RowMajor>,
    1, 32
>;
static_assert(Q4A_SoA::storage_tile_c == 16 && Q4A_SoA::logical_tile_c == 32 && Q4A_SoA::tile_c == 32);

using FP8W_CoarseSoA = BlockScaledPtr<
    ConstPackedPtr<fp8_e4m3_t, Tile2D<16, 32>, RowMajor>,
    ConstPackedPtr<float,      Tile2D<1, 1>,   RowMajor>,
    128, 128
>;
static_assert(FP8W_CoarseSoA::scale_div_r == 8 && FP8W_CoarseSoA::scale_div_c == 4);
static_assert(FP8W_CoarseSoA::tile_grid(256, 256) == TileGrid{16, 8});
static_assert(FP8W_CoarseSoA::scale_tile_grid(256, 256) == TileGrid{2, 2});
static_assert(FP8W_CoarseSoA::required_bytes(256, 256).data_bytes == 128 * 512);
static_assert(FP8W_CoarseSoA::required_bytes(256, 256).scale_bytes == 4 * sizeof(float));

// AoS ScaledTileSpec & AlignedScaledTileSpec
using Q8Spec_Default = ScaledTileSpec<
    int8_t, TileLayout<C<32>, R<32>>,
    fp16_t, TileLayout<R<32>>,
    1, 32
>;
static_assert(Q8Spec_Default::alignment == alignof(fp16_t));
static_assert(Q8Spec_Default::tile_bytes == 1088);

using Q8Spec_Fold = AlignedScaledTileSpec<
    int8_t, TileLayout<C<4>, C<8>, R<32>>,
    fp16_t, TileLayout<C<1>, R<32>>,
    1, 32, 64, TileOrder::DataFirst
>;
using Q8Spec_Flat = AlignedScaledTileSpec<
    int8_t, TileLayout<C<32>, R<32>>,
    fp16_t, TileLayout<R<32>>,
    1, 32, 64, TileOrder::DataFirst
>;
using Q8Spec_ScaleFirst = AlignedScaledTileSpec<
    int8_t, TileLayout<C<32>, R<32>>,
    fp16_t, TileLayout<R<32>>,
    1, 32, 64, TileOrder::ScaleFirst
>;
static_assert(Q8Spec_Fold::data_offset == 0 && Q8Spec_Fold::scale_offset == 1024 && Q8Spec_Fold::tile_bytes == 1088);
static_assert(is_scaled_spec_equivalent_v<Q8Spec_Flat, Q8Spec_Fold>);
static_assert(!is_scaled_spec_equivalent_v<Q8Spec_ScaleFirst, Q8Spec_Fold>);
static_assert(std::is_convertible_v<ScaledTilePtr<Q8Spec_Flat>, ConstScaledTilePtr<Q8Spec_Fold>>);
static_assert(!std::is_convertible_v<ScaledTilePtr<Q8Spec_ScaleFirst>, ConstScaledTilePtr<Q8Spec_Fold>>);
static_assert(ScaledTilePtr<Q8Spec_Fold>::required_bytes(64, 64) == 4 * 1088);

// Exact match with ggml block_q8_0 (34B) and block_q4_0 (18B) using safe default alignment
using GGML_Q8_0_Spec = ScaledTileSpec<
    int8_t, Tile2D<1, 32>,
    fp16_t, Tile2D<1, 1>,
    1, 32, alignof(fp16_t), TileOrder::ScaleFirst
>;
static_assert(GGML_Q8_0_Spec::scale_offset == 0 && GGML_Q8_0_Spec::data_offset == 2 && GGML_Q8_0_Spec::tile_bytes == 34);

using GGML_Q4_0_Spec = ScaledTileSpec<
    uint4x2_t, Tile2D<1, 16>,
    fp16_t,    Tile2D<1, 1>,
    1, 32, alignof(fp16_t), TileOrder::ScaleFirst
>;
static_assert(GGML_Q4_0_Spec::storage_tile_c == 16 && GGML_Q4_0_Spec::tile_c == 32);
static_assert(GGML_Q4_0_Spec::scale_offset == 0 && GGML_Q4_0_Spec::data_offset == 2 && GGML_Q4_0_Spec::tile_bytes == 18);

// ============================================================================
// Asymmetric Block Scale Compile-Time Assertions (AWQ / GPTQ / GGML Q4_1 & Q8_1)
// ============================================================================
using GGML_Q4_1_Spec = AsymScaledTileSpec<
    uint4x2_t, Tile2D<1, 16>,
    fp16_t,    Tile2D<1, 1>,
    fp16_t,    Tile2D<1, 1>,
    1, 32, alignof(fp16_t), TileOrder::ScaleFirst
>;
static_assert(GGML_Q4_1_Spec::scale_offset == 0 && GGML_Q4_1_Spec::zp_offset == 2 &&
              GGML_Q4_1_Spec::data_offset == 4 && GGML_Q4_1_Spec::tile_bytes == 20);
static_assert(GGML_Q4_1_Spec::storage_tile_c == 16 && GGML_Q4_1_Spec::logical_tile_c == 32);

using GGML_Q8_1_Spec = AsymScaledTileSpec<
    int8_t, Tile2D<1, 32>,
    fp16_t, Tile2D<1, 1>,
    fp16_t, Tile2D<1, 1>,
    1, 32, alignof(fp16_t), TileOrder::ScaleFirst
>;
static_assert(GGML_Q8_1_Spec::scale_offset == 0 && GGML_Q8_1_Spec::zp_offset == 2 &&
              GGML_Q8_1_Spec::data_offset == 4 && GGML_Q8_1_Spec::tile_bytes == 36);

// Packed 4-bit zero-points (e.g. AWQ uint4x2_t zp along R: 16 uint4x2_t = 32 logical zps)
using AWQ_Asym_SoA = AsymBlockScaledPtr<
    ConstPackedPtr<uint4x2_t, TileLayout<C<4>, C<4>, R<32>>, RowMajor>,
    ConstPackedPtr<fp16_t,    TileLayout<C<1>, R<32>>,       RowMajor>,
    ConstPackedPtr<fp16_t,    TileLayout<C<1>, R<32>>,       RowMajor>,
    1, 32
>;
using AWQ_Asym_SoA_Flat = AsymBlockScaledPtr<
    PackedPtr<uint4x2_t, TileLayout<C<16>, R<32>>, RowMajor>,
    PackedPtr<fp16_t,    TileLayout<R<32>>,        RowMajor>,
    PackedPtr<fp16_t,    TileLayout<R<32>>,        RowMajor>,
    1, 32
>;
static_assert(sizeof(AWQ_Asym_SoA) == 3 * sizeof(void *) && std::is_trivially_copyable_v<AWQ_Asym_SoA>);
static_assert(std::is_convertible_v<AWQ_Asym_SoA_Flat, AWQ_Asym_SoA>);

using AWQ_Asym_AoS_Fold = AsymScaledTileSpec<
    uint4x2_t, TileLayout<C<4>, C<4>, R<32>>,
    fp16_t,    TileLayout<C<1>, R<32>>,
    fp16_t,    TileLayout<C<1>, R<32>>,
    1, 32, 64, TileOrder::DataFirst
>;
using AWQ_Asym_AoS_Flat = AsymScaledTileSpec<
    uint4x2_t, TileLayout<C<16>, R<32>>,
    fp16_t,    TileLayout<R<32>>,
    fp16_t,    TileLayout<R<32>>,
    1, 32, 64, TileOrder::DataFirst
>;
static_assert(AWQ_Asym_AoS_Fold::data_offset == 0 && AWQ_Asym_AoS_Fold::scale_offset == 512 &&
              AWQ_Asym_AoS_Fold::zp_offset == 576 && AWQ_Asym_AoS_Fold::tile_bytes == 640);
static_assert(is_asym_scaled_spec_equivalent_v<AWQ_Asym_AoS_Flat, AWQ_Asym_AoS_Fold>);
static_assert(std::is_convertible_v<AsymScaledTilePtr<AWQ_Asym_AoS_Flat>, ConstAsymScaledTilePtr<AWQ_Asym_AoS_Fold>>);

// ============================================================================
// Two-Level Scaling Compile-Time Assertions (NVFP4 + Super-Block K-Quants)
// ============================================================================
using NVFP4_Inner_Flat = BlockScaledPtr<
    PackedPtr<int4x2_t,   TileLayout<C<16>, R<32>>, RowMajor>, // 16 int4x2_t = 32 logical FP4
    PackedPtr<fp8_e4m3_t, TileLayout<C<2>, R<32>>,  RowMajor>, // 1x16 group -> 2 scales per row
    1, 16
>;
using NVFP4_Inner_Fold = BlockScaledPtr<
    ConstPackedPtr<int4x2_t,   TileLayout<C<2>, C<8>, R<32>>, RowMajor>,
    ConstPackedPtr<fp8_e4m3_t, TileLayout<C<2>, R<32>>,       RowMajor>,
    1, 16
>;
using NVFP4_Ptr_Flat = GlobalScaledPtr<NVFP4_Inner_Flat, float>;
using NVFP4_Ptr_Fold = GlobalScaledPtr<NVFP4_Inner_Fold, float>;
static_assert(std::is_trivially_copyable_v<NVFP4_Ptr_Fold>);
static_assert(std::is_convertible_v<NVFP4_Ptr_Flat, NVFP4_Ptr_Fold>);
static_assert(NVFP4_Ptr_Fold::tile_r == 32 && NVFP4_Ptr_Fold::tile_c == 32);

// Hierarchical Two-Level Super-Block (sub-group 1x32 uint8_t, super-group 1x256 fp16_t)
// AoS ScaleFirst: [fp16 super (2B) | 8x uint8 sub (8B) | 128x int4x2_t (128B)] = 138B!
using SuperBlock_AoS_Spec = TwoLevelScaledTileSpec<
    int4x2_t, Tile2D<1, 128>,  // 128 bytes = 256 logical 4-bit weights
    uint8_t,  Tile2D<1, 8>,    // 8 sub-scales (1 per 32 weights)
    fp16_t,   Tile2D<1, 1>,    // 1 super-scale (1 per 256 weights)
    1, 32, 1, 256,
    alignof(fp16_t), TileOrder::ScaleFirst
>;
static_assert(SuperBlock_AoS_Spec::super_scale_offset == 0 &&
              SuperBlock_AoS_Spec::sub_scale_offset == 2 &&
              SuperBlock_AoS_Spec::data_offset == 10 &&
              SuperBlock_AoS_Spec::tile_bytes == 138);
static_assert(SuperBlock_AoS_Spec::logical_tile_c == 256 && SuperBlock_AoS_Spec::storage_tile_c == 128);

using SuperBlock_AoS_Fold = TwoLevelScaledTileSpec<
    int4x2_t, TileLayout<R<1>, C<8>, C<16>>,
    uint8_t,  TileLayout<R<1>, C<8>>,
    fp16_t,   TileLayout<R<1>, C<1>>,
    1, 32, 1, 256,
    alignof(fp16_t), TileOrder::ScaleFirst
>;
static_assert(is_two_level_spec_equivalent_v<SuperBlock_AoS_Spec, SuperBlock_AoS_Fold>);
static_assert(std::is_convertible_v<TwoLevelScaledTilePtr<SuperBlock_AoS_Spec>,
                                    ConstTwoLevelScaledTilePtr<SuperBlock_AoS_Fold>>);

using SuperBlock_SoA = TwoLevelBlockScaledPtr<
    ConstPackedPtr<int4x2_t, TileLayout<R<1>, C<8>, C<16>>, RowMajor>,
    ConstPackedPtr<uint8_t,  Tile2D<1, 8>,                  RowMajor>,
    ConstPackedPtr<fp16_t,   Tile2D<1, 1>,                  RowMajor>,
    1, 32, 1, 256
>;
using SuperBlock_SoA_Flat = TwoLevelBlockScaledPtr<
    PackedPtr<int4x2_t, Tile2D<1, 128>, RowMajor>,
    PackedPtr<uint8_t,  Tile2D<1, 8>,   RowMajor>,
    PackedPtr<fp16_t,   Tile2D<1, 1>,   RowMajor>,
    1, 32, 1, 256
>;
static_assert(sizeof(SuperBlock_SoA) == 3 * sizeof(void *) && std::is_trivially_copyable_v<SuperBlock_SoA>);
static_assert(std::is_convertible_v<SuperBlock_SoA_Flat, SuperBlock_SoA>);

// Coarse super-scale SoA: 32x32 data tile, 1x32 sub-scale, 1x256 super-scale (super_div_c == 8)
using CoarseTwoLevel_SoA = TwoLevelBlockScaledPtr<
    ConstPackedPtr<int4x2_t, TileLayout<C<16>, R<32>>, RowMajor>, // 32x32 logical
    ConstPackedPtr<uint8_t,  TileLayout<C<1>, R<32>>,  RowMajor>, // 1x32 sub-group
    ConstPackedPtr<fp16_t,   TileLayout<C<1>, R<32>>,  RowMajor>, // 1x256 super-group -> 8 K-tiles share 1 super-scale
    1, 32, 1, 256
>;
static_assert(CoarseTwoLevel_SoA::sub_div_r == 1 && CoarseTwoLevel_SoA::sub_div_c == 1);
static_assert(CoarseTwoLevel_SoA::super_div_r == 1 && CoarseTwoLevel_SoA::super_div_c == 8);
static_assert(CoarseTwoLevel_SoA::tile_grid(64, 512) == TileGrid{2, 16});
static_assert(CoarseTwoLevel_SoA::sub_scale_tile_grid(64, 512) == TileGrid{2, 16});
static_assert(CoarseTwoLevel_SoA::super_scale_tile_grid(64, 512) == TileGrid{2, 2});

// ============================================================================
// 2. Runtime Tests
// ============================================================================
void test_scalar_and_int4_types() {
    fp16_t a = static_cast<fp16_t>(1.5f);
    fp16_t b = static_cast<fp16_t>(-2.25f);
    fp16_t c = static_cast<fp16_t>(a + b);
    CHECK(std::fabs(static_cast<float>(c) - (-0.75f)) < 1e-3f);

    // Exhaustive check of all 256 (lo, hi) pairs for int4x2_t and uint4x2_t
    for (int lo = -8; lo <= 7; ++lo) {
        for (int hi = -8; hi <= 7; ++hi) {
            int4x2_t p = int4x2_t::pack(static_cast<int8_t>(lo), static_cast<int8_t>(hi));
            CHECK(p.low() == lo);
            CHECK(p.high() == hi);
            CHECK(static_cast<int8_t>(p) == lo);
        }
    }
    for (uint8_t lo = 0; lo < 16; ++lo) {
        for (uint8_t hi = 0; hi < 16; ++hi) {
            uint4x2_t p = uint4x2_t::pack(lo, hi);
            CHECK(p.low() == lo);
            CHECK(p.high() == hi);
            CHECK(static_cast<uint8_t>(p) == lo);
        }
    }
}

template <typename InnerTile, typename OuterLayout>
void test_pack_unpack_roundtrip(size_t M, size_t K) {
    std::vector<fp16_t> src(M * K);
    for (size_t r = 0; r < M; ++r) {
        for (size_t c = 0; c < K; ++c) {
            src[r * K + c] = fp16_t(static_cast<float>((r * 37 + c * 13) % 251) * 0.25f);
        }
    }

    using PtrT = AlignedPackedPtr<fp16_t, InnerTile, 64, OuterLayout>;
    AlignedBuffer packed_buf(64, PtrT::required_bytes(M, K));
    CHECK(PtrT::is_aligned(packed_buf.ptr));

    auto packed = PtrT::from_raw(packed_buf.ptr);
    pack_matrix_ref(src.data(), M, K, K, packed);

    std::vector<fp16_t> dst(M * K);
    ConstAlignedPackedPtr<fp16_t, InnerTile, 64, OuterLayout> const_packed = packed;
    unpack_matrix_ref(const_packed, M, K, K, dst.data());

    for (size_t i = 0; i < M * K; ++i) {
        CHECK(dst[i] == src[i]);
    }
}

void test_subtile_and_strided_indexing() {
    constexpr size_t M = 96, K = 128; // 3x4 tiles of 32x32
    constexpr size_t mc = 3, kc = 4;
    std::vector<uint16_t> src(M * K);
    for (size_t r = 0; r < M; ++r) {
        for (size_t c = 0; c < K; ++c) {
            src[r * K + c] = static_cast<uint16_t>(r * 200 + c);
        }
    }

    using FlatRowPtr = AlignedPackedPtr<uint16_t, TileLayout<C<32>, R<32>>, 64, RowMajor>;
    using FoldRowPtr = ConstAlignedPackedPtr<uint16_t, KbMb_4x8x32, 64, RowMajor>;
    AlignedBuffer buf(64, FlatRowPtr::required_bytes(M, K));
    auto flat_ptr = FlatRowPtr::from_raw(buf.ptr);
    pack_matrix_ref(src.data(), M, K, K, flat_ptr);

    FoldRowPtr folded_view = flat_ptr;
    for (size_t mi = 0; mi < mc; ++mi) {
        for (size_t ki = 0; ki < kc; ++ki) {
            // Compact vs strided pointer equality
            CHECK(folded_view.tile_ptr(mi, ki, mc, kc) == folded_view.tile_ptr_strided(mi, ki, kc));
            for (size_t k4 = 0; k4 < 4; ++k4) {
                const uint16_t * sub_8x32 = folded_view.subtile_ptr(mi, ki, mc, kc, k4);
                CHECK(sub_8x32 == folded_view.subtile_ptr_strided(mi, ki, kc, k4));
                for (size_t k8 = 0; k8 < 8; ++k8) {
                    const uint16_t * vec_m32 = folded_view.subtile_ptr(mi, ki, mc, kc, k4, k8);
                    CHECK(vec_m32 == sub_8x32 + k8 * 32);
                    for (size_t m32 = 0; m32 < 32; ++m32) {
                        const size_t gr = mi * 32 + m32;
                        const size_t gc = ki * 32 + k4 * 8 + k8;
                        CHECK(vec_m32[m32] == src[gr * K + gc]);
                    }
                }
            }
        }
    }

    // Sub-window test using outer_stride on RowMajor: start at tile (1, 1) with full stride kc=4
    FoldRowPtr sub_window(folded_view.tile_ptr(1, 1, mc, kc));
    for (size_t mi = 0; mi < 2; ++mi) {
        for (size_t ki = 0; ki < 2; ++ki) {
            CHECK(sub_window.tile_ptr_strided(mi, ki, kc) == folded_view.tile_ptr(mi + 1, ki + 1, mc, kc));
        }
    }

    // Sub-window test using outer_stride on ColMajor: outer_stride is full mc=3
    using ColPtr = PackedPtr<uint16_t, TileLayout<C<32>, R<32>>, ColMajor>;
    AlignedBuffer col_buf(64, ColPtr::required_bytes(M, K));
    auto col_ptr = ColPtr::from_raw(col_buf.ptr);
    pack_matrix_ref(src.data(), M, K, K, col_ptr);
    ColPtr col_sub(col_ptr.tile_ptr(1, 1, mc, kc));
    for (size_t mi = 0; mi < 2; ++mi) {
        for (size_t ki = 0; ki < 2; ++ki) {
            CHECK(col_sub.tile_ptr_strided(mi, ki, mc) == col_ptr.tile_ptr(mi + 1, ki + 1, mc, kc));
        }
    }
}

template <typename Q8Matrix>
int64_t sum_scaled_q8_kernel(Q8Matrix a, size_t mc, size_t kc) {
    int64_t acc = 0;
    for (size_t mi = 0; mi < mc; ++mi) {
        for (size_t ki = 0; ki < kc; ++ki) {
            const fp16_t * scales = a.scale_tile_ptr(mi, ki, mc, kc);
            CHECK(scales == a.scale_tile_ptr_strided(mi, ki, kc));
            for (size_t k4 = 0; k4 < 4; ++k4) {
                const int8_t * sub = a.data_subtile_ptr(mi, ki, mc, kc, k4);
                CHECK(sub == a.data_subtile_ptr_strided(mi, ki, kc, k4));
                for (size_t k8 = 0; k8 < 8; ++k8) {
                    for (size_t m32 = 0; m32 < 32; ++m32) {
                        acc += static_cast<int64_t>(sub[k8 * 32 + m32]) *
                               static_cast<int64_t>(static_cast<int32_t>(scales[m32]));
                    }
                }
            }
        }
    }
    return acc;
}

void test_block_scale_soa_and_aos() {
    constexpr size_t M = 64, K = 64;
    const TileGrid g = Q8A_SoA::tile_grid(M, K);
    CHECK(g == (TileGrid{2, 2}));

    const auto soa_req = Q8A_SoA::required_bytes(M, K);
    AlignedBuffer soa_data_buf(64, soa_req.data_bytes);
    AlignedBuffer soa_scale_buf(64, soa_req.scale_bytes);
    AlignedBuffer aos_buf(64, ScaledTilePtr<Q8Spec_Fold>::required_bytes(M, K));
    CHECK(Q8A_SoA::is_aligned(soa_data_buf.ptr, soa_scale_buf.ptr));
    CHECK(ScaledTilePtr<Q8Spec_Fold>::is_aligned(aos_buf.ptr));

    auto soa_data  = AlignedPackedPtr<int8_t, TileLayout<C<32>, R<32>>, 64, RowMajor>::from_raw(soa_data_buf.ptr);
    auto soa_scale = AlignedPackedPtr<fp16_t, TileLayout<R<32>>,        64, RowMajor>::from_raw(soa_scale_buf.ptr);
    auto aos_mut   = ScaledTilePtr<Q8Spec_Flat, RowMajor>::from_raw(aos_buf.ptr);

    int64_t expected = 0;
    for (size_t mi = 0; mi < g.rows; ++mi) {
        for (size_t ki = 0; ki < g.cols; ++ki) {
            int8_t * sd = soa_data.tile_ptr(mi, ki, g.rows, g.cols);
            fp16_t * ss = soa_scale.tile_ptr(mi, ki, g.rows, g.cols);
            int8_t * ad = aos_mut.data_tile_ptr(mi, ki, g.rows, g.cols);
            fp16_t * as = aos_mut.scale_tile_ptr(mi, ki, g.rows, g.cols);

            for (size_t m = 0; m < 32; ++m) {
                int32_t s_val = static_cast<int32_t>((mi * 3 + ki * 5 + m) % 7) + 1;
                ss[m] = fp16_t(s_val);
                as[m] = fp16_t(s_val);
            }
            for (size_t k = 0; k < 32; ++k) {
                for (size_t m = 0; m < 32; ++m) {
                    int8_t d_val = static_cast<int8_t>(((mi + ki + k + m) % 11) - 5);
                    sd[k * 32 + m] = d_val;
                    ad[k * 32 + m] = d_val;
                    expected += static_cast<int64_t>(d_val) *
                                static_cast<int64_t>(static_cast<int32_t>(ss[m]));
                }
            }
        }
    }

    Q8A_SoA_Flat soa_flat(soa_data, soa_scale);
    Q8A_SoA soa_view = soa_flat;
    ConstScaledTilePtr<Q8Spec_Fold, RowMajor> aos_view = aos_mut;

    CHECK(sum_scaled_q8_kernel(soa_view, g.rows, g.cols) == expected);
    CHECK(sum_scaled_q8_kernel(aos_view, g.rows, g.cols) == expected);

    // Coarse-grained SoA (16x32 tile sharing 128x128 scale -> scale_div_r=8, scale_div_c=4)
    const auto fp8_req = FP8W_CoarseSoA::required_bytes(256, 256);
    AlignedBuffer fp8_data_buf(64, fp8_req.data_bytes);
    AlignedBuffer fp8_scale_buf(64, fp8_req.scale_bytes);
    auto * raw_scales = static_cast<float *>(fp8_scale_buf.ptr);
    raw_scales[0] = 1.0f;
    raw_scales[1] = 2.0f;
    raw_scales[2] = 3.0f;
    raw_scales[3] = 4.0f;

    FP8W_CoarseSoA coarse_w(
        ConstPackedPtr<fp8_e4m3_t, Tile2D<16, 32>, RowMajor>::from_raw(fp8_data_buf.ptr),
        ConstPackedPtr<float,      Tile2D<1, 1>,   RowMajor>::from_raw(fp8_scale_buf.ptr)
    );
    constexpr size_t mc_fp8 = 16, kc_fp8 = 8;
    CHECK(*coarse_w.scale_tile_ptr(0, 0, mc_fp8, kc_fp8) == 1.0f);
    CHECK(*coarse_w.scale_tile_ptr(7, 3, mc_fp8, kc_fp8) == 1.0f);
    CHECK(*coarse_w.scale_tile_ptr(7, 4, mc_fp8, kc_fp8) == 2.0f);
    CHECK(*coarse_w.scale_tile_ptr(8, 3, mc_fp8, kc_fp8) == 3.0f);
    CHECK(*coarse_w.scale_tile_ptr(15, 7, mc_fp8, kc_fp8) == 4.0f);
    CHECK(*coarse_w.scale_tile_ptr_strided(15, 7, 2) == 4.0f);
}

void test_int4x2_pack_and_q4_aos() {
    constexpr size_t rows = 5, cols = 10; // storage units of int4x2_t
    std::vector<int4x2_t> src(rows * cols, int4x2_t(0));
    for (size_t i = 0; i < src.size(); ++i) {
        src[i] = int4x2_t::pack(static_cast<int8_t>((i % 15) - 7),
                                static_cast<int8_t>(((i * 3) % 15) - 7));
    }
    AlignedBuffer buf(64, 1 * 1 * 16 * 16 * sizeof(int4x2_t));
    auto dst = AlignedPackedPtr<int4x2_t, Tile2D<16, 16>, 64, RowMajor>::from_raw(buf.ptr);
    pack_matrix_ref(src.data(), rows, cols, cols, dst);

    std::vector<int4x2_t> out(rows * cols, int4x2_t(0));
    unpack_matrix_ref(dst, rows, cols, cols, out.data());
    for (size_t i = 0; i < src.size(); ++i) {
        CHECK(out[i].val == src[i].val);
        CHECK(out[i].low() == src[i].low() && out[i].high() == src[i].high());
    }

    // GGML block_q4_0 (18B) AoS indexing
    AlignedBuffer q4_buf(64, ScaledTilePtr<GGML_Q4_0_Spec>::required_bytes(2, 64));
    auto q4_mut = ScaledTilePtr<GGML_Q4_0_Spec, RowMajor>::from_raw(q4_buf.ptr);
    *q4_mut.scale_tile_ptr(1, 1, 2, 2) = fp16_t(3.5f);
    q4_mut.data_tile_ptr(1, 1, 2, 2)[15] = uint4x2_t::pack(0xB, 0xA);

    ConstScaledTilePtr<GGML_Q4_0_Spec, RowMajor> q4_const = q4_mut;
    CHECK(std::fabs(static_cast<float>(*q4_const.scale_tile_ptr(1, 1, 2, 2)) - 3.5f) < 1e-3f);
    CHECK(q4_const.data_tile_ptr(1, 1, 2, 2)[15].low() == 0xB);
    CHECK(q4_const.data_tile_ptr(1, 1, 2, 2)[15].high() == 0xA);
}

// Unified kernel for Asymmetric Block-Scaled matrices (SoA & AoS)
template <typename AsymQ4Matrix>
float sum_dequant_asym_q4(AsymQ4Matrix w, size_t mc, size_t kc) {
    float acc = 0.0f;
    for (size_t mi = 0; mi < mc; ++mi) {
        for (size_t ki = 0; ki < kc; ++ki) {
            const fp16_t * scales = w.scale_tile_ptr(mi, ki, mc, kc);
            const fp16_t * mins   = w.zp_tile_ptr(mi, ki, mc, kc);
            for (size_t k4 = 0; k4 < 4; ++k4) {
                const uint4x2_t * sub = w.data_subtile_ptr(mi, ki, mc, kc, k4);
                for (size_t j = 0; j < 4; ++j) {
                    for (size_t m = 0; m < 32; ++m) {
                        const uint4x2_t packed = sub[j * 32 + m];
                        const float s = static_cast<float>(scales[m]);
                        const float z = static_cast<float>(mins[m]);
                        acc += (static_cast<float>(packed.low()) * s + z) +
                               (static_cast<float>(packed.high()) * s + z);
                    }
                }
            }
        }
    }
    return acc;
}

void test_asymmetric_quantization() {
    constexpr size_t M = 64, K = 64;
    const TileGrid g = AWQ_Asym_SoA::tile_grid(M, K);
    CHECK(g == (TileGrid{2, 2}));

    const auto soa_req = AWQ_Asym_SoA::required_bytes(M, K);
    AlignedBuffer d_buf(64, soa_req.data_bytes);
    AlignedBuffer s_buf(64, soa_req.scale_bytes);
    AlignedBuffer z_buf(64, soa_req.zp_bytes);
    AlignedBuffer aos_buf(64, AsymScaledTilePtr<AWQ_Asym_AoS_Fold>::required_bytes(M, K));

    auto d_ptr   = PackedPtr<uint4x2_t, TileLayout<C<16>, R<32>>, RowMajor>::from_raw(d_buf.ptr);
    auto s_ptr   = PackedPtr<fp16_t,    TileLayout<R<32>>,        RowMajor>::from_raw(s_buf.ptr);
    auto z_ptr   = PackedPtr<fp16_t,    TileLayout<R<32>>,        RowMajor>::from_raw(z_buf.ptr);
    auto aos_mut = AsymScaledTilePtr<AWQ_Asym_AoS_Flat, RowMajor>::from_raw(aos_buf.ptr);

    float expected = 0.0f;
    for (size_t mi = 0; mi < g.rows; ++mi) {
        for (size_t ki = 0; ki < g.cols; ++ki) {
            uint4x2_t * sd = d_ptr.tile_ptr(mi, ki, g.rows, g.cols);
            fp16_t *    ss = s_ptr.tile_ptr(mi, ki, g.rows, g.cols);
            fp16_t *    sz = z_ptr.tile_ptr(mi, ki, g.rows, g.cols);
            uint4x2_t * ad = aos_mut.data_tile_ptr(mi, ki, g.rows, g.cols);
            fp16_t *    as = aos_mut.scale_tile_ptr(mi, ki, g.rows, g.cols);
            fp16_t *    az = aos_mut.zp_tile_ptr(mi, ki, g.rows, g.cols);

            for (size_t m = 0; m < 32; ++m) {
                const float sf = 0.25f * static_cast<float>((mi + ki + m) % 4 + 1);
                const float zf = -0.5f * static_cast<float>((mi * 2 + ki + m) % 3 + 1);
                ss[m] = fp16_t(sf); as[m] = fp16_t(sf);
                sz[m] = fp16_t(zf); az[m] = fp16_t(zf);
            }
            for (size_t c = 0; c < 16; ++c) {
                for (size_t m = 0; m < 32; ++m) {
                    const uint8_t lo = static_cast<uint8_t>((mi + ki + c + m) % 16);
                    const uint8_t hi = static_cast<uint8_t>((mi + ki + c + m + 7) % 16);
                    const uint4x2_t p = uint4x2_t::pack(lo, hi);
                    sd[c * 32 + m] = p;
                    ad[c * 32 + m] = p;
                    const float s = static_cast<float>(ss[m]);
                    const float z = static_cast<float>(sz[m]);
                    expected += (static_cast<float>(lo) * s + z) + (static_cast<float>(hi) * s + z);
                }
            }
        }
    }

    AWQ_Asym_SoA soa_view = AWQ_Asym_SoA_Flat(d_ptr, s_ptr, z_ptr);
    ConstAsymScaledTilePtr<AWQ_Asym_AoS_Fold, RowMajor> aos_view = aos_mut;

    CHECK(std::fabs(sum_dequant_asym_q4(soa_view, g.rows, g.cols) - expected) < 1e-2f);
    CHECK(std::fabs(sum_dequant_asym_q4(aos_view, g.rows, g.cols) - expected) < 1e-2f);

    // Also verify GGML Q4_1 (20B ScaleFirst) layout
    AlignedBuffer q4_1_buf(64, AsymScaledTilePtr<GGML_Q4_1_Spec>::required_bytes(2, 64));
    auto q4_1 = AsymScaledTilePtr<GGML_Q4_1_Spec>::from_raw(q4_1_buf.ptr);
    *q4_1.scale_tile_ptr(1, 0, 2, 2) = fp16_t(0.5f);
    *q4_1.zp_tile_ptr(1, 0, 2, 2)    = fp16_t(-1.25f);
    q4_1.data_tile_ptr(1, 0, 2, 2)[0] = uint4x2_t::pack(3, 12);
    CHECK(q4_1.scale_tile_ptr_strided(1, 0, 2) == q4_1.scale_tile_ptr(1, 0, 2, 2));
    CHECK(std::fabs(static_cast<float>(*q4_1.zp_tile_ptr(1, 0, 2, 2)) - (-1.25f)) < 1e-3f);
    CHECK(q4_1.data_tile_ptr(1, 0, 2, 2)[0].low() == 3 && q4_1.data_tile_ptr(1, 0, 2, 2)[0].high() == 12);
}

// Unified kernel for Two-Level Hierarchical Super-Block matrices (SoA & AoS)
template <typename SuperBlockMatrix>
float sum_dequant_super_block(SuperBlockMatrix w, size_t rows, size_t super_kc) {
    float acc = 0.0f;
    for (size_t r = 0; r < rows; ++r) {
        for (size_t sb = 0; sb < super_kc; ++sb) {
            const float     super_s = static_cast<float>(*w.super_scale_tile_ptr(r, sb, rows, super_kc));
            const uint8_t * sub_s   = w.sub_scale_tile_ptr(r, sb, rows, super_kc);
            for (size_t g8 = 0; g8 < 8; ++g8) {
                const int4x2_t * sub_q = w.data_subtile_ptr(r, sb, rows, super_kc, 0, g8);
                const float eff_scale  = super_s * static_cast<float>(sub_s[g8]);
                for (size_t j = 0; j < 16; ++j) {
                    acc += static_cast<float>(sub_q[j].low() + sub_q[j].high()) * eff_scale;
                }
            }
        }
    }
    return acc;
}

void test_two_level_scaling() {
    // Part 1: NVFP4 GlobalScaledPtr (per-16 fp8_e4m3_t + per-tensor float global_scale)
    constexpr size_t M = 32, K = 32;
    const auto nv_req = NVFP4_Ptr_Flat::required_bytes(M, K);
    AlignedBuffer nv_d_buf(64, nv_req.data_bytes);
    AlignedBuffer nv_s_buf(64, nv_req.scale_bytes);
    auto nv_d = PackedPtr<int4x2_t,   TileLayout<C<16>, R<32>>, RowMajor>::from_raw(nv_d_buf.ptr);
    auto nv_s = PackedPtr<fp8_e4m3_t, TileLayout<C<2>, R<32>>,  RowMajor>::from_raw(nv_s_buf.ptr);
    nv_d.tile_ptr(0, 0, 1, 1)[0] = int4x2_t::pack(-4, 6);
    nv_s.tile_ptr(0, 0, 1, 1)[0] = fp8_e4m3_t{ 0x38 }; // 1.0

    NVFP4_Ptr_Flat nv_flat(NVFP4_Inner_Flat(nv_d, nv_s), 0.125f);
    NVFP4_Ptr_Fold nv_fold = nv_flat; // implicit conversion across nested coalesced layout
    CHECK(nv_fold.global_scale == 0.125f);
    CHECK(nv_fold.data_subtile_ptr(0, 0, 1, 1, 0)[0].low() == -4);
    CHECK(nv_fold.data_subtile_ptr(0, 0, 1, 1, 0)[0].high() == 6);
    CHECK(nv_fold.scale_tile_ptr(0, 0, 1, 1)[0].bits == 0x38);

    // Part 2: Hierarchical Super-Block (SoA & AoS unified kernel)
    constexpr size_t rows = 4, cols = 512; // 4 x 2 super-blocks of 1x256
    const TileGrid sg = SuperBlock_SoA::tile_grid(rows, cols);
    CHECK(sg == (TileGrid{4, 2}));

    const auto sb_req = SuperBlock_SoA::required_bytes(rows, cols);
    AlignedBuffer sb_d_buf(64, sb_req.data_bytes);
    AlignedBuffer sb_sub_buf(64, sb_req.sub_scale_bytes);
    AlignedBuffer sb_sup_buf(64, sb_req.super_scale_bytes);
    AlignedBuffer sb_aos_buf(64, TwoLevelScaledTilePtr<SuperBlock_AoS_Spec>::required_bytes(rows, cols));

    auto sb_d   = PackedPtr<int4x2_t, Tile2D<1, 128>, RowMajor>::from_raw(sb_d_buf.ptr);
    auto sb_sub = PackedPtr<uint8_t,  Tile2D<1, 8>,   RowMajor>::from_raw(sb_sub_buf.ptr);
    auto sb_sup = PackedPtr<fp16_t,   Tile2D<1, 1>,   RowMajor>::from_raw(sb_sup_buf.ptr);
    auto sb_aos = TwoLevelScaledTilePtr<SuperBlock_AoS_Spec, RowMajor>::from_raw(sb_aos_buf.ptr);

    float expected = 0.0f;
    for (size_t r = 0; r < rows; ++r) {
        for (size_t sb = 0; sb < sg.cols; ++sb) {
            const float sup_f = 0.125f * static_cast<float>((r + sb) % 4 + 1);
            *sb_sup.tile_ptr(r, sb, rows, sg.cols) = fp16_t(sup_f);
            *sb_aos.super_scale_tile_ptr(r, sb, rows, sg.cols) = fp16_t(sup_f);

            uint8_t *  s_sub = sb_sub.tile_ptr(r, sb, rows, sg.cols);
            uint8_t *  a_sub = sb_aos.sub_scale_tile_ptr(r, sb, rows, sg.cols);
            int4x2_t * s_q   = sb_d.tile_ptr(r, sb, rows, sg.cols);
            int4x2_t * a_q   = sb_aos.data_tile_ptr(r, sb, rows, sg.cols);

            for (size_t g8 = 0; g8 < 8; ++g8) {
                const uint8_t sub_v = static_cast<uint8_t>((r + sb + g8) % 5 + 1);
                s_sub[g8] = sub_v;
                a_sub[g8] = sub_v;
                const float eff = sup_f * static_cast<float>(sub_v);
                for (size_t j = 0; j < 16; ++j) {
                    const int8_t lo = static_cast<int8_t>(((r + sb + g8 + j) % 15) - 7);
                    const int8_t hi = static_cast<int8_t>(((r + sb + g8 + j + 4) % 15) - 7);
                    const int4x2_t p = int4x2_t::pack(lo, hi);
                    s_q[g8 * 16 + j] = p;
                    a_q[g8 * 16 + j] = p;
                    expected += static_cast<float>(lo + hi) * eff;
                }
            }
        }
    }

    SuperBlock_SoA soa_view = SuperBlock_SoA_Flat(sb_d, sb_sub, sb_sup);
    ConstTwoLevelScaledTilePtr<SuperBlock_AoS_Fold, RowMajor> aos_view = sb_aos;

    CHECK(std::fabs(sum_dequant_super_block(soa_view, rows, sg.cols) - expected) < 1e-2f);
    CHECK(std::fabs(sum_dequant_super_block(aos_view, rows, sg.cols) - expected) < 1e-2f);

    // Part 3: Coarse super-scale SoA indexing (super_div_c = 8)
    const auto c2_req = CoarseTwoLevel_SoA::required_bytes(64, 512);
    AlignedBuffer c2_d(64, c2_req.data_bytes);
    AlignedBuffer c2_sub(64, c2_req.sub_scale_bytes);
    AlignedBuffer c2_sup(64, c2_req.super_scale_bytes);
    auto * raw_sup = static_cast<fp16_t *>(c2_sup.ptr);
    for (size_t i = 0; i < 4 * 32; ++i) raw_sup[i] = fp16_t(static_cast<float>((i / 32) + 1));

    CoarseTwoLevel_SoA c2(
        ConstPackedPtr<int4x2_t, TileLayout<C<16>, R<32>>, RowMajor>::from_raw(c2_d.ptr),
        ConstPackedPtr<uint8_t,  TileLayout<C<1>, R<32>>,  RowMajor>::from_raw(c2_sub.ptr),
        ConstPackedPtr<fp16_t,   TileLayout<C<1>, R<32>>,  RowMajor>::from_raw(c2_sup.ptr)
    );
    CHECK(static_cast<float>(c2.super_scale_tile_ptr(0, 7, 2, 16)[0]) == 1.0f);
    CHECK(static_cast<float>(c2.super_scale_tile_ptr(0, 8, 2, 16)[0]) == 2.0f);
    CHECK(static_cast<float>(c2.super_scale_tile_ptr(1, 0, 2, 16)[0]) == 3.0f);
    CHECK(static_cast<float>(c2.super_scale_tile_ptr(1, 15, 2, 16)[0]) == 4.0f);
    CHECK(static_cast<float>(c2.super_scale_tile_ptr_strided(1, 15, 2)[0]) == 4.0f);
}

} // namespace

int main() {
    test_scalar_and_int4_types();
    test_pack_unpack_roundtrip<Folded_2x4x8x8, RowMajor>(29, 53);
    test_pack_unpack_roundtrip<Folded_2x4x8x8, ColMajor>(29, 53);
    test_pack_unpack_roundtrip<KbMb_4x8x32, RowMajor>(45, 70);
    test_pack_unpack_roundtrip<TileLayout<C<4>, R<32>, C<2>>, RowMajor>(41, 19);
    test_subtile_and_strided_indexing();
    test_block_scale_soa_and_aos();
    test_int4x2_pack_and_q4_aos();
    test_asymmetric_quantization();
    test_two_level_scaling();

    std::printf("All spine-tensor-types tests passed!\n");
    return 0;
}
