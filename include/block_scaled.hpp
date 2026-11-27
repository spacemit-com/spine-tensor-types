// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once

#include "data_types.hpp"
#include "packed_ptr.hpp"
#include "tile_layout.hpp"

#include <cassert>
#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace mlir::speir {

namespace detail {

// Validates quantization granularity against logical tile extent:
//   - logical_tile >= group: each outer tile contains (logical_tile / group) scales
//   - logical_tile <  group: (group / logical_tile) outer tiles share 1 scale
constexpr bool valid_scale_ratio(size_t logical_tile_n, size_t scale_n, size_t group_n) noexcept {
    return (logical_tile_n >= group_n)
        ? ((logical_tile_n % group_n == 0) && (scale_n == logical_tile_n / group_n))
        : ((group_n % logical_tile_n == 0) && (scale_n == 1));
}

} // namespace detail

// ============================================================================
// Shared Tile Field Ordering for AoS Interleaved Tiles
// ============================================================================
enum class TileOrder : uint8_t {
    DataFirst,   // [data | scale (| zp/super)] (common repack tile)
    ScaleFirst   // [(super |) scale (| zp) | data] (e.g. ggml block_q8_0 / q4_0 / q4_1)
};

// ============================================================================
// 1. Symmetric Block Scale — SoA (Separate Data & Scale Buffers, 2 Pointers)
// ============================================================================
template <
    typename DataPtr,
    typename ScalePtr,
    size_t GroupR,
    size_t GroupC
>
struct BlockScaledPtr {
    using data_ptr_t   = DataPtr;
    using scale_ptr_t  = ScalePtr;
    using data_elem_t  = typename DataPtr::elem_t;
    using scale_elem_t = typename ScalePtr::elem_t;
    using outer_layout = typename DataPtr::outer_layout;

    struct RequiredBytes {
        size_t data_bytes  = 0;
        size_t scale_bytes = 0;
    };

    static constexpr size_t pack_factor    = DataPtr::pack_factor;
    static constexpr Axis   pack_axis      = DataPtr::pack_axis;
    static constexpr size_t storage_tile_r = DataPtr::storage_tile_r;
    static constexpr size_t storage_tile_c = DataPtr::storage_tile_c;
    static constexpr size_t logical_tile_r = DataPtr::logical_tile_r;
    static constexpr size_t logical_tile_c = DataPtr::logical_tile_c;
    static constexpr size_t tile_r         = logical_tile_r;
    static constexpr size_t tile_c         = logical_tile_c;
    static constexpr size_t group_r        = GroupR;
    static constexpr size_t group_c        = GroupC;

    static_assert(GroupR > 0 && GroupC > 0, "Group dimensions must be positive");
    static_assert(std::is_same_v<typename DataPtr::outer_layout, typename ScalePtr::outer_layout>,
                  "Data and Scale must share the same OuterLayout");
    static_assert(detail::valid_scale_ratio(logical_tile_r, ScalePtr::logical_tile_r, GroupR),
                  "Logical Data tile_r, Scale tile_r and GroupR do not match");
    static_assert(detail::valid_scale_ratio(logical_tile_c, ScalePtr::logical_tile_c, GroupC),
                  "Logical Data tile_c, Scale tile_c and GroupC do not match");

    static constexpr size_t scale_div_r = (logical_tile_r < GroupR) ? (GroupR / logical_tile_r) : 1;
    static constexpr size_t scale_div_c = (logical_tile_c < GroupC) ? (GroupC / logical_tile_c) : 1;

    DataPtr  data{};
    ScalePtr scale{};

    constexpr BlockScaledPtr() = default;
    constexpr BlockScaledPtr(DataPtr d, ScalePtr s) noexcept : data(d), scale(s) {}

    // Zero-overhead safe implicit conversion (const widening, alignment weakening, equivalent layouts)
    template <
        typename OtherData,
        typename OtherScale,
        std::enable_if_t<
            std::is_convertible_v<OtherData, DataPtr> &&
            std::is_convertible_v<OtherScale, ScalePtr> &&
            !(std::is_same_v<OtherData, DataPtr> && std::is_same_v<OtherScale, ScalePtr>),
            int
        > = 0
    >
    constexpr BlockScaledPtr(BlockScaledPtr<OtherData, OtherScale, GroupR, GroupC> other) noexcept
        : data(other.data), scale(other.scale) {}

    // ---- Framework Bridge Helpers ----
    static inline bool is_aligned(const void * data_p, const void * scale_p) noexcept {
        return DataPtr::is_aligned(data_p) && ScalePtr::is_aligned(scale_p);
    }

    static constexpr TileGrid tile_grid(size_t logical_rows, size_t logical_cols) noexcept {
        return DataPtr::tile_grid(logical_rows, logical_cols);
    }

    static constexpr TileGrid scale_tile_grid(size_t logical_rows, size_t logical_cols) noexcept {
        const TileGrid dg = tile_grid(logical_rows, logical_cols);
        return { detail::ceil_div(dg.rows, scale_div_r),
                 detail::ceil_div(dg.cols, scale_div_c) };
    }

    static constexpr RequiredBytes required_bytes(size_t logical_rows, size_t logical_cols) noexcept {
        return { tile_grid(logical_rows, logical_cols).total() * DataPtr::tile_bytes,
                 scale_tile_grid(logical_rows, logical_cols).total() * ScalePtr::tile_bytes };
    }

    // ---- Unified Accessors (Compact & Strided) ----
    inline data_elem_t * data_tile_ptr(size_t br, size_t bc, size_t num_br, size_t num_bc) const noexcept {
        return data.tile_ptr(br, bc, num_br, num_bc);
    }

    inline data_elem_t * data_tile_ptr_strided(size_t br, size_t bc, size_t data_outer_stride) const noexcept {
        return data.tile_ptr_strided(br, bc, data_outer_stride);
    }

    template <typename... SubIdx>
    inline data_elem_t * data_subtile_ptr(size_t br, size_t bc, size_t num_br, size_t num_bc, SubIdx... sub) const noexcept {
        return data.subtile_ptr(br, bc, num_br, num_bc, sub...);
    }

    template <typename... SubIdx>
    inline data_elem_t * data_subtile_ptr_strided(size_t br, size_t bc, size_t data_outer_stride, SubIdx... sub) const noexcept {
        return data.subtile_ptr_strided(br, bc, data_outer_stride, sub...);
    }

    inline scale_elem_t * scale_tile_ptr(size_t br, size_t bc, size_t num_br, size_t num_bc) const noexcept {
        if constexpr (scale_div_r == 1 && scale_div_c == 1) {
            return scale.tile_ptr(br, bc, num_br, num_bc);
        } else {
            return scale.tile_ptr(br / scale_div_r, bc / scale_div_c,
                                  detail::ceil_div(num_br, scale_div_r),
                                  detail::ceil_div(num_bc, scale_div_c));
        }
    }

    inline scale_elem_t * scale_tile_ptr_strided(size_t br, size_t bc, size_t scale_outer_stride) const noexcept {
        return scale.tile_ptr_strided(br / scale_div_r, bc / scale_div_c, scale_outer_stride);
    }

    template <typename... SubIdx>
    inline scale_elem_t * scale_subtile_ptr(size_t br, size_t bc, size_t num_br, size_t num_bc, SubIdx... sub) const noexcept {
        return scale_tile_ptr(br, bc, num_br, num_bc) + ScalePtr::inner_tile::sub_offset(sub...);
    }

    template <typename... SubIdx>
    inline scale_elem_t * scale_subtile_ptr_strided(size_t br, size_t bc, size_t scale_outer_stride, SubIdx... sub) const noexcept {
        return scale_tile_ptr_strided(br, bc, scale_outer_stride) + ScalePtr::inner_tile::sub_offset(sub...);
    }
};

// ============================================================================
// 2. Symmetric Block Scale — AoS (Interleaved Data + Scale Inside Tile, 1 Ptr)
// ============================================================================
template <
    typename DataT,
    typename DataLayout,
    typename ScaleT,
    typename ScaleLayout,
    size_t GroupR,
    size_t GroupC,
    size_t TileAlign = detail::max_align_of<DataT, ScaleT>(),
    TileOrder Order = TileOrder::DataFirst,
    Axis PackAxis = Axis::C
>
struct ScaledTileSpec {
    using data_t       = DataT;
    using scale_t      = ScaleT;
    using data_layout  = DataLayout;
    using scale_layout = ScaleLayout;

    static constexpr size_t pack_factor    = ElemTraits<DataT>::pack_factor;
    static constexpr Axis   pack_axis      = PackAxis;
    static constexpr size_t storage_tile_r = DataLayout::tile_r;
    static constexpr size_t storage_tile_c = DataLayout::tile_c;
    static constexpr size_t logical_tile_r = (PackAxis == Axis::R) ? (storage_tile_r * pack_factor) : storage_tile_r;
    static constexpr size_t logical_tile_c = (PackAxis == Axis::C) ? (storage_tile_c * pack_factor) : storage_tile_c;
    static constexpr size_t tile_r         = logical_tile_r;
    static constexpr size_t tile_c         = logical_tile_c;
    static constexpr size_t group_r        = GroupR;
    static constexpr size_t group_c        = GroupC;
    static constexpr size_t alignment      = TileAlign;
    static constexpr TileOrder order       = Order;

    static_assert(std::is_trivially_copyable_v<DataT> && std::is_trivially_copyable_v<ScaleT>,
                  "ScaledTileSpec DataT and ScaleT must be trivially copyable");
    static_assert(GroupR > 0 && GroupC > 0, "Group dimensions must be positive");
    static_assert(logical_tile_r == ScaleLayout::tile_r * GroupR,
                  "AoS ScaledTile requires logical Data tile_r == Scale tile_r * GroupR");
    static_assert(logical_tile_c == ScaleLayout::tile_c * GroupC,
                  "AoS ScaledTile requires logical Data tile_c == Scale tile_c * GroupC");
    static_assert((TileAlign & (TileAlign - 1)) == 0 &&
                  TileAlign >= alignof(DataT) && TileAlign >= alignof(ScaleT),
                  "TileAlign must be power of two and >= alignof(DataT), alignof(ScaleT)");

    static constexpr size_t data_bytes  = DataLayout::tile_elems * sizeof(DataT);
    static constexpr size_t scale_bytes = ScaleLayout::tile_elems * sizeof(ScaleT);

    static constexpr size_t data_offset =
        (Order == TileOrder::DataFirst) ? 0 : detail::align_up(scale_bytes, alignof(DataT));
    static constexpr size_t scale_offset =
        (Order == TileOrder::DataFirst) ? detail::align_up(data_bytes, alignof(ScaleT)) : 0;
    static constexpr size_t tile_bytes = detail::align_up(
        (Order == TileOrder::DataFirst) ? (scale_offset + scale_bytes) : (data_offset + data_bytes),
        TileAlign
    );
};

// Explicit aligned AoS Spec alias (e.g. 64B cache-line aligned)
template <
    typename DataT,
    typename DataLayout,
    typename ScaleT,
    typename ScaleLayout,
    size_t GroupR,
    size_t GroupC,
    size_t TileAlign = 64,
    TileOrder Order = TileOrder::DataFirst,
    Axis PackAxis = Axis::C
>
using AlignedScaledTileSpec =
    ScaledTileSpec<DataT, DataLayout, ScaleT, ScaleLayout, GroupR, GroupC, TileAlign, Order, PackAxis>;

template <typename S1, typename S2>
inline constexpr bool is_scaled_spec_equivalent_v =
    std::is_same_v<typename S1::data_t, typename S2::data_t> &&
    std::is_same_v<typename S1::scale_t, typename S2::scale_t> &&
    (S1::group_r == S2::group_r) &&
    (S1::group_c == S2::group_c) &&
    (S1::pack_axis == S2::pack_axis) &&
    (S1::order == S2::order) &&
    (S1::data_offset == S2::data_offset) &&
    (S1::scale_offset == S2::scale_offset) &&
    (S1::tile_bytes == S2::tile_bytes) &&
    is_layout_equivalent_v<typename S1::data_layout, typename S2::data_layout> &&
    is_layout_equivalent_v<typename S1::scale_layout, typename S2::scale_layout>;

template <
    typename Spec,
    typename OuterLayout = RowMajor,
    bool IsConst = false
>
struct ScaledTilePtr {
    using spec_t       = Spec;
    using outer_layout = OuterLayout;
    using byte_t       = std::conditional_t<IsConst, const std::byte, std::byte>;
    using data_elem_t  = std::conditional_t<IsConst, const typename Spec::data_t, typename Spec::data_t>;
    using scale_elem_t = std::conditional_t<IsConst, const typename Spec::scale_t, typename Spec::scale_t>;

    static constexpr size_t storage_tile_r = Spec::storage_tile_r;
    static constexpr size_t storage_tile_c = Spec::storage_tile_c;
    static constexpr size_t logical_tile_r = Spec::logical_tile_r;
    static constexpr size_t logical_tile_c = Spec::logical_tile_c;
    static constexpr size_t tile_r         = logical_tile_r;
    static constexpr size_t tile_c         = logical_tile_c;
    static constexpr size_t group_r        = Spec::group_r;
    static constexpr size_t group_c        = Spec::group_c;
    static constexpr size_t tile_bytes     = Spec::tile_bytes;
    static constexpr size_t alignment      = Spec::alignment;

    static_assert(std::is_same_v<OuterLayout, RowMajor> || std::is_same_v<OuterLayout, ColMajor>,
                  "OuterLayout must be RowMajor or ColMajor");

    byte_t * ptr = nullptr;

    constexpr ScaledTilePtr() = default;

    explicit ScaledTilePtr(byte_t * p) noexcept : ptr(p) {
        assert(is_aligned(p) && "Pointer violates required alignment");
    }

    template <
        typename OtherSpec,
        bool OtherConst,
        std::enable_if_t<
            (!OtherConst || IsConst) &&
            (OtherSpec::alignment >= Spec::alignment) &&
            is_scaled_spec_equivalent_v<OtherSpec, Spec> &&
            !(std::is_same_v<OtherSpec, Spec> && OtherConst == IsConst),
            int
        > = 0
    >
    constexpr ScaledTilePtr(ScaledTilePtr<OtherSpec, OuterLayout, OtherConst> other) noexcept
        : ptr(other.ptr) {}

    // ---- Framework Bridge Helpers ----
    static inline bool is_aligned(const void * p) noexcept {
        return (reinterpret_cast<uintptr_t>(p) % Spec::alignment) == 0;
    }

    static constexpr TileGrid tile_grid(size_t logical_rows, size_t logical_cols) noexcept {
        return { detail::ceil_div(logical_rows, logical_tile_r),
                 detail::ceil_div(logical_cols, logical_tile_c) };
    }

    static constexpr size_t required_bytes(size_t logical_rows, size_t logical_cols) noexcept {
        return tile_grid(logical_rows, logical_cols).total() * Spec::tile_bytes;
    }

    template <typename VoidPtr,
              std::enable_if_t<
                  std::is_same_v<VoidPtr, void *> ||
                  (IsConst && std::is_same_v<VoidPtr, const void *>), int> = 0>
    static ScaledTilePtr from_raw(VoidPtr p) noexcept {
        return ScaledTilePtr(static_cast<byte_t *>(p));
    }

    inline byte_t * tile_base_strided(size_t br, size_t bc, size_t outer_stride) const noexcept {
#if defined(__GNUC__) || defined(__clang__)
        auto * base = static_cast<byte_t *>(__builtin_assume_aligned(ptr, Spec::alignment));
#else
        auto * base = ptr;
#endif
        if constexpr (std::is_same_v<OuterLayout, RowMajor>) {
            return base + (br * outer_stride + bc) * Spec::tile_bytes;
        } else {
            return base + (bc * outer_stride + br) * Spec::tile_bytes;
        }
    }

    inline byte_t * tile_base(size_t br, size_t bc, size_t num_br, size_t num_bc) const noexcept {
        if constexpr (std::is_same_v<OuterLayout, RowMajor>) {
            (void)num_br;
            return tile_base_strided(br, bc, num_bc);
        } else {
            (void)num_bc;
            return tile_base_strided(br, bc, num_br);
        }
    }

    // ---- Unified Accessors (Compact & Strided) ----
    inline data_elem_t * data_tile_ptr(size_t br, size_t bc, size_t num_br, size_t num_bc) const noexcept {
        return reinterpret_cast<data_elem_t *>(tile_base(br, bc, num_br, num_bc) + Spec::data_offset);
    }

    inline data_elem_t * data_tile_ptr_strided(size_t br, size_t bc, size_t outer_stride) const noexcept {
        return reinterpret_cast<data_elem_t *>(tile_base_strided(br, bc, outer_stride) + Spec::data_offset);
    }

    template <typename... SubIdx>
    inline data_elem_t * data_subtile_ptr(size_t br, size_t bc, size_t num_br, size_t num_bc, SubIdx... sub) const noexcept {
        return data_tile_ptr(br, bc, num_br, num_bc) + Spec::data_layout::sub_offset(sub...);
    }

    template <typename... SubIdx>
    inline data_elem_t * data_subtile_ptr_strided(size_t br, size_t bc, size_t outer_stride, SubIdx... sub) const noexcept {
        return data_tile_ptr_strided(br, bc, outer_stride) + Spec::data_layout::sub_offset(sub...);
    }

    inline scale_elem_t * scale_tile_ptr(size_t br, size_t bc, size_t num_br, size_t num_bc) const noexcept {
        return reinterpret_cast<scale_elem_t *>(tile_base(br, bc, num_br, num_bc) + Spec::scale_offset);
    }

    inline scale_elem_t * scale_tile_ptr_strided(size_t br, size_t bc, size_t outer_stride) const noexcept {
        return reinterpret_cast<scale_elem_t *>(tile_base_strided(br, bc, outer_stride) + Spec::scale_offset);
    }

    template <typename... SubIdx>
    inline scale_elem_t * scale_subtile_ptr(size_t br, size_t bc, size_t num_br, size_t num_bc, SubIdx... sub) const noexcept {
        return scale_tile_ptr(br, bc, num_br, num_bc) + Spec::scale_layout::sub_offset(sub...);
    }

    template <typename... SubIdx>
    inline scale_elem_t * scale_subtile_ptr_strided(size_t br, size_t bc, size_t outer_stride, SubIdx... sub) const noexcept {
        return scale_tile_ptr_strided(br, bc, outer_stride) + Spec::scale_layout::sub_offset(sub...);
    }
};

template <typename Spec, typename OuterLayout = RowMajor>
using ConstScaledTilePtr = ScaledTilePtr<Spec, OuterLayout, true>;

// ============================================================================
// 3. Asymmetric Block Scale (Data + Scale + Zero-Point / Min: AWQ, GPTQ, Q4_1)
// ============================================================================

// ---- 3a. SoA Asymmetric Block Scale (3 Pointers) ----
template <
    typename DataPtr,
    typename ScalePtr,
    typename ZpPtr,
    size_t GroupR,
    size_t GroupC
>
struct AsymBlockScaledPtr {
    using data_ptr_t   = DataPtr;
    using scale_ptr_t  = ScalePtr;
    using zp_ptr_t     = ZpPtr;
    using data_elem_t  = typename DataPtr::elem_t;
    using scale_elem_t = typename ScalePtr::elem_t;
    using zp_elem_t    = typename ZpPtr::elem_t;
    using outer_layout = typename DataPtr::outer_layout;

    struct RequiredBytes {
        size_t data_bytes  = 0;
        size_t scale_bytes = 0;
        size_t zp_bytes    = 0;
    };

    static constexpr size_t pack_factor    = DataPtr::pack_factor;
    static constexpr Axis   pack_axis      = DataPtr::pack_axis;
    static constexpr size_t storage_tile_r = DataPtr::storage_tile_r;
    static constexpr size_t storage_tile_c = DataPtr::storage_tile_c;
    static constexpr size_t logical_tile_r = DataPtr::logical_tile_r;
    static constexpr size_t logical_tile_c = DataPtr::logical_tile_c;
    static constexpr size_t tile_r         = logical_tile_r;
    static constexpr size_t tile_c         = logical_tile_c;
    static constexpr size_t group_r        = GroupR;
    static constexpr size_t group_c        = GroupC;

    static_assert(GroupR > 0 && GroupC > 0, "Group dimensions must be positive");
    static_assert(std::is_same_v<typename DataPtr::outer_layout, typename ScalePtr::outer_layout> &&
                  std::is_same_v<typename DataPtr::outer_layout, typename ZpPtr::outer_layout>,
                  "Data, Scale and Zp must share the same OuterLayout");
    static_assert(detail::valid_scale_ratio(logical_tile_r, ScalePtr::logical_tile_r, GroupR) &&
                  detail::valid_scale_ratio(logical_tile_c, ScalePtr::logical_tile_c, GroupC),
                  "Logical Data tile, Scale tile and Group do not match");
    static_assert(detail::valid_scale_ratio(logical_tile_r, ZpPtr::logical_tile_r, GroupR) &&
                  detail::valid_scale_ratio(logical_tile_c, ZpPtr::logical_tile_c, GroupC),
                  "Logical Data tile, Zp tile and Group do not match");

    static constexpr size_t scale_div_r = (logical_tile_r < GroupR) ? (GroupR / logical_tile_r) : 1;
    static constexpr size_t scale_div_c = (logical_tile_c < GroupC) ? (GroupC / logical_tile_c) : 1;

    DataPtr  data{};
    ScalePtr scale{};
    ZpPtr    zp{};

    constexpr AsymBlockScaledPtr() = default;
    constexpr AsymBlockScaledPtr(DataPtr d, ScalePtr s, ZpPtr z) noexcept : data(d), scale(s), zp(z) {}

    template <
        typename OtherData,
        typename OtherScale,
        typename OtherZp,
        std::enable_if_t<
            std::is_convertible_v<OtherData, DataPtr> &&
            std::is_convertible_v<OtherScale, ScalePtr> &&
            std::is_convertible_v<OtherZp, ZpPtr> &&
            !(std::is_same_v<OtherData, DataPtr> &&
              std::is_same_v<OtherScale, ScalePtr> &&
              std::is_same_v<OtherZp, ZpPtr>),
            int
        > = 0
    >
    constexpr AsymBlockScaledPtr(AsymBlockScaledPtr<OtherData, OtherScale, OtherZp, GroupR, GroupC> other) noexcept
        : data(other.data), scale(other.scale), zp(other.zp) {}

    static inline bool is_aligned(const void * data_p, const void * scale_p, const void * zp_p) noexcept {
        return DataPtr::is_aligned(data_p) && ScalePtr::is_aligned(scale_p) && ZpPtr::is_aligned(zp_p);
    }

    static constexpr TileGrid tile_grid(size_t logical_rows, size_t logical_cols) noexcept {
        return DataPtr::tile_grid(logical_rows, logical_cols);
    }

    static constexpr TileGrid scale_tile_grid(size_t logical_rows, size_t logical_cols) noexcept {
        const TileGrid dg = tile_grid(logical_rows, logical_cols);
        return { detail::ceil_div(dg.rows, scale_div_r),
                 detail::ceil_div(dg.cols, scale_div_c) };
    }

    static constexpr RequiredBytes required_bytes(size_t logical_rows, size_t logical_cols) noexcept {
        const size_t n_data  = tile_grid(logical_rows, logical_cols).total();
        const size_t n_param = scale_tile_grid(logical_rows, logical_cols).total();
        return { n_data * DataPtr::tile_bytes,
                 n_param * ScalePtr::tile_bytes,
                 n_param * ZpPtr::tile_bytes };
    }

    // ---- Unified Accessors ----
    inline data_elem_t * data_tile_ptr(size_t br, size_t bc, size_t num_br, size_t num_bc) const noexcept {
        return data.tile_ptr(br, bc, num_br, num_bc);
    }

    inline data_elem_t * data_tile_ptr_strided(size_t br, size_t bc, size_t data_outer_stride) const noexcept {
        return data.tile_ptr_strided(br, bc, data_outer_stride);
    }

    template <typename... SubIdx>
    inline data_elem_t * data_subtile_ptr(size_t br, size_t bc, size_t num_br, size_t num_bc, SubIdx... sub) const noexcept {
        return data.subtile_ptr(br, bc, num_br, num_bc, sub...);
    }

    template <typename... SubIdx>
    inline data_elem_t * data_subtile_ptr_strided(size_t br, size_t bc, size_t data_outer_stride, SubIdx... sub) const noexcept {
        return data.subtile_ptr_strided(br, bc, data_outer_stride, sub...);
    }

    inline scale_elem_t * scale_tile_ptr(size_t br, size_t bc, size_t num_br, size_t num_bc) const noexcept {
        if constexpr (scale_div_r == 1 && scale_div_c == 1) {
            return scale.tile_ptr(br, bc, num_br, num_bc);
        } else {
            return scale.tile_ptr(br / scale_div_r, bc / scale_div_c,
                                  detail::ceil_div(num_br, scale_div_r),
                                  detail::ceil_div(num_bc, scale_div_c));
        }
    }

    inline scale_elem_t * scale_tile_ptr_strided(size_t br, size_t bc, size_t scale_outer_stride) const noexcept {
        return scale.tile_ptr_strided(br / scale_div_r, bc / scale_div_c, scale_outer_stride);
    }

    template <typename... SubIdx>
    inline scale_elem_t * scale_subtile_ptr(size_t br, size_t bc, size_t num_br, size_t num_bc, SubIdx... sub) const noexcept {
        return scale_tile_ptr(br, bc, num_br, num_bc) + ScalePtr::inner_tile::sub_offset(sub...);
    }

    template <typename... SubIdx>
    inline scale_elem_t * scale_subtile_ptr_strided(size_t br, size_t bc, size_t scale_outer_stride, SubIdx... sub) const noexcept {
        return scale_tile_ptr_strided(br, bc, scale_outer_stride) + ScalePtr::inner_tile::sub_offset(sub...);
    }

    inline zp_elem_t * zp_tile_ptr(size_t br, size_t bc, size_t num_br, size_t num_bc) const noexcept {
        if constexpr (scale_div_r == 1 && scale_div_c == 1) {
            return zp.tile_ptr(br, bc, num_br, num_bc);
        } else {
            return zp.tile_ptr(br / scale_div_r, bc / scale_div_c,
                               detail::ceil_div(num_br, scale_div_r),
                               detail::ceil_div(num_bc, scale_div_c));
        }
    }

    inline zp_elem_t * zp_tile_ptr_strided(size_t br, size_t bc, size_t zp_outer_stride) const noexcept {
        return zp.tile_ptr_strided(br / scale_div_r, bc / scale_div_c, zp_outer_stride);
    }

    template <typename... SubIdx>
    inline zp_elem_t * zp_subtile_ptr(size_t br, size_t bc, size_t num_br, size_t num_bc, SubIdx... sub) const noexcept {
        return zp_tile_ptr(br, bc, num_br, num_bc) + ZpPtr::inner_tile::sub_offset(sub...);
    }

    template <typename... SubIdx>
    inline zp_elem_t * zp_subtile_ptr_strided(size_t br, size_t bc, size_t zp_outer_stride, SubIdx... sub) const noexcept {
        return zp_tile_ptr_strided(br, bc, zp_outer_stride) + ZpPtr::inner_tile::sub_offset(sub...);
    }
};

// ---- 3b. AoS Asymmetric Block Scale (Interleaved Data + Scale + Zp, 1 Ptr) ----
template <
    typename DataT,
    typename DataLayout,
    typename ScaleT,
    typename ScaleLayout,
    typename ZpT,
    typename ZpLayout,
    size_t GroupR,
    size_t GroupC,
    size_t TileAlign = detail::max_align_of<DataT, ScaleT, ZpT>(),
    TileOrder Order = TileOrder::DataFirst,
    Axis PackAxis = Axis::C,
    Axis ZpPackAxis = Axis::C
>
struct AsymScaledTileSpec {
    using data_t       = DataT;
    using scale_t      = ScaleT;
    using zp_t         = ZpT;
    using data_layout  = DataLayout;
    using scale_layout = ScaleLayout;
    using zp_layout    = ZpLayout;

    static constexpr size_t pack_factor    = ElemTraits<DataT>::pack_factor;
    static constexpr size_t zp_pack_factor = ElemTraits<ZpT>::pack_factor;
    static constexpr Axis   pack_axis      = PackAxis;
    static constexpr Axis   zp_pack_axis   = ZpPackAxis;
    static constexpr size_t storage_tile_r = DataLayout::tile_r;
    static constexpr size_t storage_tile_c = DataLayout::tile_c;
    static constexpr size_t logical_tile_r = (PackAxis == Axis::R) ? (storage_tile_r * pack_factor) : storage_tile_r;
    static constexpr size_t logical_tile_c = (PackAxis == Axis::C) ? (storage_tile_c * pack_factor) : storage_tile_c;
    static constexpr size_t tile_r         = logical_tile_r;
    static constexpr size_t tile_c         = logical_tile_c;
    static constexpr size_t zp_logical_r   = (ZpPackAxis == Axis::R) ? (ZpLayout::tile_r * zp_pack_factor) : ZpLayout::tile_r;
    static constexpr size_t zp_logical_c   = (ZpPackAxis == Axis::C) ? (ZpLayout::tile_c * zp_pack_factor) : ZpLayout::tile_c;
    static constexpr size_t group_r        = GroupR;
    static constexpr size_t group_c        = GroupC;
    static constexpr size_t alignment      = TileAlign;
    static constexpr TileOrder order       = Order;

    static_assert(std::is_trivially_copyable_v<DataT> &&
                  std::is_trivially_copyable_v<ScaleT> &&
                  std::is_trivially_copyable_v<ZpT>,
                  "AsymScaledTileSpec element types must be trivially copyable");
    static_assert(GroupR > 0 && GroupC > 0, "Group dimensions must be positive");
    static_assert(logical_tile_r == ScaleLayout::tile_r * GroupR &&
                  logical_tile_c == ScaleLayout::tile_c * GroupC,
                  "AoS AsymScaledTile requires logical Data tile == Scale tile * Group");
    static_assert(logical_tile_r == zp_logical_r * GroupR &&
                  logical_tile_c == zp_logical_c * GroupC,
                  "AoS AsymScaledTile requires logical Data tile == Zp tile * Group");
    static_assert((TileAlign & (TileAlign - 1)) == 0 &&
                  TileAlign >= alignof(DataT) && TileAlign >= alignof(ScaleT) && TileAlign >= alignof(ZpT),
                  "TileAlign must be power of two and >= element alignments");

    static constexpr size_t data_bytes  = DataLayout::tile_elems * sizeof(DataT);
    static constexpr size_t scale_bytes = ScaleLayout::tile_elems * sizeof(ScaleT);
    static constexpr size_t zp_bytes    = ZpLayout::tile_elems * sizeof(ZpT);

    // DataFirst:  [data | pad | scale | pad | zp | pad]
    // ScaleFirst: [scale | pad | zp | pad | data | pad]  (matches ggml block_q4_1 / block_q8_1)
    static constexpr size_t scale_offset =
        (Order == TileOrder::DataFirst) ? detail::align_up(data_bytes, alignof(ScaleT)) : 0;
    static constexpr size_t zp_offset =
        detail::align_up(scale_offset + scale_bytes, alignof(ZpT));
    static constexpr size_t data_offset =
        (Order == TileOrder::DataFirst) ? 0 : detail::align_up(zp_offset + zp_bytes, alignof(DataT));
    static constexpr size_t tile_bytes = detail::align_up(
        (Order == TileOrder::DataFirst) ? (zp_offset + zp_bytes) : (data_offset + data_bytes),
        TileAlign
    );
};

template <typename S1, typename S2>
inline constexpr bool is_asym_scaled_spec_equivalent_v =
    std::is_same_v<typename S1::data_t, typename S2::data_t> &&
    std::is_same_v<typename S1::scale_t, typename S2::scale_t> &&
    std::is_same_v<typename S1::zp_t, typename S2::zp_t> &&
    (S1::group_r == S2::group_r) &&
    (S1::group_c == S2::group_c) &&
    (S1::pack_axis == S2::pack_axis) &&
    (S1::zp_pack_axis == S2::zp_pack_axis) &&
    (S1::order == S2::order) &&
    (S1::data_offset == S2::data_offset) &&
    (S1::scale_offset == S2::scale_offset) &&
    (S1::zp_offset == S2::zp_offset) &&
    (S1::tile_bytes == S2::tile_bytes) &&
    is_layout_equivalent_v<typename S1::data_layout, typename S2::data_layout> &&
    is_layout_equivalent_v<typename S1::scale_layout, typename S2::scale_layout> &&
    is_layout_equivalent_v<typename S1::zp_layout, typename S2::zp_layout>;

template <
    typename Spec,
    typename OuterLayout = RowMajor,
    bool IsConst = false
>
struct AsymScaledTilePtr {
    using spec_t       = Spec;
    using outer_layout = OuterLayout;
    using byte_t       = std::conditional_t<IsConst, const std::byte, std::byte>;
    using data_elem_t  = std::conditional_t<IsConst, const typename Spec::data_t, typename Spec::data_t>;
    using scale_elem_t = std::conditional_t<IsConst, const typename Spec::scale_t, typename Spec::scale_t>;
    using zp_elem_t    = std::conditional_t<IsConst, const typename Spec::zp_t, typename Spec::zp_t>;

    static constexpr size_t storage_tile_r = Spec::storage_tile_r;
    static constexpr size_t storage_tile_c = Spec::storage_tile_c;
    static constexpr size_t logical_tile_r = Spec::logical_tile_r;
    static constexpr size_t logical_tile_c = Spec::logical_tile_c;
    static constexpr size_t tile_r         = logical_tile_r;
    static constexpr size_t tile_c         = logical_tile_c;
    static constexpr size_t group_r        = Spec::group_r;
    static constexpr size_t group_c        = Spec::group_c;
    static constexpr size_t tile_bytes     = Spec::tile_bytes;
    static constexpr size_t alignment      = Spec::alignment;

    static_assert(std::is_same_v<OuterLayout, RowMajor> || std::is_same_v<OuterLayout, ColMajor>,
                  "OuterLayout must be RowMajor or ColMajor");

    byte_t * ptr = nullptr;

    constexpr AsymScaledTilePtr() = default;

    explicit AsymScaledTilePtr(byte_t * p) noexcept : ptr(p) {
        assert(is_aligned(p) && "Pointer violates required alignment");
    }

    template <
        typename OtherSpec,
        bool OtherConst,
        std::enable_if_t<
            (!OtherConst || IsConst) &&
            (OtherSpec::alignment >= Spec::alignment) &&
            is_asym_scaled_spec_equivalent_v<OtherSpec, Spec> &&
            !(std::is_same_v<OtherSpec, Spec> && OtherConst == IsConst),
            int
        > = 0
    >
    constexpr AsymScaledTilePtr(AsymScaledTilePtr<OtherSpec, OuterLayout, OtherConst> other) noexcept
        : ptr(other.ptr) {}

    static inline bool is_aligned(const void * p) noexcept {
        return (reinterpret_cast<uintptr_t>(p) % Spec::alignment) == 0;
    }

    static constexpr TileGrid tile_grid(size_t logical_rows, size_t logical_cols) noexcept {
        return { detail::ceil_div(logical_rows, logical_tile_r),
                 detail::ceil_div(logical_cols, logical_tile_c) };
    }

    static constexpr size_t required_bytes(size_t logical_rows, size_t logical_cols) noexcept {
        return tile_grid(logical_rows, logical_cols).total() * Spec::tile_bytes;
    }

    template <typename VoidPtr,
              std::enable_if_t<
                  std::is_same_v<VoidPtr, void *> ||
                  (IsConst && std::is_same_v<VoidPtr, const void *>), int> = 0>
    static AsymScaledTilePtr from_raw(VoidPtr p) noexcept {
        return AsymScaledTilePtr(static_cast<byte_t *>(p));
    }

    inline byte_t * tile_base_strided(size_t br, size_t bc, size_t outer_stride) const noexcept {
#if defined(__GNUC__) || defined(__clang__)
        auto * base = static_cast<byte_t *>(__builtin_assume_aligned(ptr, Spec::alignment));
#else
        auto * base = ptr;
#endif
        if constexpr (std::is_same_v<OuterLayout, RowMajor>) {
            return base + (br * outer_stride + bc) * Spec::tile_bytes;
        } else {
            return base + (bc * outer_stride + br) * Spec::tile_bytes;
        }
    }

    inline byte_t * tile_base(size_t br, size_t bc, size_t num_br, size_t num_bc) const noexcept {
        if constexpr (std::is_same_v<OuterLayout, RowMajor>) {
            (void)num_br;
            return tile_base_strided(br, bc, num_bc);
        } else {
            (void)num_bc;
            return tile_base_strided(br, bc, num_br);
        }
    }

    // ---- Unified Accessors (Identical API to SoA AsymBlockScaledPtr) ----
    inline data_elem_t * data_tile_ptr(size_t br, size_t bc, size_t num_br, size_t num_bc) const noexcept {
        return reinterpret_cast<data_elem_t *>(tile_base(br, bc, num_br, num_bc) + Spec::data_offset);
    }

    inline data_elem_t * data_tile_ptr_strided(size_t br, size_t bc, size_t outer_stride) const noexcept {
        return reinterpret_cast<data_elem_t *>(tile_base_strided(br, bc, outer_stride) + Spec::data_offset);
    }

    template <typename... SubIdx>
    inline data_elem_t * data_subtile_ptr(size_t br, size_t bc, size_t num_br, size_t num_bc, SubIdx... sub) const noexcept {
        return data_tile_ptr(br, bc, num_br, num_bc) + Spec::data_layout::sub_offset(sub...);
    }

    template <typename... SubIdx>
    inline data_elem_t * data_subtile_ptr_strided(size_t br, size_t bc, size_t outer_stride, SubIdx... sub) const noexcept {
        return data_tile_ptr_strided(br, bc, outer_stride) + Spec::data_layout::sub_offset(sub...);
    }

    inline scale_elem_t * scale_tile_ptr(size_t br, size_t bc, size_t num_br, size_t num_bc) const noexcept {
        return reinterpret_cast<scale_elem_t *>(tile_base(br, bc, num_br, num_bc) + Spec::scale_offset);
    }

    inline scale_elem_t * scale_tile_ptr_strided(size_t br, size_t bc, size_t outer_stride) const noexcept {
        return reinterpret_cast<scale_elem_t *>(tile_base_strided(br, bc, outer_stride) + Spec::scale_offset);
    }

    template <typename... SubIdx>
    inline scale_elem_t * scale_subtile_ptr(size_t br, size_t bc, size_t num_br, size_t num_bc, SubIdx... sub) const noexcept {
        return scale_tile_ptr(br, bc, num_br, num_bc) + Spec::scale_layout::sub_offset(sub...);
    }

    template <typename... SubIdx>
    inline scale_elem_t * scale_subtile_ptr_strided(size_t br, size_t bc, size_t outer_stride, SubIdx... sub) const noexcept {
        return scale_tile_ptr_strided(br, bc, outer_stride) + Spec::scale_layout::sub_offset(sub...);
    }

    inline zp_elem_t * zp_tile_ptr(size_t br, size_t bc, size_t num_br, size_t num_bc) const noexcept {
        return reinterpret_cast<zp_elem_t *>(tile_base(br, bc, num_br, num_bc) + Spec::zp_offset);
    }

    inline zp_elem_t * zp_tile_ptr_strided(size_t br, size_t bc, size_t outer_stride) const noexcept {
        return reinterpret_cast<zp_elem_t *>(tile_base_strided(br, bc, outer_stride) + Spec::zp_offset);
    }

    template <typename... SubIdx>
    inline zp_elem_t * zp_subtile_ptr(size_t br, size_t bc, size_t num_br, size_t num_bc, SubIdx... sub) const noexcept {
        return zp_tile_ptr(br, bc, num_br, num_bc) + Spec::zp_layout::sub_offset(sub...);
    }

    template <typename... SubIdx>
    inline zp_elem_t * zp_subtile_ptr_strided(size_t br, size_t bc, size_t outer_stride, SubIdx... sub) const noexcept {
        return zp_tile_ptr_strided(br, bc, outer_stride) + Spec::zp_layout::sub_offset(sub...);
    }
};

template <typename Spec, typename OuterLayout = RowMajor>
using ConstAsymScaledTilePtr = AsymScaledTilePtr<Spec, OuterLayout, true>;

// ============================================================================
// 4. Two-Level Scaling
//    4a. Per-Tensor Global Scale Wrapper (e.g. NVFP4: per-16 FP8 + global FP32)
//    4b. Hierarchical Super-Block + Sub-Block Scaling (SoA & AoS, e.g. Q4_K)
// ============================================================================

// ---- 4a. Global Per-Tensor Second-Level Scale Wrapper ----
template <
    typename InnerScaledPtr,
    typename GlobalScaleT = float
>
struct GlobalScaledPtr {
    using inner_ptr_t    = InnerScaledPtr;
    using global_scale_t = GlobalScaleT;
    using data_elem_t    = typename InnerScaledPtr::data_elem_t;
    using scale_elem_t   = typename InnerScaledPtr::scale_elem_t;
    using outer_layout   = typename InnerScaledPtr::outer_layout;

    static constexpr size_t storage_tile_r = InnerScaledPtr::storage_tile_r;
    static constexpr size_t storage_tile_c = InnerScaledPtr::storage_tile_c;
    static constexpr size_t logical_tile_r = InnerScaledPtr::logical_tile_r;
    static constexpr size_t logical_tile_c = InnerScaledPtr::logical_tile_c;
    static constexpr size_t tile_r         = logical_tile_r;
    static constexpr size_t tile_c         = logical_tile_c;
    static constexpr size_t group_r        = InnerScaledPtr::group_r;
    static constexpr size_t group_c        = InnerScaledPtr::group_c;

    static_assert(std::is_trivially_copyable_v<GlobalScaleT>,
                  "GlobalScaleT must be trivially copyable");

    InnerScaledPtr inner{};
    GlobalScaleT   global_scale{};

    constexpr GlobalScaledPtr() = default;
    constexpr GlobalScaledPtr(InnerScaledPtr p, GlobalScaleT gs) noexcept
        : inner(p), global_scale(gs) {}

    template <
        typename OtherInner,
        std::enable_if_t<
            std::is_convertible_v<OtherInner, InnerScaledPtr> &&
            !std::is_same_v<OtherInner, InnerScaledPtr>,
            int
        > = 0
    >
    constexpr GlobalScaledPtr(GlobalScaledPtr<OtherInner, GlobalScaleT> other) noexcept
        : inner(other.inner), global_scale(other.global_scale) {}

    static constexpr TileGrid tile_grid(size_t logical_rows, size_t logical_cols) noexcept {
        return InnerScaledPtr::tile_grid(logical_rows, logical_cols);
    }

    static constexpr auto required_bytes(size_t logical_rows, size_t logical_cols) noexcept {
        return InnerScaledPtr::required_bytes(logical_rows, logical_cols);
    }

    inline data_elem_t * data_tile_ptr(size_t br, size_t bc, size_t num_br, size_t num_bc) const noexcept {
        return inner.data_tile_ptr(br, bc, num_br, num_bc);
    }

    inline data_elem_t * data_tile_ptr_strided(size_t br, size_t bc, size_t outer_stride) const noexcept {
        return inner.data_tile_ptr_strided(br, bc, outer_stride);
    }

    template <typename... SubIdx>
    inline data_elem_t * data_subtile_ptr(size_t br, size_t bc, size_t num_br, size_t num_bc, SubIdx... sub) const noexcept {
        return inner.data_subtile_ptr(br, bc, num_br, num_bc, sub...);
    }

    template <typename... SubIdx>
    inline data_elem_t * data_subtile_ptr_strided(size_t br, size_t bc, size_t outer_stride, SubIdx... sub) const noexcept {
        return inner.data_subtile_ptr_strided(br, bc, outer_stride, sub...);
    }

    inline scale_elem_t * scale_tile_ptr(size_t br, size_t bc, size_t num_br, size_t num_bc) const noexcept {
        return inner.scale_tile_ptr(br, bc, num_br, num_bc);
    }

    inline scale_elem_t * scale_tile_ptr_strided(size_t br, size_t bc, size_t outer_stride) const noexcept {
        return inner.scale_tile_ptr_strided(br, bc, outer_stride);
    }

    template <typename... SubIdx>
    inline scale_elem_t * scale_subtile_ptr(size_t br, size_t bc, size_t num_br, size_t num_bc, SubIdx... sub) const noexcept {
        return inner.scale_subtile_ptr(br, bc, num_br, num_bc, sub...);
    }

    template <typename... SubIdx>
    inline scale_elem_t * scale_subtile_ptr_strided(size_t br, size_t bc, size_t outer_stride, SubIdx... sub) const noexcept {
        return inner.scale_subtile_ptr_strided(br, bc, outer_stride, sub...);
    }
};

// ---- 4b. SoA Hierarchical Two-Level Block Scale (3 Pointers: Data + SubScale + SuperScale) ----
template <
    typename DataPtr,
    typename SubScalePtr,
    typename SuperScalePtr,
    size_t SubGroupR,
    size_t SubGroupC,
    size_t SuperGroupR,
    size_t SuperGroupC
>
struct TwoLevelBlockScaledPtr {
    using data_ptr_t         = DataPtr;
    using sub_scale_ptr_t    = SubScalePtr;
    using super_scale_ptr_t  = SuperScalePtr;
    using data_elem_t        = typename DataPtr::elem_t;
    using scale_elem_t       = typename SubScalePtr::elem_t;
    using super_scale_elem_t = typename SuperScalePtr::elem_t;
    using outer_layout       = typename DataPtr::outer_layout;

    struct RequiredBytes {
        size_t data_bytes        = 0;
        size_t sub_scale_bytes   = 0;
        size_t super_scale_bytes = 0;
    };

    static constexpr size_t pack_factor    = DataPtr::pack_factor;
    static constexpr Axis   pack_axis      = DataPtr::pack_axis;
    static constexpr size_t storage_tile_r = DataPtr::storage_tile_r;
    static constexpr size_t storage_tile_c = DataPtr::storage_tile_c;
    static constexpr size_t logical_tile_r = DataPtr::logical_tile_r;
    static constexpr size_t logical_tile_c = DataPtr::logical_tile_c;
    static constexpr size_t tile_r         = logical_tile_r;
    static constexpr size_t tile_c         = logical_tile_c;
    static constexpr size_t group_r        = SubGroupR;
    static constexpr size_t group_c        = SubGroupC;
    static constexpr size_t sub_group_r    = SubGroupR;
    static constexpr size_t sub_group_c    = SubGroupC;
    static constexpr size_t super_group_r  = SuperGroupR;
    static constexpr size_t super_group_c  = SuperGroupC;

    static_assert(SubGroupR > 0 && SubGroupC > 0 && SuperGroupR > 0 && SuperGroupC > 0,
                  "Group dimensions must be positive");
    static_assert(SuperGroupR >= SubGroupR && (SuperGroupR % SubGroupR == 0) &&
                  SuperGroupC >= SubGroupC && (SuperGroupC % SubGroupC == 0),
                  "SuperGroup must be a positive integer multiple of SubGroup");
    static_assert(std::is_same_v<typename DataPtr::outer_layout, typename SubScalePtr::outer_layout> &&
                  std::is_same_v<typename DataPtr::outer_layout, typename SuperScalePtr::outer_layout>,
                  "Data, SubScale and SuperScale must share the same OuterLayout");
    static_assert(detail::valid_scale_ratio(logical_tile_r, SubScalePtr::logical_tile_r, SubGroupR) &&
                  detail::valid_scale_ratio(logical_tile_c, SubScalePtr::logical_tile_c, SubGroupC),
                  "Logical Data tile, SubScale tile and SubGroup do not match");
    static_assert(detail::valid_scale_ratio(logical_tile_r, SuperScalePtr::logical_tile_r, SuperGroupR) &&
                  detail::valid_scale_ratio(logical_tile_c, SuperScalePtr::logical_tile_c, SuperGroupC),
                  "Logical Data tile, SuperScale tile and SuperGroup do not match");

    static constexpr size_t sub_div_r   = (logical_tile_r < SubGroupR)   ? (SubGroupR / logical_tile_r)   : 1;
    static constexpr size_t sub_div_c   = (logical_tile_c < SubGroupC)   ? (SubGroupC / logical_tile_c)   : 1;
    static constexpr size_t super_div_r = (logical_tile_r < SuperGroupR) ? (SuperGroupR / logical_tile_r) : 1;
    static constexpr size_t super_div_c = (logical_tile_c < SuperGroupC) ? (SuperGroupC / logical_tile_c) : 1;

    DataPtr       data{};
    SubScalePtr   sub_scale{};
    SuperScalePtr super_scale{};

    constexpr TwoLevelBlockScaledPtr() = default;
    constexpr TwoLevelBlockScaledPtr(DataPtr d, SubScalePtr sub, SuperScalePtr sup) noexcept
        : data(d), sub_scale(sub), super_scale(sup) {}

    template <
        typename OtherData,
        typename OtherSub,
        typename OtherSup,
        std::enable_if_t<
            std::is_convertible_v<OtherData, DataPtr> &&
            std::is_convertible_v<OtherSub, SubScalePtr> &&
            std::is_convertible_v<OtherSup, SuperScalePtr> &&
            !(std::is_same_v<OtherData, DataPtr> &&
              std::is_same_v<OtherSub, SubScalePtr> &&
              std::is_same_v<OtherSup, SuperScalePtr>),
            int
        > = 0
    >
    constexpr TwoLevelBlockScaledPtr(
        TwoLevelBlockScaledPtr<OtherData, OtherSub, OtherSup, SubGroupR, SubGroupC, SuperGroupR, SuperGroupC> other
    ) noexcept : data(other.data), sub_scale(other.sub_scale), super_scale(other.super_scale) {}

    static inline bool is_aligned(const void * data_p, const void * sub_p, const void * sup_p) noexcept {
        return DataPtr::is_aligned(data_p) && SubScalePtr::is_aligned(sub_p) && SuperScalePtr::is_aligned(sup_p);
    }

    static constexpr TileGrid tile_grid(size_t logical_rows, size_t logical_cols) noexcept {
        return DataPtr::tile_grid(logical_rows, logical_cols);
    }

    static constexpr TileGrid sub_scale_tile_grid(size_t logical_rows, size_t logical_cols) noexcept {
        const TileGrid dg = tile_grid(logical_rows, logical_cols);
        return { detail::ceil_div(dg.rows, sub_div_r), detail::ceil_div(dg.cols, sub_div_c) };
    }

    static constexpr TileGrid super_scale_tile_grid(size_t logical_rows, size_t logical_cols) noexcept {
        const TileGrid dg = tile_grid(logical_rows, logical_cols);
        return { detail::ceil_div(dg.rows, super_div_r), detail::ceil_div(dg.cols, super_div_c) };
    }

    static constexpr RequiredBytes required_bytes(size_t logical_rows, size_t logical_cols) noexcept {
        return { tile_grid(logical_rows, logical_cols).total() * DataPtr::tile_bytes,
                 sub_scale_tile_grid(logical_rows, logical_cols).total() * SubScalePtr::tile_bytes,
                 super_scale_tile_grid(logical_rows, logical_cols).total() * SuperScalePtr::tile_bytes };
    }

    // ---- Unified Accessors ----
    inline data_elem_t * data_tile_ptr(size_t br, size_t bc, size_t num_br, size_t num_bc) const noexcept {
        return data.tile_ptr(br, bc, num_br, num_bc);
    }

    inline data_elem_t * data_tile_ptr_strided(size_t br, size_t bc, size_t data_outer_stride) const noexcept {
        return data.tile_ptr_strided(br, bc, data_outer_stride);
    }

    template <typename... SubIdx>
    inline data_elem_t * data_subtile_ptr(size_t br, size_t bc, size_t num_br, size_t num_bc, SubIdx... sub) const noexcept {
        return data.subtile_ptr(br, bc, num_br, num_bc, sub...);
    }

    template <typename... SubIdx>
    inline data_elem_t * data_subtile_ptr_strided(size_t br, size_t bc, size_t data_outer_stride, SubIdx... sub) const noexcept {
        return data.subtile_ptr_strided(br, bc, data_outer_stride, sub...);
    }

    inline scale_elem_t * sub_scale_tile_ptr(size_t br, size_t bc, size_t num_br, size_t num_bc) const noexcept {
        if constexpr (sub_div_r == 1 && sub_div_c == 1) {
            return sub_scale.tile_ptr(br, bc, num_br, num_bc);
        } else {
            return sub_scale.tile_ptr(br / sub_div_r, bc / sub_div_c,
                                      detail::ceil_div(num_br, sub_div_r),
                                      detail::ceil_div(num_bc, sub_div_c));
        }
    }

    inline scale_elem_t * sub_scale_tile_ptr_strided(size_t br, size_t bc, size_t sub_outer_stride) const noexcept {
        return sub_scale.tile_ptr_strided(br / sub_div_r, bc / sub_div_c, sub_outer_stride);
    }

    template <typename... SubIdx>
    inline scale_elem_t * sub_scale_subtile_ptr(size_t br, size_t bc, size_t num_br, size_t num_bc, SubIdx... sub) const noexcept {
        return sub_scale_tile_ptr(br, bc, num_br, num_bc) + SubScalePtr::inner_tile::sub_offset(sub...);
    }

    inline scale_elem_t * scale_tile_ptr(size_t br, size_t bc, size_t num_br, size_t num_bc) const noexcept {
        return sub_scale_tile_ptr(br, bc, num_br, num_bc);
    }

    inline super_scale_elem_t * super_scale_tile_ptr(size_t br, size_t bc, size_t num_br, size_t num_bc) const noexcept {
        if constexpr (super_div_r == 1 && super_div_c == 1) {
            return super_scale.tile_ptr(br, bc, num_br, num_bc);
        } else {
            return super_scale.tile_ptr(br / super_div_r, bc / super_div_c,
                                        detail::ceil_div(num_br, super_div_r),
                                        detail::ceil_div(num_bc, super_div_c));
        }
    }

    inline super_scale_elem_t * super_scale_tile_ptr_strided(size_t br, size_t bc, size_t sup_outer_stride) const noexcept {
        return super_scale.tile_ptr_strided(br / super_div_r, bc / super_div_c, sup_outer_stride);
    }

    template <typename... SubIdx>
    inline super_scale_elem_t * super_scale_subtile_ptr(size_t br, size_t bc, size_t num_br, size_t num_bc, SubIdx... sub) const noexcept {
        return super_scale_tile_ptr(br, bc, num_br, num_bc) + SuperScalePtr::inner_tile::sub_offset(sub...);
    }
};

// ---- 4c. AoS Hierarchical Two-Level Block Scale (Interleaved Super-Block Tile, 1 Ptr) ----
template <
    typename DataT,
    typename DataLayout,
    typename SubScaleT,
    typename SubScaleLayout,
    typename SuperScaleT,
    typename SuperScaleLayout,
    size_t SubGroupR,
    size_t SubGroupC,
    size_t SuperGroupR,
    size_t SuperGroupC,
    size_t TileAlign = detail::max_align_of<DataT, SubScaleT, SuperScaleT>(),
    TileOrder Order = TileOrder::DataFirst,
    Axis PackAxis = Axis::C
>
struct TwoLevelScaledTileSpec {
    using data_t             = DataT;
    using sub_scale_t        = SubScaleT;
    using super_scale_t      = SuperScaleT;
    using data_layout        = DataLayout;
    using sub_scale_layout   = SubScaleLayout;
    using super_scale_layout = SuperScaleLayout;

    static constexpr size_t pack_factor    = ElemTraits<DataT>::pack_factor;
    static constexpr Axis   pack_axis      = PackAxis;
    static constexpr size_t storage_tile_r = DataLayout::tile_r;
    static constexpr size_t storage_tile_c = DataLayout::tile_c;
    static constexpr size_t logical_tile_r = (PackAxis == Axis::R) ? (storage_tile_r * pack_factor) : storage_tile_r;
    static constexpr size_t logical_tile_c = (PackAxis == Axis::C) ? (storage_tile_c * pack_factor) : storage_tile_c;
    static constexpr size_t tile_r         = logical_tile_r;
    static constexpr size_t tile_c         = logical_tile_c;
    static constexpr size_t group_r        = SubGroupR;
    static constexpr size_t group_c        = SubGroupC;
    static constexpr size_t sub_group_r    = SubGroupR;
    static constexpr size_t sub_group_c    = SubGroupC;
    static constexpr size_t super_group_r  = SuperGroupR;
    static constexpr size_t super_group_c  = SuperGroupC;
    static constexpr size_t alignment      = TileAlign;
    static constexpr TileOrder order       = Order;

    static_assert(std::is_trivially_copyable_v<DataT> &&
                  std::is_trivially_copyable_v<SubScaleT> &&
                  std::is_trivially_copyable_v<SuperScaleT>,
                  "TwoLevelScaledTileSpec element types must be trivially copyable");
    static_assert(SubGroupR > 0 && SubGroupC > 0 && SuperGroupR > 0 && SuperGroupC > 0,
                  "Group dimensions must be positive");
    static_assert(SuperGroupR >= SubGroupR && (SuperGroupR % SubGroupR == 0) &&
                  SuperGroupC >= SubGroupC && (SuperGroupC % SubGroupC == 0),
                  "SuperGroup must be a positive integer multiple of SubGroup");
    static_assert(logical_tile_r == SubScaleLayout::tile_r * SubGroupR &&
                  logical_tile_c == SubScaleLayout::tile_c * SubGroupC,
                  "AoS TwoLevelScaledTile requires logical Data tile == SubScale tile * SubGroup");
    static_assert(logical_tile_r == SuperScaleLayout::tile_r * SuperGroupR &&
                  logical_tile_c == SuperScaleLayout::tile_c * SuperGroupC,
                  "AoS TwoLevelScaledTile requires logical Data tile == SuperScale tile * SuperGroup");
    static_assert((TileAlign & (TileAlign - 1)) == 0 &&
                  TileAlign >= alignof(DataT) && TileAlign >= alignof(SubScaleT) && TileAlign >= alignof(SuperScaleT),
                  "TileAlign must be power of two and >= element alignments");

    static constexpr size_t data_bytes        = DataLayout::tile_elems * sizeof(DataT);
    static constexpr size_t sub_scale_bytes   = SubScaleLayout::tile_elems * sizeof(SubScaleT);
    static constexpr size_t super_scale_bytes = SuperScaleLayout::tile_elems * sizeof(SuperScaleT);

    // DataFirst:  [data | pad | sub_scale | pad | super_scale | pad]
    // ScaleFirst: [super_scale | pad | sub_scale | pad | data | pad] (K-Quants super-block style)
    static constexpr size_t super_scale_offset =
        (Order == TileOrder::ScaleFirst)
            ? 0
            : detail::align_up(detail::align_up(data_bytes, alignof(SubScaleT)) + sub_scale_bytes, alignof(SuperScaleT));
    static constexpr size_t sub_scale_offset =
        (Order == TileOrder::ScaleFirst)
            ? detail::align_up(super_scale_bytes, alignof(SubScaleT))
            : detail::align_up(data_bytes, alignof(SubScaleT));
    static constexpr size_t data_offset =
        (Order == TileOrder::ScaleFirst)
            ? detail::align_up(sub_scale_offset + sub_scale_bytes, alignof(DataT))
            : 0;
    static constexpr size_t tile_bytes = detail::align_up(
        (Order == TileOrder::ScaleFirst) ? (data_offset + data_bytes) : (super_scale_offset + super_scale_bytes),
        TileAlign
    );
};

template <typename S1, typename S2>
inline constexpr bool is_two_level_spec_equivalent_v =
    std::is_same_v<typename S1::data_t, typename S2::data_t> &&
    std::is_same_v<typename S1::sub_scale_t, typename S2::sub_scale_t> &&
    std::is_same_v<typename S1::super_scale_t, typename S2::super_scale_t> &&
    (S1::sub_group_r == S2::sub_group_r) &&
    (S1::sub_group_c == S2::sub_group_c) &&
    (S1::super_group_r == S2::super_group_r) &&
    (S1::super_group_c == S2::super_group_c) &&
    (S1::pack_axis == S2::pack_axis) &&
    (S1::order == S2::order) &&
    (S1::data_offset == S2::data_offset) &&
    (S1::sub_scale_offset == S2::sub_scale_offset) &&
    (S1::super_scale_offset == S2::super_scale_offset) &&
    (S1::tile_bytes == S2::tile_bytes) &&
    is_layout_equivalent_v<typename S1::data_layout, typename S2::data_layout> &&
    is_layout_equivalent_v<typename S1::sub_scale_layout, typename S2::sub_scale_layout> &&
    is_layout_equivalent_v<typename S1::super_scale_layout, typename S2::super_scale_layout>;

template <
    typename Spec,
    typename OuterLayout = RowMajor,
    bool IsConst = false
>
struct TwoLevelScaledTilePtr {
    using spec_t             = Spec;
    using outer_layout       = OuterLayout;
    using byte_t             = std::conditional_t<IsConst, const std::byte, std::byte>;
    using data_elem_t        = std::conditional_t<IsConst, const typename Spec::data_t, typename Spec::data_t>;
    using scale_elem_t       = std::conditional_t<IsConst, const typename Spec::sub_scale_t, typename Spec::sub_scale_t>;
    using super_scale_elem_t = std::conditional_t<IsConst, const typename Spec::super_scale_t, typename Spec::super_scale_t>;

    static constexpr size_t storage_tile_r = Spec::storage_tile_r;
    static constexpr size_t storage_tile_c = Spec::storage_tile_c;
    static constexpr size_t logical_tile_r = Spec::logical_tile_r;
    static constexpr size_t logical_tile_c = Spec::logical_tile_c;
    static constexpr size_t tile_r         = logical_tile_r;
    static constexpr size_t tile_c         = logical_tile_c;
    static constexpr size_t group_r        = Spec::sub_group_r;
    static constexpr size_t group_c        = Spec::sub_group_c;
    static constexpr size_t sub_group_r    = Spec::sub_group_r;
    static constexpr size_t sub_group_c    = Spec::sub_group_c;
    static constexpr size_t super_group_r  = Spec::super_group_r;
    static constexpr size_t super_group_c  = Spec::super_group_c;
    static constexpr size_t tile_bytes     = Spec::tile_bytes;
    static constexpr size_t alignment      = Spec::alignment;

    static_assert(std::is_same_v<OuterLayout, RowMajor> || std::is_same_v<OuterLayout, ColMajor>,
                  "OuterLayout must be RowMajor or ColMajor");

    byte_t * ptr = nullptr;

    constexpr TwoLevelScaledTilePtr() = default;

    explicit TwoLevelScaledTilePtr(byte_t * p) noexcept : ptr(p) {
        assert(is_aligned(p) && "Pointer violates required alignment");
    }

    template <
        typename OtherSpec,
        bool OtherConst,
        std::enable_if_t<
            (!OtherConst || IsConst) &&
            (OtherSpec::alignment >= Spec::alignment) &&
            is_two_level_spec_equivalent_v<OtherSpec, Spec> &&
            !(std::is_same_v<OtherSpec, Spec> && OtherConst == IsConst),
            int
        > = 0
    >
    constexpr TwoLevelScaledTilePtr(TwoLevelScaledTilePtr<OtherSpec, OuterLayout, OtherConst> other) noexcept
        : ptr(other.ptr) {}

    static inline bool is_aligned(const void * p) noexcept {
        return (reinterpret_cast<uintptr_t>(p) % Spec::alignment) == 0;
    }

    static constexpr TileGrid tile_grid(size_t logical_rows, size_t logical_cols) noexcept {
        return { detail::ceil_div(logical_rows, logical_tile_r),
                 detail::ceil_div(logical_cols, logical_tile_c) };
    }

    static constexpr size_t required_bytes(size_t logical_rows, size_t logical_cols) noexcept {
        return tile_grid(logical_rows, logical_cols).total() * Spec::tile_bytes;
    }

    template <typename VoidPtr,
              std::enable_if_t<
                  std::is_same_v<VoidPtr, void *> ||
                  (IsConst && std::is_same_v<VoidPtr, const void *>), int> = 0>
    static TwoLevelScaledTilePtr from_raw(VoidPtr p) noexcept {
        return TwoLevelScaledTilePtr(static_cast<byte_t *>(p));
    }

    inline byte_t * tile_base_strided(size_t br, size_t bc, size_t outer_stride) const noexcept {
#if defined(__GNUC__) || defined(__clang__)
        auto * base = static_cast<byte_t *>(__builtin_assume_aligned(ptr, Spec::alignment));
#else
        auto * base = ptr;
#endif
        if constexpr (std::is_same_v<OuterLayout, RowMajor>) {
            return base + (br * outer_stride + bc) * Spec::tile_bytes;
        } else {
            return base + (bc * outer_stride + br) * Spec::tile_bytes;
        }
    }

    inline byte_t * tile_base(size_t br, size_t bc, size_t num_br, size_t num_bc) const noexcept {
        if constexpr (std::is_same_v<OuterLayout, RowMajor>) {
            (void)num_br;
            return tile_base_strided(br, bc, num_bc);
        } else {
            (void)num_bc;
            return tile_base_strided(br, bc, num_br);
        }
    }

    // ---- Unified Accessors (Identical API to SoA TwoLevelBlockScaledPtr) ----
    inline data_elem_t * data_tile_ptr(size_t br, size_t bc, size_t num_br, size_t num_bc) const noexcept {
        return reinterpret_cast<data_elem_t *>(tile_base(br, bc, num_br, num_bc) + Spec::data_offset);
    }

    inline data_elem_t * data_tile_ptr_strided(size_t br, size_t bc, size_t outer_stride) const noexcept {
        return reinterpret_cast<data_elem_t *>(tile_base_strided(br, bc, outer_stride) + Spec::data_offset);
    }

    template <typename... SubIdx>
    inline data_elem_t * data_subtile_ptr(size_t br, size_t bc, size_t num_br, size_t num_bc, SubIdx... sub) const noexcept {
        return data_tile_ptr(br, bc, num_br, num_bc) + Spec::data_layout::sub_offset(sub...);
    }

    template <typename... SubIdx>
    inline data_elem_t * data_subtile_ptr_strided(size_t br, size_t bc, size_t outer_stride, SubIdx... sub) const noexcept {
        return data_tile_ptr_strided(br, bc, outer_stride) + Spec::data_layout::sub_offset(sub...);
    }

    inline scale_elem_t * sub_scale_tile_ptr(size_t br, size_t bc, size_t num_br, size_t num_bc) const noexcept {
        return reinterpret_cast<scale_elem_t *>(tile_base(br, bc, num_br, num_bc) + Spec::sub_scale_offset);
    }

    inline scale_elem_t * sub_scale_tile_ptr_strided(size_t br, size_t bc, size_t outer_stride) const noexcept {
        return reinterpret_cast<scale_elem_t *>(tile_base_strided(br, bc, outer_stride) + Spec::sub_scale_offset);
    }

    template <typename... SubIdx>
    inline scale_elem_t * sub_scale_subtile_ptr(size_t br, size_t bc, size_t num_br, size_t num_bc, SubIdx... sub) const noexcept {
        return sub_scale_tile_ptr(br, bc, num_br, num_bc) + Spec::sub_scale_layout::sub_offset(sub...);
    }

    inline scale_elem_t * scale_tile_ptr(size_t br, size_t bc, size_t num_br, size_t num_bc) const noexcept {
        return sub_scale_tile_ptr(br, bc, num_br, num_bc);
    }

    inline super_scale_elem_t * super_scale_tile_ptr(size_t br, size_t bc, size_t num_br, size_t num_bc) const noexcept {
        return reinterpret_cast<super_scale_elem_t *>(tile_base(br, bc, num_br, num_bc) + Spec::super_scale_offset);
    }

    inline super_scale_elem_t * super_scale_tile_ptr_strided(size_t br, size_t bc, size_t outer_stride) const noexcept {
        return reinterpret_cast<super_scale_elem_t *>(tile_base_strided(br, bc, outer_stride) + Spec::super_scale_offset);
    }

    template <typename... SubIdx>
    inline super_scale_elem_t * super_scale_subtile_ptr(size_t br, size_t bc, size_t num_br, size_t num_bc, SubIdx... sub) const noexcept {
        return super_scale_tile_ptr(br, bc, num_br, num_bc) + Spec::super_scale_layout::sub_offset(sub...);
    }
};

template <typename Spec, typename OuterLayout = RowMajor>
using ConstTwoLevelScaledTilePtr = TwoLevelScaledTilePtr<Spec, OuterLayout, true>;

} // namespace mlir::speir
