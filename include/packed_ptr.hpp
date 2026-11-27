// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once

#include "data_types.hpp"
#include "tile_layout.hpp"

#include <cassert>
#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace mlir::speir {

// ============================================================================
// Strongly-Typed Packed Pointer (Zero-Overhead Wrapper, sizeof == sizeof(void*))
// ============================================================================
template <
    typename T,
    typename InnerTile,
    typename OuterLayout = RowMajor,
    size_t Align = alignof(T),
    Axis PackAxis = Axis::C
>
struct PackedPtr {
    using elem_t       = T;
    using raw_elem_t   = std::remove_const_t<T>;
    using inner_tile   = InnerTile;
    using outer_layout = OuterLayout;

    static constexpr size_t pack_factor    = ElemTraits<T>::pack_factor;
    static constexpr Axis   pack_axis      = PackAxis;
    static constexpr size_t storage_tile_r = InnerTile::tile_r;
    static constexpr size_t storage_tile_c = InnerTile::tile_c;
    static constexpr size_t logical_tile_r = (PackAxis == Axis::R) ? (storage_tile_r * pack_factor) : storage_tile_r;
    static constexpr size_t logical_tile_c = (PackAxis == Axis::C) ? (storage_tile_c * pack_factor) : storage_tile_c;
    static constexpr size_t tile_r         = logical_tile_r;
    static constexpr size_t tile_c         = logical_tile_c;
    static constexpr size_t tile_elems     = InnerTile::tile_elems;
    static constexpr size_t tile_bytes     = tile_elems * sizeof(T);
    static constexpr size_t alignment      = Align;

    static_assert(std::is_trivially_copyable_v<raw_elem_t>,
                  "PackedPtr element type must be trivially copyable");
    static_assert((Align & (Align - 1)) == 0 && Align >= alignof(T),
                  "Align must be a power of two and >= alignof(T)");
    static_assert(std::is_same_v<OuterLayout, RowMajor> || std::is_same_v<OuterLayout, ColMajor>,
                  "OuterLayout must be RowMajor or ColMajor");

    T * ptr = nullptr;

    constexpr PackedPtr() = default;

    // Explicit construction from raw pointer (asserts alignment in Debug builds)
    explicit PackedPtr(T * p) noexcept : ptr(p) {
        assert(is_aligned(p) && "Pointer violates required alignment");
    }

    // Zero-overhead safe implicit conversion:
    //   1. mutable -> const (never drops const)
    //   2. stronger alignment -> weaker alignment (OtherAlign >= Align)
    //   3. physically equivalent layouts (e.g. TileLayout<C<32>, R<32>> <-> TileLayout<C<4>, C<8>, R<32>>)
    template <
        typename OtherT,
        typename OtherTile,
        size_t OtherAlign,
        std::enable_if_t<
            std::is_same_v<std::remove_const_t<OtherT>, raw_elem_t> &&
            (!std::is_const_v<OtherT> || std::is_const_v<T>) &&
            (OtherAlign >= Align) &&
            is_layout_equivalent_v<OtherTile, InnerTile> &&
            !(std::is_same_v<OtherT, T> && std::is_same_v<OtherTile, InnerTile> && OtherAlign == Align),
            int
        > = 0
    >
    constexpr PackedPtr(PackedPtr<OtherT, OtherTile, OuterLayout, OtherAlign, PackAxis> other) noexcept
        : ptr(other.ptr) {}

    // ---- Framework Bridge Helpers ----
    static inline bool is_aligned(const void * p) noexcept {
        return (reinterpret_cast<uintptr_t>(p) % Align) == 0;
    }

    static constexpr TileGrid tile_grid(size_t logical_rows, size_t logical_cols) noexcept {
        return { detail::ceil_div(logical_rows, logical_tile_r),
                 detail::ceil_div(logical_cols, logical_tile_c) };
    }

    static constexpr size_t required_bytes(size_t logical_rows, size_t logical_cols) noexcept {
        return tile_grid(logical_rows, logical_cols).total() * tile_bytes;
    }

    // Explicit construction from void* / const void*
    template <typename VoidPtr,
              std::enable_if_t<
                  std::is_same_v<VoidPtr, void *> ||
                  (std::is_const_v<T> && std::is_same_v<VoidPtr, const void *>), int> = 0>
    static PackedPtr from_raw(VoidPtr p) noexcept {
        return PackedPtr(static_cast<T *>(p));
    }

    inline T * data() const noexcept {
#if defined(__GNUC__) || defined(__clang__)
        return static_cast<T *>(__builtin_assume_aligned(ptr, Align));
#else
        return ptr;
#endif
    }

    // ---- Outer Tile & Nested Sub-Tile Addressing ----
    // Compact outer grid indexing
    inline T * tile_ptr(size_t br, size_t bc, size_t num_br, size_t num_bc) const noexcept {
        if constexpr (std::is_same_v<OuterLayout, RowMajor>) {
            (void)num_br;
            return tile_ptr_strided(br, bc, num_bc);
        } else {
            (void)num_bc;
            return tile_ptr_strided(br, bc, num_br);
        }
    }

    // Strided outer grid indexing (for multi-threaded / L2-blocked sub-matrix windows)
    //   RowMajor: outer_stride is the leading stride in tiles along C (e.g. full kc)
    //   ColMajor: outer_stride is the leading stride in tiles along R (e.g. full mc)
    inline T * tile_ptr_strided(size_t br, size_t bc, size_t outer_stride) const noexcept {
        if constexpr (std::is_same_v<OuterLayout, RowMajor>) {
            return data() + (br * outer_stride + bc) * tile_elems;
        } else {
            return data() + (bc * outer_stride + br) * tile_elems;
        }
    }

    template <typename... SubIdx>
    inline T * subtile_ptr(size_t br, size_t bc, size_t num_br, size_t num_bc, SubIdx... sub) const noexcept {
        return tile_ptr(br, bc, num_br, num_bc) + InnerTile::sub_offset(sub...);
    }

    template <typename... SubIdx>
    inline T * subtile_ptr_strided(size_t br, size_t bc, size_t outer_stride, SubIdx... sub) const noexcept {
        return tile_ptr_strided(br, bc, outer_stride) + InnerTile::sub_offset(sub...);
    }

    // Linear index of an outer tile
    inline T * tile_ptr(size_t tile_idx) const noexcept {
        return data() + tile_idx * tile_elems;
    }
};

// Read-only alias (safe default Align = alignof(T))
template <
    typename T,
    typename InnerTile,
    typename OuterLayout = RowMajor,
    size_t Align = alignof(T),
    Axis PackAxis = Axis::C
>
using ConstPackedPtr = PackedPtr<const T, InnerTile, OuterLayout, Align, PackAxis>;

// Explicit alignment aliases (e.g. 64-byte SIMD/cache-line aligned pointers)
template <
    typename T,
    typename InnerTile,
    size_t Align = 64,
    typename OuterLayout = RowMajor,
    Axis PackAxis = Axis::C
>
using AlignedPackedPtr = PackedPtr<T, InnerTile, OuterLayout, Align, PackAxis>;

template <
    typename T,
    typename InnerTile,
    size_t Align = 64,
    typename OuterLayout = RowMajor,
    Axis PackAxis = Axis::C
>
using ConstAlignedPackedPtr = PackedPtr<const T, InnerTile, OuterLayout, Align, PackAxis>;

// ============================================================================
// Generic Reference Pack / Unpack (Operates in Storage Units of T)
// ============================================================================
template <typename T, typename InnerTile, typename OuterLayout, size_t Align, Axis PackAxis>
void pack_matrix_ref(
    const T * src,
    size_t storage_rows,
    size_t storage_cols,
    size_t ld,
    PackedPtr<T, InnerTile, OuterLayout, Align, PackAxis> dst
) {
    constexpr size_t tr = InnerTile::tile_r;
    constexpr size_t tc = InnerTile::tile_c;
    const size_t num_br = detail::ceil_div(storage_rows, tr);
    const size_t num_bc = detail::ceil_div(storage_cols, tc);

    for (size_t br = 0; br < num_br; ++br) {
        for (size_t bc = 0; bc < num_bc; ++bc) {
            T * tile = dst.tile_ptr(br, bc, num_br, num_bc);
            for (size_t r = 0; r < tr; ++r) {
                const size_t gr = br * tr + r;
                for (size_t c = 0; c < tc; ++c) {
                    const size_t gc = bc * tc + c;
                    tile[InnerTile::logical_offset(r, c)] =
                        (gr < storage_rows && gc < storage_cols) ? src[gr * ld + gc] : detail::zero_value<T>();
                }
            }
        }
    }
}

template <typename T, typename InnerTile, typename OuterLayout, size_t Align, Axis PackAxis>
void unpack_matrix_ref(
    PackedPtr<T, InnerTile, OuterLayout, Align, PackAxis> src,
    size_t storage_rows,
    size_t storage_cols,
    size_t ld,
    std::remove_const_t<T> * dst
) {
    constexpr size_t tr = InnerTile::tile_r;
    constexpr size_t tc = InnerTile::tile_c;
    const size_t num_br = detail::ceil_div(storage_rows, tr);
    const size_t num_bc = detail::ceil_div(storage_cols, tc);

    for (size_t br = 0; br < num_br; ++br) {
        for (size_t bc = 0; bc < num_bc; ++bc) {
            const auto * tile = src.tile_ptr(br, bc, num_br, num_bc);
            for (size_t r = 0; r < tr; ++r) {
                const size_t gr = br * tr + r;
                if (gr >= storage_rows) {
                    continue;
                }
                for (size_t c = 0; c < tc; ++c) {
                    const size_t gc = bc * tc + c;
                    if (gc < storage_cols) {
                        dst[gr * ld + gc] = tile[InnerTile::logical_offset(r, c)];
                    }
                }
            }
        }
    }
}

} // namespace mlir::speir
