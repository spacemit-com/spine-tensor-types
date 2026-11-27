// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once

#include <cassert>
#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace mlir::speir {

// ============================================================================
// Outer Block Ordering Tags
// ============================================================================
struct RowMajor {};  // Outer: [num_br, num_bc, ...]
struct ColMajor {};  // Outer: [num_bc, num_br, ...]

// ============================================================================
// Inner Tile Dimension & Unified Multi-Level Folded Layout
// ============================================================================
enum class Axis : uint8_t { R = 0, C = 1 };

template <Axis A, size_t N>
struct Dim {
    static constexpr Axis   axis = A;
    static constexpr size_t size = N;
    static_assert(N > 0, "Dim size must be positive");
};

template <size_t N> using R = Dim<Axis::R, N>;  // Logical row split
template <size_t N> using C = Dim<Axis::C, N>;  // Logical col split

template <typename... Dims>
struct TileLayout;

namespace detail {

// Compile-time canonicalization (Coalesce):
// merges adjacent same-axis dimensions and removes degenerate size-1 dimensions.
template <typename D, typename Layout>
struct PrependCoalesce;

template <Axis A1, size_t N1, Axis A2, size_t N2, typename... Tail>
struct PrependCoalesce<Dim<A1, N1>, TileLayout<Dim<A2, N2>, Tail...>> {
    using type = std::conditional_t<
        N1 == 1,
        TileLayout<Dim<A2, N2>, Tail...>,
        std::conditional_t<
            N2 == 1 && sizeof...(Tail) == 0,
            TileLayout<Dim<A1, N1>>,
            std::conditional_t<
                A1 == A2,
                TileLayout<Dim<A1, N1 * N2>, Tail...>,
                TileLayout<Dim<A1, N1>, Dim<A2, N2>, Tail...>
            >
        >
    >;
};

template <typename... Dims>
struct Coalesce;

template <typename D>
struct Coalesce<D> {
    using type = std::conditional_t<D::size == 1, TileLayout<R<1>>, TileLayout<D>>;
};

template <typename D, typename... Rest>
struct Coalesce<D, Rest...> {
    using type = typename PrependCoalesce<D, typename Coalesce<Rest...>::type>::type;
};

constexpr size_t align_up(size_t n, size_t a) noexcept {
    return (n + a - 1) & ~(a - 1);
}

constexpr size_t ceil_div(size_t n, size_t d) noexcept {
    return (n + d - 1) / d;
}

} // namespace detail

struct TileGrid {
    size_t rows = 0;
    size_t cols = 0;

    constexpr size_t total() const noexcept { return rows * cols; }

    constexpr bool operator==(const TileGrid & other) const noexcept {
        return rows == other.rows && cols == other.cols;
    }

    constexpr bool operator!=(const TileGrid & other) const noexcept {
        return !(*this == other);
    }
};

template <typename... Dims>
struct TileLayout {
    static_assert(sizeof...(Dims) > 0, "TileLayout requires at least one Dim");

    // Unique physical layout after coalescing adjacent same-axis dims and size-1 dims
    using canonical_t = typename detail::Coalesce<Dims...>::type;

    static constexpr size_t rank = sizeof...(Dims);
    static constexpr Axis   axes[rank]  = { Dims::axis... };
    static constexpr size_t sizes[rank] = { Dims::size... };

    // Storage-unit extents along logical row (R) and column (C) axes
    static constexpr size_t tile_r     = ((Dims::axis == Axis::R ? Dims::size : 1) * ...);
    static constexpr size_t tile_c     = ((Dims::axis == Axis::C ? Dims::size : 1) * ...);
    static constexpr size_t tile_elems = (Dims::size * ...);

    // Prefix multi-dim index: pass the leading K coordinates to compute the
    // linear offset (in storage units) of a sub-tile or single element.
    template <typename... Idx>
    static constexpr size_t sub_offset(Idx... idx) noexcept {
        constexpr size_t K = sizeof...(Idx);
        static_assert(K >= 1 && K <= rank, "Index count must be in [1, rank]");

        const size_t coords[K] = { static_cast<size_t>(idx)... };
        size_t linear = 0;
        for (size_t i = 0; i < K; ++i) {
            assert(coords[i] < sizes[i] && "Sub-tile coordinate out of bounds");
            linear = linear * sizes[i] + coords[i];
        }
        size_t tail = 1;
        for (size_t i = K; i < rank; ++i) {
            tail *= sizes[i];
        }
        return linear * tail;
    }

    // Logical (r, c) storage-unit coordinate -> physical linear offset within the tile
    static constexpr size_t logical_offset(size_t r, size_t c) noexcept {
        assert(r < tile_r && c < tile_c && "Logical coordinate out of tile bounds");
        size_t offset = 0;
        size_t stride = 1;
        for (size_t i = rank; i-- > 0;) {
            const size_t n = sizes[i];
            size_t coord = 0;
            if (axes[i] == Axis::R) {
                coord = r % n;
                r /= n;
            } else {
                coord = c % n;
                c /= n;
            }
            offset += coord * stride;
            stride *= n;
        }
        return offset;
    }
};

// Compile-time physical layout equivalence
template <typename L1, typename L2>
inline constexpr bool is_layout_equivalent_v =
    std::is_same_v<typename L1::canonical_t, typename L2::canonical_t>;

// Common 2D shorthands
template <size_t M, size_t N> using Tile2D   = TileLayout<R<M>, C<N>>;
template <size_t M, size_t N> using Tile2D_T = TileLayout<C<N>, R<M>>;

} // namespace mlir::speir
