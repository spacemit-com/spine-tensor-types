// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

// Negative compile test: Data tile, Scale tile, and Group ratio mismatch must trigger static_assert.
#include "tensor_types.hpp"

using namespace mlir::speir;

int main() {
    // Data logical_tile_c = 32, GroupC = 32 requires Scale tile_c == 1, NOT 2.
    using BadSoA = BlockScaledPtr<
        ConstPackedPtr<int8_t, Tile2D<32, 32>, RowMajor>,
        ConstPackedPtr<fp16_t, Tile2D<32, 2>,  RowMajor>,
        1, 32
    >;
    BadSoA p{};
    (void)p;
    return 0;
}
