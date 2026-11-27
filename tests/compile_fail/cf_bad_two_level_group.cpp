// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

// Negative compile test: TwoLevelBlockScaledPtr requires SuperGroup % SubGroup == 0.
#include "tensor_types.hpp"

using namespace mlir::speir;

int main() {
    using BadTwoLevel = TwoLevelBlockScaledPtr<
        ConstPackedPtr<int4x2_t, Tile2D<1, 48>, RowMajor>, // 96 logical cols
        ConstPackedPtr<uint8_t,  Tile2D<1, 3>,  RowMajor>, // sub-group 1x32
        ConstPackedPtr<fp16_t,   Tile2D<1, 1>,  RowMajor>, // super-group 1x48 (48 % 32 != 0!)
        1, 32, 1, 48
    >;
    BadTwoLevel p{};
    (void)p;
    return 0;
}
