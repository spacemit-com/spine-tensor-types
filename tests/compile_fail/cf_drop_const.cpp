// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

// Negative compile test: ConstPackedPtr must NOT implicitly convert to mutable PackedPtr.
#include "tensor_types.hpp"

using namespace mlir::speir;

int main() {
    ConstPackedPtr<fp16_t, Tile2D<16, 32>, RowMajor> a;
    PackedPtr<fp16_t, Tile2D<16, 32>, RowMajor> b = a;
    (void)b;
    return 0;
}
