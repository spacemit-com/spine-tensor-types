// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

// Negative compile test: weaker alignment (32B) must NOT implicitly convert to stronger (64B).
#include "tensor_types.hpp"

using namespace mlir::speir;

int main() {
    AlignedPackedPtr<fp16_t, Tile2D<16, 32>, 32, RowMajor> a;
    ConstAlignedPackedPtr<fp16_t, Tile2D<16, 32>, 64, RowMajor> b = a;
    (void)b;
    return 0;
}
