// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

// Negative compile test: physically non-equivalent inner layouts must NOT convert.
#include "tensor_types.hpp"

using namespace mlir::speir;

int main() {
    PackedPtr<fp16_t, TileLayout<C<32>, R<32>>, RowMajor> a;
    ConstPackedPtr<fp16_t, TileLayout<C<4>, R<32>, C<8>>, RowMajor> b = a;
    (void)b;
    return 0;
}
