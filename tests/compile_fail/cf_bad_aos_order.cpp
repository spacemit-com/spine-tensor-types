// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

// Negative compile test: AoS ScaleFirst must NOT implicitly convert to AoS DataFirst.
#include "tensor_types.hpp"

using namespace mlir::speir;

int main() {
    using SpecScaleFirst = AlignedScaledTileSpec<
        int8_t, TileLayout<C<32>, R<32>>,
        fp16_t, TileLayout<R<32>>,
        1, 32, 64, TileOrder::ScaleFirst
    >;
    using SpecDataFirst = AlignedScaledTileSpec<
        int8_t, TileLayout<C<32>, R<32>>,
        fp16_t, TileLayout<R<32>>,
        1, 32, 64, TileOrder::DataFirst
    >;
    ScaledTilePtr<SpecScaleFirst> a;
    ConstScaledTilePtr<SpecDataFirst> b = a;
    (void)b;
    return 0;
}
