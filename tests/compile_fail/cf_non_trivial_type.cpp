// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

// Negative compile test: non-trivially-copyable element types must be rejected by PackedPtr.
#include "tensor_types.hpp"

using namespace mlir::speir;

struct NonTrivialElem {
    int x = 0;
    NonTrivialElem() = default;
    NonTrivialElem(const NonTrivialElem & o) : x(o.x) {}
    ~NonTrivialElem() {}
};

int main() {
    PackedPtr<NonTrivialElem, Tile2D<4, 4>, RowMajor> p;
    (void)p;
    return 0;
}
