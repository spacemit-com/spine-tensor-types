<div align="center">

# spine-tensor-types

**Zero-Overhead C++17 Header-Only Tensor Layout & Block-Scale Type System**

[![CI](https://github.com/spacemit-com/spine-tensor-types/actions/workflows/ci.yml/badge.svg)](https://github.com/spacemit-com/spine-tensor-types/actions/workflows/ci.yml)
[![C++17](https://img.shields.io/badge/C%2B%2B-17-blue.svg)](https://en.cppreference.com/w/cpp/17)
[![Header-Only](https://img.shields.io/badge/header--only-yes-brightgreen.svg)](#quick-start)
[![RISC-V](https://img.shields.io/badge/RISC--V-rv64gc__zfh-purple.svg)](#build--test)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

English | [简体中文](README_zh.md)

</div>

---

`spine-tensor-types` (`namespace mlir::speir`) is a lightweight, zero-runtime-overhead C++17 header-only library that encodes **multi-level tiled memory layouts**, **sub-byte packed quantization types**, and **block-scale metadata (SoA & AoS)** directly into the C++ type system.

It is designed for high-performance GEMM/LLM micro-kernels (x86, ARM, RISC-V RVV/Zfh) and acts as a drop-in replacement for `spe_kernel_data_types.h`.

## ✨ Key Highlights

| Capability | Description |
| :--- | :--- |
| **Zero-Overhead Pointers** | `sizeof(PackedPtr) == sizeof(void*)`, `sizeof(BlockScaledPtr) == 2 * sizeof(void*)`, `sizeof(ScaledTilePtr) == sizeof(void*)`, all `std::is_trivially_copyable_v`. |
| **Multi-Level Folded Tiles** | Express arbitrary 2D, transposed, folded (`[2, 4, 8, 8]`, `[4, 8, 32]`), and VNNI-interleaved (`[4, 32, 2]`) tile layouts with logical axis tags `R<N>` / `C<N>`. |
| **Compile-Time Coalescing** | Automatically proves physical equivalence across folded views (e.g. `TileLayout<C<4>, C<8>, R<32>>` ↔ `TileLayout<C<32>, R<32>>`) with safe, zero-cost implicit conversions. |
| **Safe Default Alignment** | Defaults to `alignof(T)` (or `max_align_of` for AoS) to prevent silent `__builtin_assume_aligned` UB; provides explicit 64B aliases (`AlignedPackedPtr`, `AlignedScaledTileSpec`). |
| **SoA & AoS Unified API** | One templated micro-kernel seamlessly operates on both **SoA** (separate data/scale buffers) and **AoS** (interleaved tiles like `ggml block_q4_0` 18B, `block_q4_1` 20B, `block_q8_0` 34B). |
| **Full Quantization Spectrum** | Supports **Symmetric**, **Asymmetric** (AWQ / GPTQ / Q4_1 / Q8_1), and **Two-Level Scaling** (NVFP4 per-tensor global scale & K-Quants 138B super-block + sub-block). |
| **Framework Bridge Helpers** | Unified `storage_tile_*` / `logical_tile_*` semantics, `tile_grid(M, K)`, `required_bytes(M, K)`, `is_aligned(...)`, and `*_strided(..., outer_stride)` for multi-threaded / L2 sub-windows. |

---

## 🚀 Code Examples

### 1. Multi-Level Folding & Zero-Cost Coalesce Conversion

Pack with a simple flat layout, then pass directly into a folded micro-kernel — equivalence is verified at compile time with zero runtime overhead:

```cpp
#include "tensor_types.hpp"
using namespace mlir::speir;

// Kernel expects [mc, kc, 4, 8, 32] folded K-panels with 64B alignment
using A_Folded = ConstAlignedPackedPtr<fp16_t, TileLayout<C<4>, C<8>, R<32>>, 64>;

void micro_kernel(A_Folded a, size_t mc, size_t kc) {
    for (size_t k4 = 0; k4 < 4; ++k4) {
        const fp16_t * panel_8x32 = a.subtile_ptr(0, 0, mc, kc, k4);
        // ... SIMD inner product on contiguous length-32 vectors ...
    }
}

// Producer packs into the simpler equivalent flat layout [mc, kc, 32, 32]
using A_Flat = AlignedPackedPtr<fp16_t, TileLayout<C<32>, R<32>>, 64>;
A_Flat packed = A_Flat::from_raw(buf);

// ✅ Compiles with zero overhead: Coalesce proves C<32>, R<32> == C<4>, C<8>, R<32>
// ❌ Non-equivalent layouts (e.g. C<4>, R<32>, C<8>), dropping const, or strengthening
//    alignment (32B -> 64B) are rejected at compile time!
micro_kernel(packed, mc, kc);
```

### 2. One Micro-Kernel for Both SoA & AoS Block-Scaled Matrices

```cpp
using Q8Data  = TileLayout<C<4>, C<8>, R<32>>;
using Q8Scale = TileLayout<C<1>, R<32>>;

// SoA: 2 separate buffers (data + scale)
using Q8_SoA = BlockScaledPtr<
    ConstAlignedPackedPtr<int8_t, Q8Data,  64>,
    ConstAlignedPackedPtr<fp16_t, Q8Scale, 64>,
    1, 32
>;

// AoS: 1 interleaved buffer (1088B per tile: 1024B data + 64B fp16 scale)
using Q8_AoS_Spec = AlignedScaledTileSpec<int8_t, Q8Data, fp16_t, Q8Scale, 1, 32, 64>;
using Q8_AoS      = ConstScaledTilePtr<Q8_AoS_Spec>;

// Unified kernel accepts BOTH Q8_SoA and Q8_AoS!
template <typename Q8Matrix>
void compute_tile(Q8Matrix a, size_t mi, size_t ki, size_t mc, size_t kc) {
    const fp16_t * scales = a.scale_tile_ptr(mi, ki, mc, kc);
    for (size_t k4 = 0; k4 < 4; ++k4) {
        const int8_t * sub = a.data_subtile_ptr(mi, ki, mc, kc, k4);
        // ...
    }
}
```

### 3. Asymmetric Quantization & Two-Level Scaling

```cpp
// Exact match with ggml block_q4_1: [fp16 scale (2B) | fp16 min (2B) | 16x uint4x2_t (16B)] = 20B
using GGML_Q4_1 = AsymScaledTileSpec<
    uint4x2_t, Tile2D<1, 16>,  // 16 storage bytes = 32 logical 4-bit weights
    fp16_t,    Tile2D<1, 1>,   // scale
    fp16_t,    Tile2D<1, 1>,   // zero-point / min
    1, 32, alignof(fp16_t), TileOrder::ScaleFirst
>;
static_assert(GGML_Q4_1::tile_bytes == 20 && GGML_Q4_1::logical_tile_c == 32);

// NVFP4: per-16 FP8 E4M3 local scale + per-tensor FP32 global scale
using NVFP4_Weight = GlobalScaledPtr<
    BlockScaledPtr<
        ConstPackedPtr<int4x2_t,   Tile2D<1, 8>>,
        ConstPackedPtr<fp8_e4m3_t, Tile2D<1, 1>>,
        1, 16
    >,
    float
>;

// Hierarchical Super-Block (K-Quants style): [fp16 super (2B) | 8x uint8 sub (8B) | 128B int4x2] = 138B
using SuperBlock_Q4 = TwoLevelScaledTileSpec<
    int4x2_t, TileLayout<R<1>, C<8>, C<16>>,
    uint8_t,  Tile2D<1, 8>,
    fp16_t,   Tile2D<1, 1>,
    1, 32, 1, 256, alignof(fp16_t), TileOrder::ScaleFirst
>;
static_assert(SuperBlock_Q4::tile_bytes == 138 && SuperBlock_Q4::logical_tile_c == 256);
```

---

## 🧩 Built-In Data Types & Quantization Matrix

### Built-In Scalar & Sub-Byte Types (`include/data_types.hpp`)

| Type (`mlir::speir`) | Global Compat Alias | Size | `pack_factor` | Notes |
| :--- | :--- | :---: | :---: | :--- |
| `fp16_t` | `::_spe_fp16_` | 2 B | 1 | `_Float16` under `__riscv && __riscv_zfh`; IEEE-754 software struct otherwise |
| `bf16_t` | `::_spe_bf16_` | 2 B | 1 | Drop-in compatible with `spe_kernel_data_types.h` |
| `uint4x2_t` | `::uint4x2_t` | 1 B | 2 | Unsigned 4-bit pair with `low()`, `high()`, `pack()`, `from_bits()` |
| `int4x2_t` | `::int4x2_t` | 1 B | 2 | Signed 4-bit two's-complement pair (`[-8, 7]`) with `low()`, `high()`, `pack()` |
| `fp8_e4m3_t` | — | 1 B | 1 | Distinct strong type (cannot implicitly mix with `fp8_e5m2_t`) |
| `fp8_e5m2_t` | — | 1 B | 1 | Distinct strong type for mixed-precision FP8 kernels |
| `e8m0_t` | — | 1 B | 1 | OCP Microscaling (MXFP) exponent-only scale scalar |

### Quantization Type Matrix (`include/block_scaled.hpp`)

| Scheme | SoA (Separate Buffers) | AoS (Interleaved Tile) | Typical Formats |
| :--- | :--- | :--- | :--- |
| **Symmetric Block Scale** | `BlockScaledPtr` (2 ptrs) | `ScaledTileSpec` / `ScaledTilePtr` (1 ptr) | Q8_0 (34B), Q4_0 (18B), FP8 1×128 / 128×128, MXFP |
| **Asymmetric Block Scale** | `AsymBlockScaledPtr` (3 ptrs) | `AsymScaledTileSpec` / `AsymScaledTilePtr` (1 ptr) | Q4_1 (20B), Q8_1 (36B), AWQ, GPTQ |
| **Global Two-Level Scale** | `GlobalScaledPtr<BlockScaledPtr>` | `GlobalScaledPtr<ScaledTilePtr>` | NVFP4 (per-16 FP8 + global FP32) |
| **Hierarchical Super-Block** | `TwoLevelBlockScaledPtr` (3 ptrs) | `TwoLevelScaledTileSpec` / `TwoLevelScaledTilePtr` (1 ptr) | K-Quants super-blocks (138B: sub 1×32 + super 1×256) |

---

## 📁 Project Layout

```text
spine-tensor-types/
├── .github/workflows/ci.yml          # GitHub Actions: GCC + Clang (Debug/Release) + RISC-V Zfh (QEMU)
├── CMakeLists.txt
├── LICENSE                           # MIT License
├── README.md / README_zh.md
├── include/
│   ├── tensor_types.hpp              # Umbrella header (include this)
│   ├── data_types.hpp                # Scalar & sub-byte types + ElemTraits
│   ├── tile_layout.hpp               # TileLayout / TileGrid / Coalesce / is_layout_equivalent_v
│   ├── packed_ptr.hpp                # PackedPtr / AlignedPackedPtr / *_strided / pack_matrix_ref
│   └── block_scaled.hpp              # Symmetric, Asymmetric & Two-Level Scaling (SoA & AoS)
├── samples/
│   ├── gemm_f16_vfwmadot.cpp         # Sample 1: FP16 folded GEMM ([16,8] x [4,32,2] -> [2,4,8,8])
│   ├── gemm_f16_4x8x32.cpp           # Sample 2: FP16 [mc, kc, 4, 8, 32] + Coalesce implicit conversion
│   ├── gemm_q8_block_scale.cpp       # Sample 3: INT8 1x32 Block-Scale GEMM (unified SoA & AoS kernel)
│   ├── gemm_fp8_w4_block_scale.cpp   # Sample 4: Mixed FP8 (E4M3 x E5M2) coarse scale & W4A16 Q4_0 AoS
│   └── gemm_asym_and_two_level.cpp   # Sample 5: Q4_1 Asymmetric (SoA/AoS), NVFP4 & 138B Super-Block
└── tests/
    ├── test_tensor_types.cpp         # Compile-time & runtime unit test suite
    └── compile_fail/                 # 7 CTest WILL_FAIL negative compilation tests
```

---

## 📦 Quick Start

### CMake Integration

```cmake
add_subdirectory(spine-tensor-types)
target_link_libraries(your_target PRIVATE spine::tensor_types)
```

Or simply add `spine-tensor-types/include` to your include path (`-std=c++17`) and `#include "tensor_types.hpp"`.

---

## 🛠️ Build & Test

All unit tests, 5 end-to-end GEMM samples, and 7 negative compile-fail tests (`WILL_FAIL`) are registered with CTest under `-Wall -Wextra -Werror`:

```bash
# GCC
cmake -S . -B build-gcc -DCMAKE_CXX_COMPILER=g++ -DCMAKE_BUILD_TYPE=Release
cmake --build build-gcc -j
ctest --test-dir build-gcc --output-on-failure

# Clang
cmake -S . -B build-clang -DCMAKE_CXX_COMPILER=clang++ -DCMAKE_BUILD_TYPE=Release
cmake --build build-clang -j
ctest --test-dir build-clang --output-on-failure

# RISC-V Zfh Cross-Compilation + QEMU User-Mode Execution
cmake -S . -B build-rv64 \
  -DCMAKE_SYSTEM_NAME=Linux \
  -DCMAKE_SYSTEM_PROCESSOR=riscv64 \
  -DCMAKE_CXX_COMPILER=riscv64-linux-gnu-g++ \
  -DCMAKE_CXX_FLAGS="-march=rv64gc_zfh -mabi=lp64d" \
  -DCMAKE_CROSSCOMPILING_EMULATOR="qemu-riscv64;-cpu;rv64,zfh=true;-L;/usr/riscv64-linux-gnu" \
  -DCMAKE_BUILD_TYPE=Release
cmake --build build-rv64 -j
ctest --test-dir build-rv64 --output-on-failure
```

---

## 📄 License

Copyright (c) 2026 SpacemiT. All rights reserved. Licensed under the [MIT License](LICENSE).
