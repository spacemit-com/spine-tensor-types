<div align="center">

# spine-tensor-types

**零运行期开销的 C++17 Header-Only Tensor 布局与 Block-Scale 类型系统**

[![CI](https://github.com/spacemit-com/spine-tensor-types/actions/workflows/ci.yml/badge.svg)](https://github.com/spacemit-com/spine-tensor-types/actions/workflows/ci.yml)
[![C++17](https://img.shields.io/badge/C%2B%2B-17-blue.svg)](https://en.cppreference.com/w/cpp/17)
[![Header-Only](https://img.shields.io/badge/header--only-yes-brightgreen.svg)](#快速接入)
[![RISC-V](https://img.shields.io/badge/RISC--V-rv64gc__zfh-purple.svg)](#构建与测试)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

[English](README.md) | 简体中文

</div>

---

`spine-tensor-types`（`namespace mlir::speir`）是一个轻量级、零运行期开销的 C++17 Header-Only 类型库，将 **多层折叠分块布局（Tiled Layout）**、**亚字节打包量化类型** 与 **块缩放元数据（SoA & AoS）** 直接编码进 C++ 编译期类型系统中。

它面向高性能 GEMM / LLM 微内核（x86、ARM、RISC-V RVV/Zfh），并可直接替代 `spe_kernel_data_types.h`。

## ✨ 核心特性

| 能力 | 说明 |
| :--- | :--- |
| **零运行期开销** | `sizeof(PackedPtr) == sizeof(void*)`、`sizeof(BlockScaledPtr) == 2 * sizeof(void*)`、`sizeof(ScaledTilePtr) == sizeof(void*)`，全部满足 `std::is_trivially_copyable_v`。 |
| **统一多层折叠布局** | 用带逻辑轴标签（`R<N>` / `C<N>`）的 `TileLayout<Dims...>` 统一表达 2D、转置、二次/多层折叠（`[2, 4, 8, 8]`、`[4, 8, 32]`）以及 VNNI 交织（`[4, 32, 2]`）。 |
| **编译期布局等价推导** | 通过 `Coalesce` 自动合并相邻同轴维度与退化维（如 `TileLayout<C<4>, C<8>, R<32>>` ↔ `TileLayout<C<32>, R<32>>`），提供零开销安全隐式转换。 |
| **安全默认对齐** | 默认对齐使用 `alignof(T)`（AoS 使用 `max_align_of`），杜绝 `__builtin_assume_aligned` 隐式未定义行为；提供显式 64B 对齐别名（`AlignedPackedPtr`、`AlignedScaledTileSpec`）。 |
| **SoA & AoS 统一微内核接口** | 一套模板微内核无需任何分支即可同时兼容 **SoA**（data 与 scale 分离存储）和 **AoS**（块内交织，如 `ggml block_q4_0` 18B、`block_q4_1` 20B、`block_q8_0` 34B）。 |
| **全谱系量化缩放支持** | 完整覆盖 **对称量化**、**非对称量化**（AWQ / GPTQ / Q4_1 / Q8_1）与 **两级缩放**（NVFP4 全局二级 scale、K-Quants 138B 超块+子块）。 |
| **推理框架桥接辅助** | 统一 `storage_tile_*` / `logical_tile_*` 口径，内置 `tile_grid(M, K)`、`required_bytes(M, K)`、`is_aligned(...)` 及面向多线程 / L2 分块子视图的 `*_strided(..., outer_stride)` 重载。 |

---

## 🚀 代码示例

### 1. 多层折叠布局与编译期零开销等价转换

打包端只需使用简单的平面布局，调用微内核时自动触发编译期 `Coalesce` 等价推导并零开销转换为多层折叠视图：

```cpp
#include "tensor_types.hpp"
using namespace mlir::speir;

// 微内核期望 64B 对齐的 [mc, kc, 4, 8, 32] 折叠布局
using A_Folded = ConstAlignedPackedPtr<fp16_t, TileLayout<C<4>, C<8>, R<32>>, 64>;

void micro_kernel(A_Folded a, size_t mc, size_t kc) {
    for (size_t k4 = 0; k4 < 4; ++k4) {
        const fp16_t * panel_8x32 = a.subtile_ptr(0, 0, mc, kc, k4);
        // ... 对连续长度为 32 的向量执行 SIMD 外积 / 点积 ...
    }
}

// 打包端使用更直观的等价平面布局 [mc, kc, 32, 32]
using A_Flat = AlignedPackedPtr<fp16_t, TileLayout<C<32>, R<32>>, 64>;
A_Flat packed = A_Flat::from_raw(buf);

// ✅ 编译通过且零开销：Coalesce 自动证明 C<32>, R<32> == C<4>, C<8>, R<32>
// ❌ 非等价布局（如 C<4>, R<32>, C<8>）、丢弃 const 或隐式增强对齐（32B -> 64B）均在编译期拦截！
micro_kernel(packed, mc, kc);
```

### 2. 一套微内核同时兼容 SoA 与 AoS 块缩放矩阵

```cpp
using Q8Data  = TileLayout<C<4>, C<8>, R<32>>;
using Q8Scale = TileLayout<C<1>, R<32>>;

// SoA：两块独立内存（data + scale）
using Q8_SoA = BlockScaledPtr<
    ConstAlignedPackedPtr<int8_t, Q8Data,  64>,
    ConstAlignedPackedPtr<fp16_t, Q8Scale, 64>,
    1, 32
>;

// AoS：单块交织内存（每 tile 1088B：1024B data + 64B fp16 scale）
using Q8_AoS_Spec = AlignedScaledTileSpec<int8_t, Q8Data, fp16_t, Q8Scale, 1, 32, 64>;
using Q8_AoS      = ConstScaledTilePtr<Q8_AoS_Spec>;

// 同一份微内核模板同时支持 Q8_SoA 与 Q8_AoS！
template <typename Q8Matrix>
void compute_tile(Q8Matrix a, size_t mi, size_t ki, size_t mc, size_t kc) {
    const fp16_t * scales = a.scale_tile_ptr(mi, ki, mc, kc);
    for (size_t k4 = 0; k4 < 4; ++k4) {
        const int8_t * sub = a.data_subtile_ptr(mi, ki, mc, kc, k4);
        // ...
    }
}
```

### 3. 非对称量化与两级缩放

```cpp
// 精确匹配 ggml block_q4_1：[fp16 scale (2B) | fp16 min (2B) | 16x uint4x2_t (16B)] = 20B
using GGML_Q4_1 = AsymScaledTileSpec<
    uint4x2_t, Tile2D<1, 16>,  // 16 字节存储 = 32 个逻辑 4-bit 权重
    fp16_t,    Tile2D<1, 1>,   // scale
    fp16_t,    Tile2D<1, 1>,   // zero-point / min
    1, 32, alignof(fp16_t), TileOrder::ScaleFirst
>;
static_assert(GGML_Q4_1::tile_bytes == 20 && GGML_Q4_1::logical_tile_c == 32);

// NVFP4：每 16 元素 FP8 E4M3 局部 scale + Per-Tensor FP32 全局 scale
using NVFP4_Weight = GlobalScaledPtr<
    BlockScaledPtr<
        ConstPackedPtr<int4x2_t,   Tile2D<1, 8>>,
        ConstPackedPtr<fp8_e4m3_t, Tile2D<1, 1>>,
        1, 16
    >,
    float
>;

// 层级超块（K-Quants 风格）：[fp16 super (2B) | 8x uint8 sub (8B) | 128B int4x2] = 138B
using SuperBlock_Q4 = TwoLevelScaledTileSpec<
    int4x2_t, TileLayout<R<1>, C<8>, C<16>>,
    uint8_t,  Tile2D<1, 8>,
    fp16_t,   Tile2D<1, 1>,
    1, 32, 1, 256, alignof(fp16_t), TileOrder::ScaleFirst
>;
static_assert(SuperBlock_Q4::tile_bytes == 138 && SuperBlock_Q4::logical_tile_c == 256);
```

---

## 🧩 内置数据类型与量化矩阵

### 内置标量与亚字节类型（`include/data_types.hpp`）

| 类型（`mlir::speir`） | 全局兼容别名 | 字节数 | `pack_factor` | 说明 |
| :--- | :--- | :---: | :---: | :--- |
| `fp16_t` | `::_spe_fp16_` | 2 B | 1 | `__riscv && __riscv_zfh` 下为 `_Float16`，其余平台为 IEEE-754 软实现 |
| `bf16_t` | `::_spe_bf16_` | 2 B | 1 | 与 `spe_kernel_data_types.h` 无缝兼容 |
| `uint4x2_t` | `::uint4x2_t` | 1 B | 2 | 无符号 4-bit 双打包，内置 `low()` / `high()` / `pack()` / `from_bits()` |
| `int4x2_t` | `::int4x2_t` | 1 B | 2 | 有符号 4-bit 补码双打包（`[-8, 7]`），内置 `low()` / `high()` / `pack()` |
| `fp8_e4m3_t` | — | 1 B | 1 | 独立强类型（不可与 `fp8_e5m2_t` 隐式混用） |
| `fp8_e5m2_t` | — | 1 B | 1 | 独立强类型，支持混合精度 FP8 微内核 |
| `e8m0_t` | — | 1 B | 1 | OCP Microscaling（MXFP）纯指数缩放标量 |

### 量化类型矩阵（`include/block_scaled.hpp`）

| 量化范式 | SoA（分离缓存） | AoS（块内交织） | 典型格式 |
| :--- | :--- | :--- | :--- |
| **对称块缩放** | `BlockScaledPtr`（2 指针） | `ScaledTileSpec` / `ScaledTilePtr`（1 指针） | Q8_0 (34B)、Q4_0 (18B)、FP8 1×128 / 128×128、MXFP |
| **非对称块缩放** | `AsymBlockScaledPtr`（3 指针） | `AsymScaledTileSpec` / `AsymScaledTilePtr`（1 指针） | Q4_1 (20B)、Q8_1 (36B)、AWQ、GPTQ |
| **全局两级缩放** | `GlobalScaledPtr<BlockScaledPtr>` | `GlobalScaledPtr<ScaledTilePtr>` | NVFP4（每 16 元素 FP8 + 全局 FP32） |
| **层级超块两级缩放** | `TwoLevelBlockScaledPtr`（3 指针） | `TwoLevelScaledTileSpec` / `TwoLevelScaledTilePtr`（1 指针） | K-Quants 超块（138B：sub 1×32 + super 1×256） |

---

## 📁 目录结构

```text
spine-tensor-types/
├── .github/workflows/ci.yml          # GitHub Actions: GCC + Clang (Debug/Release) + RISC-V Zfh (QEMU)
├── CMakeLists.txt
├── LICENSE                           # MIT License
├── README.md / README_zh.md
├── include/
│   ├── tensor_types.hpp              # 统一入口头文件
│   ├── data_types.hpp                # 标量与亚字节类型 + ElemTraits
│   ├── tile_layout.hpp               # TileLayout / TileGrid / Coalesce / is_layout_equivalent_v
│   ├── packed_ptr.hpp                # PackedPtr / AlignedPackedPtr / *_strided / pack_matrix_ref
│   └── block_scaled.hpp              # 对称 / 非对称 / 两级缩放（SoA & AoS）
├── samples/
│   ├── gemm_f16_vfwmadot.cpp         # 示例 1：FP16 多层折叠 GEMM ([16,8] x [4,32,2] -> [2,4,8,8])
│   ├── gemm_f16_4x8x32.cpp           # 示例 2：FP16 [mc, kc, 4, 8, 32] + Coalesce 隐式等价转换
│   ├── gemm_q8_block_scale.cpp       # 示例 3：INT8 1x32 块缩放 GEMM（SoA 与 AoS 统一内核）
│   ├── gemm_fp8_w4_block_scale.cpp   # 示例 4：混合 FP8 (E4M3 x E5M2) 粗粒度缩放 & W4A16 Q4_0 AoS
│   └── gemm_asym_and_two_level.cpp   # 示例 5：Q4_1 非对称 (SoA/AoS)、NVFP4 与 138B 超块两级缩放
└── tests/
    ├── test_tensor_types.cpp         # 编译期与运行期单元测试
    └── compile_fail/                 # 7 个 CTest WILL_FAIL 负向编译测试
```

---

## 📦 快速接入

### CMake 接入

```cmake
add_subdirectory(spine-tensor-types)
target_link_libraries(your_target PRIVATE spine::tensor_types)
```

或直接将 `spine-tensor-types/include` 加入头文件路径（开启 `-std=c++17`）并 `#include "tensor_types.hpp"`。

---

## 🛠️ 构建与测试

全部单元测试、5 个端到端 GEMM 示例与 7 个负向编译测试（`WILL_FAIL`）均在 `-Wall -Wextra -Werror` 下接入 CTest：

```bash
# GCC
cmake -S . -B build-gcc -DCMAKE_CXX_COMPILER=g++ -DCMAKE_BUILD_TYPE=Release
cmake --build build-gcc -j
ctest --test-dir build-gcc --output-on-failure

# Clang
cmake -S . -B build-clang -DCMAKE_CXX_COMPILER=clang++ -DCMAKE_BUILD_TYPE=Release
cmake --build build-clang -j
ctest --test-dir build-clang --output-on-failure

# RISC-V Zfh 交叉编译 + QEMU 用户态运行测试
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

## 📄 开源协议

Copyright (c) 2026 SpacemiT. All rights reserved. 基于 [MIT License](LICENSE) 开源。
