# spine-tensor-types

轻量级、零运行期开销的 C++17 Header-Only Tensor 布局与 Block Scale 类型系统（`namespace mlir::speir`）。

## 特性

- **内置基础数据类型（可直接替换 `spe_kernel_data_types.h`）**：提供 `_spe_fp16_`（含 `__riscv_zfh` 分支）、`_spe_bf16_`、`uint4x2_t`、`int4x2_t`（完整补码位运算 + `low()/high()/pack()/from_bits()`），并在 `mlir::speir` 中提供 `fp16_t` / `bf16_t` / `fp8_e4m3_t` / `fp8_e5m2_t` / `e8m0_t` 与 `ElemTraits`。
- **统一多层内层折叠**：`TileLayout<Dims...>` 用带逻辑轴标签（`R<N>` / `C<N>`）的维度序列统一表达 2D、转置、二次/多层折叠（如 `[2, 4, 8, 8]`、`[4, 8, 32]`）以及 VNNI 交织（如 `[4, 32, 2]`）。
- **编译期布局等价性推导（Coalesce）**：自动合并相邻同轴维度与退化维（如 `TileLayout<C<4>, C<8>, R<32>>` ↔ `TileLayout<C<32>, R<32>>`），在指针类型间提供零开销安全隐式转换。
- **安全默认对齐 + 显式对齐别名**：默认对齐使用安全的 `alignof(T)`（AoS 使用各字段 `max_align_of`），避免 `__builtin_assume_aligned` 隐式未定义行为；高频 SIMD 路径提供显式 `AlignedPackedPtr` / `ConstAlignedPackedPtr` / `AlignedScaledTileSpec`（默认 64B）。
- **框架桥接与分块子视图**：统一 `storage_tile_*` / `logical_tile_*` / `tile_*` 口径，提供 `tile_grid(M, K)`、`required_bytes(M, K)`、`is_aligned(...)`、`std::is_trivially_copyable_v` 校验以及支持多线程/L2 分块的 `*_strided(..., outer_stride)` 重载。
- **完整的量化缩放体系（SoA & AoS 统一接口）**：
  - **对称量化**：`BlockScaledPtr`（SoA，支持粗粒度共享 scale）与 `ScaledTileSpec` / `ScaledTilePtr`（AoS，`DataFirst` 与 `ScaleFirst` 如 `ggml block_q8_0` 34B / `block_q4_0` 18B）。
  - **非对称量化**：`AsymBlockScaledPtr`（SoA，Data + Scale + ZeroPoint/Min）与 `AsymScaledTileSpec` / `AsymScaledTilePtr`（AoS，精确表达 `ggml block_q4_1` 20B / `block_q8_1` 36B / AWQ）。
  - **两级缩放**：`GlobalScaledPtr`（Per-Tensor 全局二级 scale，如 NVFP4）与 `TwoLevelBlockScaledPtr` / `TwoLevelScaledTileSpec` / `TwoLevelScaledTilePtr`（Super-Block + Sub-Block 层级两级缩放，如 K-Quants 138B 超块）。

## 目录结构

```text
spine-tensor-types/
├── .github/workflows/ci.yml          # GitHub Actions: GCC + Clang + RISC-V (-march=rv64gc_zfh) + compile-fail
├── CMakeLists.txt
├── README.md
├── include/
│   ├── tensor_types.hpp              # 统一入口头文件
│   ├── data_types.hpp                # _spe_fp16_ / _spe_bf16_ / uint4x2_t / int4x2_t / fp8_e4m3_t / fp8_e5m2_t / e8m0_t
│   ├── tile_layout.hpp               # TileLayout / TileGrid / Coalesce / is_layout_equivalent_v
│   ├── packed_ptr.hpp                # PackedPtr / AlignedPackedPtr / *_strided / pack_matrix_ref
│   └── block_scaled.hpp              # 对称 / 非对称 / 两级缩放 (SoA & AoS)
├── samples/
│   ├── gemm_f16_vfwmadot.cpp         # FP16 多层折叠 GEMM ([16,8] x [4,32,2] -> [2,4,8,8])
│   ├── gemm_f16_4x8x32.cpp           # FP16 [mc, kc, 4, 8, 32] GEMM + Coalesce 隐式等价转换
│   ├── gemm_q8_block_scale.cpp       # INT8 1x32 Block-Scale GEMM（同一套 kernel 兼容 SoA 与 AoS）
│   ├── gemm_fp8_w4_block_scale.cpp   # 混合 FP8 (E4M3 x E5M2) 粗粒度 Block-Scale & W4A16 Q4_0 AoS GEMM
│   └── gemm_asym_and_two_level.cpp   # 非对称量化 (Q4_1 SoA/AoS) & 两级缩放 (NVFP4 + Super-Block SoA/AoS)
└── tests/
    ├── test_tensor_types.cpp         # 编译期与运行期单元测试
    └── compile_fail/                 # 负向编译测试（CTest WILL_FAIL）
```

## 快速接入（CMake）

```cmake
add_subdirectory(spine-tensor-types)
target_link_libraries(your_target PRIVATE spine::tensor_types)
```

在代码中使用：

```cpp
#include "tensor_types.hpp"
using namespace mlir::speir;
```

## 构建与运行测试 / Samples

```bash
# GCC
cmake -S spine-tensor-types -B build-gcc -DCMAKE_CXX_COMPILER=g++
cmake --build build-gcc -j
ctest --test-dir build-gcc --output-on-failure

# Clang
cmake -S spine-tensor-types -B build-clang -DCMAKE_CXX_COMPILER=clang++
cmake --build build-clang -j
ctest --test-dir build-clang --output-on-failure

# RISC-V Zfh 交叉编译 + 负向编译测试
cmake -S spine-tensor-types -B build-rv64 \
  -DCMAKE_SYSTEM_NAME=Linux -DCMAKE_SYSTEM_PROCESSOR=riscv64 \
  -DCMAKE_CXX_COMPILER=riscv64-linux-gnu-g++ \
  -DCMAKE_CXX_FLAGS="-march=rv64gc_zfh -mabi=lp64d"
cmake --build build-rv64 -j
ctest --test-dir build-rv64 -L compile_fail --output-on-failure
```
