// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstddef>
#include <cstdint>
#include <type_traits>

// ============================================================================
// Global-namespace scalar & sub-byte packed types (drop-in compatible with
// spine-kernel's spe_kernel_data_types.h)
// ============================================================================
struct uint4x2_t {
    uint8_t val{ 0 };

    constexpr uint4x2_t() noexcept = default;

    constexpr explicit uint4x2_t(uint8_t v) noexcept : val(static_cast<uint8_t>(v & 0x0Fu)) {}

    static constexpr uint4x2_t from_bits(uint8_t raw) noexcept {
        uint4x2_t out{};
        out.val = raw;
        return out;
    }

    static constexpr uint4x2_t pack(uint8_t lo, uint8_t hi) noexcept {
        return from_bits(static_cast<uint8_t>(((hi & 0x0Fu) << 4) | (lo & 0x0Fu)));
    }

    constexpr uint8_t low() const noexcept { return static_cast<uint8_t>(val & 0x0Fu); }

    constexpr uint8_t high() const noexcept { return static_cast<uint8_t>((val >> 4) & 0x0Fu); }

    constexpr operator uint8_t() const noexcept { return low(); }
};

struct int4x2_t {
    uint8_t val{ 0 };

    constexpr int4x2_t() noexcept = default;

    constexpr explicit int4x2_t(int8_t v) noexcept
        : val(static_cast<uint8_t>(static_cast<uint8_t>(v) & 0x0Fu)) {}

    static constexpr int4x2_t from_bits(uint8_t raw) noexcept {
        int4x2_t out{};
        out.val = raw;
        return out;
    }

    static constexpr int4x2_t pack(int8_t lo, int8_t hi) noexcept {
        return from_bits(static_cast<uint8_t>(
            ((static_cast<uint8_t>(hi) & 0x0Fu) << 4) |
            (static_cast<uint8_t>(lo) & 0x0Fu)
        ));
    }

    static constexpr int8_t sign_extend4(uint8_t nibble) noexcept {
        const uint8_t n = static_cast<uint8_t>(nibble & 0x0Fu);
        return static_cast<int8_t>((n & 0x08u) ? (static_cast<int>(n) - 16) : static_cast<int>(n));
    }

    constexpr int8_t low() const noexcept { return sign_extend4(val); }

    constexpr int8_t high() const noexcept { return sign_extend4(static_cast<uint8_t>(val >> 4)); }

    constexpr operator int8_t() const noexcept { return low(); }
};

#if defined(__riscv) && defined(__riscv_zfh)
using _spe_fp16_ = _Float16;
using _spe_bf16_ = _Float16;
#else
struct _spe_fp16_ {
    union float32_bits {
        unsigned int u;
        float        f;
    };

    uint16_t val{ 0 };

    operator double() const noexcept { return static_cast<double>(ToFloat()); }

    operator float() const noexcept { return ToFloat(); }

    operator int64_t() const noexcept { return static_cast<int64_t>(ToFloat()); }

    operator int32_t() const noexcept { return static_cast<int32_t>(ToFloat()); }

    operator uint16_t() const noexcept { return static_cast<uint16_t>(ToFloat()); }

    operator int16_t() const noexcept { return static_cast<int16_t>(ToFloat()); }

    operator unsigned char() const noexcept { return static_cast<unsigned char>(ToFloat()); }

    operator signed char() const noexcept { return static_cast<signed char>(ToFloat()); }

    bool operator<(const _spe_fp16_ & other) const { return this->ToFloat() < other.ToFloat(); }

    bool operator>(const _spe_fp16_ & other) const { return this->ToFloat() > other.ToFloat(); }

    bool operator<=(const _spe_fp16_ & other) const { return this->ToFloat() <= other.ToFloat(); }

    bool operator>=(const _spe_fp16_ & other) const { return this->ToFloat() >= other.ToFloat(); }

    bool operator==(const _spe_fp16_ & other) const { return this->val == other.val; }

    bool operator!=(const _spe_fp16_ & other) const { return this->val != other.val; }

    _spe_fp16_ operator-() const {
        float result = -this->ToFloat();
        return _spe_fp16_(static_cast<float>(result));
    }

    _spe_fp16_ operator+(const _spe_fp16_ & other) const {
        float result = this->ToFloat() + other.ToFloat();
        return _spe_fp16_(static_cast<float>(result));
    }

    _spe_fp16_ operator-(const _spe_fp16_ & other) const {
        float result = this->ToFloat() - other.ToFloat();
        return _spe_fp16_(static_cast<float>(result));
    }

    _spe_fp16_ operator*(const _spe_fp16_ & other) const {
        float result = this->ToFloat() * other.ToFloat();
        return _spe_fp16_(static_cast<float>(result));
    }

    _spe_fp16_ operator/(const _spe_fp16_ & other) const {
        float result = this->ToFloat() / other.ToFloat();
        return _spe_fp16_(static_cast<float>(result));
    }

    explicit _spe_fp16_() noexcept { val = FromFloat(0.0f); }

    explicit _spe_fp16_(float v) noexcept { val = FromFloat(v); }

    explicit _spe_fp16_(double v) noexcept { val = FromFloat(static_cast<float>(v)); }

    explicit _spe_fp16_(int64_t v) noexcept { val = FromFloat(static_cast<float>(v)); }

    explicit _spe_fp16_(int32_t v) noexcept { val = FromFloat(static_cast<float>(v)); }

    _spe_fp16_ & operator=(float v) noexcept {
        val = FromFloat(v);
        return *this;
    }

    _spe_fp16_ & operator=(double v) noexcept {
        val = FromFloat(static_cast<float>(v));
        return *this;
    }

    uint16_t FromFloat(float v) const noexcept {
        float32_bits f{};
        f.f = v;

        constexpr float32_bits f32infty     = { 255 << 23 };
        constexpr float32_bits f16max       = { (127 + 16) << 23 };
        constexpr float32_bits denorm_magic = { ((127 - 15) + (23 - 10) + 1) << 23 };
        constexpr unsigned int sign_mask    = 0x80000000u;
        uint16_t               res          = static_cast<uint16_t>(0x0u);

        unsigned int sign = f.u & sign_mask;
        f.u ^= sign;

        if (f.u >= f16max.u) {
            res = (f.u > f32infty.u) ? 0x7e00 : 0x7c00;
        } else {
            if (f.u < (113 << 23)) {
                f.f += denorm_magic.f;
                res = static_cast<uint16_t>(f.u - denorm_magic.u);
            } else {
                unsigned int mant_odd = (f.u >> 13) & 1;
                f.u += 0xc8000fffU;
                f.u += mant_odd;
                res = static_cast<uint16_t>(f.u >> 13);
            }
        }

        res |= static_cast<uint16_t>(sign >> 16);
        return res;
    }

    float ToFloat() const noexcept {
        float32_bits           magic       = { 113 << 23 };
        constexpr unsigned int shifted_exp = 0x7c00 << 13;
        float32_bits           o{};

        o.u              = (val & 0x7fff) << 13;
        unsigned int exp = shifted_exp & o.u;
        o.u += (127 - 15) << 23;

        if (exp == shifted_exp) {
            o.u += (128 - 16) << 23;
        } else if (exp == 0) {
            o.u += 1 << 23;
            o.f -= magic.f;
        }

        o.u |= (val & 0x8000U) << 16U;
        return o.f;
    }
};

struct _spe_bf16_ {
    uint16_t val{ 0 };
};
#endif

namespace mlir::speir {

using fp16_t    = ::_spe_fp16_;
using bf16_t    = ::_spe_bf16_;
using uint4x2_t = ::uint4x2_t;
using int4x2_t  = ::int4x2_t;

// Additional strongly-typed quantization scalars
struct fp8_e4m3_t { uint8_t bits{ 0 }; };
struct fp8_e5m2_t { uint8_t bits{ 0 }; };
struct e8m0_t     { uint8_t bits{ 0 }; };

static_assert(sizeof(fp16_t) == 2     && alignof(fp16_t) == 2     && std::is_trivially_copyable_v<fp16_t>);
static_assert(sizeof(bf16_t) == 2     && alignof(bf16_t) == 2     && std::is_trivially_copyable_v<bf16_t>);
static_assert(sizeof(uint4x2_t) == 1  && alignof(uint4x2_t) == 1  && std::is_trivially_copyable_v<uint4x2_t>);
static_assert(sizeof(int4x2_t) == 1   && alignof(int4x2_t) == 1   && std::is_trivially_copyable_v<int4x2_t>);
static_assert(sizeof(fp8_e4m3_t) == 1 && alignof(fp8_e4m3_t) == 1 && std::is_trivially_copyable_v<fp8_e4m3_t>);
static_assert(sizeof(fp8_e5m2_t) == 1 && alignof(fp8_e5m2_t) == 1 && std::is_trivially_copyable_v<fp8_e5m2_t>);
static_assert(sizeof(e8m0_t) == 1     && alignof(e8m0_t) == 1     && std::is_trivially_copyable_v<e8m0_t>);

// Element traits: pack_factor > 1 for sub-byte packed storage units (e.g. int4x2_t / uint4x2_t)
template <typename T>
struct ElemTraits {
    using raw_t = std::remove_cv_t<T>;
    static constexpr size_t pack_factor = 1;
    static constexpr size_t bits        = sizeof(raw_t) * 8;
};

template <typename T>
struct ElemTraits<const T> : ElemTraits<T> {};

template <>
struct ElemTraits<::uint4x2_t> {
    using raw_t = ::uint4x2_t;
    static constexpr size_t pack_factor = 2;
    static constexpr size_t bits        = 4;
};

template <>
struct ElemTraits<::int4x2_t> {
    using raw_t = ::int4x2_t;
    static constexpr size_t pack_factor = 2;
    static constexpr size_t bits        = 4;
};

namespace detail {

template <typename T>
inline T zero_value() noexcept {
    if constexpr (std::is_default_constructible_v<T>) {
        return T{};
    } else {
        return T(0);
    }
}

template <typename... Ts>
constexpr size_t max_align_of() noexcept {
    size_t res = 1;
    ((res = (alignof(Ts) > res) ? alignof(Ts) : res), ...);
    return res;
}

} // namespace detail

} // namespace mlir::speir
