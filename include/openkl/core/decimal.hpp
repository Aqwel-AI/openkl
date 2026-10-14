#pragma once

#include "openkl/core/types.hpp"
#include "openkl/core/column.hpp"
#include <cstdint>
#include <string>
#include <vector>
#include <memory>

namespace openkl {
namespace decimal {

enum class RoundingMode {
    HalfEven, // Banker's rounding: round to nearest, ties to even (IEEE 754 default)
    HalfUp,   // Round to nearest, ties away from zero
    Down,     // Round towards zero (truncate)
    Up,       // Round away from zero
    Floor,    // Round towards -infinity
    Ceil      // Round towards +infinity
};

/**
 * 128-bit Fixed-Point Decimal representation.
 * Unscaled integer value with precision (1-38) and scale (0-38).
 */
struct Decimal128 {
    __int128_t unscaled = 0;
    int32_t precision = 38;
    int32_t scale = 0;

    Decimal128() = default;
    Decimal128(__int128_t u, int32_t p = 38, int32_t s = 0)
        : unscaled(u), precision(p), scale(s) {}

    static Decimal128 from_int64(int64_t val, int32_t p = 38, int32_t s = 0);
    static Decimal128 from_double(double val, int32_t target_scale = 2, int32_t precision = 38);
    static Decimal128 from_string(const std::string& str, int32_t target_scale = -1, int32_t precision = 38);

    static __int128_t rescale_value(__int128_t unscaled, int32_t current_scale, int32_t new_scale, RoundingMode mode = RoundingMode::HalfEven);
    static __int128_t round_divide(__int128_t dividend, __int128_t divisor, RoundingMode mode = RoundingMode::HalfEven);

    std::string to_string() const;
    double to_double() const;
    std::string format_currency(const std::string& symbol = "$", int32_t decimals = 2, bool grouping = true) const;

    Decimal128 rescale(int32_t new_scale, RoundingMode mode = RoundingMode::HalfEven) const;
    Decimal128 round(int32_t decimals, RoundingMode mode = RoundingMode::HalfEven) const;

    Decimal128 operator+(const Decimal128& other) const;
    Decimal128 operator-(const Decimal128& other) const;
    Decimal128 operator*(const Decimal128& other) const;
    Decimal128 operator/(const Decimal128& other) const;

    bool operator==(const Decimal128& other) const;
    bool operator!=(const Decimal128& other) const;
    bool operator<(const Decimal128& other) const;
    bool operator<=(const Decimal128& other) const;
    bool operator>(const Decimal128& other) const;
    bool operator>=(const Decimal128& other) const;
};

// ==============================================================================
// Vectorized Column Operations
// ==============================================================================

std::shared_ptr<Column> from_strings(const std::vector<std::string>& strings,
                                     int32_t precision = 38,
                                     int32_t scale = 2,
                                     DeviceType device = DeviceType::CPU,
                                     const std::string& name = "");

std::shared_ptr<Column> from_doubles(const std::vector<double>& values,
                                     int32_t precision = 38,
                                     int32_t scale = 2,
                                     DeviceType device = DeviceType::CPU,
                                     const std::string& name = "");

std::shared_ptr<Column> from_int64(const Column& col, int32_t scale = 0);
std::shared_ptr<Column> from_float64(const Column& col, int32_t precision = 38, int32_t scale = 2);
std::shared_ptr<Column> to_float64(const Column& col);
std::vector<std::string> to_strings(const Column& col);
std::vector<std::string> format_currency(const Column& col, const std::string& symbol = "$", int32_t decimals = 2, bool grouping = true);

std::shared_ptr<Column> add(const Column& a, const Column& b);
std::shared_ptr<Column> subtract(const Column& a, const Column& b);
std::shared_ptr<Column> multiply(const Column& a, const Column& b, int32_t target_scale = -1, RoundingMode mode = RoundingMode::HalfEven);
std::shared_ptr<Column> divide(const Column& a, const Column& b, int32_t target_scale = -1, RoundingMode mode = RoundingMode::HalfEven);

std::shared_ptr<Column> add_scalar(const Column& a, const Decimal128& scalar);
std::shared_ptr<Column> subtract_scalar(const Column& a, const Decimal128& scalar);
std::shared_ptr<Column> multiply_scalar(const Column& a, const Decimal128& scalar, int32_t target_scale = -1, RoundingMode mode = RoundingMode::HalfEven);
std::shared_ptr<Column> divide_scalar(const Column& a, const Decimal128& scalar, int32_t target_scale = -1, RoundingMode mode = RoundingMode::HalfEven);

std::shared_ptr<Column> round(const Column& col, int32_t decimals, RoundingMode mode = RoundingMode::HalfEven);
std::shared_ptr<Column> rescale(const Column& col, int32_t new_scale, RoundingMode mode = RoundingMode::HalfEven);

std::shared_ptr<Column> equal(const Column& a, const Column& b);
std::shared_ptr<Column> not_equal(const Column& a, const Column& b);
std::shared_ptr<Column> less_than(const Column& a, const Column& b);
std::shared_ptr<Column> less_equal(const Column& a, const Column& b);
std::shared_ptr<Column> greater_than(const Column& a, const Column& b);
std::shared_ptr<Column> greater_equal(const Column& a, const Column& b);

Decimal128 sum(const Column& col);
Decimal128 mean(const Column& col, int32_t target_scale = -1);
Decimal128 min(const Column& col);
Decimal128 max(const Column& col);

} // namespace decimal
} // namespace openkl
