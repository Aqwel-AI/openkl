#include "openkl/core/decimal.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <sstream>
#include <stdexcept>
#include <iomanip>

namespace openkl {
namespace decimal {

namespace {

static const __int128_t POW10[39] = {
    1ULL,
    10ULL,
    100ULL,
    1000ULL,
    10000ULL,
    100000ULL,
    1000000ULL,
    10000000ULL,
    100000000ULL,
    1000000000ULL,
    10000000000ULL,
    100000000000ULL,
    1000000000000ULL,
    10000000000000ULL,
    100000000000000ULL,
    1000000000000000ULL,
    10000000000000000ULL,
    100000000000000000ULL,
    1000000000000000000ULL,
    (__int128_t)1000000000000000000ULL * 10,
    (__int128_t)1000000000000000000ULL * 100,
    (__int128_t)1000000000000000000ULL * 1000,
    (__int128_t)1000000000000000000ULL * 10000,
    (__int128_t)1000000000000000000ULL * 100000,
    (__int128_t)1000000000000000000ULL * 1000000,
    (__int128_t)1000000000000000000ULL * 10000000,
    (__int128_t)1000000000000000000ULL * 100000000,
    (__int128_t)1000000000000000000ULL * 1000000000,
    (__int128_t)1000000000000000000ULL * 10000000000ULL,
    (__int128_t)1000000000000000000ULL * 100000000000ULL,
    (__int128_t)1000000000000000000ULL * 1000000000000ULL,
    (__int128_t)1000000000000000000ULL * 10000000000000ULL,
    (__int128_t)1000000000000000000ULL * 100000000000000ULL,
    (__int128_t)1000000000000000000ULL * 1000000000000000ULL,
    (__int128_t)1000000000000000000ULL * 10000000000000000ULL,
    (__int128_t)1000000000000000000ULL * 100000000000000000ULL,
    (__int128_t)1000000000000000000ULL * 1000000000000000000ULL,
    ((__int128_t)1000000000000000000ULL * 1000000000000000000ULL) * 10,
    ((__int128_t)1000000000000000000ULL * 1000000000000000000ULL) * 100
};

} // anonymous namespace

Decimal128 Decimal128::from_int64(int64_t val, int32_t p, int32_t s) {
    __int128_t u = (s > 0 && s <= 38) ? ((__int128_t)val * POW10[s]) : (__int128_t)val;
    return Decimal128(u, p, s);
}

Decimal128 Decimal128::from_double(double val, int32_t target_scale, int32_t precision) {
    double factor = std::pow(10.0, target_scale);
    double rounded = std::round(val * factor);
    return Decimal128(static_cast<__int128_t>(rounded), precision, target_scale);
}

__int128_t Decimal128::round_divide(__int128_t dividend, __int128_t divisor, RoundingMode mode) {
    if (divisor == 0) throw std::domain_error("Decimal division by zero");
    if (dividend == 0) return 0;

    bool neg = (dividend < 0) ^ (divisor < 0);
    __int128_t abs_num = dividend < 0 ? -dividend : dividend;
    __int128_t abs_den = divisor < 0 ? -divisor : divisor;

    __int128_t q = abs_num / abs_den;
    __int128_t r = abs_num % abs_den;

    if (r == 0) {
        return neg ? -q : q;
    }

    __int128_t half = abs_den / 2;
    bool round_up = false;

    switch (mode) {
        case RoundingMode::HalfEven: {
            if (r > half) {
                round_up = true;
            } else if (r == half && (abs_den % 2 == 0)) {
                if (q % 2 != 0) {
                    round_up = true;
                }
            }
            break;
        }
        case RoundingMode::HalfUp: {
            if (abs_den % 2 == 0) {
                round_up = (r >= half);
            } else {
                round_up = (r > half);
            }
            break;
        }
        case RoundingMode::Down: {
            round_up = false;
            break;
        }
        case RoundingMode::Up: {
            round_up = true;
            break;
        }
        case RoundingMode::Floor: {
            round_up = neg;
            break;
        }
        case RoundingMode::Ceil: {
            round_up = !neg;
            break;
        }
    }

    if (round_up) {
        q += 1;
    }

    return neg ? -q : q;
}

__int128_t Decimal128::rescale_value(__int128_t unscaled, int32_t current_scale, int32_t new_scale, RoundingMode mode) {
    if (new_scale == current_scale) return unscaled;
    if (new_scale > current_scale) {
        int diff = new_scale - current_scale;
        if (diff > 38) diff = 38;
        return unscaled * POW10[diff];
    } else {
        int diff = current_scale - new_scale;
        if (diff > 38) diff = 38;
        return round_divide(unscaled, POW10[diff], mode);
    }
}

Decimal128 Decimal128::from_string(const std::string& str, int32_t target_scale, int32_t precision) {
    size_t start = 0;
    while (start < str.size() && (str[start] == ' ' || str[start] == '\t' || str[start] == '\r' || str[start] == '\n')) {
        start++;
    }
    size_t end = str.size();
    while (end > start && (str[end - 1] == ' ' || str[end - 1] == '\t' || str[end - 1] == '\r' || str[end - 1] == '\n')) {
        end--;
    }
    if (start >= end) return Decimal128(0, precision, target_scale < 0 ? 0 : target_scale);

    bool neg = false;
    if (str[start] == '-') {
        neg = true;
        start++;
    } else if (str[start] == '+') {
        start++;
    }

    __int128_t unscaled = 0;
    int32_t parsed_scale = 0;
    bool in_fraction = false;

    for (size_t i = start; i < end; ++i) {
        char c = str[i];
        if (c >= '0' && c <= '9') {
            unscaled = unscaled * 10 + (c - '0');
            if (in_fraction) {
                parsed_scale++;
            }
        } else if (c == '.') {
            if (in_fraction) break;
            in_fraction = true;
        } else if (c == ',') {
            continue;
        } else {
            break;
        }
    }

    if (neg) unscaled = -unscaled;

    if (target_scale >= 0) {
        unscaled = rescale_value(unscaled, parsed_scale, target_scale, RoundingMode::HalfEven);
        return Decimal128(unscaled, precision, target_scale);
    }

    return Decimal128(unscaled, precision, parsed_scale);
}

std::string Decimal128::to_string() const {
    bool neg = (unscaled < 0);
    __int128_t abs_v = neg ? -unscaled : unscaled;

    if (scale <= 0) {
        std::string s;
        if (abs_v == 0) s = "0";
        else {
            __int128_t tmp = abs_v;
            while (tmp > 0) {
                s += static_cast<char>('0' + (tmp % 10));
                tmp /= 10;
            }
            std::reverse(s.begin(), s.end());
        }
        return (neg ? "-" : "") + s;
    }

    __int128_t p10 = POW10[scale > 38 ? 38 : scale];
    __int128_t int_part = abs_v / p10;
    __int128_t frac_part = abs_v % p10;

    std::string int_s;
    if (int_part == 0) int_s = "0";
    else {
        __int128_t tmp = int_part;
        while (tmp > 0) {
            int_s += static_cast<char>('0' + (tmp % 10));
            tmp /= 10;
        }
        std::reverse(int_s.begin(), int_s.end());
    }

    std::string frac_s;
    __int128_t tmp = frac_part;
    for (int s = 0; s < scale; ++s) {
        frac_s += static_cast<char>('0' + (tmp % 10));
        tmp /= 10;
    }
    std::reverse(frac_s.begin(), frac_s.end());

    return (neg ? "-" : "") + int_s + "." + frac_s;
}

double Decimal128::to_double() const {
    double u = static_cast<double>(unscaled);
    return u / std::pow(10.0, scale);
}

std::string Decimal128::format_currency(const std::string& symbol, int32_t decimals, bool grouping) const {
    Decimal128 rounded = rescale(decimals, RoundingMode::HalfEven);
    bool neg = (rounded.unscaled < 0);
    __int128_t abs_v = neg ? -rounded.unscaled : rounded.unscaled;

    __int128_t p10 = POW10[decimals > 38 ? 38 : decimals];
    __int128_t int_part = (decimals > 0) ? (abs_v / p10) : abs_v;
    __int128_t frac_part = (decimals > 0) ? (abs_v % p10) : 0;

    std::string int_s;
    if (int_part == 0) int_s = "0";
    else {
        __int128_t tmp = int_part;
        while (tmp > 0) {
            int_s += static_cast<char>('0' + (tmp % 10));
            tmp /= 10;
        }
        std::reverse(int_s.begin(), int_s.end());
    }

    if (grouping && int_s.size() > 3) {
        std::string grouped;
        int count = 0;
        for (int i = static_cast<int>(int_s.size()) - 1; i >= 0; --i) {
            if (count > 0 && count % 3 == 0) {
                grouped += ',';
            }
            grouped += int_s[i];
            count++;
        }
        std::reverse(grouped.begin(), grouped.end());
        int_s = std::move(grouped);
    }

    std::string frac_s;
    if (decimals > 0) {
        __int128_t tmp = frac_part;
        for (int s = 0; s < decimals; ++s) {
            frac_s += static_cast<char>('0' + (tmp % 10));
            tmp /= 10;
        }
        std::reverse(frac_s.begin(), frac_s.end());
    }

    std::string res;
    if (neg) res += "-";
    res += symbol;
    res += int_s;
    if (decimals > 0) {
        res += "." + frac_s;
    }
    return res;
}

Decimal128 Decimal128::rescale(int32_t new_scale, RoundingMode mode) const {
    __int128_t new_u = rescale_value(unscaled, scale, new_scale, mode);
    return Decimal128(new_u, precision, new_scale);
}

Decimal128 Decimal128::round(int32_t decimals, RoundingMode mode) const {
    return rescale(decimals, mode);
}

Decimal128 Decimal128::operator+(const Decimal128& other) const {
    int32_t max_s = std::max(scale, other.scale);
    __int128_t a = rescale_value(unscaled, scale, max_s);
    __int128_t b = rescale_value(other.unscaled, other.scale, max_s);
    return Decimal128(a + b, std::max(precision, other.precision), max_s);
}

Decimal128 Decimal128::operator-(const Decimal128& other) const {
    int32_t max_s = std::max(scale, other.scale);
    __int128_t a = rescale_value(unscaled, scale, max_s);
    __int128_t b = rescale_value(other.unscaled, other.scale, max_s);
    return Decimal128(a - b, std::max(precision, other.precision), max_s);
}

Decimal128 Decimal128::operator*(const Decimal128& other) const {
    int32_t res_scale = scale + other.scale;
    __int128_t prod = unscaled * other.unscaled;
    return Decimal128(prod, std::max(precision, other.precision), res_scale);
}

Decimal128 Decimal128::operator/(const Decimal128& other) const {
    int32_t target_s = std::max(scale, other.scale);
    int shift = target_s + other.scale - scale;
    __int128_t dividend = unscaled;
    __int128_t divisor = other.unscaled;

    if (shift >= 0) {
        dividend *= POW10[shift > 38 ? 38 : shift];
    } else {
        divisor *= POW10[(-shift) > 38 ? 38 : (-shift)];
    }

    __int128_t q = round_divide(dividend, divisor, RoundingMode::HalfEven);
    return Decimal128(q, std::max(precision, other.precision), target_s);
}

bool Decimal128::operator==(const Decimal128& other) const {
    int32_t max_s = std::max(scale, other.scale);
    return rescale_value(unscaled, scale, max_s) == rescale_value(other.unscaled, other.scale, max_s);
}

bool Decimal128::operator!=(const Decimal128& other) const {
    return !(*this == other);
}

bool Decimal128::operator<(const Decimal128& other) const {
    int32_t max_s = std::max(scale, other.scale);
    return rescale_value(unscaled, scale, max_s) < rescale_value(other.unscaled, other.scale, max_s);
}

bool Decimal128::operator<=(const Decimal128& other) const {
    int32_t max_s = std::max(scale, other.scale);
    return rescale_value(unscaled, scale, max_s) <= rescale_value(other.unscaled, other.scale, max_s);
}

bool Decimal128::operator>(const Decimal128& other) const {
    int32_t max_s = std::max(scale, other.scale);
    return rescale_value(unscaled, scale, max_s) > rescale_value(other.unscaled, other.scale, max_s);
}

bool Decimal128::operator>=(const Decimal128& other) const {
    int32_t max_s = std::max(scale, other.scale);
    return rescale_value(unscaled, scale, max_s) >= rescale_value(other.unscaled, other.scale, max_s);
}

// ==============================================================================
// Vectorized Column Operations
// ==============================================================================

std::shared_ptr<Column> from_strings(const std::vector<std::string>& strings,
                                     int32_t precision,
                                     int32_t scale,
                                     DeviceType device,
                                     const std::string& name) {
    size_t n = strings.size();
    std::vector<__int128_t> unscaled_vals(n);
    for (size_t i = 0; i < n; ++i) {
        auto d = Decimal128::from_string(strings[i], scale, precision);
        unscaled_vals[i] = d.unscaled;
    }
    return Column::from_decimals(unscaled_vals.data(), n, precision, scale, device, name);
}

std::shared_ptr<Column> from_doubles(const std::vector<double>& values,
                                     int32_t precision,
                                     int32_t scale,
                                     DeviceType device,
                                     const std::string& name) {
    size_t n = values.size();
    std::vector<__int128_t> unscaled_vals(n);
    for (size_t i = 0; i < n; ++i) {
        auto d = Decimal128::from_double(values[i], scale, precision);
        unscaled_vals[i] = d.unscaled;
    }
    return Column::from_decimals(unscaled_vals.data(), n, precision, scale, device, name);
}

std::shared_ptr<Column> from_int64(const Column& col, int32_t scale) {
    size_t n = col.size();
    std::vector<__int128_t> unscaled_vals(n);
    const int64_t* src = col.data<int64_t>();
    __int128_t p10 = (scale > 0 && scale <= 38) ? POW10[scale] : 1;
    for (size_t i = 0; i < n; ++i) {
        unscaled_vals[i] = src ? (static_cast<__int128_t>(src[i]) * p10) : 0;
    }
    return Column::from_decimals(unscaled_vals.data(), n, 38, scale, col.device(), col.name());
}

std::shared_ptr<Column> from_float64(const Column& col, int32_t precision, int32_t scale) {
    size_t n = col.size();
    std::vector<__int128_t> unscaled_vals(n);
    const double* src = col.data<double>();
    double factor = std::pow(10.0, scale);
    for (size_t i = 0; i < n; ++i) {
        unscaled_vals[i] = src ? static_cast<__int128_t>(std::round(src[i] * factor)) : 0;
    }
    return Column::from_decimals(unscaled_vals.data(), n, precision, scale, col.device(), col.name());
}

std::shared_ptr<Column> to_float64(const Column& col) {
    size_t n = col.size();
    std::vector<double> out(n);
    const __int128_t* src = col.data<__int128_t>();
    double factor = std::pow(10.0, col.decimal_scale());
    for (size_t i = 0; i < n; ++i) {
        out[i] = src ? (static_cast<double>(src[i]) / factor) : 0.0;
    }
    return Column::from_vector(out, col.device(), col.name());
}

std::vector<std::string> to_strings(const Column& col) {
    size_t n = col.size();
    std::vector<std::string> out(n);
    const __int128_t* src = col.data<__int128_t>();
    int32_t scale = col.decimal_scale();
    int32_t prec = col.decimal_precision();
    for (size_t i = 0; i < n; ++i) {
        if (src) {
            Decimal128 d(src[i], prec, scale);
            out[i] = d.to_string();
        } else {
            out[i] = "0";
        }
    }
    return out;
}

std::vector<std::string> format_currency(const Column& col, const std::string& symbol, int32_t decimals, bool grouping) {
    size_t n = col.size();
    std::vector<std::string> out(n);
    const __int128_t* src = col.data<__int128_t>();
    int32_t scale = col.decimal_scale();
    int32_t prec = col.decimal_precision();
    for (size_t i = 0; i < n; ++i) {
        if (src) {
            Decimal128 d(src[i], prec, scale);
            out[i] = d.format_currency(symbol, decimals, grouping);
        } else {
            out[i] = symbol + "0.00";
        }
    }
    return out;
}

std::shared_ptr<Column> add(const Column& a, const Column& b) {
    size_t n = std::min(a.size(), b.size());
    int32_t res_scale = std::max(a.decimal_scale(), b.decimal_scale());
    int32_t res_prec = std::max(a.decimal_precision(), b.decimal_precision());

    const __int128_t* a_ptr = a.data<__int128_t>();
    const __int128_t* b_ptr = b.data<__int128_t>();

    auto res = Column::create(DataType::Decimal128, n, a.device(), a.name());
    res->set_decimal_metadata(res_prec, res_scale);
    __int128_t* out = res->data<__int128_t>();

    for (size_t i = 0; i < n; ++i) {
        __int128_t val_a = Decimal128::rescale_value(a_ptr[i], a.decimal_scale(), res_scale);
        __int128_t val_b = Decimal128::rescale_value(b_ptr[i], b.decimal_scale(), res_scale);
        out[i] = val_a + val_b;
    }
    return res;
}

std::shared_ptr<Column> subtract(const Column& a, const Column& b) {
    size_t n = std::min(a.size(), b.size());
    int32_t res_scale = std::max(a.decimal_scale(), b.decimal_scale());
    int32_t res_prec = std::max(a.decimal_precision(), b.decimal_precision());

    const __int128_t* a_ptr = a.data<__int128_t>();
    const __int128_t* b_ptr = b.data<__int128_t>();

    auto res = Column::create(DataType::Decimal128, n, a.device(), a.name());
    res->set_decimal_metadata(res_prec, res_scale);
    __int128_t* out = res->data<__int128_t>();

    for (size_t i = 0; i < n; ++i) {
        __int128_t val_a = Decimal128::rescale_value(a_ptr[i], a.decimal_scale(), res_scale);
        __int128_t val_b = Decimal128::rescale_value(b_ptr[i], b.decimal_scale(), res_scale);
        out[i] = val_a - val_b;
    }
    return res;
}

std::shared_ptr<Column> multiply(const Column& a, const Column& b, int32_t target_scale, RoundingMode mode) {
    size_t n = std::min(a.size(), b.size());
    int32_t raw_scale = a.decimal_scale() + b.decimal_scale();
    int32_t final_scale = (target_scale >= 0) ? target_scale : raw_scale;
    int32_t res_prec = std::max(a.decimal_precision(), b.decimal_precision());

    const __int128_t* a_ptr = a.data<__int128_t>();
    const __int128_t* b_ptr = b.data<__int128_t>();

    auto res = Column::create(DataType::Decimal128, n, a.device(), a.name());
    res->set_decimal_metadata(res_prec, final_scale);
    __int128_t* out = res->data<__int128_t>();

    for (size_t i = 0; i < n; ++i) {
        __int128_t prod = a_ptr[i] * b_ptr[i];
        if (target_scale >= 0 && target_scale != raw_scale) {
            out[i] = Decimal128::rescale_value(prod, raw_scale, target_scale, mode);
        } else {
            out[i] = prod;
        }
    }
    return res;
}

std::shared_ptr<Column> divide(const Column& a, const Column& b, int32_t target_scale, RoundingMode mode) {
    size_t n = std::min(a.size(), b.size());
    int32_t final_scale = (target_scale >= 0) ? target_scale : std::max(a.decimal_scale(), b.decimal_scale());
    int32_t res_prec = std::max(a.decimal_precision(), b.decimal_precision());

    const __int128_t* a_ptr = a.data<__int128_t>();
    const __int128_t* b_ptr = b.data<__int128_t>();

    auto res = Column::create(DataType::Decimal128, n, a.device(), a.name());
    res->set_decimal_metadata(res_prec, final_scale);
    __int128_t* out = res->data<__int128_t>();

    for (size_t i = 0; i < n; ++i) {
        int shift = final_scale + b.decimal_scale() - a.decimal_scale();
        __int128_t dividend = a_ptr[i];
        __int128_t divisor = b_ptr[i];
        if (divisor == 0) {
            out[i] = 0;
            continue;
        }
        if (shift >= 0) {
            dividend *= POW10[shift > 38 ? 38 : shift];
        } else {
            divisor *= POW10[(-shift) > 38 ? 38 : (-shift)];
        }
        out[i] = Decimal128::round_divide(dividend, divisor, mode);
    }
    return res;
}

std::shared_ptr<Column> add_scalar(const Column& a, const Decimal128& scalar) {
    size_t n = a.size();
    int32_t res_scale = std::max(a.decimal_scale(), scalar.scale);
    int32_t res_prec = std::max(a.decimal_precision(), scalar.precision);

    const __int128_t* a_ptr = a.data<__int128_t>();
    __int128_t b_val = Decimal128::rescale_value(scalar.unscaled, scalar.scale, res_scale);

    auto res = Column::create(DataType::Decimal128, n, a.device(), a.name());
    res->set_decimal_metadata(res_prec, res_scale);
    __int128_t* out = res->data<__int128_t>();

    for (size_t i = 0; i < n; ++i) {
        __int128_t val_a = Decimal128::rescale_value(a_ptr[i], a.decimal_scale(), res_scale);
        out[i] = val_a + b_val;
    }
    return res;
}

std::shared_ptr<Column> subtract_scalar(const Column& a, const Decimal128& scalar) {
    size_t n = a.size();
    int32_t res_scale = std::max(a.decimal_scale(), scalar.scale);
    int32_t res_prec = std::max(a.decimal_precision(), scalar.precision);

    const __int128_t* a_ptr = a.data<__int128_t>();
    __int128_t b_val = Decimal128::rescale_value(scalar.unscaled, scalar.scale, res_scale);

    auto res = Column::create(DataType::Decimal128, n, a.device(), a.name());
    res->set_decimal_metadata(res_prec, res_scale);
    __int128_t* out = res->data<__int128_t>();

    for (size_t i = 0; i < n; ++i) {
        __int128_t val_a = Decimal128::rescale_value(a_ptr[i], a.decimal_scale(), res_scale);
        out[i] = val_a - b_val;
    }
    return res;
}

std::shared_ptr<Column> multiply_scalar(const Column& a, const Decimal128& scalar, int32_t target_scale, RoundingMode mode) {
    size_t n = a.size();
    int32_t raw_scale = a.decimal_scale() + scalar.scale;
    int32_t final_scale = (target_scale >= 0) ? target_scale : raw_scale;
    int32_t res_prec = std::max(a.decimal_precision(), scalar.precision);

    const __int128_t* a_ptr = a.data<__int128_t>();

    auto res = Column::create(DataType::Decimal128, n, a.device(), a.name());
    res->set_decimal_metadata(res_prec, final_scale);
    __int128_t* out = res->data<__int128_t>();

    for (size_t i = 0; i < n; ++i) {
        __int128_t prod = a_ptr[i] * scalar.unscaled;
        if (target_scale >= 0 && target_scale != raw_scale) {
            out[i] = Decimal128::rescale_value(prod, raw_scale, target_scale, mode);
        } else {
            out[i] = prod;
        }
    }
    return res;
}

std::shared_ptr<Column> divide_scalar(const Column& a, const Decimal128& scalar, int32_t target_scale, RoundingMode mode) {
    if (scalar.unscaled == 0) throw std::domain_error("Decimal division by zero scalar");
    size_t n = a.size();
    int32_t final_scale = (target_scale >= 0) ? target_scale : std::max(a.decimal_scale(), scalar.scale);
    int32_t res_prec = std::max(a.decimal_precision(), scalar.precision);

    const __int128_t* a_ptr = a.data<__int128_t>();

    auto res = Column::create(DataType::Decimal128, n, a.device(), a.name());
    res->set_decimal_metadata(res_prec, final_scale);
    __int128_t* out = res->data<__int128_t>();

    for (size_t i = 0; i < n; ++i) {
        int shift = final_scale + scalar.scale - a.decimal_scale();
        __int128_t dividend = a_ptr[i];
        __int128_t divisor = scalar.unscaled;
        if (shift >= 0) {
            dividend *= POW10[shift > 38 ? 38 : shift];
        } else {
            divisor *= POW10[(-shift) > 38 ? 38 : (-shift)];
        }
        out[i] = Decimal128::round_divide(dividend, divisor, mode);
    }
    return res;
}

std::shared_ptr<Column> round(const Column& col, int32_t decimals, RoundingMode mode) {
    size_t n = col.size();
    const __int128_t* src = col.data<__int128_t>();
    int32_t cur_scale = col.decimal_scale();

    auto res = Column::create(DataType::Decimal128, n, col.device(), col.name());
    res->set_decimal_metadata(col.decimal_precision(), decimals);
    __int128_t* out = res->data<__int128_t>();

    for (size_t i = 0; i < n; ++i) {
        out[i] = Decimal128::rescale_value(src[i], cur_scale, decimals, mode);
    }
    return res;
}

std::shared_ptr<Column> rescale(const Column& col, int32_t new_scale, RoundingMode mode) {
    return round(col, new_scale, mode);
}

std::shared_ptr<Column> equal(const Column& a, const Column& b) {
    size_t n = std::min(a.size(), b.size());
    int32_t max_s = std::max(a.decimal_scale(), b.decimal_scale());
    const __int128_t* a_ptr = a.data<__int128_t>();
    const __int128_t* b_ptr = b.data<__int128_t>();

    auto res = Column::create(DataType::Bool, n, a.device(), a.name() + "==" + b.name());
    uint8_t* out = res->data<uint8_t>();
    for (size_t i = 0; i < n; ++i) {
        __int128_t va = Decimal128::rescale_value(a_ptr[i], a.decimal_scale(), max_s);
        __int128_t vb = Decimal128::rescale_value(b_ptr[i], b.decimal_scale(), max_s);
        out[i] = (va == vb) ? 1 : 0;
    }
    return res;
}

std::shared_ptr<Column> not_equal(const Column& a, const Column& b) {
    size_t n = std::min(a.size(), b.size());
    int32_t max_s = std::max(a.decimal_scale(), b.decimal_scale());
    const __int128_t* a_ptr = a.data<__int128_t>();
    const __int128_t* b_ptr = b.data<__int128_t>();

    auto res = Column::create(DataType::Bool, n, a.device(), a.name() + "!=" + b.name());
    uint8_t* out = res->data<uint8_t>();
    for (size_t i = 0; i < n; ++i) {
        __int128_t va = Decimal128::rescale_value(a_ptr[i], a.decimal_scale(), max_s);
        __int128_t vb = Decimal128::rescale_value(b_ptr[i], b.decimal_scale(), max_s);
        out[i] = (va != vb) ? 1 : 0;
    }
    return res;
}

std::shared_ptr<Column> less_than(const Column& a, const Column& b) {
    size_t n = std::min(a.size(), b.size());
    int32_t max_s = std::max(a.decimal_scale(), b.decimal_scale());
    const __int128_t* a_ptr = a.data<__int128_t>();
    const __int128_t* b_ptr = b.data<__int128_t>();

    auto res = Column::create(DataType::Bool, n, a.device(), a.name() + "<" + b.name());
    uint8_t* out = res->data<uint8_t>();
    for (size_t i = 0; i < n; ++i) {
        __int128_t va = Decimal128::rescale_value(a_ptr[i], a.decimal_scale(), max_s);
        __int128_t vb = Decimal128::rescale_value(b_ptr[i], b.decimal_scale(), max_s);
        out[i] = (va < vb) ? 1 : 0;
    }
    return res;
}

std::shared_ptr<Column> less_equal(const Column& a, const Column& b) {
    size_t n = std::min(a.size(), b.size());
    int32_t max_s = std::max(a.decimal_scale(), b.decimal_scale());
    const __int128_t* a_ptr = a.data<__int128_t>();
    const __int128_t* b_ptr = b.data<__int128_t>();

    auto res = Column::create(DataType::Bool, n, a.device(), a.name() + "<=" + b.name());
    uint8_t* out = res->data<uint8_t>();
    for (size_t i = 0; i < n; ++i) {
        __int128_t va = Decimal128::rescale_value(a_ptr[i], a.decimal_scale(), max_s);
        __int128_t vb = Decimal128::rescale_value(b_ptr[i], b.decimal_scale(), max_s);
        out[i] = (va <= vb) ? 1 : 0;
    }
    return res;
}

std::shared_ptr<Column> greater_than(const Column& a, const Column& b) {
    size_t n = std::min(a.size(), b.size());
    int32_t max_s = std::max(a.decimal_scale(), b.decimal_scale());
    const __int128_t* a_ptr = a.data<__int128_t>();
    const __int128_t* b_ptr = b.data<__int128_t>();

    auto res = Column::create(DataType::Bool, n, a.device(), a.name() + ">" + b.name());
    uint8_t* out = res->data<uint8_t>();
    for (size_t i = 0; i < n; ++i) {
        __int128_t va = Decimal128::rescale_value(a_ptr[i], a.decimal_scale(), max_s);
        __int128_t vb = Decimal128::rescale_value(b_ptr[i], b.decimal_scale(), max_s);
        out[i] = (va > vb) ? 1 : 0;
    }
    return res;
}

std::shared_ptr<Column> greater_equal(const Column& a, const Column& b) {
    size_t n = std::min(a.size(), b.size());
    int32_t max_s = std::max(a.decimal_scale(), b.decimal_scale());
    const __int128_t* a_ptr = a.data<__int128_t>();
    const __int128_t* b_ptr = b.data<__int128_t>();

    auto res = Column::create(DataType::Bool, n, a.device(), a.name() + ">=" + b.name());
    uint8_t* out = res->data<uint8_t>();
    for (size_t i = 0; i < n; ++i) {
        __int128_t va = Decimal128::rescale_value(a_ptr[i], a.decimal_scale(), max_s);
        __int128_t vb = Decimal128::rescale_value(b_ptr[i], b.decimal_scale(), max_s);
        out[i] = (va >= vb) ? 1 : 0;
    }
    return res;
}

Decimal128 sum(const Column& col) {
    size_t n = col.size();
    if (n == 0) return Decimal128(0, col.decimal_precision(), col.decimal_scale());
    const __int128_t* src = col.data<__int128_t>();
    __int128_t total = 0;
    for (size_t i = 0; i < n; ++i) {
        total += src[i];
    }
    return Decimal128(total, col.decimal_precision(), col.decimal_scale());
}

Decimal128 mean(const Column& col, int32_t target_scale) {
    size_t n = col.size();
    if (n == 0) return Decimal128(0, col.decimal_precision(), target_scale >= 0 ? target_scale : col.decimal_scale());
    int32_t final_s = (target_scale >= 0) ? target_scale : col.decimal_scale();
    auto s = sum(col);
    Decimal128 count(static_cast<int64_t>(n), 38, 0);
    return (s / count).rescale(final_s, RoundingMode::HalfEven);
}

Decimal128 min(const Column& col) {
    size_t n = col.size();
    if (n == 0) return Decimal128(0, col.decimal_precision(), col.decimal_scale());
    const __int128_t* src = col.data<__int128_t>();
    __int128_t min_v = src[0];
    for (size_t i = 1; i < n; ++i) {
        if (src[i] < min_v) min_v = src[i];
    }
    return Decimal128(min_v, col.decimal_precision(), col.decimal_scale());
}

Decimal128 max(const Column& col) {
    size_t n = col.size();
    if (n == 0) return Decimal128(0, col.decimal_precision(), col.decimal_scale());
    const __int128_t* src = col.data<__int128_t>();
    __int128_t max_v = src[0];
    for (size_t i = 1; i < n; ++i) {
        if (src[i] > max_v) max_v = src[i];
    }
    return Decimal128(max_v, col.decimal_precision(), col.decimal_scale());
}

} // namespace decimal
} // namespace openkl
