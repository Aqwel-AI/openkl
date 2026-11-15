#include "openkl/analytics/workflow.hpp"
#include "openkl/core/nulls.hpp"

#include <charconv>
#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <locale.h>
#include <stdexcept>
#include <type_traits>
#include <unordered_set>

namespace openkl {
namespace workflow {
namespace {

bool is_ascii_space(unsigned char c) {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\v' || c == '\f';
}

bool is_unicode_space(uint32_t cp) {
    return cp == 0x85 || cp == 0xA0 || cp == 0x1680 || (cp >= 0x2000 && cp <= 0x200A) ||
           cp == 0x2028 || cp == 0x2029 || cp == 0x202F || cp == 0x205F || cp == 0x3000;
}

// Returns false when the byte sequence is not valid UTF-8.
bool next_codepoint(std::string_view text, size_t& index, uint32_t& cp) {
    if (index >= text.size()) return false;
    auto byte = static_cast<unsigned char>(text[index]);
    if (byte < 0x80) {
        cp = byte;
        index += 1;
        return true;
    }
    size_t need = byte < 0xE0 ? 2 : byte < 0xF0 ? 3 : byte < 0xF8 ? 4 : 0;
    if (need == 0 || index + need > text.size()) return false;
    cp = byte & (need == 2 ? 0x1F : need == 3 ? 0x0F : 0x07);
    for (size_t i = 1; i < need; ++i) {
        auto cont = static_cast<unsigned char>(text[index + i]);
        if ((cont & 0xC0) != 0x80) return false;
        cp = (cp << 6) | (cont & 0x3F);
    }
    index += need;
    return true;
}

bool strip_edges(std::string_view text, std::string_view& core, bool& non_ascii) {
    size_t begin = 0;
    while (begin < text.size()) {
        size_t cursor = begin;
        uint32_t cp = 0;
        if (!next_codepoint(text, cursor, cp)) return false;
        if (cp < 128) {
            if (!is_ascii_space(static_cast<unsigned char>(cp))) break;
        } else if (!is_unicode_space(cp)) {
            break;
        }
        begin = cursor;
    }
    size_t end = text.size();
    while (end > begin) {
        size_t cursor = begin;
        size_t previous = begin;
        uint32_t cp = 0;
        bool found = false;
        while (cursor < end) {
            previous = cursor;
            if (!next_codepoint(text, cursor, cp)) return false;
            found = true;
        }
        if (!found) break;
        bool space = cp < 128 ? is_ascii_space(static_cast<unsigned char>(cp)) : is_unicode_space(cp);
        if (!space) break;
        end = previous;
    }
    core = text.substr(begin, end - begin);
    non_ascii = false;
    for (unsigned char c : core) {
        if (c >= 128) {
            non_ascii = true;
            break;
        }
    }
    return true;
}

bool append_grouped(std::string_view text, size_t& index, char thousands, std::string& canonical) {
    size_t start = index;
    while (index < text.size() && text[index] >= '0' && text[index] <= '9') ++index;
    size_t first = index - start;
    if (first == 0) return false;
    if (thousands != 0 && index < text.size() && text[index] == thousands) {
        if (first > 3) return false;
        canonical.append(text.substr(start, first));
        while (index < text.size() && text[index] == thousands) {
            ++index;
            size_t group = 0;
            while (group < 3 && index < text.size() && text[index] >= '0' && text[index] <= '9') {
                canonical.push_back(text[index]);
                ++index;
                ++group;
            }
            if (group != 3) return false;
        }
        return true;
    }
    canonical.append(text.substr(start, first));
    return true;
}

bool canonicalize(std::string_view text, char decimal, char thousands, std::string& canonical) {
    canonical.clear();
    size_t index = 0;
    if (index < text.size() && (text[index] == '+' || text[index] == '-')) {
        if (text[index] == '-') canonical.push_back('-');
        ++index;
    }
    bool saw_digits = false;
    if (index < text.size() && text[index] != decimal) {
        if (!append_grouped(text, index, thousands, canonical)) return false;
        saw_digits = true;
    }
    if (index < text.size() && text[index] == decimal) {
        if (!saw_digits) canonical.push_back('0');
        canonical.push_back('.');
        ++index;
        size_t fraction = index;
        while (index < text.size() && text[index] >= '0' && text[index] <= '9') ++index;
        if (index == fraction && !saw_digits) return false;
        if (index == fraction) canonical.push_back('0');
        else canonical.append(text.substr(fraction, index - fraction));
        saw_digits = true;
    }
    if (!saw_digits) return false;
    if (index < text.size() && (text[index] == 'e' || text[index] == 'E')) {
        canonical.push_back('e');
        ++index;
        if (index < text.size() && (text[index] == '+' || text[index] == '-')) {
            if (text[index] == '-') canonical.push_back('-');
            ++index;
        }
        size_t exponent = index;
        while (index < text.size() && text[index] >= '0' && text[index] <= '9') ++index;
        if (index == exponent) return false;
        canonical.append(text.substr(exponent, index - exponent));
    }
    return index == text.size();
}

bool finish_number(const std::string& canonical, double& value) {
    const char* begin = canonical.data();
    const char* end = begin + canonical.size();
#ifdef __APPLE__
    // Older Apple libc++ releases do not provide floating-point from_chars.
    // A dedicated C locale keeps parsing independent of the process locale.
    static locale_t c_locale = [] {
        locale_t result = newlocale(LC_NUMERIC_MASK, "C", nullptr);
        if (!result) throw std::runtime_error("Unable to create C numeric locale");
        return result;
    }();
    char* parsed_end = nullptr;
    errno = 0;
    value = strtod_l(begin, &parsed_end, c_locale);
    // strtod_l may report ERANGE for representable subnormals; from_chars
    // accepts them. Reject underflow to zero and non-finite overflow.
    return parsed_end == end && std::isfinite(value) && !(errno == ERANGE && value == 0.0);
#else
    auto parsed = std::from_chars(begin, end, value);
    return parsed.ec == std::errc{} && parsed.ptr == end && std::isfinite(value);
#endif
}

template <typename T>
void numeric_summary(const T* data, size_t count, const Column& column, ColumnSummary& summary, bool floating) {
    std::unordered_set<uint64_t> seen;
    bool have = false;
    for (size_t i = 0; i < count; ++i) {
        if (nulls::is_null(column, i)) {
            ++summary.missing_count;
            continue;
        }
        if constexpr (std::is_floating_point_v<T>) {
            double raw = static_cast<double>(data[i]);
            double hashed = raw == 0 ? 0 : raw;
            uint64_t bits = 0;
            std::memcpy(&bits, &hashed, sizeof(bits));
            seen.insert(bits);
            if (!std::isfinite(raw)) {
                ++summary.nonfinite_count;
                continue;
            }
            if (!have || raw < summary.float_min) summary.float_min = raw;
            if (!have || raw > summary.float_max) summary.float_max = raw;
            have = true;
        } else {
            seen.insert(static_cast<uint64_t>(static_cast<std::make_unsigned_t<T>>(data[i])));
            if constexpr (std::is_unsigned_v<T>) {
                if (!have || data[i] < summary.uint_min) summary.uint_min = data[i];
                if (!have || data[i] > summary.uint_max) summary.uint_max = data[i];
            } else {
                if (!have || data[i] < summary.int_min) summary.int_min = data[i];
                if (!have || data[i] > summary.int_max) summary.int_max = data[i];
            }
            have = true;
        }
    }
    summary.distinct_count = static_cast<int64_t>(seen.size());
    summary.has_range = have;
    summary.numeric = true;
    summary.range_is_float = floating;
    summary.range_is_unsigned = std::is_unsigned_v<T> && !floating;
}

void text_summary(const Column& column, ColumnSummary& summary) {
    std::unordered_set<std::string> seen;
    for (size_t i = 0; i < column.size(); ++i) {
        if (nulls::is_null(column, i)) {
            ++summary.missing_count;
            continue;
        }
        seen.emplace(column.get_string(i));
    }
    summary.distinct_count = static_cast<int64_t>(seen.size());
}

} // namespace

ColumnSummary summarize_column(const Column& column) {
    ColumnSummary summary;
    summary.count = static_cast<int64_t>(column.size());
    switch (column.type()) {
        case DataType::Float32:
            numeric_summary(column.data<float>(), column.size(), column, summary, true);
            summary.supported = true;
            break;
        case DataType::Float64:
            numeric_summary(column.data<double>(), column.size(), column, summary, true);
            summary.supported = true;
            break;
        case DataType::Int32:
            numeric_summary(column.data<int32_t>(), column.size(), column, summary, false);
            summary.supported = true;
            break;
        case DataType::Int64:
            numeric_summary(column.data<int64_t>(), column.size(), column, summary, false);
            summary.supported = true;
            break;
        case DataType::UInt8:
            numeric_summary(column.data<uint8_t>(), column.size(), column, summary, false);
            summary.supported = true;
            break;
        case DataType::Bool: {
            std::unordered_set<uint8_t> seen;
            for (size_t i = 0; i < column.size(); ++i) {
                if (nulls::is_null(column, i)) {
                    ++summary.missing_count;
                    continue;
                }
                seen.insert(column.data<uint8_t>()[i] != 0);
            }
            summary.distinct_count = static_cast<int64_t>(seen.size());
            summary.supported = true;
            break;
        }
        case DataType::String:
        case DataType::Categorical:
            text_summary(column, summary);
            summary.supported = true;
            break;
        default:
            break;
    }
    return summary;
}

NumericParse parse_numeric_text(const Column& column, char decimal, char thousands) {
    NumericParse parsed;
    if (column.type() != DataType::String && column.type() != DataType::Categorical) return parsed;
    size_t count = column.size();
    parsed.values.assign(count, 0);
    parsed.is_null.assign(count, 0);
    for (size_t row = 0; row < count; ++row) {
        if (nulls::is_null(column, row)) {
            parsed.is_null[row] = 1;
            continue;
        }
        std::string original(column.get_string(row));
        std::string_view core;
        bool non_ascii = false;
        if (!strip_edges(original, core, non_ascii) || non_ascii) {
            parsed.deferred_rows.push_back(static_cast<int64_t>(row));
            continue;
        }
        std::string canonical;
        double value = 0;
        if (!canonicalize(core, decimal, thousands, canonical) || !finish_number(canonical, value)) {
            parsed.invalid_rows.push_back(static_cast<int64_t>(row));
            parsed.is_null[row] = 1;
            if (parsed.first_invalid_row < 0) {
                parsed.first_invalid_row = static_cast<int64_t>(row);
                parsed.first_invalid_text = std::move(original);
            }
            continue;
        }
        parsed.values[row] = value;
    }
    return parsed;
}

} // namespace workflow
} // namespace openkl
