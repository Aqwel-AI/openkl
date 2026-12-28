#include "openkl/extensions/codec.hpp"
#include "openkl/compute/engine.hpp"
#include <cmath>
#include <cstring>
#include <algorithm>
#include <stdexcept>
#include <limits>
#include <unordered_set>

namespace openkl {
namespace codec {

// =============================================================================
// String Conversions
// =============================================================================

std::string compression_type_to_string(CompressionType type) {
    switch (type) {
        case CompressionType::BitPacking: return "BitPacking";
        case CompressionType::FOR: return "FOR";
        case CompressionType::PFOR: return "PFOR";
        case CompressionType::DeltaOfDelta: return "DeltaOfDelta";
        case CompressionType::Dictionary: return "Dictionary";
        case CompressionType::Auto: return "Auto";
        default: return "Uncompressed";
    }
}

CompressionType string_to_compression_type(const std::string& str) {
    std::string s = str;
    std::transform(s.begin(), s.end(), s.begin(), ::tolower);
    if (s == "bitpacking" || s == "bfor") return CompressionType::BitPacking;
    if (s == "for") return CompressionType::FOR;
    if (s == "pfor") return CompressionType::PFOR;
    if (s == "delta" || s == "deltaofdelta" || s == "dod") return CompressionType::DeltaOfDelta;
    if (s == "dict" || s == "dictionary") return CompressionType::Dictionary;
    if (s == "auto") return CompressionType::Auto;
    return CompressionType::Uncompressed;
}

// =============================================================================
// Bit-Packing Helper Primitives
// =============================================================================

static inline int compute_bit_width(uint64_t max_val) {
    if (max_val == 0) return 0;
    int b = 0;
    while ((1ULL << b) <= max_val && b < 64) {
        b++;
    }
    return b;
}

static inline void pack_bits(const uint64_t* in, size_t n, int b, std::vector<uint8_t>& out) {
    if (b <= 0 || n == 0) {
        out.clear();
        return;
    }
    size_t total_bits = n * b;
    size_t total_bytes = (total_bits + 7) / 8;
    out.assign(total_bytes + 16, 0); // extra padding for safe 64-bit word writes

    uint64_t mask = (b >= 64) ? ~0ULL : ((1ULL << b) - 1ULL);
    uint64_t bit_pos = 0;

    for (size_t i = 0; i < n; ++i) {
        uint64_t val = in[i] & mask;
        size_t byte_pos = bit_pos >> 3;
        int bit_off = static_cast<int>(bit_pos & 7);

        uint64_t cur = 0;
        std::memcpy(&cur, out.data() + byte_pos, sizeof(uint64_t));
        cur |= (val << bit_off);
        std::memcpy(out.data() + byte_pos, &cur, sizeof(uint64_t));

        if (bit_off + b > 64) {
            uint8_t spill = static_cast<uint8_t>(val >> (64 - bit_off));
            out[byte_pos + 8] |= spill;
        }
        bit_pos += b;
    }
    out.resize(total_bytes);
}

static inline uint64_t unpack_single(const uint8_t* data, size_t i, int b) {
    if (b <= 0) return 0;
    size_t bit_pos = i * b;
    size_t byte_pos = bit_pos >> 3;
    int bit_off = static_cast<int>(bit_pos & 7);

    uint64_t cur = 0;
    // The last packed value may end before a full word is available.
    const size_t bytes = static_cast<size_t>(bit_off + b + 7) / 8;
    std::memcpy(&cur, data + byte_pos, std::min(bytes, sizeof(cur)));
    uint64_t val = cur >> bit_off;
    if (bit_off + b > 64) {
        uint8_t spill = data[byte_pos + 8];
        val |= (static_cast<uint64_t>(spill) << (64 - bit_off));
    }
    uint64_t mask = (b >= 64) ? ~0ULL : ((1ULL << b) - 1ULL);
    return val & mask;
}

// Zig-Zag encoding for signed integers
static inline uint64_t zigzag_encode(int64_t v) {
    return (v >= 0) ? static_cast<uint64_t>(2 * v) : static_cast<uint64_t>(-2 * v - 1);
}

static inline int64_t zigzag_decode(uint64_t u) {
    return (u & 1ULL) ? -static_cast<int64_t>((u + 1) >> 1) : static_cast<int64_t>(u >> 1);
}

// =============================================================================
// CompressedColumn Implementation
// =============================================================================

CompressedColumn::CompressedColumn() = default;

void CompressedColumn::init(CompressionType type, DataType orig_type, size_t length,
                            const std::string& name, size_t uncompressed_bytes,
                            std::vector<uint8_t> payload) {
    type_ = type;
    original_type_ = orig_type;
    length_ = length;
    name_ = name;
    uncompressed_bytes_ = uncompressed_bytes;
    compressed_payload_ = std::move(payload);
}

std::shared_ptr<Column> CompressedColumn::decompress() const {
    if (length_ == 0) {
        return Column::from_vector(std::vector<int64_t>{}, DeviceType::CPU, name_);
    }

    if (type_ == CompressionType::Uncompressed) {
        auto buf = Buffer::create(compressed_payload_.size(), DeviceType::CPU);
        std::memcpy(buf->data(), compressed_payload_.data(), compressed_payload_.size());
        return std::make_shared<Column>(original_type_, length_, buf, nullptr, name_);
    }

    if (type_ == CompressionType::BitPacking) {
        std::vector<int64_t> out(length_);
        for (size_t i = 0; i < length_; ++i) {
            out[i] = static_cast<int64_t>(unpack_single(compressed_payload_.data(), i, bit_width));
        }
        if (original_type_ == DataType::Int32) {
            std::vector<int32_t> i32(length_);
            for (size_t i = 0; i < length_; ++i) i32[i] = static_cast<int32_t>(out[i]);
            return Column::from_vector(i32, DeviceType::CPU, name_);
        }
        return Column::from_vector(out, DeviceType::CPU, name_);
    }

    if (type_ == CompressionType::FOR) {
        std::vector<int64_t> out(length_);
        for (size_t i = 0; i < length_; ++i) {
            uint64_t delta = unpack_single(compressed_payload_.data(), i, bit_width);
            out[i] = base_value + static_cast<int64_t>(delta);
        }
        if (original_type_ == DataType::Int32) {
            std::vector<int32_t> i32(length_);
            for (size_t i = 0; i < length_; ++i) i32[i] = static_cast<int32_t>(out[i]);
            return Column::from_vector(i32, DeviceType::CPU, name_);
        }
        if (original_type_ == DataType::Float64) {
            std::vector<double> f64(length_);
            for (size_t i = 0; i < length_; ++i) f64[i] = static_cast<double>(out[i]);
            return Column::from_vector(f64, DeviceType::CPU, name_);
        }
        return Column::from_vector(out, DeviceType::CPU, name_);
    }

    if (type_ == CompressionType::PFOR) {
        std::vector<int64_t> out(length_);
        for (size_t i = 0; i < length_; ++i) {
            uint64_t delta = unpack_single(compressed_payload_.data(), i, bit_width);
            out[i] = base_value + static_cast<int64_t>(delta);
        }
        // Patch exceptions
        for (const auto& exc : pfor_exceptions) {
            if (exc.first < length_) {
                out[exc.first] = exc.second;
            }
        }
        if (original_type_ == DataType::Int32) {
            std::vector<int32_t> i32(length_);
            for (size_t i = 0; i < length_; ++i) i32[i] = static_cast<int32_t>(out[i]);
            return Column::from_vector(i32, DeviceType::CPU, name_);
        }
        return Column::from_vector(out, DeviceType::CPU, name_);
    }

    if (type_ == CompressionType::DeltaOfDelta) {
        std::vector<int64_t> out(length_);
        if (length_ > 0) out[0] = base_value;
        if (length_ > 1) out[1] = base_value + delta_init;

        int64_t cur_d = delta_init;
        for (size_t i = 2; i < length_; ++i) {
            uint64_t zz = unpack_single(compressed_payload_.data(), i - 2, bit_width);
            int64_t d2 = zigzag_decode(zz);
            cur_d += d2;
            out[i] = out[i - 1] + cur_d;
        }
        return Column::from_vector(out, DeviceType::CPU, name_);
    }

    if (type_ == CompressionType::Dictionary) {
        if (!dictionary_str.empty()) {
            std::vector<std::string> out(length_);
            for (size_t i = 0; i < length_; ++i) {
                size_t code = static_cast<size_t>(unpack_single(compressed_payload_.data(), i, bit_width));
                out[i] = (code < dictionary_str.size()) ? dictionary_str[code] : "";
            }
            return Column::from_strings(out, DeviceType::CPU, name_);
        } else {
            std::vector<int64_t> out(length_);
            for (size_t i = 0; i < length_; ++i) {
                size_t code = static_cast<size_t>(unpack_single(compressed_payload_.data(), i, bit_width));
                out[i] = (code < dictionary_int.size()) ? dictionary_int[code] : 0;
            }
            return Column::from_vector(out, DeviceType::CPU, name_);
        }
    }

    throw std::runtime_error("Unsupported compression type for decompression");
}

// =============================================================================
// Compute-Over-Compressed-Data
// =============================================================================

std::vector<uint32_t> CompressedColumn::filter(const std::string& op, double scalar_val) const {
    std::vector<uint32_t> matches;
    matches.reserve(length_ / 2);

    auto matches_op = [](double val, const std::string& op, double threshold) -> bool {
        if (op == "==" || op == "=") return val == threshold;
        if (op == "!=") return val != threshold;
        if (op == ">") return val > threshold;
        if (op == ">=") return val >= threshold;
        if (op == "<") return val < threshold;
        if (op == "<=") return val <= threshold;
        return false;
    };

    if (type_ == CompressionType::FOR) {
        double delta_thresh = scalar_val - base_value;
        for (size_t i = 0; i < length_; ++i) {
            uint64_t delta = unpack_single(compressed_payload_.data(), i, bit_width);
            if (matches_op(static_cast<double>(delta), op, delta_thresh)) {
                matches.push_back(static_cast<uint32_t>(i));
            }
        }
        return matches;
    }

    if (type_ == CompressionType::BitPacking) {
        for (size_t i = 0; i < length_; ++i) {
            uint64_t val = unpack_single(compressed_payload_.data(), i, bit_width);
            if (matches_op(static_cast<double>(val), op, scalar_val)) {
                matches.push_back(static_cast<uint32_t>(i));
            }
        }
        return matches;
    }

    if (type_ == CompressionType::Dictionary && !dictionary_int.empty()) {
        std::unordered_set<size_t> matching_codes;
        for (size_t k = 0; k < dictionary_int.size(); ++k) {
            if (matches_op(static_cast<double>(dictionary_int[k]), op, scalar_val)) {
                matching_codes.insert(k);
            }
        }
        for (size_t i = 0; i < length_; ++i) {
            size_t code = static_cast<size_t>(unpack_single(compressed_payload_.data(), i, bit_width));
            if (matching_codes.count(code)) {
                matches.push_back(static_cast<uint32_t>(i));
            }
        }
        return matches;
    }

    // Default: decompress row-by-row on the fly in registers
    auto col = decompress();
    if (col->type() == DataType::Int64) {
        const int64_t* p = reinterpret_cast<const int64_t*>(col->buffer()->data());
        for (size_t i = 0; i < length_; ++i) {
            if (matches_op(static_cast<double>(p[i]), op, scalar_val)) {
                matches.push_back(static_cast<uint32_t>(i));
            }
        }
    } else if (col->type() == DataType::Int32) {
        const int32_t* p = reinterpret_cast<const int32_t*>(col->buffer()->data());
        for (size_t i = 0; i < length_; ++i) {
            if (matches_op(static_cast<double>(p[i]), op, scalar_val)) {
                matches.push_back(static_cast<uint32_t>(i));
            }
        }
    } else if (col->type() == DataType::Float64) {
        const double* p = reinterpret_cast<const double*>(col->buffer()->data());
        for (size_t i = 0; i < length_; ++i) {
            if (matches_op(p[i], op, scalar_val)) {
                matches.push_back(static_cast<uint32_t>(i));
            }
        }
    }
    return matches;
}

double CompressedColumn::sum() const {
    if (length_ == 0) return 0.0;

    if (type_ == CompressionType::FOR) {
        double delta_sum = 0.0;
        for (size_t i = 0; i < length_; ++i) {
            delta_sum += static_cast<double>(unpack_single(compressed_payload_.data(), i, bit_width));
        }
        return static_cast<double>(length_) * static_cast<double>(base_value) + delta_sum;
    }

    if (type_ == CompressionType::PFOR) {
        double delta_sum = 0.0;
        for (size_t i = 0; i < length_; ++i) {
            delta_sum += static_cast<double>(unpack_single(compressed_payload_.data(), i, bit_width));
        }
        double total = static_cast<double>(length_) * static_cast<double>(base_value) + delta_sum;
        for (const auto& exc : pfor_exceptions) {
            uint64_t delta = unpack_single(compressed_payload_.data(), exc.first, bit_width);
            total -= (base_value + static_cast<int64_t>(delta));
            total += static_cast<double>(exc.second);
        }
        return total;
    }

    if (type_ == CompressionType::BitPacking) {
        double total = 0.0;
        for (size_t i = 0; i < length_; ++i) {
            total += static_cast<double>(unpack_single(compressed_payload_.data(), i, bit_width));
        }
        return total;
    }

    if (type_ == CompressionType::Dictionary && !dictionary_int.empty()) {
        std::vector<size_t> counts(dictionary_int.size(), 0);
        for (size_t i = 0; i < length_; ++i) {
            size_t code = static_cast<size_t>(unpack_single(compressed_payload_.data(), i, bit_width));
            if (code < counts.size()) counts[code]++;
        }
        double total = 0.0;
        for (size_t k = 0; k < counts.size(); ++k) {
            total += static_cast<double>(counts[k]) * static_cast<double>(dictionary_int[k]);
        }
        return total;
    }

    auto col = decompress();
    return Engine::sum(*col);
}

double CompressedColumn::min() const {
    if (length_ == 0) return 0.0;

    if (type_ == CompressionType::FOR) {
        uint64_t min_delta = std::numeric_limits<uint64_t>::max();
        for (size_t i = 0; i < length_; ++i) {
            uint64_t delta = unpack_single(compressed_payload_.data(), i, bit_width);
            if (delta < min_delta) min_delta = delta;
        }
        return static_cast<double>(base_value + static_cast<int64_t>(min_delta));
    }

    if (type_ == CompressionType::BitPacking) {
        uint64_t min_v = std::numeric_limits<uint64_t>::max();
        for (size_t i = 0; i < length_; ++i) {
            uint64_t v = unpack_single(compressed_payload_.data(), i, bit_width);
            if (v < min_v) min_v = v;
        }
        return static_cast<double>(min_v);
    }

    if (type_ == CompressionType::Dictionary && !dictionary_int.empty()) {
        int64_t min_val = std::numeric_limits<int64_t>::max();
        for (int64_t val : dictionary_int) {
            if (val < min_val) min_val = val;
        }
        return static_cast<double>(min_val);
    }

    auto col = decompress();
    return Engine::min(*col);
}

double CompressedColumn::max() const {
    if (length_ == 0) return 0.0;

    if (type_ == CompressionType::FOR) {
        uint64_t max_delta = 0;
        for (size_t i = 0; i < length_; ++i) {
            uint64_t delta = unpack_single(compressed_payload_.data(), i, bit_width);
            if (delta > max_delta) max_delta = delta;
        }
        return static_cast<double>(base_value + static_cast<int64_t>(max_delta));
    }

    if (type_ == CompressionType::BitPacking) {
        uint64_t max_v = 0;
        for (size_t i = 0; i < length_; ++i) {
            uint64_t v = unpack_single(compressed_payload_.data(), i, bit_width);
            if (v > max_v) max_v = v;
        }
        return static_cast<double>(max_v);
    }

    if (type_ == CompressionType::Dictionary && !dictionary_int.empty()) {
        int64_t max_val = std::numeric_limits<int64_t>::lowest();
        for (int64_t val : dictionary_int) {
            if (val > max_val) max_val = val;
        }
        return static_cast<double>(max_val);
    }

    auto col = decompress();
    return Engine::max(*col);
}

double CompressedColumn::mean() const {
    if (length_ == 0) return 0.0;
    return sum() / static_cast<double>(length_);
}

// =============================================================================
// CompressedTable Implementation
// =============================================================================

void CompressedTable::add_column(std::shared_ptr<CompressedColumn> col) {
    if (!col) return;
    name_to_index_[col->name()] = columns_.size();
    columns_.push_back(col);
}

std::shared_ptr<CompressedColumn> CompressedTable::get_column(const std::string& name) const {
    auto it = name_to_index_.find(name);
    if (it != name_to_index_.end()) {
        return columns_[it->second];
    }
    return nullptr;
}

std::shared_ptr<CompressedColumn> CompressedTable::get_column(size_t index) const {
    if (index < columns_.size()) {
        return columns_[index];
    }
    return nullptr;
}

std::vector<std::string> CompressedTable::column_names() const {
    std::vector<std::string> names;
    names.reserve(columns_.size());
    for (const auto& col : columns_) {
        names.push_back(col->name());
    }
    return names;
}

size_t CompressedTable::uncompressed_bytes() const {
    size_t total = 0;
    for (const auto& col : columns_) total += col->uncompressed_bytes();
    return total;
}

size_t CompressedTable::compressed_bytes() const {
    size_t total = 0;
    for (const auto& col : columns_) total += col->compressed_bytes();
    return total;
}

double CompressedTable::compression_ratio() const {
    size_t comp = compressed_bytes();
    return comp > 0 ? static_cast<double>(uncompressed_bytes()) / comp : 1.0;
}

std::shared_ptr<Table> CompressedTable::decompress() const {
    auto tbl = std::make_shared<Table>();
    for (const auto& col : columns_) {
        tbl->add_column(col->decompress());
    }
    return tbl;
}

// =============================================================================
// DynamicCodecEngine Implementation
// =============================================================================

CompressionType DynamicCodecEngine::recommend_codec(const Column& col) {
    if (col.is_string() || col.is_categorical()) {
        return CompressionType::Dictionary;
    }

    size_t n = col.size();
    if (n < 16) {
        return CompressionType::FOR;
    }

    if (col.type() == DataType::Int64 || col.type() == DataType::Int32) {
        // Sample first 100 elements to check for delta monotonicity
        size_t sample_size = std::min(n, static_cast<size_t>(100));
        std::vector<int64_t> sample(sample_size);
        if (col.type() == DataType::Int64) {
            const int64_t* p = reinterpret_cast<const int64_t*>(col.buffer()->data());
            for (size_t i = 0; i < sample_size; ++i) sample[i] = p[i];
        } else {
            const int32_t* p = reinterpret_cast<const int32_t*>(col.buffer()->data());
            for (size_t i = 0; i < sample_size; ++i) sample[i] = p[i];
        }

        // Check if delta-of-delta is constant (monotonic timestamps/IDs)
        size_t dod_zeros = 0;
        for (size_t i = 2; i < sample_size; ++i) {
            int64_t d1 = sample[i] - sample[i - 1];
            int64_t d0 = sample[i - 1] - sample[i - 2];
            if (d1 == d0) dod_zeros++;
        }
        if (sample_size > 4 && (static_cast<double>(dod_zeros) / (sample_size - 2)) >= 0.85) {
            return CompressionType::DeltaOfDelta;
        }

        // Check distinct cardinality for dictionary
        std::unordered_set<int64_t> distinct_vals;
        for (int64_t v : sample) distinct_vals.insert(v);
        if (distinct_vals.size() <= 8 && n > 64) {
            return CompressionType::Dictionary;
        }

        // Check range for FOR vs PFOR
        int64_t min_v = sample[0], max_v = sample[0];
        for (int64_t v : sample) {
            if (v < min_v) min_v = v;
            if (v > max_v) max_v = v;
        }
        uint64_t range = static_cast<uint64_t>(max_v - min_v);
        if (range <= 65536) {
            return CompressionType::FOR;
        }
        return CompressionType::PFOR;
    }

    return CompressionType::FOR;
}

std::shared_ptr<CompressedColumn> DynamicCodecEngine::compress(const Column& col, CompressionType type) {
    if (type == CompressionType::Auto) {
        type = recommend_codec(col);
    }

    auto comp_col = std::make_shared<CompressedColumn>();
    size_t n = col.size();
    size_t uncompressed_bytes = col.buffer() ? col.buffer()->size() : 0;

    // 1. String Dictionary Compression
    if (col.is_string() || (type == CompressionType::Dictionary && col.is_string())) {
        std::vector<std::string> dict;
        std::unordered_map<std::string, size_t> str_to_code;
        std::vector<uint64_t> codes(n);

        // Read strings from Arrow layout
        const int32_t* offsets = col.offsets();
        const char* str_data = reinterpret_cast<const char*>(col.buffer()->data());

        for (size_t i = 0; i < n; ++i) {
            int32_t start = offsets[i];
            int32_t end = offsets[i + 1];
            std::string s(str_data + start, end - start);
            auto it = str_to_code.find(s);
            if (it == str_to_code.end()) {
                size_t code = dict.size();
                dict.push_back(s);
                str_to_code[s] = code;
                codes[i] = code;
            } else {
                codes[i] = it->second;
            }
        }

        int b = compute_bit_width(dict.empty() ? 0 : dict.size() - 1);
        std::vector<uint8_t> payload;
        pack_bits(codes.data(), n, b, payload);

        comp_col->init(CompressionType::Dictionary, DataType::String, n, col.name(), uncompressed_bytes, std::move(payload));
        comp_col->bit_width = b;
        comp_col->dictionary_str = std::move(dict);
        return comp_col;
    }

    // Convert numeric column to 64-bit vector
    std::vector<int64_t> vals(n);
    if (col.type() == DataType::Int64) {
        const int64_t* p = reinterpret_cast<const int64_t*>(col.buffer()->data());
        std::memcpy(vals.data(), p, n * sizeof(int64_t));
    } else if (col.type() == DataType::Int32) {
        const int32_t* p = reinterpret_cast<const int32_t*>(col.buffer()->data());
        for (size_t i = 0; i < n; ++i) vals[i] = p[i];
    } else if (col.type() == DataType::Float64) {
        const double* p = reinterpret_cast<const double*>(col.buffer()->data());
        for (size_t i = 0; i < n; ++i) vals[i] = static_cast<int64_t>(p[i]);
    } else if (col.type() == DataType::Float32) {
        const float* p = reinterpret_cast<const float*>(col.buffer()->data());
        for (size_t i = 0; i < n; ++i) vals[i] = static_cast<int64_t>(p[i]);
    } else if (col.type() == DataType::UInt8) {
        const uint8_t* p = reinterpret_cast<const uint8_t*>(col.buffer()->data());
        for (size_t i = 0; i < n; ++i) vals[i] = p[i];
    }

    // 2. Dictionary Compression for Numerics
    if (type == CompressionType::Dictionary) {
        std::vector<int64_t> dict;
        std::unordered_map<int64_t, size_t> val_to_code;
        std::vector<uint64_t> codes(n);

        for (size_t i = 0; i < n; ++i) {
            int64_t v = vals[i];
            auto it = val_to_code.find(v);
            if (it == val_to_code.end()) {
                size_t code = dict.size();
                dict.push_back(v);
                val_to_code[v] = code;
                codes[i] = code;
            } else {
                codes[i] = it->second;
            }
        }

        int b = compute_bit_width(dict.empty() ? 0 : dict.size() - 1);
        std::vector<uint8_t> payload;
        pack_bits(codes.data(), n, b, payload);

        comp_col->init(CompressionType::Dictionary, col.type(), n, col.name(), uncompressed_bytes, std::move(payload));
        comp_col->bit_width = b;
        comp_col->dictionary_int = std::move(dict);
        return comp_col;
    }

    // 3. Delta-of-Delta Compression
    if (type == CompressionType::DeltaOfDelta && n >= 2) {
        int64_t base = vals[0];
        int64_t d_init = vals[1] - vals[0];
        std::vector<uint64_t> zz_d2(n - 2);

        uint64_t max_zz = 0;
        int64_t prev_d = d_init;
        for (size_t i = 2; i < n; ++i) {
            int64_t cur_d = vals[i] - vals[i - 1];
            int64_t d2 = cur_d - prev_d;
            prev_d = cur_d;
            uint64_t zz = zigzag_encode(d2);
            zz_d2[i - 2] = zz;
            if (zz > max_zz) max_zz = zz;
        }

        int b = compute_bit_width(max_zz);
        std::vector<uint8_t> payload;
        pack_bits(zz_d2.data(), n - 2, b, payload);

        comp_col->init(CompressionType::DeltaOfDelta, col.type(), n, col.name(), uncompressed_bytes, std::move(payload));
        comp_col->base_value = base;
        comp_col->delta_init = d_init;
        comp_col->bit_width = b;
        return comp_col;
    }

    // 4. Patched Frame-Of-Reference (PFOR)
    if (type == CompressionType::PFOR && n > 0) {
        int64_t min_v = vals[0];
        for (int64_t v : vals) {
            if (v < min_v) min_v = v;
        }

        std::vector<uint64_t> deltas(n);
        for (size_t i = 0; i < n; ++i) {
            deltas[i] = static_cast<uint64_t>(vals[i] - min_v);
        }

        // Calculate 90th percentile delta to keep bit-width very small
        std::vector<uint64_t> sorted_deltas = deltas;
        std::sort(sorted_deltas.begin(), sorted_deltas.end());
        size_t p90_idx = static_cast<size_t>(0.90 * n);
        uint64_t p90_val = sorted_deltas[std::min(p90_idx, n - 1)];

        int b = compute_bit_width(p90_val);
        uint64_t max_allowed = (b >= 64) ? ~0ULL : ((1ULL << b) - 1ULL);

        std::vector<uint64_t> packed_deltas(n);
        std::vector<std::pair<uint32_t, int64_t>> exceptions;

        for (size_t i = 0; i < n; ++i) {
            if (deltas[i] > max_allowed) {
                packed_deltas[i] = max_allowed;
                exceptions.emplace_back(static_cast<uint32_t>(i), vals[i]);
            } else {
                packed_deltas[i] = deltas[i];
            }
        }

        std::vector<uint8_t> payload;
        pack_bits(packed_deltas.data(), n, b, payload);

        comp_col->init(CompressionType::PFOR, col.type(), n, col.name(), uncompressed_bytes, std::move(payload));
        comp_col->base_value = min_v;
        comp_col->bit_width = b;
        comp_col->pfor_exceptions = std::move(exceptions);
        return comp_col;
    }

    // 5. Standard Frame-Of-Reference (FOR) & BitPacking
    int64_t min_v = n > 0 ? vals[0] : 0;
    int64_t max_v = n > 0 ? vals[0] : 0;
    for (int64_t v : vals) {
        if (v < min_v) min_v = v;
        if (v > max_v) max_v = v;
    }

    int64_t base = (type == CompressionType::BitPacking) ? 0 : min_v;
    uint64_t max_delta = static_cast<uint64_t>(max_v - base);
    int b = compute_bit_width(max_delta);

    std::vector<uint64_t> deltas(n);
    for (size_t i = 0; i < n; ++i) {
        deltas[i] = static_cast<uint64_t>(vals[i] - base);
    }

    std::vector<uint8_t> payload;
    pack_bits(deltas.data(), n, b, payload);

    CompressionType final_type = (type == CompressionType::BitPacking) ? CompressionType::BitPacking : CompressionType::FOR;
    comp_col->init(final_type, col.type(), n, col.name(), uncompressed_bytes, std::move(payload));
    comp_col->base_value = base;
    comp_col->bit_width = b;
    return comp_col;
}

std::shared_ptr<CompressedTable> DynamicCodecEngine::compress_table(const Table& table, CompressionType type) {
    auto comp_tbl = std::make_shared<CompressedTable>();
    for (size_t i = 0; i < table.num_columns(); ++i) {
        auto col = table.get_column(i);
        comp_tbl->add_column(compress(*col, type));
    }
    return comp_tbl;
}

} // namespace codec
} // namespace openkl
