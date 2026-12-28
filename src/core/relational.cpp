#include "openkl/analytics/relational.hpp"
#include "openkl/analytics/window.hpp"
#include "openkl/core/nulls.hpp"
#include <algorithm>
#include <numeric>
#include <cmath>
#include <cstring>
#include <limits>
#include <unordered_map>
#include <stdexcept>
#include <future>
#include <type_traits>
#include <thread>

namespace openkl {
namespace relational {

namespace {

inline uint64_t hash_combine(uint64_t seed, uint64_t v) {
    return seed ^ (v + 0x9e3779b97f4a7c15ULL + (seed << 6) + (seed >> 2));
}

int compare_row(const Column& col, uint64_t a, uint64_t b) {
    switch (col.type()) {
        case DataType::Float32: {
            float va = col.data<float>()[a];
            float vb = col.data<float>()[b];
            return (va < vb) ? -1 : ((va > vb) ? 1 : 0);
        }
        case DataType::Float64: {
            double va = col.data<double>()[a];
            double vb = col.data<double>()[b];
            return (va < vb) ? -1 : ((va > vb) ? 1 : 0);
        }
        case DataType::Int32: {
            int32_t va = col.data<int32_t>()[a];
            int32_t vb = col.data<int32_t>()[b];
            return (va < vb) ? -1 : ((va > vb) ? 1 : 0);
        }
        case DataType::Int64:
        case DataType::Timestamp: {
            int64_t va = col.data<int64_t>()[a];
            int64_t vb = col.data<int64_t>()[b];
            return (va < vb) ? -1 : ((va > vb) ? 1 : 0);
        }
        case DataType::UInt8:
        case DataType::Bool: {
            uint8_t va = col.data<uint8_t>()[a];
            uint8_t vb = col.data<uint8_t>()[b];
            return (va < vb) ? -1 : ((va > vb) ? 1 : 0);
        }
        case DataType::String:
        case DataType::Categorical: {
            auto sa = col.get_string(a);
            auto sb = col.get_string(b);
            int cmp = sa.compare(sb);
            return (cmp < 0) ? -1 : ((cmp > 0) ? 1 : 0);
        }
        case DataType::Decimal128: {
            __int128_t va = col.data<__int128_t>()[a];
            __int128_t vb = col.data<__int128_t>()[b];
            return (va < vb) ? -1 : ((va > vb) ? 1 : 0);
        }
        case DataType::Vector:
            return 0;
    }
    return 0;
}

// Null placement is independent of sort direction. Do not change compare_row:
// it also serves grouping/equality code with separate missing-key policies.
int compare_sort_rows(const Column& col, uint64_t a, uint64_t b, bool ascending) {
    if (col.has_nulls() || col.type() == DataType::Float32 || col.type() == DataType::Float64) {
        const bool left_null = nulls::is_null(col, a), right_null = nulls::is_null(col, b);
        if (left_null || right_null) return left_null == right_null ? 0 : left_null ? 1 : -1;
    }
    const int result = compare_row(col, a, b);
    return ascending ? result : -result;
}

uint64_t hash_col_val(const Column& col, uint64_t row) {
    if (nulls::is_null(col, row)) return 0xd6e8feb86659fd93ULL;
    switch (col.type()) {
        case DataType::Float32: {
            float v = col.data<float>()[row];
            if (v == 0) v = 0;
            uint32_t u;
            std::memcpy(&u, &v, sizeof(u));
            return std::hash<uint32_t>{}(u);
        }
        case DataType::Float64: {
            double v = col.data<double>()[row];
            if (v == 0) v = 0;
            uint64_t u;
            std::memcpy(&u, &v, sizeof(u));
            return std::hash<uint64_t>{}(u);
        }
        case DataType::Int32:
            return std::hash<int32_t>{}(col.data<int32_t>()[row]);
        case DataType::Int64:
        case DataType::Timestamp:
            return std::hash<int64_t>{}(col.data<int64_t>()[row]);
        case DataType::UInt8:
        case DataType::Bool:
            return std::hash<uint8_t>{}(col.data<uint8_t>()[row]);
        case DataType::String:
        case DataType::Categorical:
            return std::hash<std::string_view>{}(col.get_string(row));
        case DataType::Decimal128: {
            __int128_t val = col.data<__int128_t>()[row];
            uint64_t low = static_cast<uint64_t>(val);
            uint64_t high = static_cast<uint64_t>(val >> 64);
            return std::hash<uint64_t>{}(low) ^ (std::hash<uint64_t>{}(high) << 1);
        }
        case DataType::Vector:
            return 0;
    }
    return 0;
}

struct RowEquality {
    const std::vector<std::shared_ptr<Column>>& cols;
    bool operator()(uint64_t row_a, uint64_t row_b) const {
        for (const auto& col : cols) {
            const bool left_null = nulls::is_null(*col, row_a), right_null = nulls::is_null(*col, row_b);
            if (left_null || right_null) {
                if (left_null != right_null) return false;
                continue;
            }
            if (compare_row(*col, row_a, row_b) != 0) return false;
        }
        return true;
    }
};

struct RowHasher {
    const std::vector<std::shared_ptr<Column>>& cols;
    size_t operator()(uint64_t row) const {
        uint64_t h = 14695981039346656037ULL;
        for (const auto& col : cols) {
            h = hash_combine(h, hash_col_val(*col, row));
        }
        return static_cast<size_t>(h);
    }
};

struct KeyValue {
    bool is_int = false;
    bool is_str = false;
    bool is_null = false;
    int64_t i_val = 0;
    double d_val = 0.0;
    std::string s_val;

    bool operator==(const KeyValue& other) const {
        if (is_null || other.is_null) return is_null == other.is_null;
        if (is_str != other.is_str) return false;
        if (is_str && other.is_str) return s_val == other.s_val;
        if (is_int && other.is_int) return i_val == other.i_val;
        return d_val == other.d_val;
    }
};

struct KeyHasher {
    size_t operator()(const KeyValue& k) const {
        if (k.is_null) return 0xd6e8feb86659fd93ULL;
        if (k.is_str) return std::hash<std::string>{}(k.s_val);
        return k.is_int ? std::hash<int64_t>{}(k.i_val) : std::hash<double>{}(k.d_val);
    }
};

KeyValue extract_key(const Column& col, uint64_t row) {
    KeyValue k;
    if (nulls::is_null(col, row)) { k.is_null = true; return k; }
    switch (col.type()) {
        case DataType::Int32:
            k.is_int = true;
            k.i_val = col.data<int32_t>()[row];
            k.d_val = static_cast<double>(k.i_val);
            break;
        case DataType::Int64:
        case DataType::Timestamp:
            k.is_int = true;
            k.i_val = col.data<int64_t>()[row];
            k.d_val = static_cast<double>(k.i_val);
            break;
        case DataType::UInt8:
        case DataType::Bool:
            k.is_int = true;
            k.i_val = col.data<uint8_t>()[row];
            k.d_val = static_cast<double>(k.i_val);
            break;
        case DataType::Float32:
            k.is_int = false;
            k.d_val = static_cast<double>(col.data<float>()[row]);
            break;
        case DataType::Float64:
            k.is_int = false;
            k.d_val = col.data<double>()[row];
            break;
        case DataType::String:
        case DataType::Categorical:
            k.is_str = true;
            k.s_val = std::string(col.get_string(row));
            break;
        case DataType::Decimal128:
            k.is_int = false;
            k.d_val = static_cast<double>(col.data<__int128_t>()[row]);
            break;
        case DataType::Vector:
            break;
    }
    return k;
}

} // anonymous namespace

// ==============================================================================
// 1. Gather / Take
// ==============================================================================
std::shared_ptr<Column> take(const Column& col, const uint64_t* indices, size_t count) {
    if (count && !indices) throw std::invalid_argument("take requires indices");
    auto out = Column::create(col.type(), count, col.device(), col.name());

    switch (col.type()) {
        case DataType::Float32: {
            const float* src = col.data<float>();
            float* dst = out->data<float>();
            float nan_val = std::numeric_limits<float>::quiet_NaN();
            for (size_t i = 0; i < count; ++i) {
                uint64_t idx = indices[i];
                dst[i] = (idx == INVALID_INDEX || idx >= col.size()) ? nan_val : src[idx];
            }
            break;
        }
        case DataType::Float64: {
            const double* src = col.data<double>();
            double* dst = out->data<double>();
            double nan_val = std::numeric_limits<double>::quiet_NaN();
            for (size_t i = 0; i < count; ++i) {
                uint64_t idx = indices[i];
                dst[i] = (idx == INVALID_INDEX || idx >= col.size()) ? nan_val : src[idx];
            }
            break;
        }
        case DataType::Int32: {
            const int32_t* src = col.data<int32_t>();
            int32_t* dst = out->data<int32_t>();
            for (size_t i = 0; i < count; ++i) {
                uint64_t idx = indices[i];
                dst[i] = (idx == INVALID_INDEX || idx >= col.size()) ? 0 : src[idx];
            }
            break;
        }
        case DataType::Int64:
        case DataType::Timestamp: {
            const int64_t* src = col.data<int64_t>();
            int64_t* dst = out->data<int64_t>();
            for (size_t i = 0; i < count; ++i) {
                uint64_t idx = indices[i];
                dst[i] = (idx == INVALID_INDEX || idx >= col.size()) ? 0 : src[idx];
            }
            break;
        }
        case DataType::UInt8:
        case DataType::Bool: {
            const uint8_t* src = col.data<uint8_t>();
            uint8_t* dst = out->data<uint8_t>();
            for (size_t i = 0; i < count; ++i) {
                uint64_t idx = indices[i];
                dst[i] = (idx == INVALID_INDEX || idx >= col.size()) ? 0 : src[idx];
            }
            break;
        }
        case DataType::String: {
            std::vector<std::string> gathered;
            gathered.reserve(count);
            for (size_t i = 0; i < count; ++i) {
                uint64_t idx = indices[i];
                if (idx == INVALID_INDEX || idx >= col.size()) {
                    gathered.emplace_back("");
                } else {
                    gathered.emplace_back(col.get_string(idx));
                }
            }
            out = Column::from_strings(gathered, col.device(), col.name());
            break;
        }
        case DataType::Categorical: {
            // Gather codes directly; rebuilding a dictionary from observed
            // values would lose unused categories and their ordering.
            const int32_t* src = col.data<int32_t>();
            int32_t* dst = out->data<int32_t>();
            out->set_categories(col.categories());
            out->set_ordered(col.is_ordered());
            for (size_t i = 0; i < count; ++i) {
                uint64_t idx = indices[i];
                dst[i] = (idx == INVALID_INDEX || idx >= col.size()) ? 0 : src[idx];
            }
            break;
        }
        case DataType::Decimal128: {
            const __int128_t* src = col.data<__int128_t>();
            __int128_t* dst = out->data<__int128_t>();
            out->set_decimal_metadata(col.decimal_precision(), col.decimal_scale());
            for (size_t i = 0; i < count; ++i) {
                uint64_t idx = indices[i];
                dst[i] = (idx == INVALID_INDEX || idx >= col.size()) ? 0 : src[idx];
            }
            break;
        }
        case DataType::Vector: {
            size_t dim = col.dimension();
            size_t total_elements = count * dim;
            auto buf = Buffer::create(total_elements * sizeof(float), col.device());
            auto out_vec = std::make_shared<Column>(DataType::Vector, count, std::move(buf), nullptr, col.name());
            out_vec->set_dimension(dim);
            float* dst = out_vec->data<float>();
            const float* src = col.data<float>();
            for (size_t i = 0; i < count; ++i) {
                uint64_t idx = indices[i];
                if (idx == INVALID_INDEX || idx >= col.size()) {
                    std::memset(dst + i * dim, 0, dim * sizeof(float));
                } else {
                    std::memcpy(dst + i * dim, src + idx * dim, dim * sizeof(float));
                }
            }
            out = std::move(out_vec);
            break;
        }
        case DataType::Int8:
        case DataType::Int16:
        case DataType::UInt16:
        case DataType::UInt32:
        case DataType::UInt64:
        case DataType::Float16:
        case DataType::BFloat16:
        case DataType::FP8_E4M3:
        case DataType::FP8_E5M2:
        case DataType::Int4:
        case DataType::Int1_58: {
            const size_t width = data_type_size(col.type());
            const uint8_t* src = col.data<uint8_t>();
            uint8_t* dst = out->data<uint8_t>();
            for (size_t i = 0; i < count; ++i) {
                const uint64_t idx = indices[i];
                if (idx == INVALID_INDEX || idx >= col.size())
                    std::memset(dst + i * width, 0, width);
                else
                    std::memcpy(dst + i * width, src + idx * width, width);
            }
            break;
        }
    }

    bool needs_bitmap = col.has_nulls();
    for (size_t i = 0; i < count && !needs_bitmap; ++i)
        needs_bitmap = indices[i] == INVALID_INDEX || indices[i] >= col.size();
    if (needs_bitmap && count) {
        auto bitmap = nulls::create_null_bitmap(count, true, col.device());
        const uint8_t* source = col.null_bitmap() ? col.null_bitmap()->as<uint8_t>() : nullptr;
        for (size_t i = 0; i < count; ++i) {
            const uint64_t idx = indices[i];
            const bool valid = idx != INVALID_INDEX && idx < col.size()
                && (!source || nulls::get_null_bit(source, idx));
            nulls::set_null_bit(bitmap->as<uint8_t>(), i, valid);
        }
        out->set_null_bitmap(std::move(bitmap));
    }
    return out;
}

std::shared_ptr<Table> take(const Table& table, const uint64_t* indices, size_t count) {
    std::vector<std::shared_ptr<Column>> out_cols;
    out_cols.reserve(table.num_columns());
    for (size_t c = 0; c < table.num_columns(); ++c) {
        out_cols.push_back(take(*table.get_column(c), indices, count));
    }
    return std::make_shared<Table>(out_cols);
}

// ==============================================================================
// 2. Sorting & Permutations
// ==============================================================================
namespace {

// Stable LSD radix argsort for fixed-width keys.
//
// Each key column is mapped to an order-preserving unsigned 64-bit key, then
// sorted with 8-bit digits from the least significant column to the most
// significant one. Every pass is stable, so ties keep their original row order,
// the same as std::stable_sort. Digit passes where every key shares the same
// byte are skipped, so narrow types and small value ranges cost fewer passes.
// NaN sorts last in both directions and -0.0 compares equal to 0.0.

bool radix_sortable(DataType t) {
    switch (t) {
        case DataType::Float32: case DataType::Float64:
        case DataType::Int32: case DataType::Int64: case DataType::Timestamp:
        case DataType::UInt8: case DataType::Bool:
            return true;
        default:
            return false;
    }
}

constexpr uint64_t kSignBit = 0x8000000000000000ULL;

inline uint64_t order_key_i64(int64_t v) { return static_cast<uint64_t>(v) ^ kSignBit; }

inline uint64_t order_key_f64(double v) {
    if (v == 0.0) v = 0.0;  // fold -0.0 into 0.0
    uint64_t u;
    std::memcpy(&u, &v, sizeof(u));
    return (u & kSignBit) ? ~u : (u | kSignBit);
}

// Fill keys[i] with the order key of row perm[i] (or row i when perm is null).
template <typename T, typename F>
void fill_keys(const T* data, const uint64_t* perm, size_t n, bool ascending,
               bool is_float, F to_key, uint64_t* keys) {
    for (size_t i = 0; i < n; ++i) {
        const T v = data[perm ? perm[i] : i];
        if (is_float && std::isnan(static_cast<double>(v))) {
            keys[i] = ~0ULL;  // NaN last regardless of direction
            continue;
        }
        uint64_t k = to_key(v);
        if (!ascending) k = ~k;
        // Keep ~0 reserved for NaN so a real value never ties with it.
        if (is_float && k == ~0ULL) k = ~0ULL - 1;
        keys[i] = k;
    }
}

void column_keys(const Column& col, const uint64_t* perm, size_t n, bool ascending, uint64_t* keys) {
    switch (col.type()) {
        case DataType::Float64:
            fill_keys(col.data<double>(), perm, n, ascending, true,
                      [](double v) { return order_key_f64(v); }, keys);
            break;
        case DataType::Float32:
            fill_keys(col.data<float>(), perm, n, ascending, true,
                      [](float v) { return order_key_f64(static_cast<double>(v)); }, keys);
            break;
        case DataType::Int64:
        case DataType::Timestamp:
            fill_keys(col.data<int64_t>(), perm, n, ascending, false,
                      [](int64_t v) { return order_key_i64(v); }, keys);
            break;
        case DataType::Int32:
            fill_keys(col.data<int32_t>(), perm, n, ascending, false,
                      [](int32_t v) { return order_key_i64(v); }, keys);
            break;
        case DataType::UInt8:
        case DataType::Bool:
            fill_keys(col.data<uint8_t>(), perm, n, ascending, false,
                      [](uint8_t v) { return static_cast<uint64_t>(v); }, keys);
            break;
        default:
            throw std::logic_error("column_keys: unsupported type");
    }
    if (col.has_nulls()) {
        // Give every null the same key, preserving secondary-key ordering.
        // A separate stable validity partition avoids colliding with an int64 extremum.
        for (size_t i = 0; i < n; ++i)
            if (nulls::is_null(col, perm ? perm[i] : i)) keys[i] = 0;
    }
}

// Stable radix sort of (keys, perm) pairs in place, using scratch buffers.
void radix_sort_pairs(std::vector<uint64_t>& keys, std::vector<uint64_t>& perm,
                      std::vector<uint64_t>& keys_tmp, std::vector<uint64_t>& perm_tmp) {
    const size_t n = keys.size();
    constexpr int kBits = 8;
    constexpr size_t kBuckets = 1u << kBits;
    constexpr int kPasses = 64 / kBits;

    // One read of the keys builds every pass's histogram.
    std::vector<size_t> hist(kPasses * kBuckets, 0);
    for (size_t i = 0; i < n; ++i) {
        const uint64_t k = keys[i];
        for (int p = 0; p < kPasses; ++p) {
            ++hist[p * kBuckets + ((k >> (p * kBits)) & (kBuckets - 1))];
        }
    }

    for (int p = 0; p < kPasses; ++p) {
        size_t* h = &hist[p * kBuckets];
        // Every key has the same digit: this pass would not move anything.
        bool trivial = false;
        for (size_t b = 0; b < kBuckets; ++b) {
            if (h[b] == n) { trivial = true; break; }
            if (h[b] != 0) break;
        }
        if (trivial) continue;

        size_t offset = 0;
        for (size_t b = 0; b < kBuckets; ++b) {
            const size_t c = h[b];
            h[b] = offset;
            offset += c;
        }
        const int shift = p * kBits;
        for (size_t i = 0; i < n; ++i) {
            const uint64_t k = keys[i];
            const size_t dst = h[(k >> shift) & (kBuckets - 1)]++;
            keys_tmp[dst] = k;
            perm_tmp[dst] = perm[i];
        }
        keys.swap(keys_tmp);
        perm.swap(perm_tmp);
    }
}

constexpr size_t kRadixMinRows = 2048;

// Returns false when the radix path does not apply; indices is untouched then.
bool radix_argsort(const std::vector<const Column*>& cols, const std::vector<bool>& ascending,
                   size_t n, std::vector<uint64_t>& indices) {
    if (n < kRadixMinRows) return false;
    for (const Column* c : cols) {
        if (!radix_sortable(c->type())) return false;
    }

    std::vector<uint64_t> perm(n), keys(n), keys_tmp(n), perm_tmp(n);
    std::iota(perm.begin(), perm.end(), 0);

    // Least significant key column first; each later pass is stable.
    for (size_t ci = cols.size(); ci-- > 0;) {
        column_keys(*cols[ci], ci + 1 == cols.size() ? nullptr : perm.data(), n,
                    ascending[ci], keys.data());
        radix_sort_pairs(keys, perm, keys_tmp, perm_tmp);
        if (cols[ci]->has_nulls()) {
            std::stable_partition(perm.begin(), perm.end(), [&](uint64_t row) {
                return !nulls::is_null(*cols[ci], row);
            });
        }
    }
    indices = std::move(perm);
    return true;
}

}  // namespace

std::vector<uint64_t> argsort(const Column& col, bool ascending) {
    size_t n = col.size();
    std::vector<uint64_t> indices;
    if (radix_argsort({&col}, {ascending}, n, indices)) {
        return indices;
    }
    indices.resize(n);
    std::iota(indices.begin(), indices.end(), 0);

    std::stable_sort(indices.begin(), indices.end(), [&](uint64_t a, uint64_t b) {
        return compare_sort_rows(col, a, b, ascending) < 0;
    });

    return indices;
}

std::vector<uint64_t> argsort(const Table& table,
                              const std::vector<std::string>& by_columns,
                              const std::vector<bool>& ascending) {
    if (by_columns.empty()) {
        throw std::invalid_argument("argsort requires at least one column to sort by");
    }
    if (ascending.size() != by_columns.size()) {
        throw std::invalid_argument("ascending list size must match by_columns size");
    }

    std::vector<std::shared_ptr<Column>> cols;
    cols.reserve(by_columns.size());
    for (const auto& name : by_columns) {
        cols.push_back(table.get_column(name));
    }

    size_t n = table.num_rows();
    std::vector<uint64_t> indices;
    {
        std::vector<const Column*> raw;
        raw.reserve(cols.size());
        for (const auto& c : cols) raw.push_back(c.get());
        if (radix_argsort(raw, ascending, n, indices)) {
            return indices;
        }
    }
    indices.resize(n);
    std::iota(indices.begin(), indices.end(), 0);

    std::stable_sort(indices.begin(), indices.end(), [&](uint64_t a, uint64_t b) {
        for (size_t i = 0; i < cols.size(); ++i) {
            const int cmp = compare_sort_rows(*cols[i], a, b, ascending[i]);
            if (cmp != 0) return cmp < 0;
        }
        return false;
    });

    return indices;
}

std::shared_ptr<Column> sort(const Column& col, bool ascending) {
    std::vector<uint64_t> perm = argsort(col, ascending);
    return take(col, perm.data(), perm.size());
}

std::shared_ptr<Table> sort(const Table& table,
                            const std::vector<std::string>& by_columns,
                            const std::vector<bool>& ascending) {
    std::vector<uint64_t> perm = argsort(table, by_columns, ascending);
    return take(table, perm.data(), perm.size());
}

// ==============================================================================
// 3. GroupBy & Multi-Column Aggregations
// ==============================================================================
GroupBy::GroupBy(std::shared_ptr<Table> table, std::vector<std::string> by_columns)
    : table_(std::move(table)), by_columns_(std::move(by_columns)) {
    if (!table_) {
        throw std::invalid_argument("Table cannot be null in GroupBy");
    }
    if (by_columns_.empty()) {
        throw std::invalid_argument("GroupBy requires at least one grouping column");
    }
    compute_groups();
}

template<typename KeyType>
static void compute_groups_flat_single(
    size_t n,
    const KeyType* keys,
    std::vector<uint64_t>& group_ids,
    size_t& num_groups,
    std::vector<uint64_t>& first_row_of_group,
    std::vector<uint64_t>& group_sizes)
{
    group_ids.resize(n);

    // Dense integer keys: a flat lookup array replaces the hash table. Group
    // ids are still assigned in first-appearance order, as below.
    if constexpr (std::is_integral_v<KeyType>) {
        if (n > 0) {
            KeyType lo = keys[0], hi = keys[0];
            for (size_t r = 1; r < n; ++r) {
                lo = std::min(lo, keys[r]);
                hi = std::max(hi, keys[r]);
            }
            const uint64_t span = static_cast<uint64_t>(hi) - static_cast<uint64_t>(lo);
            if (span < std::max<uint64_t>(n, 1024) && span < (1ULL << 26)) {
                std::vector<uint32_t> slot(span + 1, UINT32_MAX);
                for (uint64_t r = 0; r < n; ++r) {
                    uint32_t& s = slot[static_cast<uint64_t>(keys[r]) - static_cast<uint64_t>(lo)];
                    if (s == UINT32_MAX) {
                        s = static_cast<uint32_t>(num_groups++);
                        first_row_of_group.push_back(r);
                        group_sizes.push_back(0);
                    }
                    group_sizes[s]++;
                    group_ids[r] = s;
                }
                return;
            }
        }
    }

    size_t cap = 64;
    size_t mask = cap - 1;
    struct Entry {
        KeyType key;
        uint64_t gid;
        bool occupied;
    };
    std::vector<Entry> table(cap, {KeyType{}, 0, false});
    size_t count = 0;

    auto hash_k = [](KeyType k) -> uint64_t {
        if constexpr (std::is_floating_point_v<KeyType>) {
            if (std::isnan(k)) return 0xd6e8feb86659fd93ULL;
            if (k == 0) k = 0;
        }
        uint64_t x = 0;
        if constexpr (sizeof(KeyType) <= 8) {
            std::memcpy(&x, &k, sizeof(KeyType));
        }
        x ^= x >> 30;
        x *= 0xbf58476d1ce4e5b9ULL;
        x ^= x >> 27;
        x *= 0x94d049bb133111ebULL;
        x ^= x >> 31;
        return x;
    };

    for (uint64_t r = 0; r < n; ++r) {
        KeyType k = keys[r];
        size_t idx = hash_k(k) & mask;
        while (true) {
            if (!table[idx].occupied) {
                if (count * 2 >= cap) {
                    size_t new_cap = cap * 2;
                    size_t new_mask = new_cap - 1;
                    std::vector<Entry> new_table(new_cap, {KeyType{}, 0, false});
                    for (size_t j = 0; j < cap; ++j) {
                        if (table[j].occupied) {
                            size_t nidx = hash_k(table[j].key) & new_mask;
                            while (new_table[nidx].occupied) nidx = (nidx + 1) & new_mask;
                            new_table[nidx] = table[j];
                        }
                    }
                    table = std::move(new_table);
                    cap = new_cap;
                    mask = new_mask;
                    idx = hash_k(k) & mask;
                    continue;
                }
                uint64_t new_id = num_groups++;
                table[idx] = {k, new_id, true};
                count++;
                first_row_of_group.push_back(r);
                group_sizes.push_back(1);
                group_ids[r] = new_id;
                break;
            }
            bool same = table[idx].key == k;
            if constexpr (std::is_floating_point_v<KeyType>)
                same = same || (std::isnan(table[idx].key) && std::isnan(k));
            if (same) {
                uint64_t id = table[idx].gid;
                group_sizes[id]++;
                group_ids[r] = id;
                break;
            }
            idx = (idx + 1) & mask;
        }
    }
}

template<typename T>
static void accumulate_typed(const T* src, const uint64_t* gids, size_t n, AggType op, double* acc) {
    if (op == AggType::Sum || op == AggType::Mean) {
        for (size_t i = 0; i < n; ++i) {
            acc[gids[i]] += static_cast<double>(src[i]);
        }
    } else if (op == AggType::Min) {
        for (size_t i = 0; i < n; ++i) {
            double v = static_cast<double>(src[i]);
            if (v < acc[gids[i]]) acc[gids[i]] = v;
        }
    } else if (op == AggType::Max) {
        for (size_t i = 0; i < n; ++i) {
            double v = static_cast<double>(src[i]);
            if (v > acc[gids[i]]) acc[gids[i]] = v;
        }
    }
}

template<typename T>
static void accumulate_typed_parallel(const T* src, const uint64_t* gids, size_t n, size_t num_groups, AggType op, double* acc) {
    if (n < 200000 || num_groups > 10000) {
        accumulate_typed(src, gids, n, op, acc);
        return;
    }

    size_t num_threads = 4;
    size_t chunk_size = (n + num_threads - 1) / num_threads;
    std::vector<std::vector<double>> local_accs(num_threads, std::vector<double>(num_groups, 0.0));
    if (op == AggType::Min) {
        for (auto& la : local_accs) std::fill(la.begin(), la.end(), std::numeric_limits<double>::infinity());
    } else if (op == AggType::Max) {
        for (auto& la : local_accs) std::fill(la.begin(), la.end(), -std::numeric_limits<double>::infinity());
    }

    std::vector<std::future<void>> futures;
    futures.reserve(num_threads);

    for (size_t t = 0; t < num_threads; ++t) {
        size_t start = t * chunk_size;
        size_t end = std::min(start + chunk_size, n);
        if (start >= end) continue;

        futures.push_back(std::async(std::launch::async, [&, t, start, end]() {
            double* la = local_accs[t].data();
            if (op == AggType::Sum || op == AggType::Mean) {
                for (size_t i = start; i < end; ++i) {
                    la[gids[i]] += static_cast<double>(src[i]);
                }
            } else if (op == AggType::Min) {
                for (size_t i = start; i < end; ++i) {
                    double v = static_cast<double>(src[i]);
                    if (v < la[gids[i]]) la[gids[i]] = v;
                }
            } else if (op == AggType::Max) {
                for (size_t i = start; i < end; ++i) {
                    double v = static_cast<double>(src[i]);
                    if (v > la[gids[i]]) la[gids[i]] = v;
                }
            }
        }));
    }

    for (auto& f : futures) f.get();

    for (size_t t = 0; t < num_threads; ++t) {
        if (op == AggType::Sum || op == AggType::Mean) {
            for (size_t g = 0; g < num_groups; ++g) acc[g] += local_accs[t][g];
        } else if (op == AggType::Min) {
            for (size_t g = 0; g < num_groups; ++g) acc[g] = std::min(acc[g], local_accs[t][g]);
        } else if (op == AggType::Max) {
            for (size_t g = 0; g < num_groups; ++g) acc[g] = std::max(acc[g], local_accs[t][g]);
        }
    }
}

// Single string key: open addressing that stores each slot's hash, so probes
// compare hashes before bytes and resizing never rehashes strings. Group ids
// follow first appearance, like the general path.
static void compute_groups_string_single(
    size_t n,
    const Column& col,
    std::vector<uint64_t>& group_ids,
    size_t& num_groups,
    std::vector<uint64_t>& first_row_of_group,
    std::vector<uint64_t>& group_sizes)
{
    struct Slot { uint64_t hash; uint64_t gid; std::string_view key; bool used; };
    size_t cap = 64;
    std::vector<Slot> table(cap, Slot{0, 0, {}, false});
    size_t mask = cap - 1;
    for (uint64_t r = 0; r < n; ++r) {
        const std::string_view key = col.get_string(r);
        const uint64_t h = std::hash<std::string_view>{}(key);
        size_t idx = (h ^ (h >> 29)) & mask;
        while (table[idx].used && !(table[idx].hash == h && table[idx].key == key)) {
            idx = (idx + 1) & mask;
        }
        if (table[idx].used) {
            const uint64_t id = table[idx].gid;
            group_sizes[id]++;
            group_ids[r] = id;
            continue;
        }
        const uint64_t id = num_groups++;
        table[idx] = Slot{h, id, key, true};
        first_row_of_group.push_back(r);
        group_sizes.push_back(1);
        group_ids[r] = id;
        if (num_groups * 2 > cap) {
            std::vector<Slot> bigger(cap * 2, Slot{0, 0, {}, false});
            const size_t bigger_mask = cap * 2 - 1;
            for (const Slot& s : table) {
                if (!s.used) continue;
                size_t j = (s.hash ^ (s.hash >> 29)) & bigger_mask;
                while (bigger[j].used) j = (j + 1) & bigger_mask;
                bigger[j] = s;
            }
            table.swap(bigger);
            cap *= 2;
            mask = bigger_mask;
        }
    }
}

void GroupBy::compute_groups() {
    size_t n = table_->num_rows();
    if (n == 0) {
        num_groups_ = 0;
        unique_keys_ = table_->select(by_columns_);
        return;
    }

    group_ids_.resize(n);

    // Fast path: Single column grouping using flat open-addressing table
    if (by_columns_.size() == 1 && !table_->get_column(by_columns_[0])->has_nulls()) {
        auto col = table_->get_column(by_columns_[0]);
        switch (col->type()) {
            case DataType::Int64:
            case DataType::Timestamp:
                compute_groups_flat_single(n, col->data<int64_t>(), group_ids_, num_groups_, first_row_of_group_, group_sizes_);
                unique_keys_ = take(*table_->select(by_columns_), first_row_of_group_.data(), num_groups_);
                return;
            case DataType::Int32:
                compute_groups_flat_single(n, col->data<int32_t>(), group_ids_, num_groups_, first_row_of_group_, group_sizes_);
                unique_keys_ = take(*table_->select(by_columns_), first_row_of_group_.data(), num_groups_);
                return;
            case DataType::UInt8:
            case DataType::Bool:
                compute_groups_flat_single(n, col->data<uint8_t>(), group_ids_, num_groups_, first_row_of_group_, group_sizes_);
                unique_keys_ = take(*table_->select(by_columns_), first_row_of_group_.data(), num_groups_);
                return;
            case DataType::Float64:
                compute_groups_flat_single(n, col->data<double>(), group_ids_, num_groups_, first_row_of_group_, group_sizes_);
                unique_keys_ = take(*table_->select(by_columns_), first_row_of_group_.data(), num_groups_);
                return;
            case DataType::Float32:
                compute_groups_flat_single(n, col->data<float>(), group_ids_, num_groups_, first_row_of_group_, group_sizes_);
                unique_keys_ = take(*table_->select(by_columns_), first_row_of_group_.data(), num_groups_);
                return;
            case DataType::String:
                compute_groups_string_single(n, *col, group_ids_, num_groups_, first_row_of_group_, group_sizes_);
                unique_keys_ = take(*table_->select(by_columns_), first_row_of_group_.data(), num_groups_);
                return;
            default:
                break;
        }
    }

    // General multi-column flat open-addressing table
    std::vector<std::shared_ptr<Column>> key_cols;
    key_cols.reserve(by_columns_.size());
    for (const auto& name : by_columns_) {
        key_cols.push_back(table_->get_column(name));
    }

    RowHasher hasher{key_cols};
    RowEquality eq{key_cols};

    size_t cap = 64;
    while (cap < 64) cap <<= 1;
    size_t mask = cap - 1;
    struct RowSlot {
        uint64_t row;
        uint64_t gid;
        bool occupied;
    };
    std::vector<RowSlot> table(cap, {0, 0, false});
    size_t count = 0;

    for (uint64_t row = 0; row < n; ++row) {
        size_t idx = hasher(row) & mask;
        while (true) {
            if (!table[idx].occupied) {
                if (count * 2 >= cap) {
                    size_t new_cap = cap * 2;
                    size_t new_mask = new_cap - 1;
                    std::vector<RowSlot> new_table(new_cap, {0, 0, false});
                    for (size_t j = 0; j < cap; ++j) {
                        if (table[j].occupied) {
                            size_t nidx = hasher(table[j].row) & new_mask;
                            while (new_table[nidx].occupied) nidx = (nidx + 1) & new_mask;
                            new_table[nidx] = table[j];
                        }
                    }
                    table = std::move(new_table);
                    cap = new_cap;
                    mask = new_mask;
                    idx = hasher(row) & mask;
                    continue;
                }
                uint64_t new_id = num_groups_++;
                table[idx] = {row, new_id, true};
                count++;
                first_row_of_group_.push_back(row);
                group_sizes_.push_back(1);
                group_ids_[row] = new_id;
                break;
            }
            if (eq(table[idx].row, row)) {
                uint64_t id = table[idx].gid;
                group_sizes_[id]++;
                group_ids_[row] = id;
                break;
            }
            idx = (idx + 1) & mask;
        }
    }

    auto key_subtable = table_->select(by_columns_);
    unique_keys_ = take(*key_subtable, first_row_of_group_.data(), num_groups_);
}

std::shared_ptr<Table> GroupBy::agg(const std::vector<std::pair<std::string, AggType>>& aggs) const {
    std::vector<std::shared_ptr<Column>> result_cols;
    // Add unique key columns first
    for (size_t c = 0; c < unique_keys_->num_columns(); ++c) {
        result_cols.push_back(unique_keys_->get_column(c));
    }

    size_t n = table_->num_rows();

    for (const auto& [col_name, agg_op] : aggs) {
        auto col = table_->get_column(col_name);
        std::string out_name = col_name;

        // Missing values (unset validity bits or NaN) are skipped, as in pandas:
        // sum of an all-missing group is 0; mean/min/max/var/std are NaN; count
        // counts present values only. Columns without missing values keep the
        // fast paths below unchanged.
        const bool numeric_type = col->type() == DataType::Float64 || col->type() == DataType::Float32 ||
                                  col->type() == DataType::Int64 || col->type() == DataType::Timestamp ||
                                  col->type() == DataType::Int32 || col->type() == DataType::UInt8 ||
                                  col->type() == DataType::Bool;
        const bool integer_type = col->type() == DataType::Int64 || col->type() == DataType::Int32 ||
                                  col->type() == DataType::UInt8 || col->type() == DataType::Bool;
        if (integer_type && (agg_op == AggType::Sum || agg_op == AggType::Min || agg_op == AggType::Max)) {
            std::vector<__int128> acc(num_groups_, 0);
            std::vector<bool> present(num_groups_, false);
            for (size_t row = 0; row < n; ++row) {
                if (nulls::is_null(*col, row)) continue;
                const int64_t value = col->type() == DataType::Int64 ? col->data<int64_t>()[row] :
                                      col->type() == DataType::Int32 ? col->data<int32_t>()[row] : col->data<uint8_t>()[row];
                const auto group = group_ids_[row];
                if (agg_op == AggType::Sum) acc[group] += value;
                else if (!present[group]) acc[group] = value;
                else if (agg_op == AggType::Min) acc[group] = std::min(acc[group], static_cast<__int128>(value));
                else acc[group] = std::max(acc[group], static_cast<__int128>(value));
                present[group] = true;
            }
            const std::string suffix = agg_op == AggType::Sum ? "_sum" : agg_op == AggType::Min ? "_min" : "_max";
            auto output = Column::create(DataType::Int64, num_groups_, DeviceType::CPU, out_name + suffix);
            auto bitmap = nulls::create_null_bitmap(num_groups_, true, DeviceType::CPU);
            bool missing = false;
            for (size_t group = 0; group < num_groups_; ++group) {
                if (acc[group] > std::numeric_limits<int64_t>::max() || acc[group] < std::numeric_limits<int64_t>::min())
                    throw std::overflow_error("Integer grouped aggregate exceeds int64 range");
                output->data<int64_t>()[group] = static_cast<int64_t>(acc[group]);
                if (agg_op != AggType::Sum && !present[group]) {
                    nulls::set_null_bit(bitmap->as<uint8_t>(), group, false);
                    missing = true;
                }
            }
            if (missing) output->set_null_bitmap(std::move(bitmap));
            result_cols.push_back(output);
            continue;
        }
        if (nulls::null_count(*col) > 0 && (numeric_type || agg_op == AggType::Count)) {
            const uint8_t* bm = col->null_bitmap() ? col->null_bitmap()->as<uint8_t>() : nullptr;
            auto value_at = [&](size_t i, double& out) -> bool {
                if (bm && !nulls::get_null_bit(bm, i)) return false;
                switch (col->type()) {
                    case DataType::Float64: out = col->data<double>()[i]; return !std::isnan(out);
                    case DataType::Float32: out = col->data<float>()[i]; return !std::isnan(out);
                    case DataType::Int64:
                    case DataType::Timestamp: out = static_cast<double>(col->data<int64_t>()[i]); return true;
                    case DataType::Int32: out = col->data<int32_t>()[i]; return true;
                    case DataType::UInt8:
                    case DataType::Bool: out = col->data<uint8_t>()[i]; return true;
                    default: out = 0.0; return true;  // non-numeric: presence only (count)
                }
            };
            const uint64_t* gids = group_ids_.data();
            const double nan = std::numeric_limits<double>::quiet_NaN();
            std::vector<double> acc(num_groups_, 0.0);
            std::vector<int64_t> valid(num_groups_, 0);
            if (agg_op == AggType::Min) std::fill(acc.begin(), acc.end(), std::numeric_limits<double>::infinity());
            if (agg_op == AggType::Max) std::fill(acc.begin(), acc.end(), -std::numeric_limits<double>::infinity());
            for (size_t i = 0; i < n; ++i) {
                double v;
                if (!value_at(i, v)) continue;
                const uint64_t g = gids[i];
                ++valid[g];
                if (agg_op == AggType::Min) acc[g] = std::min(acc[g], v);
                else if (agg_op == AggType::Max) acc[g] = std::max(acc[g], v);
                else acc[g] += v;
            }
            if (agg_op == AggType::Count) {
                auto out_col = Column::create(DataType::Int64, num_groups_, DeviceType::CPU, out_name + "_count");
                std::memcpy(out_col->data<int64_t>(), valid.data(), num_groups_ * sizeof(int64_t));
                result_cols.push_back(out_col);
                continue;
            }
            if (agg_op == AggType::Var || agg_op == AggType::Std) {
                std::vector<double> means(num_groups_, 0.0);
                for (size_t g = 0; g < num_groups_; ++g) means[g] = valid[g] ? acc[g] / valid[g] : 0.0;
                std::fill(acc.begin(), acc.end(), 0.0);
                for (size_t i = 0; i < n; ++i) {
                    double v;
                    if (!value_at(i, v)) continue;
                    const double d = v - means[gids[i]];
                    acc[gids[i]] += d * d;
                }
                for (size_t g = 0; g < num_groups_; ++g) {
                    // Same convention as the fast path for a single value (0.0); NaN when nothing is present.
                    acc[g] = valid[g] == 0 ? nan : (valid[g] > 1 ? acc[g] / static_cast<double>(valid[g] - 1) : 0.0);
                    if (agg_op == AggType::Std && !std::isnan(acc[g])) acc[g] = std::sqrt(acc[g]);
                }
            } else if (agg_op != AggType::Sum) {  // Mean, Min, Max
                for (size_t g = 0; g < num_groups_; ++g) {
                    if (valid[g] == 0) acc[g] = nan;
                    else if (agg_op == AggType::Mean) acc[g] /= static_cast<double>(valid[g]);
                }
            }
            std::string suffix;
            switch (agg_op) {
                case AggType::Sum:  suffix = "_sum"; break;
                case AggType::Mean: suffix = "_mean"; break;
                case AggType::Min:  suffix = "_min"; break;
                case AggType::Max:  suffix = "_max"; break;
                case AggType::Var:  suffix = "_var"; break;
                case AggType::Std:  suffix = "_std"; break;
                default: break;
            }
            auto out_col = Column::create(DataType::Float64, num_groups_, DeviceType::CPU, out_name + suffix);
            std::memcpy(out_col->data<double>(), acc.data(), num_groups_ * sizeof(double));
            result_cols.push_back(out_col);
            continue;
        }

        if (agg_op == AggType::Count) {
            auto out_col = Column::create(DataType::Int64, num_groups_, DeviceType::CPU, out_name + "_count");
            int64_t* dst = out_col->data<int64_t>();
            for (size_t g = 0; g < num_groups_; ++g) {
                dst[g] = static_cast<int64_t>(group_sizes_[g]);
            }
            result_cols.push_back(out_col);
            continue;
        }

        // Generic double accumulator for numeric operations
        std::vector<double> acc(num_groups_, 0.0);

        if (agg_op == AggType::Min) {
            std::fill(acc.begin(), acc.end(), std::numeric_limits<double>::infinity());
        } else if (agg_op == AggType::Max) {
            std::fill(acc.begin(), acc.end(), -std::numeric_limits<double>::infinity());
        }

        const uint64_t* gids = group_ids_.data();

        // Pass 1: Typed Accumulation without per-row dynamic dispatch
        switch (col->type()) {
            case DataType::Float64:
                accumulate_typed_parallel(col->data<double>(), gids, n, num_groups_, agg_op, acc.data());
                break;
            case DataType::Float32:
                accumulate_typed_parallel(col->data<float>(), gids, n, num_groups_, agg_op, acc.data());
                break;
            case DataType::Int64:
            case DataType::Timestamp:
                accumulate_typed_parallel(col->data<int64_t>(), gids, n, num_groups_, agg_op, acc.data());
                break;
            case DataType::Int32:
                accumulate_typed_parallel(col->data<int32_t>(), gids, n, num_groups_, agg_op, acc.data());
                break;
            case DataType::UInt8:
            case DataType::Bool:
                accumulate_typed_parallel(col->data<uint8_t>(), gids, n, num_groups_, agg_op, acc.data());
                break;
            default:
                break;
        }

        // Finalize Means / Reductions
        if (agg_op == AggType::Mean) {
            for (size_t g = 0; g < num_groups_; ++g) {
                if (group_sizes_[g] > 0) {
                    acc[g] /= static_cast<double>(group_sizes_[g]);
                }
            }
        } else if (agg_op == AggType::Var || agg_op == AggType::Std) {
            // Compute mean first
            std::vector<double> means(num_groups_, 0.0);
            for (size_t i = 0; i < n; ++i) {
                uint64_t g = gids[i];
                double val = 0.0;
                switch (col->type()) {
                    case DataType::Float32: val = col->data<float>()[i]; break;
                    case DataType::Float64: val = col->data<double>()[i]; break;
                    case DataType::Int32:   val = col->data<int32_t>()[i]; break;
                    case DataType::Int64:   val = col->data<int64_t>()[i]; break;
                    case DataType::UInt8:
                    case DataType::Bool:    val = col->data<uint8_t>()[i]; break;
                    default: break;
                }
                means[g] += val;
            }
            for (size_t g = 0; g < num_groups_; ++g) {
                if (group_sizes_[g] > 0) means[g] /= group_sizes_[g];
            }

            // Second pass: squared diffs
            std::fill(acc.begin(), acc.end(), 0.0);
            for (size_t i = 0; i < n; ++i) {
                uint64_t g = gids[i];
                double val = 0.0;
                switch (col->type()) {
                    case DataType::Float32: val = col->data<float>()[i]; break;
                    case DataType::Float64: val = col->data<double>()[i]; break;
                    case DataType::Int32:   val = col->data<int32_t>()[i]; break;
                    case DataType::Int64:   val = col->data<int64_t>()[i]; break;
                    case DataType::UInt8:
                    case DataType::Bool:    val = col->data<uint8_t>()[i]; break;
                    default: break;
                }
                double diff = val - means[g];
                acc[g] += diff * diff;
            }
            for (size_t g = 0; g < num_groups_; ++g) {
                if (group_sizes_[g] > 1) {
                    acc[g] /= static_cast<double>(group_sizes_[g] - 1);
                } else {
                    acc[g] = 0.0;
                }
                if (agg_op == AggType::Std) {
                    acc[g] = std::sqrt(acc[g]);
                }
            }
        }

        // Construct result column (Float64 for general precision)
        std::string suffix = "";
        switch (agg_op) {
            case AggType::Sum:  suffix = "_sum"; break;
            case AggType::Mean: suffix = "_mean"; break;
            case AggType::Min:  suffix = "_min"; break;
            case AggType::Max:  suffix = "_max"; break;
            case AggType::Var:  suffix = "_var"; break;
            case AggType::Std:  suffix = "_std"; break;
            default: break;
        }

        auto out_col = Column::create(DataType::Float64, num_groups_, DeviceType::CPU, out_name + suffix);
        double* dst = out_col->data<double>();
        std::memcpy(dst, acc.data(), num_groups_ * sizeof(double));
        result_cols.push_back(out_col);
    }

    return std::make_shared<Table>(result_cols);
}

std::shared_ptr<Table> GroupBy::aggregate_all(AggType type) const {
    std::vector<std::pair<std::string, AggType>> aggs;
    for (const auto& name : table_->column_names()) {
        // Skip key columns from aggregation
        bool is_key = false;
        for (const auto& k : by_columns_) {
            if (k == name) { is_key = true; break; }
        }
        if (!is_key) {
            aggs.emplace_back(name, type);
        }
    }
    return agg(aggs);
}

std::shared_ptr<Table> GroupBy::sum() const   { return aggregate_all(AggType::Sum); }
std::shared_ptr<Table> GroupBy::mean() const  { return aggregate_all(AggType::Mean); }
std::shared_ptr<Table> GroupBy::min() const   { return aggregate_all(AggType::Min); }
std::shared_ptr<Table> GroupBy::max() const   { return aggregate_all(AggType::Max); }
std::shared_ptr<Table> GroupBy::count() const { return aggregate_all(AggType::Count); }
std::shared_ptr<Table> GroupBy::std() const   { return aggregate_all(AggType::Std); }
std::shared_ptr<Table> GroupBy::var() const   { return aggregate_all(AggType::Var); }

namespace {

static window::RankMethod parse_rank_method_str(const std::string& method) {
    if (method == "average") return window::RankMethod::Average;
    if (method == "min") return window::RankMethod::Min;
    if (method == "max") return window::RankMethod::Max;
    if (method == "dense") return window::RankMethod::Dense;
    if (method == "first") return window::RankMethod::First;
    throw std::invalid_argument("Unknown rank method: " + method);
}

template<typename Op>
static std::shared_ptr<Column> apply_grouped_window_impl(const Table& table, size_t num_groups,
                                                         const std::vector<uint64_t>& group_ids,
                                                         const std::vector<uint64_t>& group_sizes,
                                                         const std::string& col_name, Op&& op) {
    auto col = table.get_column(col_name);
    size_t n = table.num_rows();
    if (n == 0) return Column::create(col->type(), 0, col->device(), col_name);

    std::vector<std::vector<uint64_t>> group_rows(num_groups);
    for (size_t g = 0; g < num_groups; ++g) {
        group_rows[g].reserve(group_sizes[g]);
    }
    for (uint64_t r = 0; r < n; ++r) {
        group_rows[group_ids[r]].push_back(r);
    }

    std::shared_ptr<Column> sample_res;
    for (size_t g = 0; g < num_groups; ++g) {
        if (!group_rows[g].empty()) {
            auto sub_col = take(*col, group_rows[g].data(), group_rows[g].size());
            sample_res = op(*sub_col);
            break;
        }
    }
    if (!sample_res) {
        return Column::create(col->type(), 0, col->device(), col_name);
    }

    DataType out_type = sample_res->type();

    if (out_type == DataType::String || out_type == DataType::Categorical) {
        std::vector<std::string> out_strings(n);
        for (size_t g = 0; g < num_groups; ++g) {
            const auto& rows = group_rows[g];
            if (rows.empty()) continue;
            auto sub_col = take(*col, rows.data(), rows.size());
            auto res = op(*sub_col);
            for (size_t i = 0; i < rows.size(); ++i) {
                out_strings[rows[i]] = std::string(res->get_string(i));
            }
        }
        return (out_type == DataType::Categorical)
            ? Column::from_categorical(out_strings, col->device(), col_name)
            : Column::from_strings(out_strings, col->device(), col_name);
    }

    auto out = Column::create(out_type, n, col->device(), col_name);

    auto scatter = [&](auto tag) {
        using T = decltype(tag);
        T* dst = out->template data<T>();
        for (size_t g = 0; g < num_groups; ++g) {
            const auto& rows = group_rows[g];
            if (rows.empty()) continue;
            auto sub_col = take(*col, rows.data(), rows.size());
            auto res = op(*sub_col);
            const T* src = res->template data<T>();
            for (size_t i = 0; i < rows.size(); ++i) {
                dst[rows[i]] = src[i];
            }
        }
    };

    if (out_type == DataType::Float32) scatter(float{});
    else if (out_type == DataType::Float64) scatter(double{});
    else if (out_type == DataType::Int32) scatter(int32_t{});
    else if (out_type == DataType::Int64) scatter(int64_t{});
    else if (out_type == DataType::UInt8 || out_type == DataType::Bool) scatter(uint8_t{});

    return out;
}

} // namespace

std::shared_ptr<Column> GroupBy::shift(const std::string& col_name, int64_t periods, double fill_value) const {
    return apply_grouped_window_impl(*table_, num_groups_, group_ids_, group_sizes_, col_name, [&](const Column& sub) {
        return window::shift(sub, periods, fill_value);
    });
}

std::shared_ptr<Column> GroupBy::diff(const std::string& col_name, int64_t periods) const {
    return apply_grouped_window_impl(*table_, num_groups_, group_ids_, group_sizes_, col_name, [&](const Column& sub) {
        return window::diff(sub, periods);
    });
}

std::shared_ptr<Column> GroupBy::pct_change(const std::string& col_name, int64_t periods) const {
    return apply_grouped_window_impl(*table_, num_groups_, group_ids_, group_sizes_, col_name, [&](const Column& sub) {
        return window::pct_change(sub, periods);
    });
}

std::shared_ptr<Column> GroupBy::cumsum(const std::string& col_name) const {
    return apply_grouped_window_impl(*table_, num_groups_, group_ids_, group_sizes_, col_name, [&](const Column& sub) {
        return window::cumsum(sub);
    });
}

std::shared_ptr<Column> GroupBy::cumprod(const std::string& col_name) const {
    return apply_grouped_window_impl(*table_, num_groups_, group_ids_, group_sizes_, col_name, [&](const Column& sub) {
        return window::cumprod(sub);
    });
}

std::shared_ptr<Column> GroupBy::cummin(const std::string& col_name) const {
    return apply_grouped_window_impl(*table_, num_groups_, group_ids_, group_sizes_, col_name, [&](const Column& sub) {
        return window::cummin(sub);
    });
}

std::shared_ptr<Column> GroupBy::cummax(const std::string& col_name) const {
    return apply_grouped_window_impl(*table_, num_groups_, group_ids_, group_sizes_, col_name, [&](const Column& sub) {
        return window::cummax(sub);
    });
}

std::shared_ptr<Column> GroupBy::rank(const std::string& col_name, const std::string& method, bool ascending) const {
    auto m = parse_rank_method_str(method);
    return apply_grouped_window_impl(*table_, num_groups_, group_ids_, group_sizes_, col_name, [&](const Column& sub) {
        return window::rank(sub, m, ascending);
    });
}

std::shared_ptr<Column> GroupBy::rolling_mean(const std::string& col_name, size_t window, size_t min_periods) const {
    return apply_grouped_window_impl(*table_, num_groups_, group_ids_, group_sizes_, col_name, [&](const Column& sub) {
        return window::rolling_mean(sub, window, min_periods);
    });
}

std::shared_ptr<Column> GroupBy::rolling_sum(const std::string& col_name, size_t window, size_t min_periods) const {
    return apply_grouped_window_impl(*table_, num_groups_, group_ids_, group_sizes_, col_name, [&](const Column& sub) {
        return window::rolling_sum(sub, window, min_periods);
    });
}

std::shared_ptr<Column> GroupBy::rolling_min(const std::string& col_name, size_t window, size_t min_periods) const {
    return apply_grouped_window_impl(*table_, num_groups_, group_ids_, group_sizes_, col_name, [&](const Column& sub) {
        return window::rolling_min(sub, window, min_periods);
    });
}

std::shared_ptr<Column> GroupBy::rolling_max(const std::string& col_name, size_t window, size_t min_periods) const {
    return apply_grouped_window_impl(*table_, num_groups_, group_ids_, group_sizes_, col_name, [&](const Column& sub) {
        return window::rolling_max(sub, window, min_periods);
    });
}

std::shared_ptr<Column> GroupBy::rolling_std(const std::string& col_name, size_t window, size_t min_periods, int ddof) const {
    return apply_grouped_window_impl(*table_, num_groups_, group_ids_, group_sizes_, col_name, [&](const Column& sub) {
        return window::rolling_std(sub, window, min_periods, ddof);
    });
}

std::shared_ptr<Column> GroupBy::rolling_var(const std::string& col_name, size_t window, size_t min_periods, int ddof) const {
    return apply_grouped_window_impl(*table_, num_groups_, group_ids_, group_sizes_, col_name, [&](const Column& sub) {
        return window::rolling_var(sub, window, min_periods, ddof);
    });
}

// ==============================================================================
// 4. Relational Joins & Merges (Hash Join)
// ==============================================================================
template<typename KeyType>
static void execute_fast_hash_join(
    const Column& left_col,
    const Column& right_col,
    JoinType type,
    std::vector<uint64_t>& left_indices,
    std::vector<uint64_t>& right_indices)
{
    size_t r_count = right_col.size();
    size_t l_count = left_col.size();
    const KeyType* r_keys = right_col.data<KeyType>();
    const KeyType* l_keys = left_col.data<KeyType>();

    size_t cap = 16;
    while (cap < r_count * 2) cap <<= 1;
    size_t mask = cap - 1;

    std::vector<uint32_t> head(cap, 0xFFFFFFFF);
    std::vector<uint32_t> next(r_count, 0xFFFFFFFF);
    std::vector<bool> right_matched(r_count, false);

    auto hash_k = [](KeyType k) -> uint64_t {
        uint64_t x = 0;
        if constexpr (sizeof(KeyType) <= 8) {
            std::memcpy(&x, &k, sizeof(KeyType));
        }
        x ^= x >> 30;
        x *= 0xbf58476d1ce4e5b9ULL;
        x ^= x >> 27;
        x *= 0x94d049bb133111ebULL;
        x ^= x >> 31;
        return x;
    };

    // Build in reverse so each chain lists right rows in input order; duplicate
    // keys then match in the same order as pandas.
    for (uint32_t r = static_cast<uint32_t>(r_count); r-- > 0;) {
        size_t b = hash_k(r_keys[r]) & mask;
        next[r] = head[b];
        head[b] = r;
    }

    // Parallel probe for joins that never consult right_matched. Two passes
    // (count, then write at exact offsets) keep the sequential output order.
    const bool parallel_ok = type == JoinType::Inner || type == JoinType::Left ||
                             type == JoinType::Semi || type == JoinType::Anti;
    constexpr size_t kParallelProbeRows = 1u << 18;
    if (parallel_ok && l_count >= kParallelProbeRows) {
        const bool emit_pairs = type == JoinType::Inner || type == JoinType::Left;
        // Visits the output rows of left row l, in the same order as the sequential loop below.
        auto visit = [&](uint64_t l, auto&& out) {
            const KeyType k = l_keys[l];
            bool matched = false;
            for (uint32_t r = head[hash_k(k) & mask]; r != 0xFFFFFFFF; r = next[r]) {
                if (r_keys[r] != k) continue;
                matched = true;
                if (type == JoinType::Semi) { out(l, INVALID_INDEX); break; }
                if (type == JoinType::Anti) break;
                out(l, r);
            }
            if (!matched && (type == JoinType::Left || type == JoinType::Anti)) out(l, INVALID_INDEX);
        };
        const size_t hw = std::max<size_t>(1, std::thread::hardware_concurrency());
        const size_t chunks = std::min<size_t>(hw, 16);
        const size_t step = (l_count + chunks - 1) / chunks;
        std::vector<size_t> counts(chunks, 0);
        auto run = [&](auto&& body) {
            std::vector<std::future<void>> tasks;
            for (size_t c = 0; c < chunks; ++c) tasks.push_back(std::async(std::launch::async, body, c));
            for (auto& t : tasks) t.get();
        };
        run([&](size_t c) {
            const size_t b = std::min(l_count, c * step), e = std::min(l_count, b + step);
            size_t n = 0;
            for (uint64_t l = b; l < e; ++l) visit(l, [&](uint64_t, uint64_t) { ++n; });
            counts[c] = n;
        });
        std::vector<size_t> offsets(chunks + 1, 0);
        for (size_t c = 0; c < chunks; ++c) offsets[c + 1] = offsets[c] + counts[c];
        left_indices.resize(offsets[chunks]);
        if (emit_pairs) right_indices.resize(offsets[chunks]);
        run([&](size_t c) {
            const size_t b = std::min(l_count, c * step), e = std::min(l_count, b + step);
            size_t pos = offsets[c];
            uint64_t* li = left_indices.data();
            uint64_t* ri = emit_pairs ? right_indices.data() : nullptr;
            for (uint64_t l = b; l < e; ++l) {
                visit(l, [&](uint64_t lv, uint64_t rv) {
                    li[pos] = lv;
                    if (ri) ri[pos] = rv;
                    ++pos;
                });
            }
        });
        return;
    }

    // Probe
    left_indices.reserve(l_count);
    right_indices.reserve(l_count);

    for (uint64_t l = 0; l < l_count; ++l) {
        KeyType k = l_keys[l];
        size_t b = hash_k(k) & mask;
        bool matched = false;
        for (uint32_t r = head[b]; r != 0xFFFFFFFF; r = next[r]) {
            if (r_keys[r] == k) {
                if (type == JoinType::Semi) {
                    left_indices.push_back(l);
                    matched = true;
                    break;
                }
                if (type == JoinType::Anti) {
                    matched = true;
                    break;
                }
                left_indices.push_back(l);
                right_indices.push_back(r);
                right_matched[r] = true;
                matched = true;
            }
        }
        if (!matched) {
            if (type == JoinType::Left || type == JoinType::Outer) {
                left_indices.push_back(l);
                right_indices.push_back(INVALID_INDEX);
            } else if (type == JoinType::Anti) {
                left_indices.push_back(l);
            }
        }
    }

    if (type == JoinType::Right || type == JoinType::Outer) {
        for (uint64_t r = 0; r < r_count; ++r) {
            if (!right_matched[r]) {
                left_indices.push_back(INVALID_INDEX);
                right_indices.push_back(r);
            }
        }
    }
}

// Row gather for join output: fixed-width, null-free sources with only valid
// indices are gathered by row ranges in parallel; everything else (nulls,
// INVALID_INDEX rows, strings, decimals) goes through take().
static std::shared_ptr<Column> gather_rows(const Column& col, const std::vector<uint64_t>& indices, size_t count) {
    constexpr size_t kParallelGatherRows = 1u << 18;
    size_t width = 0;
    switch (col.type()) {
        case DataType::Float64: case DataType::Int64: case DataType::Timestamp: width = 8; break;
        case DataType::Float32: case DataType::Int32: width = 4; break;
        case DataType::UInt8: case DataType::Bool: width = 1; break;
        default: break;
    }
    if (count < kParallelGatherRows || width == 0 || col.has_nulls() || col.device() != DeviceType::CPU) {
        return take(col, indices.data(), count);
    }
    const size_t hw = std::max<size_t>(1, std::thread::hardware_concurrency());
    const size_t chunks = std::min<size_t>(hw, 16);
    const size_t step = (count + chunks - 1) / chunks;
    std::vector<uint8_t> has_invalid(chunks, 0);
    auto out = Column::create(col.type(), count, DeviceType::CPU, col.name());
    const uint8_t* src = col.data<uint8_t>();
    uint8_t* dst = out->data<uint8_t>();
    const uint64_t* idx = indices.data();
    std::vector<std::future<void>> tasks;
    for (size_t c = 0; c < chunks; ++c) {
        const size_t b = std::min(count, c * step), e = std::min(count, b + step);
        tasks.push_back(std::async(std::launch::async, [&, c, b, e]() {
            for (size_t i = b; i < e; ++i) {
                if (idx[i] == INVALID_INDEX) { has_invalid[c] = 1; return; }
            }
            switch (width) {
                case 8: { auto* s = reinterpret_cast<const uint64_t*>(src); auto* d = reinterpret_cast<uint64_t*>(dst);
                          for (size_t i = b; i < e; ++i) d[i] = s[idx[i]]; break; }
                case 4: { auto* s = reinterpret_cast<const uint32_t*>(src); auto* d = reinterpret_cast<uint32_t*>(dst);
                          for (size_t i = b; i < e; ++i) d[i] = s[idx[i]]; break; }
                default: for (size_t i = b; i < e; ++i) dst[i] = src[idx[i]]; break;
            }
        }));
    }
    for (auto& t : tasks) t.get();
    for (uint8_t bad : has_invalid) {
        if (bad) return take(col, indices.data(), count);  // needs null output rows
    }
    return out;
}

std::shared_ptr<Table> merge(const Table& left,
                             const Table& right,
                             const std::string& left_on,
                             const std::string& right_on,
                             JoinType type,
                             const std::string& suffix_left,
                             const std::string& suffix_right) {
    auto left_key_col = left.get_column(left_on);
    auto right_key_col = right.get_column(right_on);

    std::vector<uint64_t> left_indices;
    std::vector<uint64_t> right_indices;

    if (left_key_col->type() == right_key_col->type() &&
        !left_key_col->has_nulls() && !right_key_col->has_nulls()) {
        if (left_key_col->type() == DataType::Int64 || left_key_col->type() == DataType::Timestamp) {
            execute_fast_hash_join<int64_t>(*left_key_col, *right_key_col, type, left_indices, right_indices);
            goto materialize;
        } else if (left_key_col->type() == DataType::Int32) {
            execute_fast_hash_join<int32_t>(*left_key_col, *right_key_col, type, left_indices, right_indices);
            goto materialize;
        } else if (left_key_col->type() == DataType::UInt8 || left_key_col->type() == DataType::Bool) {
            execute_fast_hash_join<uint8_t>(*left_key_col, *right_key_col, type, left_indices, right_indices);
            goto materialize;
        }
    }

    {
        // Build hash multimap on right table key (general fallback)
        std::unordered_map<KeyValue, std::vector<uint64_t>, KeyHasher> right_map;
        size_t r_count = right.num_rows();
        right_map.reserve(r_count);
        for (uint64_t r = 0; r < r_count; ++r) {
            right_map[extract_key(*right_key_col, r)].push_back(r);
        }

        std::vector<bool> right_matched(r_count, false);
        size_t l_count = left.num_rows();

        // Probe phase with Left Table
        for (uint64_t l = 0; l < l_count; ++l) {
            KeyValue k = extract_key(*left_key_col, l);
            auto it = right_map.find(k);
            if (it != right_map.end() && !it->second.empty()) {
                if (type == JoinType::Semi) {
                    left_indices.push_back(l);
                    continue;
                }
                if (type == JoinType::Anti) {
                    continue;
                }
                for (uint64_t r : it->second) {
                    left_indices.push_back(l);
                    right_indices.push_back(r);
                    right_matched[r] = true;
                }
            } else {
                if (type == JoinType::Left || type == JoinType::Outer) {
                    left_indices.push_back(l);
                    right_indices.push_back(INVALID_INDEX);
                } else if (type == JoinType::Anti) {
                    left_indices.push_back(l);
                }
            }
        }

        if (type == JoinType::Right || type == JoinType::Outer) {
            for (uint64_t r = 0; r < r_count; ++r) {
                if (!right_matched[r]) {
                    left_indices.push_back(INVALID_INDEX);
                    right_indices.push_back(r);
                }
            }
        }
    }

materialize:

    if (type == JoinType::Semi || type == JoinType::Anti) {
        std::vector<std::shared_ptr<Column>> out_columns;
        for (size_t i = 0; i < left.num_columns(); ++i) {
            auto col = left.get_column(i);
            auto gathered = take(*col, left_indices.data(), left_indices.size());
            gathered->set_name(col->name());
            out_columns.push_back(gathered);
        }
        return std::make_shared<Table>(out_columns);
    }

    size_t out_rows = left_indices.size();

    // Materialize output columns
    std::vector<std::shared_ptr<Column>> out_columns;

    // 1. Process left columns
    for (size_t i = 0; i < left.num_columns(); ++i) {
        auto col = left.get_column(i);
        std::string name = col->name();
        if (right.has_column(name) && name != right_on) {
            name += suffix_left;
        }
        std::shared_ptr<Column> gathered;
        if (col->name() == left_on && left_on == right_on &&
            std::find(left_indices.begin(), left_indices.end(), INVALID_INDEX) != left_indices.end()) {
            if (col->type() != right_key_col->type())
                throw std::invalid_argument("Coalescing outer/right join keys requires matching dtypes");
            auto combined = Table::concat({std::make_shared<Table>(std::vector<std::shared_ptr<Column>>{col}),
                                          std::make_shared<Table>(std::vector<std::shared_ptr<Column>>{right_key_col})});
            std::vector<uint64_t> positions(out_rows);
            for (size_t r = 0; r < out_rows; ++r)
                positions[r] = left_indices[r] == INVALID_INDEX ? left.num_rows() + right_indices[r] : left_indices[r];
            gathered = take(*combined->get_column(0), positions.data(), positions.size());
        } else {
            gathered = gather_rows(*col, left_indices, out_rows);
        }
        gathered->set_name(name);
        out_columns.push_back(gathered);
    }

    // 2. Process right columns
    for (size_t i = 0; i < right.num_columns(); ++i) {
        auto col = right.get_column(i);
        std::string name = col->name();
        // If it's the join key and left_on == right_on, we skip duplicate key column
        if (name == right_on && left_on == right_on) {
            continue;
        }
        if (left.has_column(name)) {
            name += suffix_right;
        }
        auto gathered = gather_rows(*col, right_indices, out_rows);
        gathered->set_name(name);
        out_columns.push_back(gathered);
    }

    return std::make_shared<Table>(out_columns);
}

std::shared_ptr<Table> merge(const Table& left,
                             const Table& right,
                             const std::string& on,
                             JoinType type,
                             const std::string& suffix_left,
                             const std::string& suffix_right) {
    return merge(left, right, on, on, type, suffix_left, suffix_right);
}

} // namespace relational
} // namespace openkl
