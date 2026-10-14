#include "openkl/analytics/join.hpp"
#include "openkl/analytics/relational.hpp"
#include "openkl/core/column.hpp"
#include "openkl/core/table.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <unordered_map>
#include <stdexcept>
#include <limits>
#include <type_traits>

namespace openkl {
namespace join {

namespace {

struct KeyVal {
    bool is_int = false;
    bool is_str = false;
    int64_t i_val = 0;
    double d_val = 0.0;
    std::string s_val;

    bool operator==(const KeyVal& o) const {
        if (is_str && o.is_str) return s_val == o.s_val;
        if (is_int && o.is_int) return i_val == o.i_val;
        return d_val == o.d_val;
    }
};

KeyVal extract_key_val(const Column& col, uint64_t row) {
    KeyVal k;
    switch (col.type()) {
        case DataType::Int32:
            k.is_int = true;
            k.i_val = col.data<int32_t>()[row];
            break;
        case DataType::Int64:
        case DataType::Timestamp:
            k.is_int = true;
            k.i_val = col.data<int64_t>()[row];
            break;
        case DataType::UInt8:
        case DataType::Bool:
            k.is_int = true;
            k.i_val = col.data<uint8_t>()[row];
            break;
        case DataType::Float32:
            k.d_val = static_cast<double>(col.data<float>()[row]);
            break;
        case DataType::Float64:
            k.d_val = col.data<double>()[row];
            break;
        case DataType::String:
        case DataType::Categorical:
            k.is_str = true;
            k.s_val = col.get_string(row);
            break;
        default:
            break;
    }
    return k;
}

struct PartitionKey {
    std::vector<KeyVal> parts;
    bool operator==(const PartitionKey& o) const {
        if (parts.size() != o.parts.size()) return false;
        for (size_t i = 0; i < parts.size(); ++i) {
            if (!(parts[i] == o.parts[i])) return false;
        }
        return true;
    }
};

struct PartitionHasher {
    size_t operator()(const PartitionKey& pk) const {
        uint64_t h = 14695981039346656037ULL;
        for (const auto& k : pk.parts) {
            uint64_t kh = k.is_str ? std::hash<std::string>{}(k.s_val) :
                          (k.is_int ? std::hash<int64_t>{}(k.i_val) : std::hash<double>{}(k.d_val));
            h ^= (kh + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2));
        }
        return static_cast<size_t>(h);
    }
};

template <typename T>
struct RowRef {
    T val;
    uint64_t row_idx;
    bool operator<(const RowRef& o) const {
        return val < o.val;
    }
};

template <typename T>
void execute_asof_core(
    const Column& left_on_col,
    const Column& right_on_col,
    const std::vector<std::shared_ptr<Column>>& left_by_cols,
    const std::vector<std::shared_ptr<Column>>& right_by_cols,
    const std::string& direction,
    double tolerance,
    bool allow_exact_matches,
    std::vector<uint64_t>& matched_right
) {
    size_t n_left = left_on_col.size();
    size_t n_right = right_on_col.size();
    matched_right.assign(n_left, INVALID_INDEX);

    bool has_by = !right_by_cols.empty();

    std::unordered_map<PartitionKey, std::vector<RowRef<T>>, PartitionHasher> right_partitions;
    std::vector<RowRef<T>> right_unpartitioned;

    auto get_right_val = [&](uint64_t r) -> T {
        if constexpr (std::is_integral_v<T>) {
            if (right_on_col.type() == DataType::Int32) {
                return static_cast<T>(right_on_col.data<int32_t>()[r]);
            } else {
                return static_cast<T>(right_on_col.data<int64_t>()[r]);
            }
        } else {
            if (right_on_col.type() == DataType::Float32) {
                return static_cast<T>(right_on_col.data<float>()[r]);
            } else {
                return static_cast<T>(right_on_col.data<double>()[r]);
            }
        }
    };

    auto get_left_val = [&](uint64_t l) -> T {
        if constexpr (std::is_integral_v<T>) {
            if (left_on_col.type() == DataType::Int32) {
                return static_cast<T>(left_on_col.data<int32_t>()[l]);
            } else {
                return static_cast<T>(left_on_col.data<int64_t>()[l]);
            }
        } else {
            if (left_on_col.type() == DataType::Float32) {
                return static_cast<T>(left_on_col.data<float>()[l]);
            } else {
                return static_cast<T>(left_on_col.data<double>()[l]);
            }
        }
    };

    if (has_by) {
        for (size_t r = 0; r < n_right; ++r) {
            PartitionKey pk;
            pk.parts.reserve(right_by_cols.size());
            for (const auto& col : right_by_cols) {
                pk.parts.push_back(extract_key_val(*col, r));
            }
            right_partitions[pk].push_back({get_right_val(r), static_cast<uint64_t>(r)});
        }
        for (auto& pair : right_partitions) {
            std::sort(pair.second.begin(), pair.second.end());
        }
    } else {
        right_unpartitioned.reserve(n_right);
        for (size_t r = 0; r < n_right; ++r) {
            right_unpartitioned.push_back({get_right_val(r), static_cast<uint64_t>(r)});
        }
        std::sort(right_unpartitioned.begin(), right_unpartitioned.end());
    }

    bool is_backward = (direction == "backward");
    bool is_forward = (direction == "forward");
    bool is_nearest = (direction == "nearest");

    if (!is_backward && !is_forward && !is_nearest) {
        throw std::invalid_argument("Invalid direction: " + direction + ". Expected 'backward', 'forward', or 'nearest'.");
    }

    for (size_t l = 0; l < n_left; ++l) {
        T l_val = get_left_val(l);
        const std::vector<RowRef<T>>* plist = nullptr;

        if (has_by) {
            PartitionKey pk;
            pk.parts.reserve(left_by_cols.size());
            for (const auto& col : left_by_cols) {
                pk.parts.push_back(extract_key_val(*col, l));
            }
            auto it = right_partitions.find(pk);
            if (it != right_partitions.end()) {
                plist = &it->second;
            }
        } else {
            plist = &right_unpartitioned;
        }

        if (!plist || plist->empty()) {
            continue;
        }

        const auto& part = *plist;
        RowRef<T> target{l_val, 0};

        if (is_backward) {
            if (allow_exact_matches) {
                auto it = std::upper_bound(part.begin(), part.end(), target);
                if (it != part.begin()) {
                    --it;
                    T diff = l_val - it->val;
                    if (tolerance < 0 || diff <= static_cast<T>(tolerance)) {
                        matched_right[l] = it->row_idx;
                    }
                }
            } else {
                auto it = std::lower_bound(part.begin(), part.end(), target);
                if (it != part.begin()) {
                    --it;
                    T diff = l_val - it->val;
                    if (tolerance < 0 || diff <= static_cast<T>(tolerance)) {
                        matched_right[l] = it->row_idx;
                    }
                }
            }
        } else if (is_forward) {
            if (allow_exact_matches) {
                auto it = std::lower_bound(part.begin(), part.end(), target);
                if (it != part.end()) {
                    T diff = it->val - l_val;
                    if (tolerance < 0 || diff <= static_cast<T>(tolerance)) {
                        matched_right[l] = it->row_idx;
                    }
                }
            } else {
                auto it = std::upper_bound(part.begin(), part.end(), target);
                if (it != part.end()) {
                    T diff = it->val - l_val;
                    if (tolerance < 0 || diff <= static_cast<T>(tolerance)) {
                        matched_right[l] = it->row_idx;
                    }
                }
            }
        } else if (is_nearest) {
            auto it = std::lower_bound(part.begin(), part.end(), target);
            const RowRef<T>* cand_bwd = nullptr;
            const RowRef<T>* cand_fwd = nullptr;

            if (allow_exact_matches) {
                if (it != part.end()) {
                    cand_fwd = &(*it);
                }
                if (it != part.begin()) {
                    cand_bwd = &(*(it - 1));
                }
            } else {
                if (it != part.end()) {
                    if (it->val == l_val) {
                        if (it + 1 != part.end()) {
                            cand_fwd = &(*(it + 1));
                        }
                    } else {
                        cand_fwd = &(*it);
                    }
                }
                if (it != part.begin()) {
                    cand_bwd = &(*(it - 1));
                }
            }

            const RowRef<T>* best = nullptr;
            T min_diff = 0;

            if (cand_bwd && cand_fwd) {
                T diff_b = l_val - cand_bwd->val;
                T diff_f = cand_fwd->val - l_val;
                if (diff_b <= diff_f) {
                    best = cand_bwd;
                    min_diff = diff_b;
                } else {
                    best = cand_fwd;
                    min_diff = diff_f;
                }
            } else if (cand_bwd) {
                best = cand_bwd;
                min_diff = l_val - cand_bwd->val;
            } else if (cand_fwd) {
                best = cand_fwd;
                min_diff = cand_fwd->val - l_val;
            }

            if (best && (tolerance < 0 || min_diff <= static_cast<T>(tolerance))) {
                matched_right[l] = best->row_idx;
            }
        }
    }
}

template <typename KeyType>
void execute_two_pointer_merge(
    const Column& left_col,
    const Column& right_col,
    JoinType type,
    std::vector<uint64_t>& left_indices,
    std::vector<uint64_t>& right_indices
) {
    size_t l_count = left_col.size();
    size_t r_count = right_col.size();
    const KeyType* l_keys = left_col.data<KeyType>();
    const KeyType* r_keys = right_col.data<KeyType>();

    size_t l_idx = 0;
    size_t r_idx = 0;

    while (l_idx < l_count && r_idx < r_count) {
        KeyType l_k = l_keys[l_idx];
        KeyType r_k = r_keys[r_idx];

        if (l_k < r_k) {
            if (type == JoinType::Left || type == JoinType::Outer) {
                left_indices.push_back(l_idx);
                right_indices.push_back(INVALID_INDEX);
            } else if (type == JoinType::Anti) {
                left_indices.push_back(l_idx);
            }
            ++l_idx;
        } else if (r_k < l_k) {
            if (type == JoinType::Right || type == JoinType::Outer) {
                left_indices.push_back(INVALID_INDEX);
                right_indices.push_back(r_idx);
            }
            ++r_idx;
        } else {
            size_t l_end = l_idx;
            while (l_end < l_count && l_keys[l_end] == l_k) ++l_end;

            size_t r_end = r_idx;
            while (r_end < r_count && r_keys[r_end] == r_k) ++r_end;

            if (type == JoinType::Semi) {
                for (size_t i = l_idx; i < l_end; ++i) {
                    left_indices.push_back(i);
                }
            } else if (type != JoinType::Anti) {
                for (size_t i = l_idx; i < l_end; ++i) {
                    for (size_t j = r_idx; j < r_end; ++j) {
                        left_indices.push_back(i);
                        right_indices.push_back(j);
                    }
                }
            }
            l_idx = l_end;
            r_idx = r_end;
        }
    }

    while (l_idx < l_count) {
        if (type == JoinType::Left || type == JoinType::Outer || type == JoinType::Anti) {
            left_indices.push_back(l_idx);
            if (type != JoinType::Anti) right_indices.push_back(INVALID_INDEX);
        }
        ++l_idx;
    }

    while (r_idx < r_count) {
        if (type == JoinType::Right || type == JoinType::Outer) {
            left_indices.push_back(INVALID_INDEX);
            right_indices.push_back(r_idx);
        }
        ++r_idx;
    }
}

} // anonymous namespace

std::shared_ptr<Table> join_asof(
    const Table& left,
    const Table& right,
    const std::string& on_col,
    const std::vector<std::string>& by_cols,
    const std::string& direction,
    double tolerance,
    bool allow_exact_matches,
    const std::string& suffix_left,
    const std::string& suffix_right
) {
    if (!left.has_column(on_col)) throw std::invalid_argument("Left table does not contain on_col: " + on_col);
    if (!right.has_column(on_col)) throw std::invalid_argument("Right table does not contain on_col: " + on_col);

    for (const auto& bc : by_cols) {
        if (!left.has_column(bc)) throw std::invalid_argument("Left table does not contain by_col: " + bc);
        if (!right.has_column(bc)) throw std::invalid_argument("Right table does not contain by_col: " + bc);
    }

    auto left_on = left.get_column(on_col);
    auto right_on = right.get_column(on_col);

    std::vector<std::shared_ptr<Column>> left_by_cols;
    std::vector<std::shared_ptr<Column>> right_by_cols;
    left_by_cols.reserve(by_cols.size());
    right_by_cols.reserve(by_cols.size());
    for (const auto& bc : by_cols) {
        left_by_cols.push_back(left.get_column(bc));
        right_by_cols.push_back(right.get_column(bc));
    }

    size_t n_left = left.num_rows();
    std::vector<uint64_t> matched_right(n_left, INVALID_INDEX);

    bool is_float = (left_on->type() == DataType::Float64 || left_on->type() == DataType::Float32 ||
                     right_on->type() == DataType::Float64 || right_on->type() == DataType::Float32);

    if (is_float) {
        execute_asof_core<double>(*left_on, *right_on, left_by_cols, right_by_cols, direction, tolerance, allow_exact_matches, matched_right);
    } else {
        execute_asof_core<int64_t>(*left_on, *right_on, left_by_cols, right_by_cols, direction, tolerance, allow_exact_matches, matched_right);
    }

    std::vector<std::shared_ptr<Column>> out_columns;
    std::vector<uint64_t> left_seq(n_left);
    for (size_t i = 0; i < n_left; ++i) left_seq[i] = i;

    auto is_by_col = [&](const std::string& name) {
        return std::find(by_cols.begin(), by_cols.end(), name) != by_cols.end();
    };

    // 1. All left columns
    for (const auto& name : left.column_names()) {
        auto col = left.get_column(name);
        std::string out_name = name;
        if (right.has_column(name) && name != on_col && !is_by_col(name)) {
            out_name += suffix_left;
        }
        auto col_copy = relational::take(*col, left_seq.data(), n_left);
        col_copy->set_name(out_name);
        out_columns.push_back(col_copy);
    }

    // 2. Matching right columns (skipping on_col and by_cols)
    for (const auto& name : right.column_names()) {
        if (name == on_col || is_by_col(name)) {
            continue;
        }
        std::string out_name = name;
        if (left.has_column(name)) {
            out_name += suffix_right;
        }
        auto r_col = right.get_column(name);
        auto gathered_col = relational::take(*r_col, matched_right.data(), n_left);
        gathered_col->set_name(out_name);
        out_columns.push_back(gathered_col);
    }

    return std::make_shared<Table>(out_columns);
}

std::shared_ptr<Table> cross_join(
    const Table& left,
    const Table& right,
    const std::string& suffix_left,
    const std::string& suffix_right
) {
    size_t l_count = left.num_rows();
    size_t r_count = right.num_rows();
    size_t total = l_count * r_count;

    std::vector<uint64_t> left_indices(total);
    std::vector<uint64_t> right_indices(total);

    size_t pos = 0;
    for (size_t i = 0; i < l_count; ++i) {
        for (size_t j = 0; j < r_count; ++j) {
            left_indices[pos] = i;
            right_indices[pos] = j;
            ++pos;
        }
    }

    std::vector<std::shared_ptr<Column>> out_columns;
    for (size_t i = 0; i < left.num_columns(); ++i) {
        auto col = left.get_column(i);
        std::string name = col->name();
        if (right.has_column(name)) {
            name += suffix_left;
        }
        auto gathered = relational::take(*col, left_indices.data(), total);
        gathered->set_name(name);
        out_columns.push_back(gathered);
    }
    for (size_t i = 0; i < right.num_columns(); ++i) {
        auto col = right.get_column(i);
        std::string name = col->name();
        if (left.has_column(name)) {
            name += suffix_right;
        }
        auto gathered = relational::take(*col, right_indices.data(), total);
        gathered->set_name(name);
        out_columns.push_back(gathered);
    }

    return std::make_shared<Table>(out_columns);
}

std::shared_ptr<Table> semi_join(
    const Table& left,
    const Table& right,
    const std::string& left_on,
    const std::string& right_on
) {
    return relational::merge(left, right, left_on, right_on, JoinType::Semi);
}

std::shared_ptr<Table> anti_join(
    const Table& left,
    const Table& right,
    const std::string& left_on,
    const std::string& right_on
) {
    return relational::merge(left, right, left_on, right_on, JoinType::Anti);
}

std::shared_ptr<Table> merge_sorted(
    const Table& left,
    const Table& right,
    const std::string& left_on,
    const std::string& right_on,
    JoinType type,
    const std::string& suffix_left,
    const std::string& suffix_right
) {
    auto left_key_col = left.get_column(left_on);
    auto right_key_col = right.get_column(right_on);

    std::vector<uint64_t> left_indices;
    std::vector<uint64_t> right_indices;

    if (left_key_col->type() == DataType::Int64 || left_key_col->type() == DataType::Timestamp) {
        execute_two_pointer_merge<int64_t>(*left_key_col, *right_key_col, type, left_indices, right_indices);
    } else if (left_key_col->type() == DataType::Int32) {
        execute_two_pointer_merge<int32_t>(*left_key_col, *right_key_col, type, left_indices, right_indices);
    } else if (left_key_col->type() == DataType::Float64) {
        execute_two_pointer_merge<double>(*left_key_col, *right_key_col, type, left_indices, right_indices);
    } else if (left_key_col->type() == DataType::Float32) {
        execute_two_pointer_merge<float>(*left_key_col, *right_key_col, type, left_indices, right_indices);
    } else if (left_key_col->type() == DataType::UInt8 || left_key_col->type() == DataType::Bool) {
        execute_two_pointer_merge<uint8_t>(*left_key_col, *right_key_col, type, left_indices, right_indices);
    } else {
        // Fallback to relational::merge for complex types
        return relational::merge(left, right, left_on, right_on, type, suffix_left, suffix_right);
    }

    if (type == JoinType::Semi || type == JoinType::Anti) {
        std::vector<std::shared_ptr<Column>> out_columns;
        for (size_t i = 0; i < left.num_columns(); ++i) {
            auto col = left.get_column(i);
            auto gathered = relational::take(*col, left_indices.data(), left_indices.size());
            gathered->set_name(col->name());
            out_columns.push_back(gathered);
        }
        return std::make_shared<Table>(out_columns);
    }

    size_t out_rows = left_indices.size();
    std::vector<std::shared_ptr<Column>> out_columns;

    for (size_t i = 0; i < left.num_columns(); ++i) {
        auto col = left.get_column(i);
        std::string name = col->name();
        if (right.has_column(name) && name != right_on) {
            name += suffix_left;
        }
        auto gathered = relational::take(*col, left_indices.data(), out_rows);
        gathered->set_name(name);
        out_columns.push_back(gathered);
    }

    for (size_t i = 0; i < right.num_columns(); ++i) {
        auto col = right.get_column(i);
        std::string name = col->name();
        if (name == right_on && left_on == right_on) {
            continue;
        }
        if (left.has_column(name)) {
            name += suffix_right;
        }
        auto gathered = relational::take(*col, right_indices.data(), out_rows);
        gathered->set_name(name);
        out_columns.push_back(gathered);
    }

    return std::make_shared<Table>(out_columns);
}

} // namespace join
} // namespace openkl
