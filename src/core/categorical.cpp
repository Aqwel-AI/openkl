#include "openkl/core/categorical.hpp"
#include <unordered_map>
#include <unordered_set>
#include <algorithm>
#include <stdexcept>

namespace openkl {
namespace categorical {

std::shared_ptr<Column> make_categorical(const std::vector<std::string>& strings,
                                         const std::vector<std::string>& fixed_categories,
                                         bool ordered,
                                         DeviceType device,
                                         const std::string& name) {
    size_t length = strings.size();
    std::vector<std::string> cats;
    std::unordered_map<std::string, int32_t> cat_map;
    std::vector<int32_t> codes(length);

    if (!fixed_categories.empty()) {
        cats = fixed_categories;
        for (size_t i = 0; i < cats.size(); ++i) {
            cat_map[cats[i]] = static_cast<int32_t>(i);
        }
        for (size_t i = 0; i < length; ++i) {
            auto it = cat_map.find(strings[i]);
            codes[i] = (it != cat_map.end()) ? it->second : -1;
        }
    } else {
        for (size_t i = 0; i < length; ++i) {
            const auto& s = strings[i];
            auto it = cat_map.find(s);
            if (it == cat_map.end()) {
                int32_t code = static_cast<int32_t>(cats.size());
                cat_map[s] = code;
                cats.push_back(s);
                codes[i] = code;
            } else {
                codes[i] = it->second;
            }
        }
    }

    auto col = Column::from_vector(codes, device, name);
    auto cat_col = std::make_shared<Column>(DataType::Categorical, length, col->buffer(), nullptr, name);
    cat_col->set_categories(std::move(cats));
    cat_col->set_ordered(ordered);
    return cat_col;
}

std::shared_ptr<Column> get_codes(const Column& cat_col) {
    size_t n = cat_col.size();
    auto out = Column::create(DataType::Int32, n, cat_col.device(), cat_col.name() + "_codes");
    if (cat_col.type() == DataType::Categorical && cat_col.data<int32_t>()) {
        std::memcpy(out->data<int32_t>(), cat_col.data<int32_t>(), n * sizeof(int32_t));
    } else {
        std::fill(out->data<int32_t>(), out->data<int32_t>() + n, -1);
    }
    return out;
}

std::shared_ptr<Column> reorder_categories(const Column& cat_col,
                                           const std::vector<std::string>& new_categories,
                                           bool ordered) {
    if (cat_col.type() != DataType::Categorical) {
        throw std::runtime_error("reorder_categories requires a Categorical column");
    }

    const auto& old_cats = cat_col.categories();
    std::unordered_map<std::string, int32_t> new_map;
    for (size_t i = 0; i < new_categories.size(); ++i) {
        new_map[new_categories[i]] = static_cast<int32_t>(i);
    }

    std::vector<int32_t> old_to_new(old_cats.size(), -1);
    for (size_t i = 0; i < old_cats.size(); ++i) {
        auto it = new_map.find(old_cats[i]);
        if (it != new_map.end()) {
            old_to_new[i] = it->second;
        }
    }

    size_t n = cat_col.size();
    const int32_t* old_codes = cat_col.data<int32_t>();
    std::vector<int32_t> new_codes(n);

    for (size_t i = 0; i < n; ++i) {
        int32_t oc = old_codes[i];
        if (oc >= 0 && static_cast<size_t>(oc) < old_to_new.size()) {
            new_codes[i] = old_to_new[oc];
        } else {
            new_codes[i] = -1;
        }
    }

    auto col = Column::from_vector(new_codes, cat_col.device(), cat_col.name());
    auto out = std::make_shared<Column>(DataType::Categorical, n, col->buffer(), nullptr, cat_col.name());
    out->set_categories(new_categories);
    out->set_ordered(ordered);
    return out;
}

std::shared_ptr<Column> add_categories(const Column& cat_col,
                                       const std::vector<std::string>& extra_categories) {
    if (cat_col.type() != DataType::Categorical) {
        throw std::runtime_error("add_categories requires a Categorical column");
    }

    std::vector<std::string> cats = cat_col.categories();
    std::unordered_set<std::string> existing(cats.begin(), cats.end());

    for (const auto& ec : extra_categories) {
        if (existing.find(ec) == existing.end()) {
            cats.push_back(ec);
            existing.insert(ec);
        }
    }

    size_t n = cat_col.size();
    auto out = std::make_shared<Column>(DataType::Categorical, n, cat_col.buffer(), nullptr, cat_col.name());
    out->set_categories(std::move(cats));
    out->set_ordered(cat_col.is_ordered());
    return out;
}

std::shared_ptr<Column> remove_categories(const Column& cat_col,
                                          const std::vector<std::string>& to_remove) {
    if (cat_col.type() != DataType::Categorical) {
        throw std::runtime_error("remove_categories requires a Categorical column");
    }

    std::unordered_set<std::string> remove_set(to_remove.begin(), to_remove.end());
    const auto& old_cats = cat_col.categories();

    std::vector<std::string> new_cats;
    std::vector<int32_t> old_to_new(old_cats.size(), -1);

    for (size_t i = 0; i < old_cats.size(); ++i) {
        if (remove_set.find(old_cats[i]) == remove_set.end()) {
            old_to_new[i] = static_cast<int32_t>(new_cats.size());
            new_cats.push_back(old_cats[i]);
        } else {
            old_to_new[i] = -1;
        }
    }

    size_t n = cat_col.size();
    const int32_t* old_codes = cat_col.data<int32_t>();
    std::vector<int32_t> new_codes(n);

    for (size_t i = 0; i < n; ++i) {
        int32_t oc = old_codes[i];
        if (oc >= 0 && static_cast<size_t>(oc) < old_to_new.size()) {
            new_codes[i] = old_to_new[oc];
        } else {
            new_codes[i] = -1;
        }
    }

    auto col = Column::from_vector(new_codes, cat_col.device(), cat_col.name());
    auto out = std::make_shared<Column>(DataType::Categorical, n, col->buffer(), nullptr, cat_col.name());
    out->set_categories(std::move(new_cats));
    out->set_ordered(cat_col.is_ordered());
    return out;
}

std::shared_ptr<Column> set_categories(const Column& cat_col,
                                       const std::vector<std::string>& new_categories,
                                       bool ordered) {
    return reorder_categories(cat_col, new_categories, ordered);
}

std::shared_ptr<Table> fast_categorical_groupby_sum(const Column& cat_col, const Column& val_col) {
    if (cat_col.type() != DataType::Categorical) {
        throw std::runtime_error("fast_categorical_groupby_sum requires a Categorical column");
    }

    size_t n = cat_col.size();
    const auto& cats = cat_col.categories();
    size_t K = cats.size();

    std::vector<double> sums(K, 0.0);
    std::vector<bool> seen(K, false);

    const int32_t* codes = cat_col.data<int32_t>();

    if (val_col.type() == DataType::Float64) {
        const double* v = val_col.data<double>();
        for (size_t i = 0; i < n; ++i) {
            int32_t c = codes[i];
            if (c >= 0 && static_cast<size_t>(c) < K) {
                sums[c] += v[i];
                seen[c] = true;
            }
        }
    } else if (val_col.type() == DataType::Float32) {
        const float* v = val_col.data<float>();
        for (size_t i = 0; i < n; ++i) {
            int32_t c = codes[i];
            if (c >= 0 && static_cast<size_t>(c) < K) {
                sums[c] += static_cast<double>(v[i]);
                seen[c] = true;
            }
        }
    } else if (val_col.type() == DataType::Int32) {
        const int32_t* v = val_col.data<int32_t>();
        for (size_t i = 0; i < n; ++i) {
            int32_t c = codes[i];
            if (c >= 0 && static_cast<size_t>(c) < K) {
                sums[c] += static_cast<double>(v[i]);
                seen[c] = true;
            }
        }
    } else if (val_col.type() == DataType::Int64) {
        const int64_t* v = val_col.data<int64_t>();
        for (size_t i = 0; i < n; ++i) {
            int32_t c = codes[i];
            if (c >= 0 && static_cast<size_t>(c) < K) {
                sums[c] += static_cast<double>(v[i]);
                seen[c] = true;
            }
        }
    }

    std::vector<std::string> out_cats;
    std::vector<double> out_sums;
    for (size_t k = 0; k < K; ++k) {
        if (seen[k]) {
            out_cats.push_back(cats[k]);
            out_sums.push_back(sums[k]);
        }
    }

    auto col_cat = Column::from_strings(out_cats, cat_col.device(), "category");
    auto col_sum = Column::from_vector(out_sums, cat_col.device(), "sum");
    return Table::create({col_cat, col_sum});
}

std::shared_ptr<Table> fast_categorical_groupby_count(const Column& cat_col) {
    if (cat_col.type() != DataType::Categorical) {
        throw std::runtime_error("fast_categorical_groupby_count requires a Categorical column");
    }

    size_t n = cat_col.size();
    const auto& cats = cat_col.categories();
    size_t K = cats.size();

    std::vector<int64_t> counts(K, 0);
    std::vector<bool> seen(K, false);

    const int32_t* codes = cat_col.data<int32_t>();
    for (size_t i = 0; i < n; ++i) {
        int32_t c = codes[i];
        if (c >= 0 && static_cast<size_t>(c) < K) {
            counts[c]++;
            seen[c] = true;
        }
    }

    std::vector<std::string> out_cats;
    std::vector<int64_t> out_counts;
    for (size_t k = 0; k < K; ++k) {
        if (seen[k]) {
            out_cats.push_back(cats[k]);
            out_counts.push_back(counts[k]);
        }
    }

    auto col_cat = Column::from_strings(out_cats, cat_col.device(), "category");
    auto col_count = Column::from_vector(out_counts, cat_col.device(), "count");
    return Table::create({col_cat, col_count});
}

} // namespace categorical
} // namespace openkl
