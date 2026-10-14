#pragma once

#include "openkl/core/types.hpp"
#include "openkl/core/column.hpp"
#include "openkl/core/table.hpp"
#include <string>
#include <vector>
#include <memory>
#include <unordered_map>

namespace openkl {
namespace multiindex {

class MultiIndex {
public:
    MultiIndex() = default;
    MultiIndex(std::vector<std::string> names, std::vector<std::vector<std::string>> levels_data);

    size_t length() const noexcept { return length_; }
    size_t nlevels() const noexcept { return names_.size(); }
    const std::vector<std::string>& names() const noexcept { return names_; }
    const std::vector<std::string>& get_level(size_t level_idx) const;

    std::vector<std::string> get_tuple(size_t row_idx) const;
    std::string get_value(size_t row_idx, size_t level_idx) const;

    // Fast lookup
    std::vector<size_t> find_matches(const std::string& key, size_t level_idx) const;

    // Slicing & Dropping
    std::shared_ptr<MultiIndex> slice(const std::vector<size_t>& indices) const;
    std::shared_ptr<MultiIndex> drop_level(size_t level_idx) const;

    // Factory methods
    static std::shared_ptr<MultiIndex> from_tuples(
        const std::vector<std::vector<std::string>>& tuples,
        const std::vector<std::string>& names = {}
    );

    static std::shared_ptr<MultiIndex> from_arrays(
        const std::vector<std::vector<std::string>>& arrays,
        const std::vector<std::string>& names = {}
    );

private:
    std::vector<std::string> names_;
    std::vector<std::vector<std::string>> levels_data_; // [level_idx][row_idx]
    size_t length_ = 0;
};

struct XSResult {
    std::shared_ptr<Table> table;
    std::shared_ptr<MultiIndex> index;
};

XSResult xs(const Table& table, const MultiIndex& index, const std::string& key, size_t level_idx = 0);

struct UnstackResult {
    std::shared_ptr<Table> table;
    std::shared_ptr<MultiIndex> index;
};

UnstackResult unstack(const Table& table, const MultiIndex& index, size_t level_idx = 1);

struct StackResult {
    std::shared_ptr<Table> table;
    std::shared_ptr<MultiIndex> index;
};

StackResult stack(const Table& table, const MultiIndex& index, const std::vector<std::string>& columns_to_stack);

} // namespace multiindex
} // namespace openkl
