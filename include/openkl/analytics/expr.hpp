#pragma once

#include "openkl/core/column.hpp"
#include "openkl/core/table.hpp"
#include "openkl/core/types.hpp"
#include <memory>
#include <string>
#include <vector>
#include <unordered_map>

namespace openkl {
namespace expr {

enum class ExprKind {
    Column,
    Literal,
    BinaryOp,
    UnaryOp,
    WhenThen,
    Aggregate,
    Filter,
    WindowOver
};

enum class BinaryOpType {
    Add, Sub, Mul, Div, Mod, Pow,
    Gt, Ge, Lt, Le, Eq, Ne,
    And, Or, Xor
};

enum class UnaryOpType {
    Neg, Not, Abs, Sqrt, Exp, Log
};

enum class ExprAggType {
    Sum, Mean, Min, Max, Count, First, Last
};

class ExprNode {
public:
    virtual ~ExprNode() = default;
    virtual ExprKind kind() const = 0;
    virtual std::string to_string() const = 0;
    virtual std::shared_ptr<Column> evaluate(const Table& table) const = 0;

    std::string alias_name;

    std::string name() const {
        return alias_name.empty() ? to_string() : alias_name;
    }

    std::shared_ptr<ExprNode> alias(const std::string& new_name) {
        alias_name = new_name;
        return shared_from_this_node();
    }

    virtual std::shared_ptr<ExprNode> shared_from_this_node() = 0;
};

// Builder constructors
std::shared_ptr<ExprNode> col(const std::string& name);
std::shared_ptr<ExprNode> lit(double value);
std::shared_ptr<ExprNode> lit(int64_t value);
std::shared_ptr<ExprNode> lit(const std::string& value);

std::shared_ptr<ExprNode> binary_op(BinaryOpType op,
                                    std::shared_ptr<ExprNode> left,
                                    std::shared_ptr<ExprNode> right);

std::shared_ptr<ExprNode> unary_op(UnaryOpType op,
                                   std::shared_ptr<ExprNode> operand);

std::shared_ptr<ExprNode> when(std::shared_ptr<ExprNode> condition,
                               std::shared_ptr<ExprNode> then_val,
                               std::shared_ptr<ExprNode> otherwise_val);

std::shared_ptr<ExprNode> agg(ExprAggType agg_type,
                              std::shared_ptr<ExprNode> operand);

std::shared_ptr<ExprNode> filter(std::shared_ptr<ExprNode> operand,
                                 std::shared_ptr<ExprNode> predicate);

std::shared_ptr<ExprNode> over(std::shared_ptr<ExprNode> operand,
                               const std::vector<std::string>& partition_cols);

// Table-level execution engines
std::shared_ptr<Table> select(const Table& table,
                              const std::vector<std::shared_ptr<ExprNode>>& exprs);

std::shared_ptr<Table> with_columns(const Table& table,
                                    const std::vector<std::shared_ptr<ExprNode>>& exprs);

std::shared_ptr<Table> group_by_agg(const Table& table,
                                    const std::vector<std::string>& group_by_cols,
                                    const std::vector<std::shared_ptr<ExprNode>>& agg_exprs);

} // namespace expr
} // namespace openkl
