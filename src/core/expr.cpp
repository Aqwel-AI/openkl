#include "openkl/analytics/expr.hpp"
#include "openkl/analytics/relational.hpp"
#include "openkl/core/nulls.hpp"
#include "cpu_engine.hpp"
#include "remainder.hpp"
#include <limits>
#include <cmath>
#include <sstream>
#include <algorithm>
#include <unordered_map>
#include <stdexcept>

namespace openkl {
namespace expr {

namespace {

// Helper to extract double from cell
double cell_double(const Column& col, size_t row) {
    if (row >= col.size()) return 0.0;
    switch (col.type()) {
        case DataType::Float64: return col.data<double>()[row];
        case DataType::Float32: return static_cast<double>(col.data<float>()[row]);
        case DataType::Int64:   return static_cast<double>(col.data<int64_t>()[row]);
        case DataType::Int32:   return static_cast<double>(col.data<int32_t>()[row]);
        case DataType::UInt8:   return static_cast<double>(col.data<uint8_t>()[row]);
        case DataType::Bool:    return col.data<uint8_t>()[row] ? 1.0 : 0.0;
        default: return 0.0;
    }
}

// Helper to check truthiness of cell
bool cell_bool(const Column& col, size_t row) {
    if (row >= col.size()) return false;
    switch (col.type()) {
        case DataType::Bool:
        case DataType::UInt8:   return col.data<uint8_t>()[row] != 0;
        case DataType::Int64:   return col.data<int64_t>()[row] != 0;
        case DataType::Int32:   return col.data<int32_t>()[row] != 0;
        case DataType::Float64: return col.data<double>()[row] != 0.0;
        case DataType::Float32: return col.data<float>()[row] != 0.0f;
        case DataType::String:  return !col.get_string(row).empty();
        default: return false;
    }
}

} // anonymous namespace

// ==============================================================================
// 1. Concrete Expression Nodes
// ==============================================================================

class ColNode : public ExprNode, public std::enable_shared_from_this<ColNode> {
public:
    explicit ColNode(std::string col_name) : col_name_(std::move(col_name)) {}
    ExprKind kind() const override { return ExprKind::Column; }
    std::string to_string() const override { return col_name_; }

    std::shared_ptr<ExprNode> shared_from_this_node() override {
        return shared_from_this();
    }

    std::shared_ptr<Column> evaluate(const Table& table) const override {
        auto col = table.get_column(col_name_);
        if (!col) {
            throw std::invalid_argument("Column '" + col_name_ + "' not found in Table");
        }
        return col;
    }

private:
    std::string col_name_;
};

class LitNode : public ExprNode, public std::enable_shared_from_this<LitNode> {
public:
    enum class LitType { Double, Int64, String };

    explicit LitNode(double v) : type_(LitType::Double), d_val_(v) {}
    explicit LitNode(int64_t v) : type_(LitType::Int64), i_val_(v), d_val_(static_cast<double>(v)) {}
    explicit LitNode(std::string v) : type_(LitType::String), s_val_(std::move(v)) {}

    ExprKind kind() const override { return ExprKind::Literal; }

    std::string to_string() const override {
        if (type_ == LitType::Double) return std::to_string(d_val_);
        if (type_ == LitType::Int64) return std::to_string(i_val_);
        return "\"" + s_val_ + "\"";
    }

    std::shared_ptr<ExprNode> shared_from_this_node() override {
        return shared_from_this();
    }

    std::shared_ptr<Column> evaluate(const Table& table) const override {
        size_t n = table.num_rows();
        if (type_ == LitType::Int64) {
            std::vector<int64_t> vec(n, i_val_);
            return Column::from_vector(vec, DeviceType::CPU, name());
        } else if (type_ == LitType::Double) {
            std::vector<double> vec(n, d_val_);
            return Column::from_vector(vec, DeviceType::CPU, name());
        } else {
            std::vector<std::string> vec(n, s_val_);
            return Column::from_strings(vec, DeviceType::CPU, name());
        }
    }

private:
    LitType type_;
    int64_t i_val_ = 0;
    double d_val_ = 0.0;
    std::string s_val_;
};

class BinaryOpNode : public ExprNode, public std::enable_shared_from_this<BinaryOpNode> {
public:
    BinaryOpNode(BinaryOpType op, std::shared_ptr<ExprNode> l, std::shared_ptr<ExprNode> r)
        : op_(op), left_(std::move(l)), right_(std::move(r)) {}

    ExprKind kind() const override { return ExprKind::BinaryOp; }

    std::string to_string() const override {
        std::string op_str;
        switch (op_) {
            case BinaryOpType::Add: op_str = "+"; break;
            case BinaryOpType::Sub: op_str = "-"; break;
            case BinaryOpType::Mul: op_str = "*"; break;
            case BinaryOpType::Div: op_str = "/"; break;
            case BinaryOpType::Mod: op_str = "%"; break;
            case BinaryOpType::Pow: op_str = "**"; break;
            case BinaryOpType::Gt:  op_str = ">"; break;
            case BinaryOpType::Ge:  op_str = ">="; break;
            case BinaryOpType::Lt:  op_str = "<"; break;
            case BinaryOpType::Le:  op_str = "<="; break;
            case BinaryOpType::Eq:  op_str = "=="; break;
            case BinaryOpType::Ne:  op_str = "!="; break;
            case BinaryOpType::And: op_str = "&"; break;
            case BinaryOpType::Or:  op_str = "|"; break;
            case BinaryOpType::Xor: op_str = "^"; break;
        }
        return "(" + left_->to_string() + " " + op_str + " " + right_->to_string() + ")";
    }

    std::shared_ptr<ExprNode> shared_from_this_node() override {
        return shared_from_this();
    }

    std::shared_ptr<Column> evaluate(const Table& table) const override {
        auto l_col = left_->evaluate(table);
        auto r_col = right_->evaluate(table);
        size_t n = table.num_rows();

        bool is_comparison = (op_ == BinaryOpType::Gt || op_ == BinaryOpType::Ge ||
                              op_ == BinaryOpType::Lt || op_ == BinaryOpType::Le ||
                              op_ == BinaryOpType::Eq || op_ == BinaryOpType::Ne ||
                              op_ == BinaryOpType::And || op_ == BinaryOpType::Or ||
                              op_ == BinaryOpType::Xor);

        if (is_comparison) {
            std::shared_ptr<Column> output;
            switch (op_) {
                case BinaryOpType::Gt: output = cpu::greater_than(*l_col, *r_col); break;
                case BinaryOpType::Ge: output = cpu::greater_equal(*l_col, *r_col); break;
                case BinaryOpType::Lt: output = cpu::less_than(*l_col, *r_col); break;
                case BinaryOpType::Le: output = cpu::less_equal(*l_col, *r_col); break;
                case BinaryOpType::Eq: output = cpu::equal(*l_col, *r_col); break;
                case BinaryOpType::Ne: output = cpu::not_equal(*l_col, *r_col); break;
                case BinaryOpType::And: output = cpu::bitwise_and(*l_col, *r_col); break;
                case BinaryOpType::Or: output = cpu::bitwise_or(*l_col, *r_col); break;
                case BinaryOpType::Xor: output = cpu::bitwise_xor(*l_col, *r_col); break;
                default: throw std::logic_error("Unexpected comparison operation");
            }
            output->set_name(name());
            return output;
        }

        auto integer = [](DataType type) {
            return type == DataType::Int64 || type == DataType::Int32 || type == DataType::UInt8 || type == DataType::Bool;
        };
        if (integer(l_col->type()) && integer(r_col->type()) &&
            (op_ == BinaryOpType::Add || op_ == BinaryOpType::Sub || op_ == BinaryOpType::Mul || op_ == BinaryOpType::Mod)) {
            auto output = Column::create(DataType::Int64, n, DeviceType::CPU, name());
            auto bitmap = nulls::create_null_bitmap(n, true, DeviceType::CPU);
            bool missing = false;
            auto value = [](const Column& column, size_t row) -> int64_t {
                if (column.type() == DataType::Int64) return column.data<int64_t>()[row];
                if (column.type() == DataType::Int32) return column.data<int32_t>()[row];
                return column.data<uint8_t>()[row];
            };
            for (size_t i = 0; i < n; ++i) {
                const size_t li = l_col->size() == 1 ? 0 : i, ri = r_col->size() == 1 ? 0 : i;
                if (nulls::is_null(*l_col, li) || nulls::is_null(*r_col, ri)) {
                    output->data<int64_t>()[i] = 0;
                    nulls::set_null_bit(bitmap->as<uint8_t>(), i, false); missing = true;
                    continue;
                }
                const __int128 left = value(*l_col, li), right = value(*r_col, ri);
                const __int128 result = op_ == BinaryOpType::Add ? left + right :
                                        op_ == BinaryOpType::Sub ? left - right :
                                        op_ == BinaryOpType::Mod ? cpu::floor_remainder<int64_t>(left, right) :
                                        left * right;
                if (result > std::numeric_limits<int64_t>::max() || result < std::numeric_limits<int64_t>::min())
                    throw std::overflow_error("Integer expression exceeds int64 range");
                output->data<int64_t>()[i] = static_cast<int64_t>(result);
            }
            if (missing) output->set_null_bitmap(std::move(bitmap));
            return output;
        }

        // Arithmetic
        std::vector<double> out(n, 0.0);
        for (size_t i = 0; i < n; ++i) {
            size_t li = l_col->size() == 1 ? 0 : i;
            size_t ri = r_col->size() == 1 ? 0 : i;
            double lv = cell_double(*l_col, li);
            double rv = cell_double(*r_col, ri);

            switch (op_) {
                case BinaryOpType::Add: out[i] = lv + rv; break;
                case BinaryOpType::Sub: out[i] = lv - rv; break;
                case BinaryOpType::Mul: out[i] = lv * rv; break;
                case BinaryOpType::Div: out[i] = lv / rv; break;
                case BinaryOpType::Mod: out[i] = cpu::floor_remainder(lv, rv); break;
                case BinaryOpType::Pow: out[i] = std::pow(lv, rv); break;
                default: break;
            }
        }
        auto result = Column::from_vector(out, DeviceType::CPU, name());
        if (l_col->has_nulls() || r_col->has_nulls()) {
            auto bitmap = nulls::create_null_bitmap(n, true, DeviceType::CPU);
            for (size_t i = 0; i < n; ++i) {
                const size_t li = l_col->size() == 1 ? 0 : i, ri = r_col->size() == 1 ? 0 : i;
                nulls::set_null_bit(bitmap->as<uint8_t>(), i, !nulls::is_null(*l_col, li) && !nulls::is_null(*r_col, ri));
            }
            result->set_null_bitmap(std::move(bitmap));
        }
        return result;
    }

private:
    BinaryOpType op_;
    std::shared_ptr<ExprNode> left_;
    std::shared_ptr<ExprNode> right_;
};

class UnaryOpNode : public ExprNode, public std::enable_shared_from_this<UnaryOpNode> {
public:
    UnaryOpNode(UnaryOpType op, std::shared_ptr<ExprNode> operand)
        : op_(op), operand_(std::move(operand)) {}

    ExprKind kind() const override { return ExprKind::UnaryOp; }

    std::string to_string() const override {
        std::string op_str;
        switch (op_) {
            case UnaryOpType::Neg:  op_str = "-"; break;
            case UnaryOpType::Not:  op_str = "!"; break;
            case UnaryOpType::Abs:  op_str = "abs"; break;
            case UnaryOpType::Sqrt: op_str = "sqrt"; break;
            case UnaryOpType::Exp:  op_str = "exp"; break;
            case UnaryOpType::Log:  op_str = "log"; break;
        }
        return op_str + "(" + operand_->to_string() + ")";
    }

    std::shared_ptr<ExprNode> shared_from_this_node() override {
        return shared_from_this();
    }

    std::shared_ptr<Column> evaluate(const Table& table) const override {
        auto col = operand_->evaluate(table);
        size_t n = col->size();

        if (op_ == UnaryOpType::Not) {
            auto output = cpu::bitwise_not(*col);
            output->set_name(name());
            return output;
        }

        std::vector<double> out(n, 0.0);
        for (size_t i = 0; i < n; ++i) {
            double v = cell_double(*col, i);
            switch (op_) {
                case UnaryOpType::Neg:  out[i] = -v; break;
                case UnaryOpType::Abs:  out[i] = std::abs(v); break;
                case UnaryOpType::Sqrt: out[i] = std::sqrt(v); break;
                case UnaryOpType::Exp:  out[i] = std::exp(v); break;
                case UnaryOpType::Log:  out[i] = std::log(v); break;
                default: break;
            }
        }
        return Column::from_vector(out, DeviceType::CPU, name());
    }

private:
    UnaryOpType op_;
    std::shared_ptr<ExprNode> operand_;
};

class WhenThenNode : public ExprNode, public std::enable_shared_from_this<WhenThenNode> {
public:
    WhenThenNode(std::shared_ptr<ExprNode> condition,
                 std::shared_ptr<ExprNode> then_val,
                 std::shared_ptr<ExprNode> otherwise_val)
        : cond_(std::move(condition)), then_(std::move(then_val)), otherwise_(std::move(otherwise_val)) {}

    ExprKind kind() const override { return ExprKind::WhenThen; }

    std::string to_string() const override {
        return "when(" + cond_->to_string() + ").then(" + then_->to_string() + ").otherwise(" + otherwise_->to_string() + ")";
    }

    std::shared_ptr<ExprNode> shared_from_this_node() override {
        return shared_from_this();
    }

    std::shared_ptr<Column> evaluate(const Table& table) const override {
        auto c_col = cond_->evaluate(table);
        auto t_col = then_->evaluate(table);
        auto o_col = otherwise_->evaluate(table);

        size_t n = table.num_rows();
        if (t_col->type() == DataType::String || o_col->type() == DataType::String) {
            std::vector<std::string> out(n);
            for (size_t i = 0; i < n; ++i) {
                bool cond_res = cell_bool(*c_col, c_col->size() == 1 ? 0 : i);
                if (cond_res) {
                    size_t ti = t_col->size() == 1 ? 0 : i;
                    out[i] = (t_col->type() == DataType::String) ? std::string(t_col->get_string(ti)) : std::to_string(cell_double(*t_col, ti));
                } else {
                    size_t oi = o_col->size() == 1 ? 0 : i;
                    out[i] = (o_col->type() == DataType::String) ? std::string(o_col->get_string(oi)) : std::to_string(cell_double(*o_col, oi));
                }
            }
            return Column::from_strings(out, DeviceType::CPU, name());
        }

        std::vector<double> out(n, 0.0);
        for (size_t i = 0; i < n; ++i) {
            bool cond_res = cell_bool(*c_col, c_col->size() == 1 ? 0 : i);
            if (cond_res) {
                size_t ti = t_col->size() == 1 ? 0 : i;
                out[i] = cell_double(*t_col, ti);
            } else {
                size_t oi = o_col->size() == 1 ? 0 : i;
                out[i] = cell_double(*o_col, oi);
            }
        }
        return Column::from_vector(out, DeviceType::CPU, name());
    }

private:
    std::shared_ptr<ExprNode> cond_;
    std::shared_ptr<ExprNode> then_;
    std::shared_ptr<ExprNode> otherwise_;
};

class AggNode : public ExprNode, public std::enable_shared_from_this<AggNode> {
public:
    AggNode(ExprAggType agg_type, std::shared_ptr<ExprNode> operand)
        : agg_type_(agg_type), operand_(std::move(operand)) {}

    ExprKind kind() const override { return ExprKind::Aggregate; }

    std::string to_string() const override {
        std::string fn;
        switch (agg_type_) {
            case ExprAggType::Sum:   fn = "sum"; break;
            case ExprAggType::Mean:  fn = "mean"; break;
            case ExprAggType::Min:   fn = "min"; break;
            case ExprAggType::Max:   fn = "max"; break;
            case ExprAggType::Count: fn = "count"; break;
            case ExprAggType::First: fn = "first"; break;
            case ExprAggType::Last:  fn = "last"; break;
        }
        return operand_->to_string() + "." + fn + "()";
    }

    std::shared_ptr<ExprNode> shared_from_this_node() override {
        return shared_from_this();
    }

    std::shared_ptr<Column> evaluate(const Table& table) const override {
        auto col = operand_->evaluate(table);
        size_t n = col->size();
        if (n == 0) {
            std::vector<double> out = {0.0};
            return Column::from_vector(out, DeviceType::CPU, name());
        }

        double res = 0.0;
        if (agg_type_ == ExprAggType::Count) {
            res = static_cast<double>(n);
        } else if (agg_type_ == ExprAggType::First) {
            res = cell_double(*col, 0);
        } else if (agg_type_ == ExprAggType::Last) {
            res = cell_double(*col, n - 1);
        } else {
            double s = 0.0;
            double mn = 1e300;
            double mx = -1e300;
            for (size_t i = 0; i < n; ++i) {
                double v = cell_double(*col, i);
                s += v;
                mn = std::min(mn, v);
                mx = std::max(mx, v);
            }
            if (agg_type_ == ExprAggType::Sum) res = s;
            else if (agg_type_ == ExprAggType::Mean) res = s / static_cast<double>(n);
            else if (agg_type_ == ExprAggType::Min) res = mn;
            else if (agg_type_ == ExprAggType::Max) res = mx;
        }

        std::vector<double> out = {res};
        return Column::from_vector(out, DeviceType::CPU, name());
    }

    ExprAggType agg_type() const noexcept { return agg_type_; }
    std::shared_ptr<ExprNode> operand() const noexcept { return operand_; }

private:
    ExprAggType agg_type_;
    std::shared_ptr<ExprNode> operand_;
};

class FilterNode : public ExprNode, public std::enable_shared_from_this<FilterNode> {
public:
    FilterNode(std::shared_ptr<ExprNode> operand, std::shared_ptr<ExprNode> predicate)
        : operand_(std::move(operand)), predicate_(std::move(predicate)) {}

    ExprKind kind() const override { return ExprKind::Filter; }

    std::string to_string() const override {
        return operand_->to_string() + ".filter(" + predicate_->to_string() + ")";
    }

    std::shared_ptr<ExprNode> shared_from_this_node() override {
        return shared_from_this();
    }

    std::shared_ptr<Column> evaluate(const Table& table) const override {
        auto col = operand_->evaluate(table);
        auto pred = predicate_->evaluate(table);

        size_t n = col->size();
        std::vector<size_t> matched_idx;
        for (size_t i = 0; i < n; ++i) {
            if (cell_bool(*pred, pred->size() == 1 ? 0 : i)) {
                matched_idx.push_back(i);
            }
        }

        if (col->type() == DataType::String) {
            std::vector<std::string> out(matched_idx.size());
            for (size_t k = 0; k < matched_idx.size(); ++k) {
                out[k] = std::string(col->get_string(matched_idx[k]));
            }
            return Column::from_strings(out, DeviceType::CPU, name());
        }

        std::vector<double> out(matched_idx.size());
        for (size_t k = 0; k < matched_idx.size(); ++k) {
            out[k] = cell_double(*col, matched_idx[k]);
        }
        return Column::from_vector(out, DeviceType::CPU, name());
    }

    std::shared_ptr<ExprNode> operand() const noexcept { return operand_; }
    std::shared_ptr<ExprNode> predicate() const noexcept { return predicate_; }

private:
    std::shared_ptr<ExprNode> operand_;
    std::shared_ptr<ExprNode> predicate_;
};

class OverNode : public ExprNode, public std::enable_shared_from_this<OverNode> {
public:
    OverNode(std::shared_ptr<ExprNode> operand, std::vector<std::string> partition_cols)
        : operand_(std::move(operand)), partition_cols_(std::move(partition_cols)) {}

    ExprKind kind() const override { return ExprKind::WindowOver; }

    std::string to_string() const override {
        std::string p;
        for (size_t i = 0; i < partition_cols_.size(); ++i) {
            p += partition_cols_[i] + (i + 1 < partition_cols_.size() ? ", " : "");
        }
        return operand_->to_string() + ".over([" + p + "])";
    }

    std::shared_ptr<ExprNode> shared_from_this_node() override {
        return shared_from_this();
    }

    std::shared_ptr<Column> evaluate(const Table& table) const override {
        size_t n = table.num_rows();
        if (n == 0) {
            std::vector<double> empty;
            return Column::from_vector(empty, DeviceType::CPU, name());
        }

        // Group rows by partition key
        std::unordered_map<std::string, std::vector<size_t>> groups;
        for (size_t r = 0; r < n; ++r) {
            std::string key;
            for (const auto& pcol_name : partition_cols_) {
                auto pc = table.get_column(pcol_name);
                if (pc) {
                    if (pc->type() == DataType::String) key += std::string(pc->get_string(r)) + "|";
                    else key += std::to_string(cell_double(*pc, r)) + "|";
                }
            }
            groups[key].push_back(r);
        }

        // Evaluate operand per group
        std::vector<double> out(n, 0.0);
        for (const auto& kv : groups) {
            const auto& row_indices = kv.second;
            // Build sub-table
            std::vector<uint64_t> u_indices(row_indices.begin(), row_indices.end());
            auto sub_tbl = openkl::relational::take(table, u_indices.data(), u_indices.size());
            auto res_col = operand_->evaluate(*sub_tbl);

            for (size_t k = 0; k < row_indices.size(); ++k) {
                size_t dest_row = row_indices[k];
                size_t src_row = res_col->size() == 1 ? 0 : k;
                out[dest_row] = cell_double(*res_col, src_row);
            }
        }

        return Column::from_vector(out, DeviceType::CPU, name());
    }

private:
    std::shared_ptr<ExprNode> operand_;
    std::vector<std::string> partition_cols_;
};

// ==============================================================================
// 2. Factory Methods
// ==============================================================================

std::shared_ptr<ExprNode> col(const std::string& name) {
    return std::make_shared<ColNode>(name);
}

std::shared_ptr<ExprNode> lit(double value) {
    return std::make_shared<LitNode>(value);
}

std::shared_ptr<ExprNode> lit(int64_t value) {
    return std::make_shared<LitNode>(value);
}

std::shared_ptr<ExprNode> lit(const std::string& value) {
    return std::make_shared<LitNode>(value);
}

std::shared_ptr<ExprNode> binary_op(BinaryOpType op,
                                    std::shared_ptr<ExprNode> left,
                                    std::shared_ptr<ExprNode> right) {
    return std::make_shared<BinaryOpNode>(op, std::move(left), std::move(right));
}

std::shared_ptr<ExprNode> unary_op(UnaryOpType op,
                                   std::shared_ptr<ExprNode> operand) {
    return std::make_shared<UnaryOpNode>(op, std::move(operand));
}

std::shared_ptr<ExprNode> when(std::shared_ptr<ExprNode> condition,
                               std::shared_ptr<ExprNode> then_val,
                               std::shared_ptr<ExprNode> otherwise_val) {
    return std::make_shared<WhenThenNode>(std::move(condition), std::move(then_val), std::move(otherwise_val));
}

std::shared_ptr<ExprNode> agg(ExprAggType agg_type,
                              std::shared_ptr<ExprNode> operand) {
    return std::make_shared<AggNode>(agg_type, std::move(operand));
}

std::shared_ptr<ExprNode> filter(std::shared_ptr<ExprNode> operand,
                                 std::shared_ptr<ExprNode> predicate) {
    return std::make_shared<FilterNode>(std::move(operand), std::move(predicate));
}

std::shared_ptr<ExprNode> over(std::shared_ptr<ExprNode> operand,
                               const std::vector<std::string>& partition_cols) {
    return std::make_shared<OverNode>(std::move(operand), partition_cols);
}

// ==============================================================================
// 3. Table-Level Engine Operations
// ==============================================================================

std::shared_ptr<Table> select(const Table& table,
                              const std::vector<std::shared_ptr<ExprNode>>& exprs) {
    std::vector<std::shared_ptr<Column>> out_cols;
    out_cols.reserve(exprs.size());

    for (const auto& ex : exprs) {
        auto col = ex->evaluate(table);
        // Rename column to expression name/alias
        if (col->name() != ex->name()) col = std::make_shared<Column>(*col);
        col->set_name(ex->name());
        out_cols.push_back(std::move(col));
    }

    return Table::create(out_cols);
}

std::shared_ptr<Table> with_columns(const Table& table,
                                    const std::vector<std::shared_ptr<ExprNode>>& exprs) {
    std::unordered_map<std::string, std::shared_ptr<Column>> col_map;
    std::vector<std::string> col_order;

    for (const auto& name : table.column_names()) {
        col_map[name] = table.get_column(name);
        col_order.push_back(name);
    }

    for (const auto& ex : exprs) {
        auto eval_col = ex->evaluate(table);
        if (eval_col->name() != ex->name()) eval_col = std::make_shared<Column>(*eval_col);
        eval_col->set_name(ex->name());

        if (col_map.find(ex->name()) == col_map.end()) {
            col_order.push_back(ex->name());
        }
        col_map[ex->name()] = std::move(eval_col);
    }

    std::vector<std::shared_ptr<Column>> out_cols;
    out_cols.reserve(col_order.size());
    for (const auto& name : col_order) {
        out_cols.push_back(col_map[name]);
    }

    return Table::create(out_cols);
}

std::shared_ptr<Table> group_by_agg(const Table& table,
                                    const std::vector<std::string>& group_by_cols,
                                    const std::vector<std::shared_ptr<ExprNode>>& agg_exprs) {
    size_t n = table.num_rows();
    if (n == 0) return Table::create({});

    // Collect distinct groups in encounter order
    std::vector<std::string> group_keys;
    std::unordered_map<std::string, std::vector<size_t>> group_rows;

    for (size_t r = 0; r < n; ++r) {
        std::string key;
        for (const auto& gc : group_by_cols) {
            auto c = table.get_column(gc);
            if (c) {
                if (c->type() == DataType::String) key += std::string(c->get_string(r)) + "|";
                else key += std::to_string(cell_double(*c, r)) + "|";
            }
        }
        if (group_rows.find(key) == group_rows.end()) {
            group_keys.push_back(key);
        }
        group_rows[key].push_back(r);
    }

    size_t num_groups = group_keys.size();

    // 1. Build grouped index columns
    std::vector<std::shared_ptr<Column>> out_columns;
    for (const auto& gc : group_by_cols) {
        auto orig = table.get_column(gc);
        if (orig->type() == DataType::String) {
            std::vector<std::string> vals(num_groups);
            for (size_t g = 0; g < num_groups; ++g) {
                size_t rep_row = group_rows[group_keys[g]][0];
                vals[g] = std::string(orig->get_string(rep_row));
            }
            out_columns.push_back(Column::from_strings(vals, DeviceType::CPU, gc));
        } else {
            std::vector<double> vals(num_groups);
            for (size_t g = 0; g < num_groups; ++g) {
                size_t rep_row = group_rows[group_keys[g]][0];
                vals[g] = cell_double(*orig, rep_row);
            }
            out_columns.push_back(Column::from_vector(vals, DeviceType::CPU, gc));
        }
    }

    // 2. Evaluate aggregation expressions per group
    for (const auto& ex : agg_exprs) {
        std::vector<double> agg_vals(num_groups, 0.0);
        for (size_t g = 0; g < num_groups; ++g) {
            const auto& rows = group_rows[group_keys[g]];
            std::vector<uint64_t> u_rows(rows.begin(), rows.end());
            auto sub_tbl = openkl::relational::take(table, u_rows.data(), u_rows.size());
            auto col = ex->evaluate(*sub_tbl);
            agg_vals[g] = cell_double(*col, 0);
        }
        out_columns.push_back(Column::from_vector(agg_vals, DeviceType::CPU, ex->name()));
    }

    return Table::create(out_columns);
}

} // namespace expr
} // namespace openkl
