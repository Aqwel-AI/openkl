#pragma once

#include "openkl/analytics/expr.hpp"
#include <algorithm>
#include <stdexcept>

namespace openkl {

// One instance per iterator. Only limits and the source cursor survive a batch.
class BatchPipeline {
    using Expressions = std::vector<std::shared_ptr<expr::ExprNode>>;
    enum class Kind { Filter, Project, Extend, Limit };
    struct Stage {
        Kind kind;
        Expressions expressions;
        size_t remaining = 0;
    };
    std::vector<Stage> stages_;
    size_t batch_size_;
    size_t offset_ = 0;
    bool done_ = false;

public:
    explicit BatchPipeline(size_t batch_size) : batch_size_(batch_size) {
        if (!batch_size) throw std::invalid_argument("Batch size must be positive");
    }

    void filter(std::shared_ptr<expr::ExprNode> predicate) {
        if (!predicate) throw std::invalid_argument("Missing predicate");
        stages_.push_back({Kind::Filter, {std::move(predicate)}});
    }

    void project(Expressions expressions, bool extend) {
        if (expressions.empty() || std::find(expressions.begin(), expressions.end(), nullptr) != expressions.end())
            throw std::invalid_argument("Expected nonempty batch expressions");
        stages_.push_back({extend ? Kind::Extend : Kind::Project, std::move(expressions)});
    }

    void limit(size_t count) {
        stages_.push_back({Kind::Limit, {}, count});
        done_ |= count == 0;
    }

    bool done() const { return done_; }

    std::shared_ptr<Table> run(std::shared_ptr<Table> batch) {
        if (!batch || batch->num_rows() > batch_size_ || done_)
            throw std::invalid_argument("Invalid batch or exhausted pipeline");
        for (auto& stage : stages_) {
            if (!batch->num_rows()) break;
            switch (stage.kind) {
                case Kind::Filter: {
                    auto mask = stage.expressions.front()->evaluate(*batch);
                    if (mask->type() != DataType::Bool && mask->type() != DataType::UInt8)
                        throw std::invalid_argument("Native filter requires a boolean predicate");
                    batch = batch->filter(*mask);
                    break;
                }
                case Kind::Project:
                    batch = expr::select(*batch, stage.expressions);
                    break;
                case Kind::Extend:
                    batch = expr::with_columns(*batch, stage.expressions);
                    break;
                case Kind::Limit:
                    if (batch->num_rows() > stage.remaining)
                        batch = batch->slice(0, stage.remaining);
                    stage.remaining -= batch->num_rows();
                    done_ |= stage.remaining == 0;
                    break;
            }
        }
        return batch;
    }

    // Pull in-memory input directly. Skip empty outputs without a Python round trip.
    std::shared_ptr<Table> next(const Table& source) {
        while (!done_ && offset_ < source.num_rows()) {
            auto batch = source.slice(offset_, batch_size_);
            offset_ += batch->num_rows();
            auto result = run(std::move(batch));
            if (result->num_rows()) return result;
        }
        done_ = true;
        return nullptr;
    }
};

} // namespace openkl
