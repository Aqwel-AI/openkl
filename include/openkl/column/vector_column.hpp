#pragma once

#include "openkl/core/column.hpp"
#include "openkl/kernels/vector_distance.hpp"
#include <memory>
#include <string>
#include <vector>

namespace openkl {

/**
 * First-Class Vector Column for High-Dimensional Embeddings (Phase 303).
 * Wraps contiguous 2D float32 buffers with fused SIMD / Metal hardware acceleration.
 */
class VectorColumn {
public:
    VectorColumn(std::shared_ptr<Column> col);
    VectorColumn(size_t num_vectors, size_t dim, DeviceType device = DeviceType::CPU, const std::string& name = "");

    static std::shared_ptr<VectorColumn> create(
        size_t num_vectors,
        size_t dim,
        DeviceType device = DeviceType::CPU,
        const std::string& name = ""
    );

    static std::shared_ptr<VectorColumn> from_column(std::shared_ptr<Column> col);

    static std::shared_ptr<VectorColumn> from_data(
        const float* data,
        size_t num_vectors,
        size_t dim,
        DeviceType device = DeviceType::CPU,
        const std::string& name = ""
    );

    size_t num_vectors() const noexcept;
    size_t dimension() const noexcept;
    size_t size() const noexcept { return num_vectors(); }

    const float* raw_data() const noexcept;
    float* raw_data() noexcept;

    const float* vector_at(size_t index) const;
    float* vector_at(size_t index);

    std::shared_ptr<Column> to_column() const { return col_; }
    std::shared_ptr<Column> column() const { return col_; }

    const std::string& name() const { return col_ ? col_->name() : name_; }
    void set_name(const std::string& name) {
        name_ = name;
        if (col_) col_->set_name(name);
    }

    DeviceType device() const { return col_ ? col_->device() : DeviceType::CPU; }

    // Fused distance computation across all vectors in the column
    std::vector<float> compute_similarity(
        const float* query,
        size_t dim,
        const std::string& metric = "cosine"
    ) const;

    // Fused Top-K retrieval
    std::vector<kernels::TopKEntry> search_top_k(
        const float* query,
        size_t dim,
        size_t k,
        const std::string& metric = "cosine",
        const uint8_t* mask = nullptr
    ) const;

private:
    std::shared_ptr<Column> col_;
    std::string name_;
    size_t dim_{0};
    size_t num_vectors_{0};
};

} // namespace openkl
