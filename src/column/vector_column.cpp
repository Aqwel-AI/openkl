#include "openkl/column/vector_column.hpp"
#include <stdexcept>

namespace openkl {

VectorColumn::VectorColumn(std::shared_ptr<Column> col) : col_(std::move(col)) {
    if (!col_) {
        throw std::invalid_argument("VectorColumn: column pointer cannot be null");
    }
    if (col_->type() != DataType::Vector) {
        throw std::invalid_argument("VectorColumn: underlying column must have DataType::Vector");
    }
    num_vectors_ = col_->size();
    dim_ = col_->dimension();
    name_ = col_->name();
}

VectorColumn::VectorColumn(size_t num_vectors, size_t dim, DeviceType device, const std::string& name)
    : name_(name), dim_(dim), num_vectors_(num_vectors) {
    size_t total_elements = num_vectors * dim;
    auto buf = Buffer::create(total_elements * sizeof(float), device);
    col_ = std::make_shared<Column>(DataType::Vector, num_vectors, std::move(buf), nullptr, name);
    col_->set_dimension(dim);
}

std::shared_ptr<VectorColumn> VectorColumn::create(
    size_t num_vectors,
    size_t dim,
    DeviceType device,
    const std::string& name
) {
    return std::make_shared<VectorColumn>(num_vectors, dim, device, name);
}

std::shared_ptr<VectorColumn> VectorColumn::from_column(std::shared_ptr<Column> col) {
    return std::make_shared<VectorColumn>(std::move(col));
}

std::shared_ptr<VectorColumn> VectorColumn::from_data(
    const float* data,
    size_t num_vectors,
    size_t dim,
    DeviceType device,
    const std::string& name
) {
    auto col = Column::from_flat_vectors(data, num_vectors, dim, device, name);
    return std::make_shared<VectorColumn>(std::move(col));
}

size_t VectorColumn::num_vectors() const noexcept {
    return col_ ? col_->size() : num_vectors_;
}

size_t VectorColumn::dimension() const noexcept {
    return col_ ? col_->dimension() : dim_;
}

const float* VectorColumn::raw_data() const noexcept {
    return (col_ && col_->buffer()) ? col_->data<float>() : nullptr;
}

float* VectorColumn::raw_data() noexcept {
    return (col_ && col_->buffer()) ? col_->data<float>() : nullptr;
}

const float* VectorColumn::vector_at(size_t index) const {
    if (index >= num_vectors()) {
        throw std::out_of_range("VectorColumn::vector_at: index out of bounds");
    }
    return col_->vector_data(index);
}

float* VectorColumn::vector_at(size_t index) {
    if (index >= num_vectors()) {
        throw std::out_of_range("VectorColumn::vector_at: index out of bounds");
    }
    return col_->vector_data(index);
}

std::vector<float> VectorColumn::compute_similarity(
    const float* query,
    size_t dim,
    const std::string& metric
) const {
    if (dim != dimension()) {
        throw std::invalid_argument("VectorColumn::compute_similarity: query dim (" +
                                    std::to_string(dim) + ") != column dim (" +
                                    std::to_string(dimension()) + ")");
    }
    size_t n = num_vectors();
    std::vector<float> scores(n);
    if (n == 0) return scores;

    auto m = kernels::parse_metric(metric);
    kernels::compute_batch_distances(query, raw_data(), n, dim, m, scores.data(), nullptr);
    return scores;
}

std::vector<kernels::TopKEntry> VectorColumn::search_top_k(
    const float* query,
    size_t dim,
    size_t k,
    const std::string& metric,
    const uint8_t* mask
) const {
    if (dim != dimension()) {
        throw std::invalid_argument("VectorColumn::search_top_k: query dim (" +
                                    std::to_string(dim) + ") != column dim (" +
                                    std::to_string(dimension()) + ")");
    }
    size_t n = num_vectors();
    if (n == 0 || k == 0) return {};

    auto m = kernels::parse_metric(metric);
    return kernels::select_top_k(query, raw_data(), n, dim, k, m, mask);
}

} // namespace openkl
