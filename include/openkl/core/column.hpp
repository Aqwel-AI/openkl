#pragma once

#include "openkl/core/types.hpp"
#include "openkl/core/buffer.hpp"
#include <memory>
#include <string>
#include <vector>

namespace openkl {

class Column {
public:
    Column(DataType type,
           size_t length,
           std::shared_ptr<Buffer> data_buffer,
           std::shared_ptr<Buffer> null_bitmap = nullptr,
           std::string name = "");

    Column(DataType type,
           size_t length,
           std::shared_ptr<Buffer> data_buffer,
           std::shared_ptr<Buffer> offsets_buffer,
           std::shared_ptr<Buffer> null_bitmap,
           std::string name);

    ~Column() = default;

    size_t size() const noexcept { return length_; }
    DataType type() const noexcept { return type_; }
    DeviceType device() const noexcept {
        return data_buffer_ ? data_buffer_->device() : DeviceType::CPU;
    }
    const std::string& name() const noexcept { return name_; }
    void set_name(const std::string& name) { name_ = name; }

    std::shared_ptr<Buffer> buffer() const noexcept { return data_buffer_; }
    std::shared_ptr<Buffer> offsets_buffer() const noexcept { return offsets_buffer_; }
    std::shared_ptr<Buffer> null_bitmap() const noexcept { return null_bitmap_; }
    void set_null_bitmap(std::shared_ptr<Buffer> bm) noexcept { null_bitmap_ = std::move(bm); }
    bool has_nulls() const noexcept { return null_bitmap_ != nullptr; }

    bool is_string() const noexcept { return type_ == DataType::String; }
    bool is_categorical() const noexcept { return type_ == DataType::Categorical; }
    bool is_vector() const noexcept { return type_ == DataType::Vector; }
    bool is_decimal() const noexcept { return type_ == DataType::Decimal128; }

    // Decimal layout accessors
    int32_t decimal_precision() const noexcept { return decimal_precision_; }
    int32_t decimal_scale() const noexcept { return decimal_scale_; }
    void set_decimal_metadata(int32_t precision, int32_t scale) noexcept {
        decimal_precision_ = precision;
        decimal_scale_ = scale;
    }

    // Vector layout accessors (N vectors of dimension D, dense Float32)
    size_t dimension() const noexcept { return vector_dim_; }
    void set_dimension(size_t dim) noexcept { vector_dim_ = dim; }
    const float* vector_data(size_t index) const noexcept {
        return (data_buffer_ && vector_dim_ > 0) ? (data<float>() + index * vector_dim_) : nullptr;
    }
    float* vector_data(size_t index) noexcept {
        return (data_buffer_ && vector_dim_ > 0) ? (data<float>() + index * vector_dim_) : nullptr;
    }

    // String layout accessors (Arrow format: contiguous UTF-8 bytes + int32 offsets)
    const int32_t* offsets() const noexcept {
        return offsets_buffer_ ? offsets_buffer_->as<int32_t>() : nullptr;
    }
    int32_t* offsets() noexcept {
        return offsets_buffer_ ? offsets_buffer_->as<int32_t>() : nullptr;
    }
    const uint8_t* raw_bytes() const noexcept {
        return data_buffer_ ? data_buffer_->as<uint8_t>() : nullptr;
    }
    std::string_view get_string(size_t index) const;

    // Categorical metadata
    const std::vector<std::string>& categories() const noexcept { return categories_; }
    void set_categories(std::vector<std::string> cats) { categories_ = std::move(cats); }
    bool is_ordered() const noexcept { return is_ordered_; }
    void set_ordered(bool ord) noexcept { is_ordered_ = ord; }

    template<typename T>
    T* data() noexcept {
        return data_buffer_ ? data_buffer_->as<T>() : nullptr;
    }

    template<typename T>
    const T* data() const noexcept {
        return data_buffer_ ? data_buffer_->as<T>() : nullptr;
    }

    // Factory methods
    static std::shared_ptr<Column> create(DataType type,
                                          size_t length,
                                          DeviceType device = DeviceType::CPU,
                                          const std::string& name = "");

    template<typename T>
    static std::shared_ptr<Column> from_vector(const std::vector<T>& vec,
                                               DeviceType device = DeviceType::CPU,
                                               const std::string& name = "");

    static std::shared_ptr<Column> from_strings(const std::vector<std::string>& strings,
                                                DeviceType device = DeviceType::CPU,
                                                const std::string& name = "");

    static std::shared_ptr<Column> from_categorical(const std::vector<std::string>& strings,
                                                    DeviceType device = DeviceType::CPU,
                                                    const std::string& name = "");

    static std::shared_ptr<Column> from_vectors(const std::vector<std::vector<float>>& vectors,
                                                DeviceType device = DeviceType::CPU,
                                                const std::string& name = "");

    static std::shared_ptr<Column> from_flat_vectors(const float* data,
                                                     size_t num_vectors,
                                                     size_t dim,
                                                     DeviceType device = DeviceType::CPU,
                                                     const std::string& name = "");

    static std::shared_ptr<Column> from_decimals(const __int128_t* data,
                                                 size_t length,
                                                 int32_t precision = 38,
                                                 int32_t scale = 2,
                                                 DeviceType device = DeviceType::CPU,
                                                 const std::string& name = "");

    std::vector<std::string> to_string_vector() const;

    std::string to_string(size_t max_rows = 10) const;

private:
    DataType type_;
    size_t length_;
    std::shared_ptr<Buffer> data_buffer_;
    std::shared_ptr<Buffer> offsets_buffer_;
    std::shared_ptr<Buffer> null_bitmap_;
    std::string name_;
    std::vector<std::string> categories_; // for DataType::Categorical
    bool is_ordered_ = false;             // for DataType::Categorical
    size_t vector_dim_ = 0;               // for DataType::Vector
    int32_t decimal_precision_ = 38;      // for DataType::Decimal128
    int32_t decimal_scale_ = 0;           // for DataType::Decimal128
};

} // namespace openkl
