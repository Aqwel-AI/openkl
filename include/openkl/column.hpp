#pragma once

#include "types.hpp"
#include "buffer.hpp"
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

    ~Column() = default;

    size_t size() const noexcept { return length_; }
    DataType type() const noexcept { return type_; }
    DeviceType device() const noexcept {
        return data_buffer_ ? data_buffer_->device() : DeviceType::CPU;
    }
    const std::string& name() const noexcept { return name_; }
    void set_name(const std::string& name) { name_ = name; }

    std::shared_ptr<Buffer> buffer() const noexcept { return data_buffer_; }
    std::shared_ptr<Buffer> null_bitmap() const noexcept { return null_bitmap_; }
    bool has_nulls() const noexcept { return null_bitmap_ != nullptr; }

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

    std::string to_string(size_t max_rows = 10) const;

private:
    DataType type_;
    size_t length_;
    std::shared_ptr<Buffer> data_buffer_;
    std::shared_ptr<Buffer> null_bitmap_;
    std::string name_;
};

} // namespace openkl
