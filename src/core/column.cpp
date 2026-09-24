#include "openkl/column.hpp"
#include <sstream>
#include <iomanip>

namespace openkl {

Column::Column(DataType type,
               size_t length,
               std::shared_ptr<Buffer> data_buffer,
               std::shared_ptr<Buffer> null_bitmap,
               std::string name)
    : type_(type),
      length_(length),
      data_buffer_(std::move(data_buffer)),
      null_bitmap_(std::move(null_bitmap)),
      name_(std::move(name)) {}

std::shared_ptr<Column> Column::create(DataType type,
                                      size_t length,
                                      DeviceType device,
                                      const std::string& name) {
    size_t byte_size = length * data_type_size(type);
    auto buf = Buffer::create(byte_size, device);
    return std::make_shared<Column>(type, length, std::move(buf), nullptr, name);
}

template<typename T>
std::shared_ptr<Column> Column::from_vector(const std::vector<T>& vec,
                                           DeviceType device,
                                           const std::string& name) {
    DataType dt = DataType::Float32;
    if constexpr (std::is_same_v<T, float>) {
        dt = DataType::Float32;
    } else if constexpr (std::is_same_v<T, double>) {
        dt = DataType::Float64;
    } else if constexpr (std::is_same_v<T, int32_t>) {
        dt = DataType::Int32;
    } else if constexpr (std::is_same_v<T, int64_t>) {
        dt = DataType::Int64;
    } else if constexpr (std::is_same_v<T, uint8_t>) {
        dt = DataType::UInt8;
    }

    size_t byte_size = vec.size() * sizeof(T);
    auto buf = Buffer::from_data(vec.data(), byte_size, device);
    return std::make_shared<Column>(dt, vec.size(), std::move(buf), nullptr, name);
}

template<>
std::shared_ptr<Column> Column::from_vector<bool>(const std::vector<bool>& vec,
                                                 DeviceType device,
                                                 const std::string& name) {
    size_t length = vec.size();
    auto buf = Buffer::create(length * sizeof(uint8_t), device);
    uint8_t* dst = buf->as<uint8_t>();
    for (size_t i = 0; i < length; ++i) {
        dst[i] = vec[i] ? 1 : 0;
    }
    return std::make_shared<Column>(DataType::Bool, length, std::move(buf), nullptr, name);
}

// Explicit template instantiations
template std::shared_ptr<Column> Column::from_vector<float>(const std::vector<float>&, DeviceType, const std::string&);
template std::shared_ptr<Column> Column::from_vector<double>(const std::vector<double>&, DeviceType, const std::string&);
template std::shared_ptr<Column> Column::from_vector<int32_t>(const std::vector<int32_t>&, DeviceType, const std::string&);
template std::shared_ptr<Column> Column::from_vector<int64_t>(const std::vector<int64_t>&, DeviceType, const std::string&);
template std::shared_ptr<Column> Column::from_vector<uint8_t>(const std::vector<uint8_t>&, DeviceType, const std::string&);

std::string Column::to_string(size_t max_rows) const {
    std::ostringstream ss;
    size_t show_count = std::min(length_, max_rows);

    auto print_val = [&](size_t idx) {
        if (!data_buffer_ || !data_buffer_->data()) {
            ss << "null";
            return;
        }
        switch (type_) {
            case DataType::Float32:
                ss << reinterpret_cast<const float*>(data_buffer_->data())[idx];
                break;
            case DataType::Float64:
                ss << reinterpret_cast<const double*>(data_buffer_->data())[idx];
                break;
            case DataType::Int32:
                ss << reinterpret_cast<const int32_t*>(data_buffer_->data())[idx];
                break;
            case DataType::Int64:
                ss << reinterpret_cast<const int64_t*>(data_buffer_->data())[idx];
                break;
            case DataType::UInt8:
                ss << static_cast<int>(reinterpret_cast<const uint8_t*>(data_buffer_->data())[idx]);
                break;
            case DataType::Bool:
                ss << (reinterpret_cast<const uint8_t*>(data_buffer_->data())[idx] ? "true" : "false");
                break;
        }
    };

    for (size_t i = 0; i < show_count; ++i) {
        ss << std::setw(6) << i << "    ";
        print_val(i);
        ss << "\n";
    }

    if (length_ > show_count) {
        ss << "   ... (" << (length_ - show_count) << " more rows)\n";
    }

    ss << "Name: " << (name_.empty() ? "None" : name_)
       << ", Length: " << length_
       << ", dtype: " << data_type_name(type_)
       << ", device: " << device_type_name(device());

    return ss.str();
}

} // namespace openkl
