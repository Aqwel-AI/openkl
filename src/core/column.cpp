#include "openkl/core/column.hpp"
#include <algorithm>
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
      offsets_buffer_(nullptr),
      null_bitmap_(std::move(null_bitmap)),
      name_(std::move(name)) {}

Column::Column(DataType type,
               size_t length,
               std::shared_ptr<Buffer> data_buffer,
               std::shared_ptr<Buffer> offsets_buffer,
               std::shared_ptr<Buffer> null_bitmap,
               std::string name)
    : type_(type),
      length_(length),
      data_buffer_(std::move(data_buffer)),
      offsets_buffer_(std::move(offsets_buffer)),
      null_bitmap_(std::move(null_bitmap)),
      name_(std::move(name)) {}

std::string_view Column::get_string(size_t index) const {
    if (index >= length_ || !data_buffer_) return {};
    if (type_ == DataType::String) {
        if (!offsets_buffer_) return {};
        const int32_t* offs = offsets();
        int32_t start = offs[index];
        int32_t end = offs[index + 1];
        const char* bytes = reinterpret_cast<const char*>(data_buffer_->data());
        return std::string_view(bytes + start, end - start);
    } else if (type_ == DataType::Categorical) {
        int32_t code = reinterpret_cast<const int32_t*>(data_buffer_->data())[index];
        if (code >= 0 && static_cast<size_t>(code) < categories_.size()) {
            return std::string_view(categories_[code]);
        }
    }
    return {};
}

std::shared_ptr<Column> Column::from_strings(const std::vector<std::string>& strings,
                                            DeviceType device,
                                            const std::string& name) {
    size_t length = strings.size();
    size_t total_bytes = 0;
    for (const auto& s : strings) {
        total_bytes += s.size();
    }

    auto offsets_buf = Buffer::create((length + 1) * sizeof(int32_t), device);
    int32_t* offs = offsets_buf->as<int32_t>();

    auto data_buf = Buffer::create(std::max(total_bytes, size_t(1)), device);
    char* dst = reinterpret_cast<char*>(data_buf->data());

    int32_t current_offset = 0;
    offs[0] = 0;
    for (size_t i = 0; i < length; ++i) {
        const auto& s = strings[i];
        if (!s.empty()) {
            std::memcpy(dst + current_offset, s.data(), s.size());
        }
        current_offset += static_cast<int32_t>(s.size());
        offs[i + 1] = current_offset;
    }

    return std::make_shared<Column>(DataType::String, length, std::move(data_buf), std::move(offsets_buf), nullptr, name);
}

std::shared_ptr<Column> Column::from_categorical(const std::vector<std::string>& strings,
                                                DeviceType device,
                                                const std::string& name) {
    size_t length = strings.size();
    std::unordered_map<std::string, int32_t> cat_map;
    std::vector<std::string> cats;
    std::vector<int32_t> codes(length);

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

    auto col = from_vector(codes, device, name);
    auto cat_col = std::make_shared<Column>(DataType::Categorical, length, col->buffer(), nullptr, name);
    cat_col->set_categories(std::move(cats));
    return cat_col;
}

std::shared_ptr<Column> Column::from_vectors(const std::vector<std::vector<float>>& vectors,
                                            DeviceType device,
                                            const std::string& name) {
    size_t length = vectors.size();
    if (length == 0) {
        auto col = std::make_shared<Column>(DataType::Vector, 0, Buffer::create(0, device), nullptr, name);
        col->set_dimension(0);
        return col;
    }

    size_t dim = vectors[0].size();
    for (size_t i = 1; i < length; ++i) {
        if (vectors[i].size() != dim) {
            throw std::runtime_error("All vectors in Column must have identical dimension. Expected " +
                                     std::to_string(dim) + ", got " + std::to_string(vectors[i].size()));
        }
    }

    size_t total_elements = length * dim;
    auto buf = Buffer::create(total_elements * sizeof(float), device);
    float* dst = buf->as<float>();

    for (size_t i = 0; i < length; ++i) {
        if (dim > 0) {
            std::memcpy(dst + i * dim, vectors[i].data(), dim * sizeof(float));
        }
    }

    auto col = std::make_shared<Column>(DataType::Vector, length, std::move(buf), nullptr, name);
    col->set_dimension(dim);
    return col;
}

std::shared_ptr<Column> Column::from_flat_vectors(const float* data,
                                                 size_t num_vectors,
                                                 size_t dim,
                                                 DeviceType device,
                                                 const std::string& name) {
    size_t total_elements = num_vectors * dim;
    auto buf = Buffer::from_data(data, total_elements * sizeof(float), device);
    auto col = std::make_shared<Column>(DataType::Vector, num_vectors, std::move(buf), nullptr, name);
    col->set_dimension(dim);
    return col;
}

std::vector<std::string> Column::to_string_vector() const {
    std::vector<std::string> res;
    res.reserve(length_);
    for (size_t i = 0; i < length_; ++i) {
        res.emplace_back(get_string(i));
    }
    return res;
}

std::shared_ptr<Column> Column::from_decimals(const __int128_t* data,
                                             size_t length,
                                             int32_t precision,
                                             int32_t scale,
                                             DeviceType device,
                                             const std::string& name) {
    auto buf = Buffer::from_data(data, length * sizeof(__int128_t), device);
    auto col = std::make_shared<Column>(DataType::Decimal128, length, std::move(buf), nullptr, name);
    col->set_decimal_metadata(precision, scale);
    return col;
}

std::shared_ptr<Column> Column::create(DataType type,
                                      size_t length,
                                      DeviceType device,
                                      const std::string& name) {
    if (type == DataType::String) {
        auto offsets_buf = Buffer::create((length + 1) * sizeof(int32_t), device);
        std::memset(offsets_buf->data(), 0, (length + 1) * sizeof(int32_t));
        auto data_buf = Buffer::create(1, device);
        return std::make_shared<Column>(type, length, std::move(data_buf), std::move(offsets_buf), nullptr, name);
    }
    size_t byte_size = length * data_type_size(type);
    auto buf = Buffer::create(byte_size, device);
    auto col = std::make_shared<Column>(type, length, std::move(buf), nullptr, name);
    if (type == DataType::Decimal128) {
        col->set_decimal_metadata(38, 2);
    }
    return col;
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
            case DataType::String:
                ss << "\"" << get_string(idx) << "\"";
                break;
            case DataType::Categorical:
                ss << "'" << get_string(idx) << "'";
                break;
            case DataType::Timestamp:
                ss << reinterpret_cast<const int64_t*>(data_buffer_->data())[idx];
                break;
            case DataType::Vector: {
                ss << "[";
                size_t dim = vector_dim_;
                const float* v = vector_data(idx);
                size_t print_d = std::min(dim, size_t(4));
                for (size_t d = 0; d < print_d; ++d) {
                    if (d > 0) ss << ", ";
                    ss << v[d];
                }
                if (dim > print_d) {
                    ss << ", ... (" << dim << " dims)";
                }
                ss << "]";
                break;
            }
            case DataType::Decimal128: {
                __int128_t val = reinterpret_cast<const __int128_t*>(data_buffer_->data())[idx];
                bool is_neg = (val < 0);
                __int128_t abs_v = is_neg ? -val : val;
                __int128_t p10 = 1;
                for (int s = 0; s < decimal_scale_; ++s) p10 *= 10;
                __int128_t int_part = (decimal_scale_ > 0) ? (abs_v / p10) : abs_v;
                __int128_t frac_part = (decimal_scale_ > 0) ? (abs_v % p10) : 0;
                std::string int_s;
                if (int_part == 0) int_s = "0";
                else {
                    __int128_t tmp = int_part;
                    while (tmp > 0) {
                        int_s += static_cast<char>('0' + (tmp % 10));
                        tmp /= 10;
                    }
                    std::reverse(int_s.begin(), int_s.end());
                }
                if (is_neg) ss << "-";
                ss << int_s;
                if (decimal_scale_ > 0) {
                    std::string frac_s;
                    __int128_t tmp = frac_part;
                    for (int s = 0; s < decimal_scale_; ++s) {
                        frac_s += static_cast<char>('0' + (tmp % 10));
                        tmp /= 10;
                    }
                    std::reverse(frac_s.begin(), frac_s.end());
                    ss << "." << frac_s;
                }
                break;
            }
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

