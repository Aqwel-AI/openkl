#include "openkl/core/nested.hpp"
#include <fstream>
#include <sstream>
#include <cmath>
#include <algorithm>
#include <cctype>

namespace openkl {
namespace nested {

// ==============================================================================
// 1. ListColumn Implementation
// ==============================================================================

ListColumn::ListColumn(const std::string& name,
                       std::vector<uint32_t> offsets,
                       std::shared_ptr<Column> values)
    : name_(name), offsets_(std::move(offsets)), values_(std::move(values)) {
    if (offsets_.empty()) {
        offsets_.push_back(0);
    }
}

std::shared_ptr<ListColumn> ListColumn::from_int64s(const std::string& name, const std::vector<std::vector<int64_t>>& data) {
    std::vector<uint32_t> offsets;
    offsets.reserve(data.size() + 1);
    offsets.push_back(0);

    size_t total_elements = 0;
    for (const auto& row : data) {
        total_elements += row.size();
        offsets.push_back(static_cast<uint32_t>(total_elements));
    }

    std::vector<int64_t> flat;
    flat.reserve(total_elements);
    for (const auto& row : data) {
        flat.insert(flat.end(), row.begin(), row.end());
    }

    auto val_col = Column::from_vector(flat, DeviceType::CPU, name + ".elements");
    return std::make_shared<ListColumn>(name, std::move(offsets), val_col);
}

std::shared_ptr<ListColumn> ListColumn::from_doubles(const std::string& name, const std::vector<std::vector<double>>& data) {
    std::vector<uint32_t> offsets;
    offsets.reserve(data.size() + 1);
    offsets.push_back(0);

    size_t total_elements = 0;
    for (const auto& row : data) {
        total_elements += row.size();
        offsets.push_back(static_cast<uint32_t>(total_elements));
    }

    std::vector<double> flat;
    flat.reserve(total_elements);
    for (const auto& row : data) {
        flat.insert(flat.end(), row.begin(), row.end());
    }

    auto val_col = Column::from_vector(flat, DeviceType::CPU, name + ".elements");
    return std::make_shared<ListColumn>(name, std::move(offsets), val_col);
}

std::shared_ptr<ListColumn> ListColumn::from_strings(const std::string& name, const std::vector<std::vector<std::string>>& data) {
    std::vector<uint32_t> offsets;
    offsets.reserve(data.size() + 1);
    offsets.push_back(0);

    size_t total_elements = 0;
    for (const auto& row : data) {
        total_elements += row.size();
        offsets.push_back(static_cast<uint32_t>(total_elements));
    }

    std::vector<std::string> flat;
    flat.reserve(total_elements);
    for (const auto& row : data) {
        flat.insert(flat.end(), row.begin(), row.end());
    }

    auto val_col = Column::from_strings(flat, DeviceType::CPU, name + ".elements");
    return std::make_shared<ListColumn>(name, std::move(offsets), val_col);
}

std::shared_ptr<Column> ListColumn::lengths() const {
    size_t n = size();
    std::vector<int64_t> lens(n, 0);
    for (size_t i = 0; i < n; ++i) {
        lens[i] = static_cast<int64_t>(offsets_[i + 1] - offsets_[i]);
    }
    return Column::from_vector(lens, DeviceType::CPU, name_ + ".len");
}

std::shared_ptr<Column> ListColumn::get(int64_t index) const {
    size_t n = size();
    if (!values_) {
        std::vector<int64_t> empty(n, 0);
        return Column::from_vector(empty, DeviceType::CPU, name_ + ".item");
    }

    DataType dtype = values_->type();
    switch (dtype) {
        case DataType::Int64: {
            const int64_t* src = values_->data<int64_t>();
            std::vector<int64_t> out(n, 0);
            for (size_t i = 0; i < n; ++i) {
                int64_t len = static_cast<int64_t>(offsets_[i + 1] - offsets_[i]);
                int64_t eff_idx = index >= 0 ? index : (len + index);
                if (eff_idx >= 0 && eff_idx < len) {
                    out[i] = src[offsets_[i] + eff_idx];
                }
            }
            return Column::from_vector(out, DeviceType::CPU, name_ + ".item");
        }
        case DataType::Int32: {
            const int32_t* src = values_->data<int32_t>();
            std::vector<int32_t> out(n, 0);
            for (size_t i = 0; i < n; ++i) {
                int64_t len = static_cast<int64_t>(offsets_[i + 1] - offsets_[i]);
                int64_t eff_idx = index >= 0 ? index : (len + index);
                if (eff_idx >= 0 && eff_idx < len) {
                    out[i] = src[offsets_[i] + eff_idx];
                }
            }
            return Column::from_vector(out, DeviceType::CPU, name_ + ".item");
        }
        case DataType::Float64: {
            const double* src = values_->data<double>();
            std::vector<double> out(n, std::nan(""));
            for (size_t i = 0; i < n; ++i) {
                int64_t len = static_cast<int64_t>(offsets_[i + 1] - offsets_[i]);
                int64_t eff_idx = index >= 0 ? index : (len + index);
                if (eff_idx >= 0 && eff_idx < len) {
                    out[i] = src[offsets_[i] + eff_idx];
                }
            }
            return Column::from_vector(out, DeviceType::CPU, name_ + ".item");
        }
        case DataType::Float32: {
            const float* src = values_->data<float>();
            std::vector<float> out(n, std::nanf(""));
            for (size_t i = 0; i < n; ++i) {
                int64_t len = static_cast<int64_t>(offsets_[i + 1] - offsets_[i]);
                int64_t eff_idx = index >= 0 ? index : (len + index);
                if (eff_idx >= 0 && eff_idx < len) {
                    out[i] = src[offsets_[i] + eff_idx];
                }
            }
            return Column::from_vector(out, DeviceType::CPU, name_ + ".item");
        }
        case DataType::String:
        default: {
            std::vector<std::string> out(n, "");
            for (size_t i = 0; i < n; ++i) {
                int64_t len = static_cast<int64_t>(offsets_[i + 1] - offsets_[i]);
                int64_t eff_idx = index >= 0 ? index : (len + index);
                if (eff_idx >= 0 && eff_idx < len) {
                    out[i] = std::string(values_->get_string(offsets_[i] + eff_idx));
                }
            }
            return Column::from_strings(out, DeviceType::CPU, name_ + ".item");
        }
    }
}

std::shared_ptr<Column> ListColumn::contains_int(int64_t target) const {
    size_t n = size();
    std::vector<uint8_t> matched(n, 0);
    if (!values_) return Column::from_vector(matched, DeviceType::CPU, name_ + ".contains");

    if (values_->type() == DataType::Int64) {
        const int64_t* src = values_->data<int64_t>();
        for (size_t i = 0; i < n; ++i) {
            uint32_t start = offsets_[i];
            uint32_t end = offsets_[i + 1];
            for (uint32_t k = start; k < end; ++k) {
                if (src[k] == target) {
                    matched[i] = 1;
                    break;
                }
            }
        }
    } else if (values_->type() == DataType::Int32) {
        const int32_t* src = values_->data<int32_t>();
        for (size_t i = 0; i < n; ++i) {
            uint32_t start = offsets_[i];
            uint32_t end = offsets_[i + 1];
            for (uint32_t k = start; k < end; ++k) {
                if (static_cast<int64_t>(src[k]) == target) {
                    matched[i] = 1;
                    break;
                }
            }
        }
    }
    return Column::from_vector(matched, DeviceType::CPU, name_ + ".contains");
}

std::shared_ptr<Column> ListColumn::contains_double(double target) const {
    size_t n = size();
    std::vector<uint8_t> matched(n, 0);
    if (!values_) return Column::from_vector(matched, DeviceType::CPU, name_ + ".contains");

    if (values_->type() == DataType::Float64) {
        const double* src = values_->data<double>();
        for (size_t i = 0; i < n; ++i) {
            uint32_t start = offsets_[i];
            uint32_t end = offsets_[i + 1];
            for (uint32_t k = start; k < end; ++k) {
                if (std::abs(src[k] - target) < 1e-9) {
                    matched[i] = 1;
                    break;
                }
            }
        }
    } else if (values_->type() == DataType::Float32) {
        const float* src = values_->data<float>();
        for (size_t i = 0; i < n; ++i) {
            uint32_t start = offsets_[i];
            uint32_t end = offsets_[i + 1];
            for (uint32_t k = start; k < end; ++k) {
                if (std::abs(static_cast<double>(src[k]) - target) < 1e-6) {
                    matched[i] = 1;
                    break;
                }
            }
        }
    }
    return Column::from_vector(matched, DeviceType::CPU, name_ + ".contains");
}

std::shared_ptr<Column> ListColumn::contains_string(const std::string& target) const {
    size_t n = size();
    std::vector<uint8_t> matched(n, 0);
    if (!values_) return Column::from_vector(matched, DeviceType::CPU, name_ + ".contains");

    for (size_t i = 0; i < n; ++i) {
        uint32_t start = offsets_[i];
        uint32_t end = offsets_[i + 1];
        for (uint32_t k = start; k < end; ++k) {
            if (values_->get_string(k) == target) {
                matched[i] = 1;
                break;
            }
        }
    }
    return Column::from_vector(matched, DeviceType::CPU, name_ + ".contains");
}

std::shared_ptr<ListColumn> ListColumn::slice(int64_t offset, int64_t length) const {
    size_t n = size();
    std::vector<uint32_t> new_offsets;
    new_offsets.reserve(n + 1);
    new_offsets.push_back(0);

    size_t total_out = 0;
    std::vector<size_t> gather_indices;

    for (size_t i = 0; i < n; ++i) {
        int64_t row_len = static_cast<int64_t>(offsets_[i + 1] - offsets_[i]);
        int64_t start = offset >= 0 ? offset : (row_len + offset);
        if (start < 0) start = 0;

        int64_t take_cnt = 0;
        if (start < row_len && length > 0) {
            take_cnt = std::min(length, row_len - start);
            for (int64_t k = 0; k < take_cnt; ++k) {
                gather_indices.push_back(offsets_[i] + start + k);
            }
        }
        total_out += take_cnt;
        new_offsets.push_back(static_cast<uint32_t>(total_out));
    }

    std::shared_ptr<Column> new_values;
    if (!values_ || gather_indices.empty()) {
        std::vector<double> dummy;
        new_values = Column::from_vector(dummy, DeviceType::CPU, name_ + ".elements");
    } else {
        DataType dt = values_->type();
        if (dt == DataType::Int64) {
            const int64_t* src = values_->data<int64_t>();
            std::vector<int64_t> out(gather_indices.size());
            for (size_t idx = 0; idx < gather_indices.size(); ++idx) {
                out[idx] = src[gather_indices[idx]];
            }
            new_values = Column::from_vector(out, DeviceType::CPU, name_ + ".elements");
        } else if (dt == DataType::Float64) {
            const double* src = values_->data<double>();
            std::vector<double> out(gather_indices.size());
            for (size_t idx = 0; idx < gather_indices.size(); ++idx) {
                out[idx] = src[gather_indices[idx]];
            }
            new_values = Column::from_vector(out, DeviceType::CPU, name_ + ".elements");
        } else {
            std::vector<std::string> out(gather_indices.size());
            for (size_t idx = 0; idx < gather_indices.size(); ++idx) {
                out[idx] = std::string(values_->get_string(gather_indices[idx]));
            }
            new_values = Column::from_strings(out, DeviceType::CPU, name_ + ".elements");
        }
    }

    return std::make_shared<ListColumn>(name_, std::move(new_offsets), new_values);
}

std::shared_ptr<Column> ListColumn::sum() const {
    size_t n = size();
    std::vector<double> out(n, 0.0);
    if (!values_) return Column::from_vector(out, DeviceType::CPU, name_ + ".sum");

    DataType dt = values_->type();
    for (size_t i = 0; i < n; ++i) {
        uint32_t start = offsets_[i];
        uint32_t end = offsets_[i + 1];
        double s = 0.0;
        if (dt == DataType::Int64) {
            const int64_t* src = values_->data<int64_t>();
            for (uint32_t k = start; k < end; ++k) s += static_cast<double>(src[k]);
        } else if (dt == DataType::Float64) {
            const double* src = values_->data<double>();
            for (uint32_t k = start; k < end; ++k) s += src[k];
        } else if (dt == DataType::Int32) {
            const int32_t* src = values_->data<int32_t>();
            for (uint32_t k = start; k < end; ++k) s += static_cast<double>(src[k]);
        }
        out[i] = s;
    }
    return Column::from_vector(out, DeviceType::CPU, name_ + ".sum");
}

std::shared_ptr<Column> ListColumn::mean() const {
    size_t n = size();
    std::vector<double> out(n, std::nan(""));
    if (!values_) return Column::from_vector(out, DeviceType::CPU, name_ + ".mean");

    DataType dt = values_->type();
    for (size_t i = 0; i < n; ++i) {
        uint32_t start = offsets_[i];
        uint32_t end = offsets_[i + 1];
        size_t cnt = end - start;
        if (cnt == 0) continue;

        double s = 0.0;
        if (dt == DataType::Int64) {
            const int64_t* src = values_->data<int64_t>();
            for (uint32_t k = start; k < end; ++k) s += static_cast<double>(src[k]);
        } else if (dt == DataType::Float64) {
            const double* src = values_->data<double>();
            for (uint32_t k = start; k < end; ++k) s += src[k];
        } else if (dt == DataType::Int32) {
            const int32_t* src = values_->data<int32_t>();
            for (uint32_t k = start; k < end; ++k) s += static_cast<double>(src[k]);
        }
        out[i] = s / static_cast<double>(cnt);
    }
    return Column::from_vector(out, DeviceType::CPU, name_ + ".mean");
}

std::shared_ptr<Column> ListColumn::min() const {
    size_t n = size();
    std::vector<double> out(n, std::nan(""));
    if (!values_) return Column::from_vector(out, DeviceType::CPU, name_ + ".min");

    DataType dt = values_->type();
    for (size_t i = 0; i < n; ++i) {
        uint32_t start = offsets_[i];
        uint32_t end = offsets_[i + 1];
        if (start == end) continue;

        double m = 1e300;
        if (dt == DataType::Int64) {
            const int64_t* src = values_->data<int64_t>();
            for (uint32_t k = start; k < end; ++k) m = std::min(m, static_cast<double>(src[k]));
        } else if (dt == DataType::Float64) {
            const double* src = values_->data<double>();
            for (uint32_t k = start; k < end; ++k) m = std::min(m, src[k]);
        }
        out[i] = m;
    }
    return Column::from_vector(out, DeviceType::CPU, name_ + ".min");
}

std::shared_ptr<Column> ListColumn::max() const {
    size_t n = size();
    std::vector<double> out(n, std::nan(""));
    if (!values_) return Column::from_vector(out, DeviceType::CPU, name_ + ".max");

    DataType dt = values_->type();
    for (size_t i = 0; i < n; ++i) {
        uint32_t start = offsets_[i];
        uint32_t end = offsets_[i + 1];
        if (start == end) continue;

        double m = -1e300;
        if (dt == DataType::Int64) {
            const int64_t* src = values_->data<int64_t>();
            for (uint32_t k = start; k < end; ++k) m = std::max(m, static_cast<double>(src[k]));
        } else if (dt == DataType::Float64) {
            const double* src = values_->data<double>();
            for (uint32_t k = start; k < end; ++k) m = std::max(m, src[k]);
        }
        out[i] = m;
    }
    return Column::from_vector(out, DeviceType::CPU, name_ + ".max");
}

std::vector<std::string> ListColumn::get_as_strings(size_t row) const {
    std::vector<std::string> res;
    if (row >= size() || !values_) return res;

    uint32_t start = offsets_[row];
    uint32_t end = offsets_[row + 1];
    res.reserve(end - start);

    DataType dt = values_->type();
    for (uint32_t k = start; k < end; ++k) {
        if (dt == DataType::Int64) {
            res.push_back(std::to_string(values_->data<int64_t>()[k]));
        } else if (dt == DataType::Float64) {
            res.push_back(std::to_string(values_->data<double>()[k]));
        } else if (dt == DataType::Int32) {
            res.push_back(std::to_string(values_->data<int32_t>()[k]));
        } else {
            res.push_back(std::string(values_->get_string(k)));
        }
    }
    return res;
}

std::string ListColumn::to_string(size_t max_rows) const {
    std::ostringstream ss;
    ss << "ListColumn('" << name_ << "', length=" << size() << ") [\n";
    size_t limit = std::min(size(), max_rows);
    for (size_t i = 0; i < limit; ++i) {
        auto items = get_as_strings(i);
        ss << "  [";
        for (size_t j = 0; j < items.size(); ++j) {
            ss << items[j] << (j + 1 < items.size() ? ", " : "");
        }
        ss << "]\n";
    }
    if (size() > limit) {
        ss << "  ... (" << (size() - limit) << " more rows)\n";
    }
    ss << "]";
    return ss.str();
}

// ==============================================================================
// 2. StructColumn Implementation
// ==============================================================================

StructColumn::StructColumn(const std::string& name, std::vector<std::shared_ptr<Column>> fields)
    : name_(name), fields_(std::move(fields)) {
    for (size_t i = 0; i < fields_.size(); ++i) {
        field_map_[fields_[i]->name()] = i;
    }
}

size_t StructColumn::size() const noexcept {
    return fields_.empty() ? 0 : fields_[0]->size();
}

std::vector<std::string> StructColumn::field_names() const {
    std::vector<std::string> names;
    names.reserve(fields_.size());
    for (const auto& f : fields_) {
        names.push_back(f->name());
    }
    return names;
}

std::shared_ptr<Column> StructColumn::field(const std::string& field_name) const {
    auto it = field_map_.find(field_name);
    if (it == field_map_.end()) {
        throw std::invalid_argument("StructColumn '" + name_ + "' has no field '" + field_name + "'");
    }
    return fields_[it->second];
}

std::shared_ptr<Column> StructColumn::field(size_t idx) const {
    if (idx >= fields_.size()) {
        throw std::out_of_range("StructColumn field index out of range");
    }
    return fields_[idx];
}

bool StructColumn::has_field(const std::string& field_name) const {
    return field_map_.find(field_name) != field_map_.end();
}

std::shared_ptr<Table> StructColumn::unnest(const std::string& prefix) const {
    std::vector<std::shared_ptr<Column>> cols;
    cols.reserve(fields_.size());
    for (const auto& f : fields_) {
        std::string new_name = prefix.empty() ? f->name() : (prefix + "_" + f->name());
        // Clone with new name
        switch (f->type()) {
            case DataType::Int64: {
                std::vector<int64_t> vec(f->data<int64_t>(), f->data<int64_t>() + f->size());
                cols.push_back(Column::from_vector(vec, DeviceType::CPU, new_name));
                break;
            }
            case DataType::Float64: {
                std::vector<double> vec(f->data<double>(), f->data<double>() + f->size());
                cols.push_back(Column::from_vector(vec, DeviceType::CPU, new_name));
                break;
            }
            case DataType::Int32: {
                std::vector<int32_t> vec(f->data<int32_t>(), f->data<int32_t>() + f->size());
                cols.push_back(Column::from_vector(vec, DeviceType::CPU, new_name));
                break;
            }
            case DataType::Float32: {
                std::vector<float> vec(f->data<float>(), f->data<float>() + f->size());
                cols.push_back(Column::from_vector(vec, DeviceType::CPU, new_name));
                break;
            }
            default: {
                std::vector<std::string> vec;
                vec.reserve(f->size());
                for (size_t r = 0; r < f->size(); ++r) {
                    vec.push_back(std::string(f->get_string(r)));
                }
                cols.push_back(Column::from_strings(vec, DeviceType::CPU, new_name));
                break;
            }
        }
    }
    return Table::create(cols);
}

std::string StructColumn::to_string(size_t /*max_rows*/) const {
    std::ostringstream ss;
    ss << "StructColumn('" << name_ << "', fields=[";
    for (size_t f = 0; f < fields_.size(); ++f) {
        ss << fields_[f]->name() << (f + 1 < fields_.size() ? ", " : "");
    }
    ss << "], length=" << size() << ")";
    return ss.str();
}

// ==============================================================================
// 3. Fast JSON / NDJSON Parser & Unnest Engine
// ==============================================================================

namespace {

// Lightweight JSON token scanner
enum class JsonType { Null, Bool, Number, String, Array, Object };

struct JsonValue {
    JsonType type = JsonType::Null;
    bool b_val = false;
    double num_val = 0.0;
    bool is_int = false;
    int64_t int_val = 0;
    std::string str_val;
    std::vector<JsonValue> arr_val;
    std::unordered_map<std::string, JsonValue> obj_val;
};

void skip_whitespace(const std::string& s, size_t& pos) {
    while (pos < s.length() && std::isspace(static_cast<unsigned char>(s[pos]))) {
        pos++;
    }
}

JsonValue parse_json_value(const std::string& s, size_t& pos);

std::string parse_json_string(const std::string& s, size_t& pos) {
    pos++; // skip opening quote
    std::string out;
    while (pos < s.length()) {
        char c = s[pos++];
        if (c == '"') {
            return out;
        } else if (c == '\\' && pos < s.length()) {
            char esc = s[pos++];
            if (esc == 'n') out += '\n';
            else if (esc == 't') out += '\t';
            else if (esc == 'r') out += '\r';
            else if (esc == '"') out += '"';
            else if (esc == '\\') out += '\\';
            else out += esc;
        } else {
            out += c;
        }
    }
    return out;
}

JsonValue parse_json_object(const std::string& s, size_t& pos) {
    pos++; // skip '{'
    JsonValue v;
    v.type = JsonType::Object;

    while (pos < s.length()) {
        skip_whitespace(s, pos);
        if (pos < s.length() && s[pos] == '}') {
            pos++;
            break;
        }

        if (s[pos] != '"') {
            pos++;
            continue;
        }
        std::string key = parse_json_string(s, pos);
        skip_whitespace(s, pos);
        if (pos < s.length() && s[pos] == ':') pos++;

        skip_whitespace(s, pos);
        JsonValue val = parse_json_value(s, pos);
        v.obj_val[key] = std::move(val);

        skip_whitespace(s, pos);
        if (pos < s.length() && s[pos] == ',') {
            pos++;
        } else if (pos < s.length() && s[pos] == '}') {
            pos++;
            break;
        }
    }
    return v;
}

JsonValue parse_json_array(const std::string& s, size_t& pos) {
    pos++; // skip '['
    JsonValue v;
    v.type = JsonType::Array;

    while (pos < s.length()) {
        skip_whitespace(s, pos);
        if (pos < s.length() && s[pos] == ']') {
            pos++;
            break;
        }

        JsonValue elem = parse_json_value(s, pos);
        v.arr_val.push_back(std::move(elem));

        skip_whitespace(s, pos);
        if (pos < s.length() && s[pos] == ',') {
            pos++;
        } else if (pos < s.length() && s[pos] == ']') {
            pos++;
            break;
        }
    }
    return v;
}

JsonValue parse_json_value(const std::string& s, size_t& pos) {
    skip_whitespace(s, pos);
    if (pos >= s.length()) return JsonValue{};

    char c = s[pos];
    if (c == '{') {
        return parse_json_object(s, pos);
    } else if (c == '[') {
        return parse_json_array(s, pos);
    } else if (c == '"') {
        JsonValue v;
        v.type = JsonType::String;
        v.str_val = parse_json_string(s, pos);
        return v;
    } else if (c == 't' || c == 'f') {
        JsonValue v;
        v.type = JsonType::Bool;
        if (s.compare(pos, 4, "true") == 0) {
            v.b_val = true;
            pos += 4;
        } else if (s.compare(pos, 5, "false") == 0) {
            v.b_val = false;
            pos += 5;
        }
        return v;
    } else if (c == 'n') {
        if (s.compare(pos, 4, "null") == 0) pos += 4;
        return JsonValue{};
    } else if (c == '-' || std::isdigit(static_cast<unsigned char>(c))) {
        size_t start = pos;
        bool has_dot = false;
        if (s[pos] == '-') pos++;
        while (pos < s.length() && (std::isdigit(static_cast<unsigned char>(s[pos])) || s[pos] == '.' || s[pos] == 'e' || s[pos] == 'E' || s[pos] == '+')) {
            if (s[pos] == '.') has_dot = true;
            pos++;
        }
        std::string num_str = s.substr(start, pos - start);
        JsonValue v;
        v.type = JsonType::Number;
        if (has_dot) {
            v.is_int = false;
            v.num_val = std::stod(num_str);
        } else {
            v.is_int = true;
            v.int_val = std::stoll(num_str);
            v.num_val = static_cast<double>(v.int_val);
        }
        return v;
    }
    pos++;
    return JsonValue{};
}

} // anonymous namespace

std::shared_ptr<Table> NestedEngine::parse_ndjson(const std::string& json_text) {
    std::vector<JsonValue> records;
    size_t pos = 0;
    skip_whitespace(json_text, pos);

    if (pos < json_text.length() && json_text[pos] == '[') {
        // Array of JSON objects
        JsonValue arr = parse_json_array(json_text, pos);
        for (auto& item : arr.arr_val) {
            if (item.type == JsonType::Object) {
                records.push_back(std::move(item));
            }
        }
    } else {
        // Newline-delimited JSON (NDJSON)
        std::stringstream ss(json_text);
        std::string line;
        while (std::getline(ss, line)) {
            size_t lpos = 0;
            skip_whitespace(line, lpos);
            if (lpos >= line.length()) continue;
            JsonValue val = parse_json_value(line, lpos);
            if (val.type == JsonType::Object) {
                records.push_back(std::move(val));
            }
        }
    }

    if (records.empty()) {
        return Table::create({});
    }

    // Discover schema and field order
    std::vector<std::string> keys;
    std::unordered_map<std::string, JsonType> schema;

    for (const auto& rec : records) {
        for (const auto& kv : rec.obj_val) {
            if (schema.find(kv.first) == schema.end()) {
                schema[kv.first] = kv.second.type;
                keys.push_back(kv.first);
            }
        }
    }

    size_t n_rows = records.size();
    std::vector<std::shared_ptr<Column>> columns;

    for (const auto& key : keys) {
        JsonType t = schema[key];
        if (t == JsonType::Number) {
            // Check if all instances are integers
            bool all_int = true;
            for (const auto& rec : records) {
                auto it = rec.obj_val.find(key);
                if (it != rec.obj_val.end() && !it->second.is_int) {
                    all_int = false;
                    break;
                }
            }

            if (all_int) {
                std::vector<int64_t> vec(n_rows, 0);
                for (size_t r = 0; r < n_rows; ++r) {
                    auto it = records[r].obj_val.find(key);
                    if (it != records[r].obj_val.end()) {
                        vec[r] = it->second.int_val;
                    }
                }
                columns.push_back(Column::from_vector(vec, DeviceType::CPU, key));
            } else {
                std::vector<double> vec(n_rows, 0.0);
                for (size_t r = 0; r < n_rows; ++r) {
                    auto it = records[r].obj_val.find(key);
                    if (it != records[r].obj_val.end()) {
                        vec[r] = it->second.num_val;
                    }
                }
                columns.push_back(Column::from_vector(vec, DeviceType::CPU, key));
            }
        } else if (t == JsonType::Bool) {
            std::vector<uint8_t> vec(n_rows, 0);
            for (size_t r = 0; r < n_rows; ++r) {
                auto it = records[r].obj_val.find(key);
                if (it != records[r].obj_val.end()) {
                    vec[r] = it->second.b_val ? 1 : 0;
                }
            }
            columns.push_back(Column::from_vector(vec, DeviceType::CPU, key));
        } else {
            // String representation for strings, arrays, or objects
            std::vector<std::string> vec(n_rows, "");
            for (size_t r = 0; r < n_rows; ++r) {
                auto it = records[r].obj_val.find(key);
                if (it != records[r].obj_val.end()) {
                    if (it->second.type == JsonType::String) {
                        vec[r] = it->second.str_val;
                    } else if (it->second.type == JsonType::Array) {
                        std::ostringstream arr_ss;
                        arr_ss << "[";
                        for (size_t a = 0; a < it->second.arr_val.size(); ++a) {
                            if (it->second.arr_val[a].type == JsonType::String) {
                                arr_ss << "\"" << it->second.arr_val[a].str_val << "\"";
                            } else if (it->second.arr_val[a].is_int) {
                                arr_ss << it->second.arr_val[a].int_val;
                            } else {
                                arr_ss << it->second.arr_val[a].num_val;
                            }
                            if (a + 1 < it->second.arr_val.size()) arr_ss << ", ";
                        }
                        arr_ss << "]";
                        vec[r] = arr_ss.str();
                    } else {
                        vec[r] = "";
                    }
                }
            }
            columns.push_back(Column::from_strings(vec, DeviceType::CPU, key));
        }
    }

    return Table::create(columns);
}

std::shared_ptr<Table> NestedEngine::read_json_file(const std::string& filepath) {
    std::ifstream f(filepath);
    if (!f.is_open()) {
        throw std::runtime_error("Cannot open JSON file: " + filepath);
    }
    std::stringstream buffer;
    buffer << f.rdbuf();
    return parse_ndjson(buffer.str());
}

std::shared_ptr<Table> NestedEngine::unnest_struct(const Table& table,
                                                   const StructColumn& struct_col,
                                                   const std::string& prefix) {
    std::vector<std::shared_ptr<Column>> out_cols;

    // Retain all columns from table except struct_col.name()
    for (const auto& col_name : table.column_names()) {
        if (col_name != struct_col.name()) {
            out_cols.push_back(table.get_column(col_name));
        }
    }

    // Add unnested columns
    auto unnested_table = struct_col.unnest(prefix.empty() ? struct_col.name() : prefix);
    for (const auto& col_name : unnested_table->column_names()) {
        out_cols.push_back(unnested_table->get_column(col_name));
    }

    return Table::create(out_cols);
}

} // namespace nested
} // namespace openkl
