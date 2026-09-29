#include "openkl/string_engine.hpp"
#include <cctype>
#include <algorithm>

namespace openkl {
namespace strings {

std::shared_ptr<Column> str_len(const Column& col) {
    size_t n = col.size();
    auto out = Column::create(DataType::Int32, n, col.device(), col.name() + "_len");
    int32_t* dst = out->data<int32_t>();

    if (col.type() == DataType::String && col.offsets()) {
        const int32_t* offs = col.offsets();
        for (size_t i = 0; i < n; ++i) {
            dst[i] = offs[i + 1] - offs[i];
        }
    } else {
        for (size_t i = 0; i < n; ++i) {
            dst[i] = static_cast<int32_t>(col.get_string(i).size());
        }
    }
    return out;
}

std::shared_ptr<Column> str_contains(const Column& col, const std::string& pattern) {
    size_t n = col.size();
    auto out = Column::create(DataType::Bool, n, col.device(), col.name() + "_contains");
    uint8_t* dst = out->data<uint8_t>();
    std::string_view pat(pattern);

    for (size_t i = 0; i < n; ++i) {
        std::string_view s = col.get_string(i);
        dst[i] = (s.find(pat) != std::string_view::npos) ? 1 : 0;
    }
    return out;
}

std::shared_ptr<Column> str_startswith(const Column& col, const std::string& prefix) {
    size_t n = col.size();
    auto out = Column::create(DataType::Bool, n, col.device(), col.name() + "_startswith");
    uint8_t* dst = out->data<uint8_t>();
    std::string_view pfx(prefix);

    for (size_t i = 0; i < n; ++i) {
        std::string_view s = col.get_string(i);
        dst[i] = (s.size() >= pfx.size() && s.substr(0, pfx.size()) == pfx) ? 1 : 0;
    }
    return out;
}

std::shared_ptr<Column> str_endswith(const Column& col, const std::string& suffix) {
    size_t n = col.size();
    auto out = Column::create(DataType::Bool, n, col.device(), col.name() + "_endswith");
    uint8_t* dst = out->data<uint8_t>();
    std::string_view sfx(suffix);

    for (size_t i = 0; i < n; ++i) {
        std::string_view s = col.get_string(i);
        dst[i] = (s.size() >= sfx.size() && s.substr(s.size() - sfx.size()) == sfx) ? 1 : 0;
    }
    return out;
}

std::shared_ptr<Column> str_lower(const Column& col) {
    size_t n = col.size();
    std::vector<std::string> lowered;
    lowered.reserve(n);

    for (size_t i = 0; i < n; ++i) {
        std::string_view s = col.get_string(i);
        std::string res;
        res.resize(s.size());
        for (size_t j = 0; j < s.size(); ++j) {
            res[j] = static_cast<char>(std::tolower(static_cast<unsigned char>(s[j])));
        }
        lowered.push_back(std::move(res));
    }

    return Column::from_strings(lowered, col.device(), col.name() + "_lower");
}

std::shared_ptr<Column> str_upper(const Column& col) {
    size_t n = col.size();
    std::vector<std::string> uppered;
    uppered.reserve(n);

    for (size_t i = 0; i < n; ++i) {
        std::string_view s = col.get_string(i);
        std::string res;
        res.resize(s.size());
        for (size_t j = 0; j < s.size(); ++j) {
            res[j] = static_cast<char>(std::toupper(static_cast<unsigned char>(s[j])));
        }
        uppered.push_back(std::move(res));
    }

    return Column::from_strings(uppered, col.device(), col.name() + "_upper");
}

std::shared_ptr<Column> str_replace(const Column& col, const std::string& from, const std::string& to) {
    size_t n = col.size();
    std::vector<std::string> replaced;
    replaced.reserve(n);

    if (from.empty()) {
        for (size_t i = 0; i < n; ++i) {
            replaced.emplace_back(col.get_string(i));
        }
        return Column::from_strings(replaced, col.device(), col.name());
    }

    for (size_t i = 0; i < n; ++i) {
        std::string s(col.get_string(i));
        size_t pos = 0;
        while ((pos = s.find(from, pos)) != std::string::npos) {
            s.replace(pos, from.length(), to);
            pos += to.length();
        }
        replaced.push_back(std::move(s));
    }

    return Column::from_strings(replaced, col.device(), col.name() + "_replace");
}

} // namespace strings
} // namespace openkl
