#include "openkl/extensions/string_engine.hpp"
#include <cctype>
#include <algorithm>
#include <regex>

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

std::shared_ptr<Column> str_contains(const Column& col, const std::string& pattern, bool is_regex) {
    size_t n = col.size();
    auto out = Column::create(DataType::Bool, n, col.device(), col.name() + "_contains");
    uint8_t* dst = out->data<uint8_t>();

    if (!is_regex) {
        std::string_view pat(pattern);
        for (size_t i = 0; i < n; ++i) {
            std::string_view s = col.get_string(i);
            dst[i] = (s.find(pat) != std::string_view::npos) ? 1 : 0;
        }
    } else {
        try {
            std::regex re(pattern);
            for (size_t i = 0; i < n; ++i) {
                std::string s(col.get_string(i));
                dst[i] = std::regex_search(s, re) ? 1 : 0;
            }
        } catch (const std::regex_error&) {
            for (size_t i = 0; i < n; ++i) dst[i] = 0;
        }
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

// ==============================================================================
// Phase 51 Vectorized String & Regex Implementations
// ==============================================================================

std::shared_ptr<Column> str_extract(const Column& col, const std::string& regex_pat, int group_index) {
    size_t n = col.size();
    std::vector<std::string> extracted;
    extracted.reserve(n);

    try {
        std::regex re(regex_pat);
        for (size_t i = 0; i < n; ++i) {
            std::string s(col.get_string(i));
            std::smatch m;
            if (std::regex_search(s, m, re)) {
                if (group_index >= 0 && static_cast<size_t>(group_index) < m.size()) {
                    extracted.push_back(m[group_index].str());
                } else {
                    extracted.push_back(m[0].str());
                }
            } else {
                extracted.push_back("");
            }
        }
    } catch (const std::regex_error&) {
        extracted.assign(n, "");
    }

    return Column::from_strings(extracted, col.device(), col.name() + "_extract");
}

std::shared_ptr<nested::ListColumn> str_extract_all(const Column& col, const std::string& regex_pat) {
    size_t n = col.size();
    std::vector<std::vector<std::string>> all_matches;
    all_matches.reserve(n);

    try {
        std::regex re(regex_pat);
        for (size_t i = 0; i < n; ++i) {
            std::string s(col.get_string(i));
            std::vector<std::string> matches;
            for (auto it = std::sregex_iterator(s.begin(), s.end(), re); it != std::sregex_iterator(); ++it) {
                matches.push_back(it->str());
            }
            all_matches.push_back(std::move(matches));
        }
    } catch (const std::regex_error&) {
        all_matches.resize(n);
    }

    return nested::ListColumn::from_strings(col.name() + "_extract_all", all_matches);
}

std::shared_ptr<Table> str_extract_groups(const Column& col, const std::string& regex_pat, const std::vector<std::string>& group_names) {
    size_t n = col.size();
    size_t num_groups = group_names.size();

    std::vector<std::vector<std::string>> group_data(num_groups, std::vector<std::string>(n));

    try {
        std::regex re(regex_pat);
        for (size_t i = 0; i < n; ++i) {
            std::string s(col.get_string(i));
            std::smatch m;
            bool matched = std::regex_search(s, m, re);
            for (size_t g = 0; g < num_groups; ++g) {
                if (matched && g + 1 < m.size()) {
                    group_data[g][i] = m[g + 1].str();
                } else {
                    group_data[g][i] = "";
                }
            }
        }
    } catch (const std::regex_error&) {
        // Leave empty strings
    }

    std::vector<std::shared_ptr<Column>> columns;
    columns.reserve(num_groups);
    for (size_t g = 0; g < num_groups; ++g) {
        columns.push_back(Column::from_strings(group_data[g], col.device(), group_names[g]));
    }

    return Table::create(columns);
}

std::shared_ptr<Column> str_replace_all_regex(const Column& col, const std::string& regex_pat, const std::string& replacement) {
    size_t n = col.size();
    std::vector<std::string> replaced;
    replaced.reserve(n);

    try {
        std::regex re(regex_pat);
        for (size_t i = 0; i < n; ++i) {
            std::string s(col.get_string(i));
            replaced.push_back(std::regex_replace(s, re, replacement));
        }
    } catch (const std::regex_error&) {
        for (size_t i = 0; i < n; ++i) {
            replaced.emplace_back(col.get_string(i));
        }
    }

    return Column::from_strings(replaced, col.device(), col.name() + "_replace_all");
}

std::shared_ptr<nested::ListColumn> str_split(const Column& col, const std::string& delimiter) {
    size_t n = col.size();
    std::vector<std::vector<std::string>> rows;
    rows.reserve(n);

    for (size_t i = 0; i < n; ++i) {
        std::string s(col.get_string(i));
        std::vector<std::string> tokens;

        if (delimiter.empty()) {
            for (char c : s) {
                tokens.emplace_back(1, c);
            }
        } else {
            size_t start = 0;
            size_t pos = s.find(delimiter);
            while (pos != std::string::npos) {
                tokens.push_back(s.substr(start, pos - start));
                start = pos + delimiter.length();
                pos = s.find(delimiter, start);
            }
            tokens.push_back(s.substr(start));
        }
        rows.push_back(std::move(tokens));
    }

    return nested::ListColumn::from_strings(col.name() + "_split", rows);
}

std::shared_ptr<Table> str_split_expand(const Column& col, const std::string& delimiter, int max_splits) {
    size_t n = col.size();
    std::vector<std::vector<std::string>> rows;
    rows.reserve(n);
    size_t max_cols = 1;

    for (size_t i = 0; i < n; ++i) {
        std::string s(col.get_string(i));
        std::vector<std::string> tokens;

        if (delimiter.empty()) {
            for (char c : s) {
                tokens.emplace_back(1, c);
            }
        } else {
            size_t start = 0;
            int splits = 0;
            size_t pos = s.find(delimiter);
            while (pos != std::string::npos && (max_splits < 0 || splits < max_splits)) {
                tokens.push_back(s.substr(start, pos - start));
                start = pos + delimiter.length();
                pos = s.find(delimiter, start);
                splits++;
            }
            tokens.push_back(s.substr(start));
        }

        if (tokens.size() > max_cols) {
            max_cols = tokens.size();
        }
        rows.push_back(std::move(tokens));
    }

    std::vector<std::shared_ptr<Column>> columns;
    columns.reserve(max_cols);

    for (size_t c = 0; c < max_cols; ++c) {
        std::vector<std::string> col_vals;
        col_vals.reserve(n);
        for (size_t r = 0; r < n; ++r) {
            if (c < rows[r].size()) {
                col_vals.push_back(rows[r][c]);
            } else {
                col_vals.push_back("");
            }
        }
        columns.push_back(Column::from_strings(col_vals, col.device(), col.name() + "_" + std::to_string(c)));
    }

    return Table::create(columns);
}

std::shared_ptr<Column> str_slice(const Column& col, int64_t offset, int64_t length) {
    size_t n = col.size();
    std::vector<std::string> sliced;
    sliced.reserve(n);

    for (size_t i = 0; i < n; ++i) {
        std::string_view s = col.get_string(i);
        int64_t slen = static_cast<int64_t>(s.size());
        int64_t start = offset;
        if (start < 0) {
            start = std::max<int64_t>(0, slen + start);
        }
        if (start >= slen || length <= 0) {
            sliced.push_back("");
        } else {
            size_t take = std::min<size_t>(static_cast<size_t>(length), static_cast<size_t>(slen - start));
            sliced.push_back(std::string(s.substr(start, take)));
        }
    }

    return Column::from_strings(sliced, col.device(), col.name() + "_slice");
}

std::shared_ptr<Column> str_strip(const Column& col, const std::string& chars) {
    size_t n = col.size();
    std::vector<std::string> stripped;
    stripped.reserve(n);

    for (size_t i = 0; i < n; ++i) {
        std::string s(col.get_string(i));
        size_t start = s.find_first_not_of(chars);
        if (start == std::string::npos) {
            stripped.push_back("");
        } else {
            size_t end = s.find_last_not_of(chars);
            stripped.push_back(s.substr(start, end - start + 1));
        }
    }

    return Column::from_strings(stripped, col.device(), col.name() + "_strip");
}

std::shared_ptr<Column> str_lstrip(const Column& col, const std::string& chars) {
    size_t n = col.size();
    std::vector<std::string> stripped;
    stripped.reserve(n);

    for (size_t i = 0; i < n; ++i) {
        std::string s(col.get_string(i));
        size_t start = s.find_first_not_of(chars);
        if (start == std::string::npos) {
            stripped.push_back("");
        } else {
            stripped.push_back(s.substr(start));
        }
    }

    return Column::from_strings(stripped, col.device(), col.name() + "_lstrip");
}

std::shared_ptr<Column> str_rstrip(const Column& col, const std::string& chars) {
    size_t n = col.size();
    std::vector<std::string> stripped;
    stripped.reserve(n);

    for (size_t i = 0; i < n; ++i) {
        std::string s(col.get_string(i));
        size_t end = s.find_last_not_of(chars);
        if (end == std::string::npos) {
            stripped.push_back("");
        } else {
            stripped.push_back(s.substr(0, end + 1));
        }
    }

    return Column::from_strings(stripped, col.device(), col.name() + "_rstrip");
}

std::shared_ptr<Column> str_pad_start(const Column& col, size_t target_len, char fill_char) {
    size_t n = col.size();
    std::vector<std::string> padded;
    padded.reserve(n);

    for (size_t i = 0; i < n; ++i) {
        std::string_view s = col.get_string(i);
        if (s.size() < target_len) {
            std::string res(target_len - s.size(), fill_char);
            res.append(s);
            padded.push_back(std::move(res));
        } else {
            padded.emplace_back(s);
        }
    }

    return Column::from_strings(padded, col.device(), col.name() + "_pad_start");
}

std::shared_ptr<Column> str_pad_end(const Column& col, size_t target_len, char fill_char) {
    size_t n = col.size();
    std::vector<std::string> padded;
    padded.reserve(n);

    for (size_t i = 0; i < n; ++i) {
        std::string_view s = col.get_string(i);
        if (s.size() < target_len) {
            std::string res(s);
            res.append(target_len - s.size(), fill_char);
            padded.push_back(std::move(res));
        } else {
            padded.emplace_back(s);
        }
    }

    return Column::from_strings(padded, col.device(), col.name() + "_pad_end");
}

std::shared_ptr<Column> str_zfill(const Column& col, size_t width) {
    size_t n = col.size();
    std::vector<std::string> padded;
    padded.reserve(n);

    for (size_t i = 0; i < n; ++i) {
        std::string_view s = col.get_string(i);
        if (s.size() >= width) {
            padded.emplace_back(s);
        } else {
            std::string res;
            res.reserve(width);
            if (!s.empty() && (s[0] == '+' || s[0] == '-')) {
                res.push_back(s[0]);
                res.append(width - s.size(), '0');
                res.append(s.substr(1));
            } else {
                res.append(width - s.size(), '0');
                res.append(s);
            }
            padded.push_back(std::move(res));
        }
    }

    return Column::from_strings(padded, col.device(), col.name() + "_zfill");
}

std::shared_ptr<Column> str_count_matches(const Column& col, const std::string& pattern, bool is_regex) {
    size_t n = col.size();
    auto out = Column::create(DataType::Int32, n, col.device(), col.name() + "_count");
    int32_t* dst = out->data<int32_t>();

    if (!is_regex) {
        if (pattern.empty()) {
            for (size_t i = 0; i < n; ++i) {
                dst[i] = static_cast<int32_t>(col.get_string(i).size());
            }
        } else {
            for (size_t i = 0; i < n; ++i) {
                std::string_view s = col.get_string(i);
                int32_t cnt = 0;
                size_t pos = 0;
                while ((pos = s.find(pattern, pos)) != std::string_view::npos) {
                    cnt++;
                    pos += pattern.size();
                }
                dst[i] = cnt;
            }
        }
    } else {
        try {
            std::regex re(pattern);
            for (size_t i = 0; i < n; ++i) {
                std::string s(col.get_string(i));
                int32_t cnt = 0;
                for (auto it = std::sregex_iterator(s.begin(), s.end(), re); it != std::sregex_iterator(); ++it) {
                    cnt++;
                }
                dst[i] = cnt;
            }
        } catch (const std::regex_error&) {
            for (size_t i = 0; i < n; ++i) dst[i] = 0;
        }
    }

    return out;
}

} // namespace strings
} // namespace openkl
