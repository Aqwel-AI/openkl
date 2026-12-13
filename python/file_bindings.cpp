#include <pybind11/pybind11.h>
#include <algorithm>
#include <array>
#include <cerrno>
#include <cctype>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <random>
#include <string>
#include <vector>

namespace py = pybind11;

namespace {
std::string path_string(const py::object& path) {
    return py::str(py::module_::import("os").attr("fsdecode")(path));
}

std::ifstream open_file(const std::string& path) {
    errno = 0;
    std::ifstream input(std::filesystem::u8path(path), std::ios::binary);
    if (!input) {
        if (!errno) errno = EIO;
        PyErr_SetFromErrnoWithFilename(PyExc_OSError, path.c_str());
        throw py::error_already_set();
    }
    return input;
}

std::string detect_format(const py::object& path_obj) {
    const auto path = path_string(path_obj);
    auto input = open_file(path);
    std::array<char, 4> magic{};
    input.read(magic.data(), magic.size());
    if (input.gcount() == 4 && std::string(magic.data(), 4) == "PAR1") return "parquet";
    if (input.bad()) throw std::runtime_error("Failed to read file: " + path);
    auto ext = std::filesystem::u8path(path).extension().u8string();
    std::transform(ext.begin(), ext.end(), ext.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    if (ext == ".csv") return "csv";
    throw py::value_error("Unrecognized file format: " + path);
}

std::string fingerprint(const py::object& path_obj, py::ssize_t chunk_size) {
    if (chunk_size <= 0) throw py::value_error("chunk_size must be positive");
    const auto path = path_string(path_obj);
    auto input = open_file(path);
    auto digest = py::module_::import("hashlib").attr("sha256")();
    std::vector<char> buffer(static_cast<size_t>(chunk_size));
    while (input) {
        input.read(buffer.data(), static_cast<std::streamsize>(buffer.size()));
        const auto count = input.gcount();
        if (count) digest.attr("update")(py::bytes(buffer.data(), count));
    }
    if (input.bad()) throw std::runtime_error("Failed to read file: " + path);
    return digest.attr("hexdigest")().cast<std::string>();
}

py::object dataset(const py::object& path) {
    return py::module_::import("pyarrow.dataset").attr("dataset")(py::str(path),
        py::arg("format") = detect_format(path));
}

py::object read_many(const py::iterable& paths, const py::object& columns, const py::object& filter) {
    py::list tables;
    py::object schema = py::none();
    for (const auto& item : paths) {
        py::object data = dataset(py::reinterpret_borrow<py::object>(item));
        py::object current = data.attr("schema");
        if (schema.is_none()) schema = current;
        else if (!current.attr("equals")(schema).cast<bool>())
            throw py::value_error("Input files must have matching schemas");
        tables.append(data.attr("to_table")(py::arg("columns") = columns, py::arg("filter") = filter));
    }
    if (tables.empty()) throw py::value_error("Provide at least one input file");
    return py::module_::import("pyarrow").attr("concat_tables")(tables);
}

py::list compare_schema(const py::iterable& paths) {
    py::list result;
    py::object first = py::none();
    for (const auto& item : paths) {
        py::object path = py::reinterpret_borrow<py::object>(item);
        py::object schema = dataset(path).attr("schema");
        if (first.is_none()) first = schema;
        py::dict ref, cur;
        for (const auto& field : first) ref[field.attr("name")] = field.attr("type");
        for (const auto& field : schema) cur[field.attr("name")] = field.attr("type");
        py::list added, missing, changed;
        for (const auto& pair : cur) {
            if (!ref.contains(pair.first)) added.append(pair.first);
            else if (!pair.second.attr("equals")(ref[pair.first]).cast<bool>()) {
                py::dict diff;
                diff["column"] = pair.first;
                diff["expected"] = py::str(ref[pair.first]);
                diff["actual"] = py::str(pair.second);
                changed.append(diff);
            }
        }
        for (const auto& pair : ref) if (!cur.contains(pair.first)) missing.append(pair.first);
        py::dict entry;
        entry["path"] = py::str(path);
        entry["schema"] = schema;
        entry["matches_first"] = schema.attr("equals")(first);
        entry["added_columns"] = added;
        entry["missing_columns"] = missing;
        entry["type_changes"] = changed;
        result.append(entry);
    }
    return result;
}

py::dict write_datasets(const py::list& datasets, const py::object& destination, py::ssize_t batch_size, const py::object& filter, const py::object& compression = py::none()) {
    if (batch_size <= 0) throw py::value_error("batch_size must be positive");
    auto path = path_string(destination);
    auto suffix = std::filesystem::u8path(path).extension().u8string();
    std::transform(suffix.begin(), suffix.end(), suffix.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    if (suffix != ".csv" && suffix != ".parquet") throw py::value_error("Output must be CSV or Parquet");
    if (!compression.is_none() && suffix != ".parquet") throw py::value_error("Compression requires a Parquet destination");
    if (datasets.empty()) throw py::value_error("Provide at least one input file");
    auto schema = datasets[0].attr("schema");
    for (const auto& data : datasets) {
        if (!data.attr("schema").attr("equals")(schema).cast<bool>())
            throw py::value_error("Input files must have matching schemas");
    }
    auto os = py::module_::import("os");
    py::object parent = py::module_::import("os.path").attr("dirname")(py::str(path));
    if (py::len(parent) == 0) parent = py::str(".");
    py::tuple temp = py::module_::import("tempfile").attr("mkstemp")(py::arg("prefix")=".openkl-", py::arg("dir")=parent);
    os.attr("close")(temp[0]);
    py::object name = temp[1];
    py::object writer = py::none();
    int64_t rows = 0;
    try {
        py::object module = py::module_::import(suffix == ".csv" ? "pyarrow.csv" : "pyarrow.parquet");
        if (compression.is_none()) writer = module.attr(suffix == ".csv" ? "CSVWriter" : "ParquetWriter")(name, schema);
        else writer = module.attr("ParquetWriter")(name, schema, py::arg("compression") = compression);
        for (const auto& data : datasets) {
            py::object scanner = data.attr("scanner")(py::arg("batch_size") = batch_size, py::arg("filter") = filter);
            for (const auto& batch : scanner.attr("to_batches")()) {
                writer.attr("write_batch")(batch);
                rows += batch.attr("num_rows").cast<int64_t>();
            }
        }
        writer.attr("close")();
        writer = py::none();
        os.attr("link")(name, py::str(path));
        os.attr("unlink")(name);
    } catch (...) {
        try { if (!writer.is_none()) writer.attr("close")(); } catch (...) { PyErr_Clear(); }
        try { os.attr("unlink")(name); } catch (...) { PyErr_Clear(); }
        throw;
    }
    py::dict result;
    result["path"] = path;
    result["rows"] = rows;
    return result;
}
py::dict convert(const py::object& source, const py::object& destination, py::ssize_t batch_size, const py::object& filter) {
    py::list datasets;
    datasets.append(dataset(source));
    return write_datasets(datasets, destination, batch_size, filter);
}

py::dict merge_files(const py::iterable& paths, const py::object& destination, py::ssize_t batch_size) {
    py::list datasets;
    for (const auto& path : paths) datasets.append(dataset(py::reinterpret_borrow<py::object>(path)));
    return write_datasets(datasets, destination, batch_size, py::none());
}

py::dict validate_file(const py::object& path, const py::object& expected, py::ssize_t batch_size) {
    if (batch_size <= 0) throw py::value_error("batch_size must be positive");
    auto arrow = py::module_::import("pyarrow");
    if (!py::isinstance(expected, arrow.attr("Schema"))) throw py::type_error("schema must be a PyArrow Schema");
    auto data = dataset(path);
    auto actual = data.attr("schema");
    bool matches = actual.attr("equals")(expected).cast<bool>();
    py::dict result;
    result["valid"] = matches;
    result["schema"] = actual;
    if (matches) {
        int64_t rows = 0;
        auto scanner = data.attr("scanner")(py::arg("batch_size") = batch_size);
        for (const auto& batch : scanner.attr("to_batches")()) {
            batch.attr("validate")(py::arg("full") = true);
            rows += batch.attr("num_rows").cast<int64_t>();
        }
        result["rows"] = rows;
    } else {
        result["rows"] = py::none();
    }
    return result;
}

py::dict inspect_nulls(const py::object& path, py::ssize_t batch_size) {
    if (batch_size <= 0) throw py::value_error("batch_size must be positive");
    auto data = dataset(path);
    auto schema = data.attr("schema");
    py::dict counts;
    for (const auto& name : schema.attr("names")) counts[name] = py::int_(0);
    int64_t rows = 0;
    auto scanner = data.attr("scanner")(py::arg("batch_size") = batch_size);
    for (const auto& batch : scanner.attr("to_batches")()) {
        rows += batch.attr("num_rows").cast<int64_t>();
        auto batch_schema = batch.attr("schema");
        auto names = batch_schema.attr("names").cast<py::list>();
        for (py::ssize_t i = 0; i < static_cast<py::ssize_t>(py::len(names)); ++i) {
            auto name = names[i];
            auto count = batch.attr("column")(i).attr("null_count").cast<int64_t>();
            counts[name] = py::int_(counts[name].cast<int64_t>() + count);
        }
    }
    py::dict columns;
    for (const auto& item : counts) {
        auto count = item.second.cast<int64_t>();
        py::dict stats;
        stats["null_count"] = count;
        stats["null_fraction"] = rows ? static_cast<double>(count) / rows : 0.0;
        columns[item.first] = stats;
    }
    py::dict result;
    result["rows"] = rows;
    result["columns"] = columns;
    return result;
}

py::dict column_stats(const py::object& path, const py::object& columns) {
    auto data = dataset(path);
    auto table = data.attr("to_table")(py::arg("columns") = columns);
    auto types = py::module_::import("pyarrow.types");
    auto compute = py::module_::import("pyarrow.compute");
    py::dict result;
    auto schema = table.attr("schema");
    auto names = schema.attr("names").cast<py::list>();
    for (py::ssize_t i = 0; i < static_cast<py::ssize_t>(py::len(names)); ++i) {
        auto name = names[i];
        auto column = table.attr("column")(i);
        auto type = column.attr("type");
        bool numeric = types.attr("is_integer")(type).cast<bool>() || types.attr("is_floating")(type).cast<bool>() || types.attr("is_decimal")(type).cast<bool>();
        if (!numeric) {
            if (!columns.is_none()) throw py::type_error("column_stats requires numeric columns");
            continue;
        }
        auto bounds = compute.attr("min_max")(column).attr("as_py")();
        py::dict stats;
        stats["min"] = bounds[py::str("min")];
        stats["max"] = bounds[py::str("max")];
        stats["mean"] = compute.attr("mean")(column).attr("as_py")();
        stats["null_count"] = column.attr("null_count");
        result[name] = stats;
    }
    return result;
}

py::dict check_integrity(const py::object& path, py::ssize_t batch_size) {
    if (batch_size <= 0) throw py::value_error("batch_size must be positive");
    py::dict result;
    try {
        auto data = dataset(path);
        int64_t rows = 0;
        auto scanner = data.attr("scanner")(py::arg("batch_size") = batch_size);
        for (const auto& batch : scanner.attr("to_batches")()) {
            batch.attr("validate")(py::arg("full") = true);
            rows += batch.attr("num_rows").cast<int64_t>();
        }
        result["valid"] = true;
        result["rows"] = rows;
        result["error"] = py::none();
    } catch (const py::error_already_set& e) {
        auto arrow_exception = py::module_::import("pyarrow").attr("ArrowException");
        if (!e.matches(PyExc_OSError) && !e.matches(PyExc_ValueError) && !e.matches(arrow_exception.ptr())) throw;
        result["valid"] = false;
        result["rows"] = py::none();
        result["error"] = e.what();
    } catch (const py::value_error& e) {
        result["valid"] = false;
        result["rows"] = py::none();
        result["error"] = e.what();
    }
    return result;
}

py::list create_manifest(const py::iterable& paths) {
    auto os = py::module_::import("os");
    py::list result;
    for (const auto& item : paths) {
        auto path = py::reinterpret_borrow<py::object>(item);
        py::dict entry;
        entry["path"] = py::str(path);
        entry["size_bytes"] = os.attr("stat")(path).attr("st_size");
        entry["format"] = detect_format(path);
        entry["schema"] = dataset(path).attr("schema");
        entry["sha256"] = fingerprint(path, 1024 * 1024);
        result.append(entry);
    }
    return result;
}

py::dict transform_columns(const py::object& source, const py::object& output,
                           const py::dict& mapping, bool rename, py::ssize_t batch_size) {
    if (batch_size <= 0) throw py::value_error("batch_size must be positive");
    auto data = dataset(source);
    auto table = data.attr("to_table")();
    auto schema = table.attr("schema");
    auto names = schema.attr("names").cast<py::list>();
    auto types = py::module_::import("pyarrow");
    for (const auto& item : mapping) {
        if (!py::isinstance<py::str>(item.first)) throw py::type_error("column names must be strings");
        int index = schema.attr("get_field_index")(item.first).cast<int>();
        if (index < 0) throw py::key_error("unknown or ambiguous column: " + py::str(item.first).cast<std::string>());
        if (rename) {
            if (!py::isinstance<py::str>(item.second)) throw py::type_error("new column names must be strings");
            names[index] = item.second;
        } else {
            if (!py::isinstance(item.second, types.attr("DataType"))) throw py::type_error("cast types must be PyArrow DataType objects");
            auto field = schema.attr("field")(index).attr("with_type")(item.second);
            schema = schema.attr("set")(index, field);
        }
    }
    if (rename) {
        if (py::len(py::set(names)) != py::len(names)) throw py::value_error("new column names must be unique");
        table = table.attr("rename_columns")(names);
    } else {
        table = table.attr("cast")(schema, py::arg("safe") = true);
    }
    py::list datasets;
    datasets.append(py::module_::import("pyarrow.dataset").attr("dataset")(table));
    return write_datasets(datasets, output, batch_size, py::none());
}

py::dict write_table(const py::object& table, const py::object& output, py::ssize_t batch_size) {
    py::list datasets;
    datasets.append(py::module_::import("pyarrow.dataset").attr("dataset")(table));
    return write_datasets(datasets, output, batch_size, py::none());
}

py::dict sort_to_file(const py::object& source, const py::object& output, const py::object& by, py::ssize_t batch_size) {
    if (batch_size <= 0) throw py::value_error("batch_size must be positive");
    py::object keys = by;
    if (py::isinstance<py::str>(by)) {
        py::list list;
        list.append(py::make_tuple(by, "ascending"));
        keys = list;
    }
    auto table = dataset(source).attr("to_table")().attr("sort_by")(keys);
    return write_table(table, output, batch_size);
}

py::dict aggregate_to_file(const py::object& source, const py::object& output,
                           const py::object& by, const py::object& metrics, py::ssize_t batch_size) {
    if (batch_size <= 0) throw py::value_error("batch_size must be positive");
    auto table = dataset(source).attr("to_table")();
    auto grouped = table.attr("group_by")(by).attr("aggregate")(metrics);
    return write_table(grouped, output, batch_size);
}

py::dict join_to_file(const py::object& left, const py::object& right, const py::object& output,
                      const py::object& on, const std::string& join_type, py::ssize_t batch_size) {
    if (batch_size <= 0) throw py::value_error("batch_size must be positive");
    auto l = dataset(left).attr("to_table")();
    auto r = dataset(right).attr("to_table")();
    auto joined = l.attr("join")(r, py::arg("keys") = on, py::arg("join_type") = join_type,
                                  py::arg("left_suffix") = "_left", py::arg("right_suffix") = "_right");
    return write_table(joined, output, batch_size);
}

py::dict inspect_cardinality(const py::object& path, const py::object& columns) {
    auto table = dataset(path).attr("to_table")(py::arg("columns") = columns);
    auto names = table.attr("schema").attr("names").cast<py::list>();
    auto compute = py::module_::import("pyarrow.compute");
    py::dict result;
    for (py::ssize_t i = 0; i < static_cast<py::ssize_t>(py::len(names)); ++i) {
        auto count = compute.attr("count_distinct")(table.attr("column")(i), py::arg("mode") = "only_valid");
        result[names[i]] = count.attr("as_py")();
    }
    return result;
}

py::dict compress_file(const py::object& source, const py::object& output, const std::string& codec, py::ssize_t batch_size) {
    py::list datasets;
    datasets.append(dataset(source));
    return write_datasets(datasets, output, batch_size, py::none(), py::str(codec));
}

py::dict sample_to_file(const py::object& source, const py::object& output,
                        int64_t rows, uint64_t seed, py::ssize_t batch_size) {
    if (rows < 0) throw py::value_error("rows must be nonnegative");
    if (batch_size <= 0) throw py::value_error("batch_size must be positive");
    auto table = dataset(source).attr("to_table")();
    const auto n = table.attr("num_rows").cast<int64_t>();
    const auto take = std::min(rows, n);
    std::vector<int64_t> indices(static_cast<size_t>(n));
    std::iota(indices.begin(), indices.end(), 0);
    std::mt19937_64 generator(seed);
    std::shuffle(indices.begin(), indices.end(), generator);
    py::list selected;
    for (int64_t i = 0; i < take; ++i) selected.append(indices[static_cast<size_t>(i)]);
    auto arrow = py::module_::import("pyarrow");
    auto array = arrow.attr("array")(selected, py::arg("type") = arrow.attr("int64")());
    return write_table(table.attr("take")(array), output, batch_size);
}

py::dict check_constraints(const py::object& path, const py::dict& rules) {
    auto data = dataset(path);
    auto schema = data.attr("schema");
    py::list columns;
    for (const auto& entry : rules) {
        if (!py::isinstance<py::str>(entry.first)) throw py::type_error("constraint column names must be strings");
        if (schema.attr("get_field_index")(entry.first).cast<int>() < 0) throw py::key_error("unknown or ambiguous constraint column");
        if (!py::isinstance<py::dict>(entry.second)) throw py::type_error("constraint rules must be dictionaries");
        auto options = py::reinterpret_borrow<py::dict>(entry.second);
        for (const auto& option : options) {
            auto name = py::str(option.first).cast<std::string>();
            if (name != "not_null" && name != "unique") throw py::value_error("supported rules are not_null and unique");
            if (!py::isinstance<py::bool_>(option.second)) throw py::type_error("constraint values must be booleans");
        }
        columns.append(entry.first);
    }
    auto table = data.attr("to_table")(py::arg("columns") = columns);
    auto compute = py::module_::import("pyarrow.compute");
    py::dict results;
    bool valid = true;
    for (const auto& entry : rules) {
        auto options = py::reinterpret_borrow<py::dict>(entry.second);
        auto column = table.attr("column")(entry.first);
        auto nulls = column.attr("null_count").cast<int64_t>();
        py::dict report;
        bool column_valid = true;
        if (options.contains("not_null") && options["not_null"].cast<bool>()) {
            report["null_count"] = nulls;
            column_valid = column_valid && nulls == 0;
        }
        if (options.contains("unique") && options["unique"].cast<bool>()) {
            auto count = static_cast<int64_t>(py::len(column));
            auto distinct = compute.attr("count_distinct")(column, py::arg("mode") = "only_valid").attr("as_py")().cast<int64_t>();
            auto duplicates = count - nulls - distinct;
            report["duplicate_values"] = duplicates;
            column_valid = column_valid && duplicates == 0;
        }
        report["valid"] = column_valid;
        valid = valid && column_valid;
        results[entry.first] = report;
    }
    py::dict result;
    result["valid"] = valid;
    result["columns"] = results;
    return result;
}

py::dict audit_file(const py::object& path, const py::dict& rules, py::ssize_t batch_size) {
    auto integrity = check_integrity(path, batch_size);
    py::dict result;
    result["integrity"] = integrity;
    if (!integrity["valid"].cast<bool>()) return result;
    result["schema"] = dataset(path).attr("schema");
    result["nulls"] = inspect_nulls(path, batch_size);
    result["numeric_stats"] = column_stats(path, py::none());
    result["constraints"] = check_constraints(path, rules);
    return result;
}

py::list normalize_keys(const py::object& keys, const py::object& schema) {
    py::list names;
    if (py::isinstance<py::str>(keys)) names.append(keys);
    else names = py::list(keys);
    if (names.empty() || py::len(py::set(names)) != py::len(names)) throw py::value_error("keys must contain distinct column names");
    for (const auto& key : names) {
        if (!py::isinstance<py::str>(key)) throw py::type_error("keys must be column names");
        if (schema.attr("get_field_index")(key).cast<int>() < 0) throw py::key_error("unknown or ambiguous key column");
    }
    return names;
}

py::tuple row_key(const py::dict& row, const py::list& keys) {
    py::tuple key(py::len(keys));
    for (py::ssize_t i = 0; i < static_cast<py::ssize_t>(py::len(keys)); ++i) {
        auto value = row[keys[i]];
        if (value.is_none()) throw py::value_error("key values must be non-null");
        if (PyFloat_Check(value.ptr()) && !std::isfinite(PyFloat_AsDouble(value.ptr())))
            throw py::value_error("floating-point keys must be finite");
        key[i] = value;
    }
    return key;
}

bool values_equal(const py::handle& a, const py::handle& b) {
    if (PyFloat_Check(a.ptr()) && PyFloat_Check(b.ptr()) &&
        std::isnan(PyFloat_AsDouble(a.ptr())) && std::isnan(PyFloat_AsDouble(b.ptr()))) return true;
    int equal = PyObject_RichCompareBool(a.ptr(), b.ptr(), Py_EQ);
    if (equal < 0) throw py::error_already_set();
    return equal != 0;
}

py::dict compare_data(const py::object& old_path, const py::object& new_path, const py::object& keys) {
    auto old_table = dataset(old_path).attr("to_table")();
    auto new_table = dataset(new_path).attr("to_table")();
    auto schema = old_table.attr("schema");
    if (!schema.attr("equals")(new_table.attr("schema")).cast<bool>()) throw py::value_error("Input files must have matching schemas");
    auto names = schema.attr("names").cast<py::list>();
    if (py::len(py::set(names)) != py::len(names)) throw py::value_error("column names must be unique");
    auto key_names = normalize_keys(keys, schema);
    auto old_rows = old_table.attr("to_pylist")().cast<py::list>();
    auto new_rows = new_table.attr("to_pylist")().cast<py::list>();
    py::dict old_map, new_map;
    for (const auto& item : old_rows) {
        auto row = py::reinterpret_borrow<py::dict>(item);
        auto key = row_key(row, key_names);
        if (old_map.contains(key)) throw py::value_error("keys must be unique in each input");
        old_map[key] = row;
    }
    for (const auto& item : new_rows) {
        auto row = py::reinterpret_borrow<py::dict>(item);
        auto key = row_key(row, key_names);
        if (new_map.contains(key)) throw py::value_error("keys must be unique in each input");
        new_map[key] = row;
    }
    py::list added, removed, changed;
    for (const auto& entry : old_map) if (!new_map.contains(entry.first)) removed.append(entry.second);
    for (const auto& entry : new_map) {
        if (!old_map.contains(entry.first)) { added.append(entry.second); continue; }
        auto before = old_map[entry.first].cast<py::dict>();
        auto after = py::reinterpret_borrow<py::dict>(entry.second);
        py::list columns;
        for (const auto& name : names) if (!values_equal(before[name], after[name])) columns.append(name);
        if (!columns.empty()) {
            py::dict diff;
            diff["key"] = entry.first;
            diff["before"] = before;
            diff["after"] = after;
            diff["columns"] = columns;
            changed.append(diff);
        }
    }
    py::dict result;
    result["added"] = added;
    result["removed"] = removed;
    result["changed"] = changed;
    return result;
}

py::dict deduplicate(const py::object& path, const py::object& output, const py::object& keys, py::ssize_t batch_size) {
    if (batch_size <= 0) throw py::value_error("batch_size must be positive");
    auto table = dataset(path).attr("to_table")();
    auto key_names = normalize_keys(keys, table.attr("schema"));
    auto rows = table.attr("select")(key_names).attr("to_pylist")().cast<py::list>();
    py::set seen;
    py::list selected;
    int64_t index = 0;
    for (const auto& item : rows) {
        auto key = row_key(py::reinterpret_borrow<py::dict>(item), key_names);
        if (!seen.contains(key)) { seen.add(key); selected.append(index); }
        ++index;
    }
    auto arrow = py::module_::import("pyarrow");
    auto indices = arrow.attr("array")(selected, py::arg("type") = arrow.attr("int64")());
    auto result = write_table(table.attr("take")(indices), output, batch_size);
    result["removed_rows"] = index - static_cast<int64_t>(py::len(selected));
    return result;
}
}  // namespace

void bind_file_operations(py::module_& m) {
    m.def("_file_compare_data", &compare_data, py::arg("old"), py::arg("new"), py::arg("keys"));
    m.def("_file_deduplicate", &deduplicate, py::arg("path"), py::arg("output"), py::arg("keys"), py::arg("batch_size"));
    m.def("_file_check_constraints", &check_constraints, py::arg("path"), py::arg("rules"));
    m.def("_file_audit", &audit_file, py::arg("path"), py::arg("rules"), py::arg("batch_size"));
    m.def("_file_sample", &sample_to_file, py::arg("source"), py::arg("output"), py::arg("rows"), py::arg("seed"), py::arg("batch_size"));
    m.def("_file_inspect_cardinality", &inspect_cardinality, py::arg("path"), py::arg("columns"));
    m.def("_file_compress", &compress_file, py::arg("source"), py::arg("output"), py::arg("codec"), py::arg("batch_size"));
    m.def("_file_sort_to_file", &sort_to_file, py::arg("source"), py::arg("output"), py::arg("by"), py::arg("batch_size"));
    m.def("_file_aggregate_to_file", &aggregate_to_file, py::arg("source"), py::arg("output"), py::arg("by"), py::arg("metrics"), py::arg("batch_size"));
    m.def("_file_join_to_file", &join_to_file, py::arg("left"), py::arg("right"), py::arg("output"), py::arg("on"), py::arg("join_type"), py::arg("batch_size"));
    m.def("_file_transform_columns", &transform_columns, py::arg("source"), py::arg("output"), py::arg("mapping"), py::arg("rename"), py::arg("batch_size"));
    m.def("_file_inspect_nulls", &inspect_nulls, py::arg("path"), py::arg("batch_size"));
    m.def("_file_column_stats", &column_stats, py::arg("path"), py::arg("columns"));
    m.def("_file_check_integrity", &check_integrity, py::arg("path"), py::arg("batch_size"));
    m.def("_file_create_manifest", &create_manifest, py::arg("paths"));
    m.def("_file_convert", &convert, py::arg("source"), py::arg("destination"), py::arg("batch_size"), py::arg("filter"));
    m.def("_file_merge", &merge_files, py::arg("paths"), py::arg("destination"), py::arg("batch_size"));
    m.def("_file_validate", &validate_file, py::arg("path"), py::arg("schema"), py::arg("batch_size"));
    m.def("_file_read_many", &read_many, py::arg("paths"), py::arg("columns"), py::arg("filter"));
    m.def("_file_compare_schema", &compare_schema, py::arg("paths"));
    m.def("_file_detect_format", &detect_format, py::arg("path"));
    m.def("_file_fingerprint", &fingerprint, py::arg("path"), py::arg("chunk_size"));
}
