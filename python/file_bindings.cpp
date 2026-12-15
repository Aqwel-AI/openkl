#include <pybind11/pybind11.h>
#include <algorithm>
#include <array>
#include <cerrno>
#include <cctype>
#include <cmath>
#include <chrono>
#include <limits>
#if defined(__unix__) || defined(__APPLE__)
#include <sys/resource.h>
#endif
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <sstream>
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

template <typename Produce>
py::dict write_batches(const py::object& destination, const py::object& schema,
                       Produce produce, const py::object& compression = py::none()) {
    auto path = path_string(destination);
    auto suffix = std::filesystem::u8path(path).extension().u8string();
    std::transform(suffix.begin(), suffix.end(), suffix.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    if (suffix != ".csv" && suffix != ".parquet") throw py::value_error("Output must be CSV or Parquet");
    if (!compression.is_none() && suffix != ".parquet") throw py::value_error("Compression requires a Parquet destination");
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
        produce([&](const py::object& batch) {
            auto count = batch.attr("num_rows").cast<int64_t>();
            if (count) writer.attr("write_batch")(batch);
            rows += count;
        });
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

py::object scan_batches(const py::handle& data, py::ssize_t batch_size, const py::object& filter = py::none()) {
    return data.attr("scanner")(py::arg("batch_size") = batch_size, py::arg("filter") = filter,
                                py::arg("batch_readahead") = 1, py::arg("fragment_readahead") = 1)
               .attr("to_batches")();
}

py::dict write_datasets(const py::list& datasets, const py::object& destination, py::ssize_t batch_size,
                        const py::object& filter, const py::object& compression = py::none()) {
    if (batch_size <= 0) throw py::value_error("batch_size must be positive");
    if (datasets.empty()) throw py::value_error("Provide at least one input file");
    py::object schema = datasets[0].attr("schema");
    for (const auto& data : datasets) {
        if (!data.attr("schema").attr("equals")(schema).cast<bool>())
            throw py::value_error("Input files must have matching schemas");
    }
    return write_batches(destination, schema, [&](auto write) {
        for (const auto& data : datasets) {
            for (const auto& batch : scan_batches(data, batch_size, filter))
                write(py::reinterpret_borrow<py::object>(batch));
        }
    }, compression);
}

template <typename Transform>
py::dict write_transformed(const py::object& data, const py::object& output,
                           py::ssize_t batch_size, Transform transform) {
    if (batch_size <= 0) throw py::value_error("batch_size must be positive");
    py::object schema = data.attr("schema");
    auto empty = py::module_::import("pyarrow").attr("RecordBatch").attr("from_pylist")(
        py::list(), py::arg("schema") = schema);
    py::object output_schema = transform(empty).attr("schema");
    return write_batches(output, output_schema, [&](auto write) {
        for (const auto& batch : scan_batches(data, batch_size))
            write(transform(py::reinterpret_borrow<py::object>(batch)));
    });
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

py::dict check_integrity(const py::object& path, py::ssize_t batch_size, bool verify_checksums = false) {
    if (batch_size <= 0) throw py::value_error("batch_size must be positive");
    py::dict result;
    try {
        int64_t rows = 0;
        if (verify_checksums) {
            if (detect_format(path) != "parquet") throw py::value_error("page checksum verification requires Parquet");
            auto reader = py::module_::import("pyarrow.parquet").attr("ParquetFile")(path, py::arg("page_checksum_verification") = true);
            try {
                for (const auto& batch : reader.attr("iter_batches")(py::arg("batch_size") = batch_size)) {
                    batch.attr("validate")(py::arg("full") = true);
                    rows += batch.attr("num_rows").cast<int64_t>();
                }
                reader.attr("close")();
            } catch (...) {
                try { reader.attr("close")(); } catch (...) { PyErr_Clear(); }
                throw;
            }
        } else {
            auto data = dataset(path);
            auto scanner = data.attr("scanner")(py::arg("batch_size") = batch_size);
            for (const auto& batch : scanner.attr("to_batches")()) {
                batch.attr("validate")(py::arg("full") = true);
                rows += batch.attr("num_rows").cast<int64_t>();
            }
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
    py::object schema = data.attr("schema");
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
    }
    return write_transformed(data, output, batch_size, [&](const py::object& batch) {
        return rename ? batch.attr("rename_columns")(names)
                      : batch.attr("cast")(schema, py::arg("safe") = true);
    });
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

py::object disallowed_mask(const py::object& column, const py::handle& values) {
    if (!py::isinstance<py::list>(values) && !py::isinstance<py::tuple>(values))
        throw py::type_error("allowed must be a list or tuple");
    for (const auto& value : py::reinterpret_borrow<py::iterable>(values))
        if (value.is_none()) throw py::value_error("allowed must not contain null; use not_null separately");
    auto arrow = py::module_::import("pyarrow");
    auto compute = py::module_::import("pyarrow.compute");
    auto choices = arrow.attr("array")(values, py::arg("type") = column.attr("type"));
    auto included = compute.attr("is_in")(column, py::arg("value_set") = choices);
    return compute.attr("and_kleene")(compute.attr("is_valid")(column), compute.attr("invert")(included));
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
            if (name != "not_null" && name != "unique" && name != "min" && name != "max" && name != "allowed") throw py::value_error("supported rules are not_null, unique, min, max and allowed");
            if ((name == "not_null" || name == "unique") && !py::isinstance<py::bool_>(option.second)) throw py::type_error("not_null and unique must be booleans");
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
        if (options.contains("min") && options.contains("max")) {
            int bad = PyObject_RichCompareBool(options["min"].ptr(), options["max"].ptr(), Py_GT);
            if (bad < 0) throw py::error_already_set();
            if (bad) throw py::value_error("min must not exceed max");
        }
        for (const auto* limit : {"min", "max"}) {
            if (!options.contains(limit)) continue;
            auto mask = compute.attr(std::string(limit) == "min" ? "less" : "greater")(column, options[limit]);
            auto clean_mask = compute.attr("fill_null")(mask, false);
            auto scalar = compute.attr("sum")(clean_mask).attr("as_py")();
            auto violations = scalar.is_none() ? 0 : scalar.cast<int64_t>();
            report[(std::string(limit) + "_violations").c_str()] = violations;
            column_valid = column_valid && violations == 0;
        }
        if (options.contains("allowed")) {
            auto mask = disallowed_mask(column, options["allowed"]);
            auto count = compute.attr("sum")(compute.attr("fill_null")(mask, false)).attr("as_py")();
            auto violations = count.is_none() ? 0 : count.cast<int64_t>();
            report["allowed_violations"] = violations;
            column_valid = column_valid && violations == 0;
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

py::dict compare_data(const py::object& old_path, const py::object& new_path, const py::object& keys,
                      const py::object& projection) {
    auto old_table = dataset(old_path).attr("to_table")(py::arg("columns") = projection);
    auto new_table = dataset(new_path).attr("to_table")(py::arg("columns") = projection);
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
    auto data = dataset(path);
    auto key_names = normalize_keys(keys, data.attr("schema"));
    py::set seen;
    int64_t removed = 0;
    auto arrow = py::module_::import("pyarrow");
    auto result = write_transformed(data, output, batch_size, [&](const py::object& batch) {
        auto rows = batch.attr("select")(key_names).attr("to_pylist")().cast<py::list>();
        py::list selected;
        int64_t index = 0;
        for (const auto& item : rows) {
            auto key = row_key(py::reinterpret_borrow<py::dict>(item), key_names);
            if (seen.contains(key)) ++removed;
            else { seen.add(key); selected.append(index); }
            ++index;
        }
        auto indices = arrow.attr("array")(selected, py::arg("type") = arrow.attr("int64")());
        return batch.attr("take")(indices);
    });
    result["removed_rows"] = removed;
    return result;
}

py::dict split_file(const py::object& source, const py::object& output_dir, int64_t rows_per_file,
                    const std::string& format, py::ssize_t batch_size) {
    if (rows_per_file <= 0 || batch_size <= 0) throw py::value_error("rows and batch_size must be positive");
    if (format != "csv" && format != "parquet") throw py::value_error("format must be csv or parquet");
    auto input = dataset(source);
    auto os = py::module_::import("os");
    auto os_path = py::module_::import("os.path");
    auto output = path_string(output_dir);
    auto parent = os_path.attr("dirname")(output);
    if (py::len(parent) == 0) parent = py::str(".");
    auto temp = py::module_::import("tempfile").attr("TemporaryDirectory")(
        py::arg("prefix") = ".openkl-split-", py::arg("dir") = parent);
    auto staging = temp.attr("name");
    auto module = py::module_::import(format == "csv" ? "pyarrow.csv" : "pyarrow.parquet");
    py::list names;
    py::list published;
    py::object writer = py::none();
    int64_t current_rows = 0, total_rows = 0;
    bool created = false;
    try {
        auto open_writer = [&]() {
            std::ostringstream name;
            name << "part-" << std::setfill('0') << std::setw(5) << py::len(names) << "." << format;
            py::str filename(name.str());
            names.append(filename);
            writer = module.attr(format == "csv" ? "CSVWriter" : "ParquetWriter")(
                os_path.attr("join")(staging, filename), input.attr("schema"));
            current_rows = 0;
        };
        auto scanner = input.attr("scanner")(py::arg("batch_size") = batch_size,
                                               py::arg("use_threads") = false);
        for (const auto& batch : scanner.attr("to_batches")()) {
            const auto count = batch.attr("num_rows").cast<int64_t>();
            int64_t offset = 0;
            while (offset < count) {
                if (writer.is_none()) open_writer();
                const auto take = std::min(rows_per_file - current_rows, count - offset);
                writer.attr("write_batch")(batch.attr("slice")(offset, take));
                current_rows += take;
                total_rows += take;
                offset += take;
                if (current_rows == rows_per_file) { writer.attr("close")(); writer = py::none(); }
            }
        }
        // Preserve schema even if the input has no rows.
        if (names.empty()) open_writer();
        if (!writer.is_none()) { writer.attr("close")(); writer = py::none(); }
        // Reserve the output directory exclusively before linking completed files.
        os.attr("mkdir")(output);
        created = true;
        for (const auto& name : names) {
            auto destination = os_path.attr("join")(output, name);
            os.attr("link")(os_path.attr("join")(staging, name), destination);
            published.append(destination);
        }
        temp.attr("cleanup")();
    } catch (...) {
        try { if (!writer.is_none()) writer.attr("close")(); } catch (...) { PyErr_Clear(); }
        for (const auto& path : published) {
            try { os.attr("unlink")(path); } catch (...) { PyErr_Clear(); }
        }
        if (created) { try { os.attr("rmdir")(output); } catch (...) { PyErr_Clear(); } }
        try { temp.attr("cleanup")(); } catch (...) { PyErr_Clear(); }
        throw;
    }
    py::dict result;
    result["path"] = output;
    result["rows"] = total_rows;
    result["files"] = published;
    return result;
}

py::dict inspect_outliers(const py::object& path, const std::string& column_name, double multiplier) {
    if (!std::isfinite(multiplier) || multiplier < 0) throw py::value_error("multiplier must be finite and nonnegative");
    auto table = dataset(path).attr("to_table")();
    auto schema = table.attr("schema");
    if (schema.attr("get_field_index")(column_name).cast<int>() < 0) throw py::key_error("unknown or ambiguous column");
    auto column = table.attr("column")(column_name);
    auto types = py::module_::import("pyarrow.types");
    auto type = column.attr("type");
    if (!types.attr("is_integer")(type).cast<bool>() && !types.attr("is_floating")(type).cast<bool>())
        throw py::type_error("outlier column must have an integer or floating type");
    auto compute = py::module_::import("pyarrow.compute");
    auto finite = compute.attr("filter")(column, compute.attr("is_finite")(column));
    py::dict result;
    result["method"] = "iqr";
    result["multiplier"] = multiplier;
    if (py::len(finite) == 0) {
        result["q1"] = py::none(); result["q3"] = py::none();
        result["lower"] = py::none(); result["upper"] = py::none();
        result["outliers"] = table.attr("slice")(0, 0);
        return result;
    }
    py::list probabilities; probabilities.append(0.25); probabilities.append(0.75);
    auto q = compute.attr("quantile")(finite, py::arg("q") = probabilities).attr("to_pylist")().cast<py::list>();
    const double q1 = q[0].cast<double>(), q3 = q[1].cast<double>();
    const double lower = q1 - multiplier * (q3 - q1), upper = q3 + multiplier * (q3 - q1);
    auto outside = compute.attr("or_kleene")(compute.attr("less")(column, lower), compute.attr("greater")(column, upper));
    auto valid = compute.attr("and_kleene")(outside, compute.attr("is_finite")(column));
    auto mask = compute.attr("fill_null")(valid, false);
    result["q1"] = q1; result["q3"] = q3; result["lower"] = lower; result["upper"] = upper;
    result["outliers"] = table.attr("filter")(mask);
    return result;
}

py::object mask_batch(py::object batch, const py::dict& rules) {
    auto schema = batch.attr("schema");
    auto arrow = py::module_::import("pyarrow");
    auto rows = batch.attr("num_rows").cast<int64_t>();
    for (const auto& entry : rules) {
        if (!py::isinstance<py::str>(entry.first)) throw py::type_error("column names must be strings");
        if (!py::isinstance<py::dict>(entry.second)) throw py::type_error("mask rules must be dictionaries");
        auto rule = py::reinterpret_borrow<py::dict>(entry.second);
        if (!rule.contains("mode")) throw py::value_error("mask rule requires a mode");
        auto mode = py::str(rule["mode"]).cast<std::string>();
        for (const auto& option : rule) {
            auto key = py::str(option.first).cast<std::string>();
            if (key != "mode" && key != "value") throw py::value_error("unknown mask rule option");
        }
        if (mode != "null" && mode != "constant") throw py::value_error("mask mode must be null or constant");
        if (mode == "null" && rule.contains("value")) throw py::value_error("null mode does not accept a value");
        if (mode == "constant" && (!rule.contains("value") || rule["value"].is_none()))
            throw py::value_error("constant mode requires a non-null value");
        int index = schema.attr("get_field_index")(entry.first).cast<int>();
        if (index < 0) throw py::key_error("unknown or ambiguous column");
        auto field = schema.attr("field")(index);
        py::object array;
        if (mode == "null") array = arrow.attr("nulls")(rows, py::arg("type") = field.attr("type"));
        else {
            auto scalar = arrow.attr("scalar")(rule["value"], py::arg("type") = field.attr("type"));
            array = arrow.attr("repeat")(scalar, rows);
        }
        batch = batch.attr("set_column")(index, field, array);
    }
    return batch;
}

py::dict mask_columns(const py::object& source, const py::object& output,
                      const py::dict& rules, py::ssize_t batch_size) {
    return write_transformed(dataset(source), output, batch_size,
                             [&](const py::object& batch) { return mask_batch(batch, rules); });
}

py::object normalize_batch(py::object batch, const py::dict& rules) {
    auto schema = batch.attr("schema");
    auto types = py::module_::import("pyarrow.types");
    auto compute = py::module_::import("pyarrow.compute");
    for (const auto& entry : rules) {
        if (!py::isinstance<py::str>(entry.first)) throw py::type_error("column names must be strings");
        if (!py::isinstance<py::dict>(entry.second)) throw py::type_error("normalization rules must be dictionaries");
        int index = schema.attr("get_field_index")(entry.first).cast<int>();
        if (index < 0) throw py::key_error("unknown or ambiguous column");
        auto field = schema.attr("field")(index);
        if (!types.attr("is_string")(field.attr("type")).cast<bool>() &&
            !types.attr("is_large_string")(field.attr("type")).cast<bool>())
            throw py::type_error("normalization requires string columns");
        auto options = py::reinterpret_borrow<py::dict>(entry.second);
        for (const auto& option : options) {
            auto name = py::str(option.first).cast<std::string>();
            if (name != "trim" && name != "lower") throw py::value_error("supported normalization rules are trim and lower");
            if (!py::isinstance<py::bool_>(option.second)) throw py::type_error("normalization options must be booleans");
        }
        auto column = batch.attr("column")(index);
        if (options.contains("trim") && options["trim"].cast<bool>()) column = compute.attr("utf8_trim_whitespace")(column);
        if (options.contains("lower") && options["lower"].cast<bool>()) column = compute.attr("utf8_lower")(column);
        batch = batch.attr("set_column")(index, field, column);
    }
    return batch;
}

py::dict normalize_file(const py::object& source, const py::object& output,
                        const py::dict& rules, py::ssize_t batch_size) {
    return write_transformed(dataset(source), output, batch_size,
                             [&](const py::object& batch) { return normalize_batch(batch, rules); });
}

py::dict extract_errors(const py::object& source, const py::object& output_dir,
                        const py::dict& rules, py::ssize_t batch_size) {
    if (batch_size <= 0) throw py::value_error("batch_size must be positive");
    auto table = dataset(source).attr("to_table")();
    auto schema = table.attr("schema");
    auto compute = py::module_::import("pyarrow.compute");
    auto arrow = py::module_::import("pyarrow");
    auto total = table.attr("num_rows").cast<int64_t>();
    std::vector<bool> rejected(static_cast<size_t>(total), false);
    std::vector<py::list> violations(static_cast<size_t>(total));
    for (const auto& entry : rules) {
        if (!py::isinstance<py::str>(entry.first)) throw py::type_error("column names must be strings");
        if (!py::isinstance<py::dict>(entry.second)) throw py::type_error("rules must be dictionaries");
        int index = schema.attr("get_field_index")(entry.first).cast<int>();
        if (index < 0) throw py::key_error("unknown or ambiguous column");
        auto column = table.attr("column")(index);
        auto options = py::reinterpret_borrow<py::dict>(entry.second);
        for (const auto& rule : options) {
            auto name = py::str(rule.first).cast<std::string>();
            if (name != "not_null" && name != "min" && name != "max" && name != "allowed")
                throw py::value_error("supported extraction rules are not_null, min, max and allowed");
            if (name == "not_null" && !py::isinstance<py::bool_>(rule.second))
                throw py::type_error("not_null must be a boolean");
        }
        if (options.contains("min") && options.contains("max")) {
            auto invalid = PyObject_RichCompareBool(options["min"].ptr(), options["max"].ptr(), Py_GT);
            if (invalid < 0) throw py::error_already_set();
            if (invalid) throw py::value_error("min must not exceed max");
        }
        for (const auto* name : {"not_null", "min", "max", "allowed"}) {
            if (!options.contains(name)) continue;
            if (std::string(name) == "not_null" && !options[name].cast<bool>()) continue;
            py::object mask;
            if (std::string(name) == "not_null") mask = compute.attr("is_null")(column);
            else if (std::string(name) == "allowed") mask = disallowed_mask(column, options[name]);
            else mask = compute.attr(std::string(name) == "min" ? "less" : "greater")(column, options[name]);
            auto values = compute.attr("fill_null")(mask, false).attr("to_pylist")().cast<py::list>();
            for (int64_t i = 0; i < total; ++i) {
                if (!values[i].cast<bool>()) continue;
                rejected[static_cast<size_t>(i)] = true;
                py::dict reason;
                reason["column"] = entry.first;
                reason["rule"] = name;
                violations[static_cast<size_t>(i)].append(reason);
            }
        }
    }
    py::list good_mask, bad_mask, errors;
    int64_t rejected_count = 0;
    for (int64_t i = 0; i < total; ++i) {
        bool bad = rejected[static_cast<size_t>(i)];
        good_mask.append(!bad); bad_mask.append(bad);
        if (bad) {
            ++rejected_count;
            py::dict item; item["row"] = i; item["violations"] = violations[static_cast<size_t>(i)];
            errors.append(item);
        }
    }
    auto good = table.attr("filter")(arrow.attr("array")(good_mask, py::arg("type") = arrow.attr("bool_")()));
    auto bad = table.attr("filter")(arrow.attr("array")(bad_mask, py::arg("type") = arrow.attr("bool_")()));
    auto os = py::module_::import("os");
    auto ospath = py::module_::import("os.path");
    auto output = path_string(output_dir);
    auto parent = ospath.attr("dirname")(output);
    if (py::len(parent) == 0) parent = py::str(".");
    auto temp = py::module_::import("tempfile").attr("TemporaryDirectory")(py::arg("prefix") = ".openkl-validation-", py::arg("dir") = parent);
    auto staging = temp.attr("name");
    py::list published;
    bool created = false;
    try {
        write_table(good, ospath.attr("join")(staging, "accepted.parquet"), batch_size);
        write_table(bad, ospath.attr("join")(staging, "rejected.parquet"), batch_size);
        os.attr("mkdir")(output);
        created = true;
        for (const auto* name : {"accepted.parquet", "rejected.parquet"}) {
            auto dest = ospath.attr("join")(output, name);
            os.attr("link")(ospath.attr("join")(staging, name), dest);
            published.append(dest);
        }
        temp.attr("cleanup")();
    } catch (...) {
        for (const auto& path : published) { try { os.attr("unlink")(path); } catch (...) { PyErr_Clear(); } }
        if (created) { try { os.attr("rmdir")(output); } catch (...) { PyErr_Clear(); } }
        try { temp.attr("cleanup")(); } catch (...) { PyErr_Clear(); }
        throw;
    }
    py::dict result;
    result["accepted_path"] = published[0]; result["rejected_path"] = published[1];
    result["accepted_rows"] = total - rejected_count; result["rejected_rows"] = rejected_count;
    result["errors"] = errors;
    return result;
}

py::object duplicate_rows(const py::object& path, const py::object& keys) {
    auto table = dataset(path).attr("to_table")();
    auto key_names = normalize_keys(keys, table.attr("schema"));
    auto rows = table.attr("select")(key_names).attr("to_pylist")().cast<py::list>();
    // One sentinel groups all floating NaNs without colliding with real values.
    auto nan_key = py::module_::import("builtins").attr("object")();
    py::dict counts;
    py::list row_keys;
    for (const auto& item : rows) {
        auto row = py::reinterpret_borrow<py::dict>(item);
        py::tuple key(py::len(key_names));
        for (py::ssize_t i = 0; i < static_cast<py::ssize_t>(py::len(key_names)); ++i) {
            auto value = row[key_names[i]];
            if (PyFloat_Check(value.ptr()) && std::isnan(PyFloat_AsDouble(value.ptr()))) key[i] = nan_key;
            else key[i] = value;
        }
        auto n = counts.contains(key) ? counts[key].cast<int64_t>() : 0;
        counts[key] = n + 1;
        row_keys.append(key);
    }
    py::list indices;
    for (py::ssize_t i = 0; i < static_cast<py::ssize_t>(py::len(row_keys)); ++i)
        if (counts[row_keys[i]].cast<int64_t>() > 1) indices.append(i);
    auto arrow = py::module_::import("pyarrow");
    auto selected = arrow.attr("array")(indices, py::arg("type") = arrow.attr("int64")());
    return table.attr("take")(selected);
}

py::dict reconcile_schema(const py::iterable& paths, const py::object& output,
                          const std::string& columns_policy, const std::string& type_policy,
                          py::ssize_t batch_size) {
    if (batch_size <= 0) throw py::value_error("batch_size must be positive");
    if (columns_policy != "union" && columns_policy != "exact") throw py::value_error("columns_policy must be union or exact");
    if (type_policy != "safe" && type_policy != "exact") throw py::value_error("type_policy must be safe or exact");
    auto arrow = py::module_::import("pyarrow");
    py::list datasets, schemas;
    py::object first = py::none();
    for (const auto& path : paths) {
        auto data = dataset(py::reinterpret_borrow<py::object>(path));
        auto schema = data.attr("schema");
        auto names = schema.attr("names").cast<py::list>();
        if (py::len(py::set(names)) != py::len(names)) throw py::value_error("duplicate column names are unsupported");
        if (first.is_none()) first = schema;
        else {
            if (columns_policy == "exact" && !py::set(names).equal(py::set(first.attr("names"))))
                throw py::value_error("column names must match");
            if (type_policy == "exact") {
                for (const auto& field : schema) {
                    auto name = field.attr("name");
                    int idx = first.attr("get_field_index")(name).cast<int>();
                    if (idx >= 0 && !field.attr("type").attr("equals")(first.attr("field")(idx).attr("type")).cast<bool>())
                        throw py::type_error("column types must match");
                }
            }
        }
        datasets.append(data); schemas.append(schema);
    }
    if (datasets.empty()) throw py::value_error("Provide at least one input file");
    auto merged = arrow.attr("unify_schemas")(schemas, py::arg("promote_options") = type_policy == "safe" ? "permissive" : "default");
    if (columns_policy == "union") {
        for (py::ssize_t i = 0; i < static_cast<py::ssize_t>(py::len(merged)); ++i) {
            auto field = merged.attr("field")(i);
            if (field.attr("nullable").cast<bool>()) continue;
            for (const auto& schema : schemas) {
                if (schema.attr("get_field_index")(field.attr("name")).cast<int>() < 0) {
                    merged = merged.attr("set")(i, field.attr("with_nullable")(true));
                    break;
                }
            }
        }
    }
    auto compute = py::module_::import("pyarrow.compute");
    auto report = write_batches(output, merged, [&](auto write) {
        for (const auto& data : datasets) {
            auto original_schema = data.attr("schema");
            std::vector<int> indices;
            for (const auto& field : merged)
                indices.push_back(original_schema.attr("get_field_index")(field.attr("name")).cast<int>());
            for (const auto& batch : scan_batches(data, batch_size)) {
                py::list columns;
                size_t position = 0;
                for (const auto& field : merged) {
                    int index = indices[position++];
                    auto type = field.attr("type");
                    if (index < 0) columns.append(arrow.attr("nulls")(batch.attr("num_rows"), py::arg("type") = type));
                    else columns.append(compute.attr("cast")(batch.attr("column")(index), py::arg("target_type") = type, py::arg("safe") = true));
                }
                write(arrow.attr("RecordBatch").attr("from_arrays")(columns, py::arg("schema") = merged));
            }
        }
    });
    report["schema"] = merged;
    return report;
}

py::dict benchmark_file(const py::object& path, py::ssize_t batch_size) {
    if (batch_size <= 0) throw py::value_error("batch_size must be positive");
    const auto started = std::chrono::steady_clock::now();
    auto data = dataset(path);
    int64_t rows = 0;
    auto scanner = data.attr("scanner")(py::arg("batch_size") = batch_size);
    for (const auto& batch : scanner.attr("to_batches")()) rows += batch.attr("num_rows").cast<int64_t>();
    const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
    auto bytes = py::module_::import("os").attr("stat")(path).attr("st_size").cast<int64_t>();
    py::dict result;
    result["rows"] = rows; result["file_bytes"] = bytes; result["seconds"] = seconds;
    result["bytes_per_second"] = seconds > 0 ? static_cast<double>(bytes) / seconds : 0.0;
    result["peak_process_memory_bytes"] = py::none();
#if defined(__unix__) || defined(__APPLE__)
    struct rusage usage{};
    if (getrusage(RUSAGE_SELF, &usage) == 0) {
#if defined(__APPLE__)
        result["peak_process_memory_bytes"] = py::int_(static_cast<int64_t>(usage.ru_maxrss));
#else
        result["peak_process_memory_bytes"] = py::int_(static_cast<int64_t>(usage.ru_maxrss) * 1024);
#endif
    }
#endif
    return result;
}

py::dict estimate_output_size(const py::object& path, const std::string& format, int64_t sample_rows) {
    if (sample_rows <= 0) throw py::value_error("sample_rows must be positive");
    if (format != "csv" && format != "parquet") throw py::value_error("format must be csv or parquet");
    auto data = dataset(path);
    auto total = data.attr("count_rows")().cast<int64_t>();
    auto sample = data.attr("head")(sample_rows);
    auto count = sample.attr("num_rows").cast<int64_t>();
    auto arrow = py::module_::import("pyarrow");
    auto sink = arrow.attr("BufferOutputStream")();
    auto module = py::module_::import(format == "csv" ? "pyarrow.csv" : "pyarrow.parquet");
    module.attr(format == "csv" ? "write_csv" : "write_table")(sample, sink);
    auto bytes = sink.attr("getvalue")().attr("size").cast<int64_t>();
    long double estimate = count ? std::ceil(static_cast<long double>(bytes) * total / count) : bytes;
    if (estimate >= static_cast<long double>(std::numeric_limits<int64_t>::max())) throw std::overflow_error("estimated size exceeds int64");
    py::dict result;
    result["format"] = format; result["total_rows"] = total; result["sample_rows"] = count;
    result["sample_bytes"] = bytes; result["estimated_bytes"] = static_cast<int64_t>(estimate);
    result["method"] = "first rows extrapolation; includes sample file overhead";
    return result;
}

py::dict check_encoding(const py::object& source, int64_t max_errors) {
    if (max_errors < 0) throw py::value_error("max_errors must be nonnegative");
    auto path = path_string(source);
    auto input = open_file(path);
    std::array<unsigned char, 4> bom{};
    input.read(reinterpret_cast<char*>(bom.data()), bom.size());
    auto bom_length = input.gcount();
    input.clear(); input.seekg(0);
    if (!input) throw std::runtime_error("Unable to seek input file: " + path);
    py::object bom_encoding = py::none();
    if (bom_length >= 4 && bom[0] == 0xff && bom[1] == 0xfe && bom[2] == 0 && bom[3] == 0) bom_encoding = py::str("utf-32-le");
    else if (bom_length >= 4 && bom[0] == 0 && bom[1] == 0 && bom[2] == 0xfe && bom[3] == 0xff) bom_encoding = py::str("utf-32-be");
    else if (bom_length >= 2 && bom[0] == 0xff && bom[1] == 0xfe) bom_encoding = py::str("utf-16-le");
    else if (bom_length >= 2 && bom[0] == 0xfe && bom[1] == 0xff) bom_encoding = py::str("utf-16-be");
    else if (bom_length >= 3 && bom[0] == 0xef && bom[1] == 0xbb && bom[2] == 0xbf) bom_encoding = py::str("utf-8-sig");
    py::list offsets;
    int64_t errors = 0, index = 0, start = 0;
    int remaining = 0, min_byte = 0x80, max_byte = 0xbf;
    auto record = [&](int64_t offset) { ++errors; if (py::len(offsets) < static_cast<size_t>(max_errors)) offsets.append(offset); };
    char raw;
    while (input.get(raw)) {
        unsigned char byte = static_cast<unsigned char>(raw);
        bool process = true;
        while (process) {
            process = false;
            if (remaining) {
                if (byte < min_byte || byte > max_byte) {
                    record(start); remaining = 0; min_byte = 0x80; max_byte = 0xbf; process = true;
                } else {
                    --remaining; min_byte = 0x80; max_byte = 0xbf;
                }
            } else if (byte <= 0x7f) {
                // ASCII is valid UTF-8.
            } else if (byte >= 0xc2 && byte <= 0xdf) {
                start = index; remaining = 1;
            } else if (byte >= 0xe0 && byte <= 0xef) {
                start = index; remaining = 2;
                if (byte == 0xe0) min_byte = 0xa0;
                if (byte == 0xed) max_byte = 0x9f;
            } else if (byte >= 0xf0 && byte <= 0xf4) {
                start = index; remaining = 3;
                if (byte == 0xf0) min_byte = 0x90;
                if (byte == 0xf4) max_byte = 0x8f;
            } else record(index);
        }
        ++index;
    }
    if (input.bad()) throw std::runtime_error("Failed to read file: " + path);
    if (remaining) record(start);
    py::dict result;
    result["utf8_valid"] = errors == 0;
    result["invalid_utf8_sequences"] = errors;
    result["invalid_utf8_offsets"] = offsets;
    result["offsets_truncated"] = errors > max_errors;
    result["bom_encoding"] = bom_encoding;
    result["suggested_encoding"] = !bom_encoding.is_none() ? bom_encoding : (errors == 0 ? py::object(py::str("utf-8")) : py::object(py::none()));
    return result;
}

py::dict convert_encoding(const py::object& source, const py::object& destination,
                          const std::string& source_encoding, const std::string& target_encoding,
                          py::ssize_t chunk_chars) {
    if (chunk_chars <= 0) throw py::value_error("chunk_chars must be positive");
    auto os = py::module_::import("os");
    auto ospath = py::module_::import("os.path");
    auto output = path_string(destination);
    auto parent = ospath.attr("dirname")(output);
    if (py::len(parent) == 0) parent = py::str(".");
    auto reader = py::module_::import("builtins").attr("open")(source, "r", py::arg("encoding") = source_encoding,
                                                                py::arg("errors") = "strict", py::arg("newline") = "");
    py::object writer = py::none(), temporary = py::none(), fd = py::none();
    int64_t characters = 0;
    try {
        py::tuple temp = py::module_::import("tempfile").attr("mkstemp")(py::arg("prefix") = ".openkl-text-", py::arg("dir") = parent);
        fd = temp[0]; temporary = temp[1];
        writer = os.attr("fdopen")(fd, "w", py::arg("encoding") = target_encoding,
                                   py::arg("errors") = "strict", py::arg("newline") = "");
        fd = py::none();
        while (true) {
            auto chunk = reader.attr("read")(chunk_chars);
            auto count = py::len(chunk);
            if (!count) break;
            writer.attr("write")(chunk);
            characters += static_cast<int64_t>(count);
        }
        writer.attr("close")(); writer = py::none();
        reader.attr("close")(); reader = py::none();
        os.attr("link")(temporary, output);
        os.attr("unlink")(temporary);
    } catch (...) {
        try { if (!writer.is_none()) writer.attr("close")(); } catch (...) { PyErr_Clear(); }
        try { if (!fd.is_none()) os.attr("close")(fd); } catch (...) { PyErr_Clear(); }
        try { if (!reader.is_none()) reader.attr("close")(); } catch (...) { PyErr_Clear(); }
        try { if (!temporary.is_none()) os.attr("unlink")(temporary); } catch (...) { PyErr_Clear(); }
        throw;
    }
    py::dict result;
    result["path"] = output; result["characters"] = characters;
    result["source_encoding"] = source_encoding; result["target_encoding"] = target_encoding;
    return result;
}

py::dict repair_csv(const py::object& source, const py::object& output, const std::string& on_invalid) {
    if (on_invalid != "skip") throw py::value_error("on_invalid must be explicitly set to skip");
    auto os = py::module_::import("os");
    auto ospath = py::module_::import("os.path");
    auto destination = path_string(output);
    auto suffix = std::filesystem::u8path(destination).extension().u8string();
    std::transform(suffix.begin(), suffix.end(), suffix.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    if (suffix != ".csv") throw py::value_error("repair output must have a .csv extension");
    auto input = py::module_::import("builtins").attr("open")(source, "r", py::arg("encoding") = "utf-8-sig", py::arg("newline") = "");
    py::list headers;
    try {
        auto reader = py::module_::import("csv").attr("reader")(input, py::arg("strict") = true);
        headers = py::module_::import("builtins").attr("next")(reader).cast<py::list>();
        input.attr("close")();
    } catch (...) { try { input.attr("close")(); } catch (...) { PyErr_Clear(); } throw; }
    if (headers.empty() || py::len(py::set(headers)) != py::len(headers)) throw py::value_error("CSV header names must be unique and nonempty");
    for (const auto& name : headers) if (py::str(name).cast<std::string>().empty()) throw py::value_error("CSV header names must be unique and nonempty");
    auto arrow = py::module_::import("pyarrow");
    auto csv = py::module_::import("pyarrow.csv");
    py::dict column_types;
    for (const auto& name : headers) column_types[name] = arrow.attr("string")();
    py::list rejections;
    py::cpp_function handler([rejections](const py::object& row) mutable {
        py::dict entry;
        entry["expected_columns"] = row.attr("expected_columns");
        entry["actual_columns"] = row.attr("actual_columns");
        entry["row_number"] = row.attr("number");
        entry["text"] = row.attr("text");
        rejections.append(entry);
        return std::string("skip");
    });
    auto reader = csv.attr("open_csv")(source,
        py::arg("read_options") = csv.attr("ReadOptions")(py::arg("use_threads") = false),
        py::arg("parse_options") = csv.attr("ParseOptions")(py::arg("invalid_row_handler") = handler, py::arg("newlines_in_values") = true),
        py::arg("convert_options") = csv.attr("ConvertOptions")(py::arg("column_types") = column_types,
                              py::arg("strings_can_be_null") = false, py::arg("quoted_strings_can_be_null") = false));
    auto parent = ospath.attr("dirname")(destination);
    if (py::len(parent) == 0) parent = py::str(".");
    py::object temp = py::none(), writer = py::none();
    int64_t kept = 0;
    try {
        auto pair = py::module_::import("tempfile").attr("mkstemp")(py::arg("prefix") = ".openkl-repair-", py::arg("dir") = parent).cast<py::tuple>();
        temp = pair[1];
        os.attr("close")(pair[0]);
        writer = csv.attr("CSVWriter")(temp, reader.attr("schema"));
        for (const auto& batch : reader) {
            writer.attr("write_batch")(batch);
            kept += batch.attr("num_rows").cast<int64_t>();
        }
        writer.attr("close")(); writer = py::none();
        reader.attr("close")(); reader = py::none();
        os.attr("link")(temp, destination);
        os.attr("unlink")(temp);
    } catch (...) {
        try { if (!writer.is_none()) writer.attr("close")(); } catch (...) { PyErr_Clear(); }
        try { if (!reader.is_none()) reader.attr("close")(); } catch (...) { PyErr_Clear(); }
        try { if (!temp.is_none()) os.attr("unlink")(temp); } catch (...) { PyErr_Clear(); }
        throw;
    }
    py::dict result;
    result["path"] = destination; result["kept_rows"] = kept;
    result["skipped_rows"] = py::len(rejections); result["rejections"] = rejections;
    return result;
}

py::dict detect_sensitive_columns(const py::object& source, int64_t sample_rows) {
    if (sample_rows <= 0) throw py::value_error("sample_rows must be positive");
    auto table = dataset(source).attr("head")(sample_rows);
    auto schema = table.attr("schema");
    auto names = schema.attr("names").cast<py::list>();
    auto types = py::module_::import("pyarrow.types");
    auto compute = py::module_::import("pyarrow.compute");
    py::list suggestions;
    for (py::ssize_t i = 0; i < static_cast<py::ssize_t>(py::len(names)); ++i) {
        auto name = names[i];
        auto lower = py::str(name).cast<std::string>();
        std::transform(lower.begin(), lower.end(), lower.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
        py::list reasons;
        for (const auto* word : {"email", "e-mail", "phone", "ssn", "passport"}) {
            if (lower.find(word) != std::string::npos) { reasons.append("column name suggests personal information"); break; }
        }
        auto column = table.attr("column")(i);
        auto type = column.attr("type");
        int64_t matches = 0;
        if (types.attr("is_string")(type).cast<bool>() || types.attr("is_large_string")(type).cast<bool>()) {
            auto mask = compute.attr("match_substring_regex")(column,
                R"(^[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}$)");
            auto total = compute.attr("sum")(compute.attr("fill_null")(mask, false)).attr("as_py")();
            if (!total.is_none()) matches = total.cast<int64_t>();
            if (matches) reasons.append("sample contains email-like values");
        }
        if (!reasons.empty()) {
            py::dict suggestion;
            suggestion["column"] = name; suggestion["reasons"] = reasons;
            suggestion["email_like_sample_values"] = matches;
            suggestions.append(suggestion);
        }
    }
    py::dict result;
    result["sample_rows"] = table.attr("num_rows"); result["suggestions"] = suggestions;
    return result;
}
}  // namespace

void bind_file_operations(py::module_& m) {
    m.def("_file_detect_sensitive_columns", &detect_sensitive_columns, py::arg("path"), py::arg("sample_rows"));
    m.def("_file_repair_csv", &repair_csv, py::arg("path"), py::arg("output"), py::arg("on_invalid"));
    m.def("_file_check_encoding", &check_encoding, py::arg("path"), py::arg("max_errors"));
    m.def("_file_convert_encoding", &convert_encoding, py::arg("source"), py::arg("destination"), py::arg("source_encoding"), py::arg("target_encoding"), py::arg("chunk_chars"));
    m.def("_file_benchmark", &benchmark_file, py::arg("path"), py::arg("batch_size"));
    m.def("_file_estimate_output_size", &estimate_output_size, py::arg("path"), py::arg("format"), py::arg("sample_rows"));
    m.def("_file_reconcile_schema", &reconcile_schema, py::arg("paths"), py::arg("output"), py::arg("columns_policy"), py::arg("type_policy"), py::arg("batch_size"));
    m.def("_file_duplicate_rows", &duplicate_rows, py::arg("path"), py::arg("keys"));
    m.def("_file_extract_errors", &extract_errors, py::arg("path"), py::arg("output_dir"), py::arg("rules"), py::arg("batch_size"));
    m.def("_file_normalize", &normalize_file, py::arg("path"), py::arg("output"), py::arg("rules"), py::arg("batch_size"));
    m.def("_file_mask_columns", &mask_columns, py::arg("path"), py::arg("output"), py::arg("rules"), py::arg("batch_size"));
    m.def("_file_inspect_outliers", &inspect_outliers, py::arg("path"), py::arg("column"), py::arg("multiplier"));
    m.def("_file_split", &split_file, py::arg("source"), py::arg("output_dir"), py::arg("rows"), py::arg("format"), py::arg("batch_size"));
    m.def("_file_compare_data", &compare_data, py::arg("old"), py::arg("new"), py::arg("keys"),
          py::arg("projection") = py::none());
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
    m.def("_file_check_integrity", &check_integrity, py::arg("path"), py::arg("batch_size"), py::arg("verify_checksums"));
    m.def("_file_create_manifest", &create_manifest, py::arg("paths"));
    m.def("_file_convert", &convert, py::arg("source"), py::arg("destination"), py::arg("batch_size"), py::arg("filter"));
    m.def("_file_merge", &merge_files, py::arg("paths"), py::arg("destination"), py::arg("batch_size"));
    m.def("_file_validate", &validate_file, py::arg("path"), py::arg("schema"), py::arg("batch_size"));
    m.def("_file_read_many", &read_many, py::arg("paths"), py::arg("columns"), py::arg("filter"));
    m.def("_file_compare_schema", &compare_schema, py::arg("paths"));
    m.def("_file_detect_format", &detect_format, py::arg("path"));
    m.def("_file_fingerprint", &fingerprint, py::arg("path"), py::arg("chunk_size"));
}
