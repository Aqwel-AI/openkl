#include <pybind11/pybind11.h>
#include <algorithm>
#include <array>
#include <cerrno>
#include <cctype>
#include <filesystem>
#include <fstream>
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

py::dict write_datasets(const py::list& datasets, const py::object& destination, py::ssize_t batch_size, const py::object& filter) {
    if (batch_size <= 0) throw py::value_error("batch_size must be positive");
    auto path = path_string(destination);
    auto suffix = std::filesystem::u8path(path).extension().u8string();
    std::transform(suffix.begin(), suffix.end(), suffix.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    if (suffix != ".csv" && suffix != ".parquet") throw py::value_error("Output must be CSV or Parquet");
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
        writer = module.attr(suffix == ".csv" ? "CSVWriter" : "ParquetWriter")(name, schema);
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
}  // namespace

void bind_file_operations(py::module_& m) {
    m.def("_file_convert", &convert, py::arg("source"), py::arg("destination"), py::arg("batch_size"), py::arg("filter"));
    m.def("_file_merge", &merge_files, py::arg("paths"), py::arg("destination"), py::arg("batch_size"));
    m.def("_file_validate", &validate_file, py::arg("path"), py::arg("schema"), py::arg("batch_size"));
    m.def("_file_read_many", &read_many, py::arg("paths"), py::arg("columns"), py::arg("filter"));
    m.def("_file_compare_schema", &compare_schema, py::arg("paths"));
    m.def("_file_detect_format", &detect_format, py::arg("path"));
    m.def("_file_fingerprint", &fingerprint, py::arg("path"), py::arg("chunk_size"));
}
