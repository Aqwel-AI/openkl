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
}  // namespace

void bind_file_operations(py::module_& m) {
    m.def("_file_detect_format", &detect_format, py::arg("path"));
    m.def("_file_fingerprint", &fingerprint, py::arg("path"), py::arg("chunk_size"));
}
