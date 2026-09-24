#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>

#include "openkl/openkl.hpp"

namespace py = pybind11;
using namespace openkl;

static std::shared_ptr<Column> column_from_numpy(py::buffer b, DeviceType device, const std::string& name) {
    py::buffer_info info = b.request();
    if (info.ndim != 1) {
        throw std::runtime_error("Only 1D arrays are currently supported for Column");
    }

    DataType dt;
    if (info.format == py::format_descriptor<float>::format()) {
        dt = DataType::Float32;
    } else if (info.format == py::format_descriptor<double>::format()) {
        dt = DataType::Float64;
    } else if (info.format == py::format_descriptor<int32_t>::format() || info.format == "i" || info.format == "l") {
        dt = DataType::Int32;
    } else if (info.format == py::format_descriptor<int64_t>::format() || info.format == "q") {
        dt = DataType::Int64;
    } else if (info.format == py::format_descriptor<uint8_t>::format() || info.format == "B") {
        dt = DataType::UInt8;
    } else if (info.format == py::format_descriptor<bool>::format() || info.format == "?") {
        dt = DataType::Bool;
    } else {
        throw std::runtime_error("Unsupported numpy format: " + info.format);
    }

    size_t length = static_cast<size_t>(info.shape[0]);
    size_t byte_size = length * data_type_size(dt);
    auto buf = Buffer::from_data(info.ptr, byte_size, device);
    return std::make_shared<Column>(dt, length, std::move(buf), nullptr, name);
}

static py::array column_to_numpy(const Column& col) {
    std::string format;
    size_t itemsize = data_type_size(col.type());
    switch (col.type()) {
        case DataType::Float32: format = py::format_descriptor<float>::format(); break;
        case DataType::Float64: format = py::format_descriptor<double>::format(); break;
        case DataType::Int32:   format = py::format_descriptor<int32_t>::format(); break;
        case DataType::Int64:   format = py::format_descriptor<int64_t>::format(); break;
        case DataType::UInt8:   format = py::format_descriptor<uint8_t>::format(); break;
        case DataType::Bool:    format = py::format_descriptor<bool>::format(); break;
    }

    const void* ptr = col.buffer() ? col.buffer()->data() : nullptr;
    return py::array(
        py::dtype(format),
        {col.size()},
        {itemsize},
        ptr
    );
}

static py::list column_to_list(const Column& col) {
    py::list l;
    size_t n = col.size();
    if (!col.buffer() || !col.buffer()->data()) return l;

    switch (col.type()) {
        case DataType::Float32: {
            const float* p = col.data<float>();
            for (size_t i = 0; i < n; ++i) l.append(p[i]);
            break;
        }
        case DataType::Float64: {
            const double* p = col.data<double>();
            for (size_t i = 0; i < n; ++i) l.append(p[i]);
            break;
        }
        case DataType::Int32: {
            const int32_t* p = col.data<int32_t>();
            for (size_t i = 0; i < n; ++i) l.append(p[i]);
            break;
        }
        case DataType::Int64: {
            const int64_t* p = col.data<int64_t>();
            for (size_t i = 0; i < n; ++i) l.append(p[i]);
            break;
        }
        case DataType::UInt8: {
            const uint8_t* p = col.data<uint8_t>();
            for (size_t i = 0; i < n; ++i) l.append(p[i]);
            break;
        }
        case DataType::Bool: {
            const uint8_t* p = col.data<uint8_t>();
            for (size_t i = 0; i < n; ++i) l.append(p[i] != 0);
            break;
        }
    }
    return l;
}

PYBIND11_MODULE(_openkl, m) {
    m.doc() = "OpenKL hardware-accelerated columnar data engine C++ extension";

    // Enums
    py::enum_<DataType>(m, "DataType")
        .value("Float32", DataType::Float32)
        .value("Float64", DataType::Float64)
        .value("Int32", DataType::Int32)
        .value("Int64", DataType::Int64)
        .value("UInt8", DataType::UInt8)
        .value("Bool", DataType::Bool)
        .export_values();

    py::enum_<DeviceType>(m, "DeviceType")
        .value("CPU", DeviceType::CPU)
        .value("Metal", DeviceType::Metal)
        .value("CUDA", DeviceType::CUDA)
        .value("Auto", DeviceType::Auto)
        .export_values();

    // Buffer
    py::class_<Buffer, std::shared_ptr<Buffer>>(m, "Buffer")
        .def(py::init<size_t, DeviceType>(),
             py::arg("size_in_bytes"), py::arg("device") = DeviceType::CPU)
        .def("size", &Buffer::size)
        .def("device", &Buffer::device);

    // Column
    py::class_<Column, std::shared_ptr<Column>>(m, "Column")
        .def(py::init(&Column::create),
             py::arg("type"), py::arg("length"), py::arg("device") = DeviceType::CPU, py::arg("name") = "")
        .def_static("from_numpy", &column_from_numpy,
                    py::arg("array"), py::arg("device") = DeviceType::CPU, py::arg("name") = "")
        .def("to_numpy", &column_to_numpy)
        .def("to_list", &column_to_list)
        .def("size", &Column::size)
        .def("type", &Column::type)
        .def("device", &Column::device)
        .def("name", &Column::name)
        .def("set_name", &Column::set_name)
        .def("to_string", &Column::to_string, py::arg("max_rows") = 10)
        .def("__len__", &Column::size)
        .def("__repr__", [](const Column& col) { return col.to_string(10); });

    // Table
    py::class_<Table, std::shared_ptr<Table>>(m, "Table")
        .def(py::init<>())
        .def(py::init<std::vector<std::shared_ptr<Column>>>(), py::arg("columns"))
        .def_property_readonly("num_rows", &Table::num_rows)
        .def_property_readonly("num_columns", &Table::num_columns)
        .def("column_names", &Table::column_names)
        .def("has_column", &Table::has_column, py::arg("name"))
        .def("get_column", py::overload_cast<size_t>(&Table::get_column, py::const_), py::arg("index"))
        .def("get_column", py::overload_cast<const std::string&>(&Table::get_column, py::const_), py::arg("name"))
        .def("add_column", &Table::add_column, py::arg("column"))
        .def("set_column", &Table::set_column, py::arg("name"), py::arg("column"))
        .def("remove_column", &Table::remove_column, py::arg("name"))
        .def("select", &Table::select, py::arg("col_names"))
        .def("filter", &Table::filter, py::arg("mask"))
        .def("to_string", &Table::to_string, py::arg("max_rows") = 10)
        .def("__len__", &Table::num_rows)
        .def("__repr__", [](const Table& tbl) { return tbl.to_string(10); });

    // Engine device checks
    m.def("is_metal_available", &Engine::is_metal_available);
    m.def("is_cuda_available", &Engine::is_cuda_available);
    m.def("get_device_info", &Engine::get_device_info);

    // Engine operations
    m.def("sum", &Engine::sum, py::arg("column"), py::arg("device") = DeviceType::Auto);
    m.def("mean", &Engine::mean, py::arg("column"), py::arg("device") = DeviceType::Auto);
    m.def("add", &Engine::add, py::arg("a"), py::arg("b"), py::arg("device") = DeviceType::Auto);
    m.def("add_scalar", &Engine::add_scalar, py::arg("column"), py::arg("scalar"), py::arg("device") = DeviceType::Auto);
    m.def("greater_than", &Engine::greater_than, py::arg("column"), py::arg("threshold"), py::arg("device") = DeviceType::Auto);
    m.def("filter", &Engine::filter, py::arg("column"), py::arg("mask"));
}
