#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>

#include "openkl/openkl.hpp"

namespace py = pybind11;
using namespace openkl;

static std::shared_ptr<Column> column_from_numpy(py::buffer b, DeviceType device, const std::string& name) {
    py::buffer_info info = b.request();
    if (info.ndim == 2) {
        if (info.format != py::format_descriptor<float>::format() && info.format != "f") {
            throw std::runtime_error("Only float32 2D arrays are currently supported for Vector Column");
        }
        size_t n = static_cast<size_t>(info.shape[0]);
        size_t dim = static_cast<size_t>(info.shape[1]);
        return Column::from_flat_vectors(reinterpret_cast<const float*>(info.ptr), n, dim, device, name);
    }
    if (info.ndim != 1) {
        throw std::runtime_error("Only 1D or 2D (vector) arrays are currently supported for Column");
    }

    DataType dt;
    if (info.format.find("M8") != std::string::npos || info.format == "M" || info.format.find("datetime64") != std::string::npos) {
        dt = DataType::Timestamp;
    } else if (info.format == py::format_descriptor<float>::format() || info.format == "f") {
        dt = DataType::Float32;
    } else if (info.format == py::format_descriptor<double>::format() || info.format == "d") {
        dt = DataType::Float64;
    } else if (info.itemsize == 4 && (info.format == "i" || info.format == "l" || info.format == py::format_descriptor<int32_t>::format())) {
        dt = DataType::Int32;
    } else if (info.itemsize == 8 && (info.format == "q" || info.format == "l" || info.format == py::format_descriptor<int64_t>::format())) {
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
    if (col.type() == DataType::Vector) {
        size_t n = col.size();
        size_t dim = col.dimension();
        const void* ptr = col.buffer() ? col.buffer()->data() : nullptr;
        return py::array(
            py::dtype(py::format_descriptor<float>::format()),
            {n, dim},
            {dim * sizeof(float), sizeof(float)},
            ptr
        );
    }

    if (col.type() == DataType::String || col.type() == DataType::Categorical) {
        py::list l;
        for (size_t i = 0; i < col.size(); ++i) {
            l.append(std::string(col.get_string(i)));
        }
        py::object np = py::module_::import("numpy");
        return np.attr("array")(l, py::arg("dtype") = "object");
    }

    if (col.type() == DataType::Timestamp) {
        py::object np = py::module_::import("numpy");
        const void* ptr = col.buffer() ? col.buffer()->data() : nullptr;
        py::array raw = py::array(
            py::dtype(py::format_descriptor<int64_t>::format()),
            {col.size()},
            {sizeof(int64_t)},
            ptr
        );
        return raw.attr("view")(np.attr("dtype")("datetime64[ns]"));
    }

    std::string format;
    size_t itemsize = data_type_size(col.type());
    switch (col.type()) {
        case DataType::Float32: format = py::format_descriptor<float>::format(); break;
        case DataType::Float64: format = py::format_descriptor<double>::format(); break;
        case DataType::Int32:   format = py::format_descriptor<int32_t>::format(); break;
        case DataType::Int64:   format = py::format_descriptor<int64_t>::format(); break;
        case DataType::UInt8:   format = py::format_descriptor<uint8_t>::format(); break;
        case DataType::Bool:    format = py::format_descriptor<bool>::format(); break;
        default: break;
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
        case DataType::Timestamp: {
            const int64_t* p = col.data<int64_t>();
            for (size_t i = 0; i < n; ++i) l.append(temporal::format_iso8601(p[i], false));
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
        case DataType::String:
        case DataType::Categorical: {
            for (size_t i = 0; i < n; ++i) l.append(std::string(col.get_string(i)));
            break;
        }
        case DataType::Vector: {
            size_t dim = col.dimension();
            const float* p = col.data<float>();
            for (size_t i = 0; i < n; ++i) {
                py::list vec_item;
                for (size_t d = 0; d < dim; ++d) {
                    vec_item.append(p[i * dim + d]);
                }
                l.append(vec_item);
            }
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
        .value("String", DataType::String)
        .value("Categorical", DataType::Categorical)
        .value("Timestamp", DataType::Timestamp)
        .value("Vector", DataType::Vector)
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
        .def_static("from_strings", &Column::from_strings,
                    py::arg("strings"), py::arg("device") = DeviceType::CPU, py::arg("name") = "")
        .def_static("from_categorical", &Column::from_categorical,
                    py::arg("strings"), py::arg("device") = DeviceType::CPU, py::arg("name") = "")
        .def_static("from_vectors", &Column::from_vectors,
                    py::arg("vectors"), py::arg("device") = DeviceType::CPU, py::arg("name") = "")
        .def_static("from_flat_vectors", [](py::buffer b, size_t num_vectors, size_t dim, DeviceType device, const std::string& name) {
            py::buffer_info info = b.request();
            if (info.format != py::format_descriptor<float>::format() && info.format != "f") {
                throw std::runtime_error("Only float32 buffers supported for from_flat_vectors");
            }
            return Column::from_flat_vectors(reinterpret_cast<const float*>(info.ptr), num_vectors, dim, device, name);
        }, py::arg("data"), py::arg("num_vectors"), py::arg("dim"), py::arg("device") = DeviceType::CPU, py::arg("name") = "")
        .def("to_numpy", &column_to_numpy)
        .def("to_list", &column_to_list)
        .def("dimension", &Column::dimension)
        .def("is_vector", &Column::is_vector)
        .def("get_string", [](const Column& col, size_t idx) {
            return std::string(col.get_string(idx));
        })
        .def_property_readonly("categories", &Column::categories)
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

    // Reductions & Statistics
    m.def("sum", &Engine::sum, py::arg("column"), py::arg("device") = DeviceType::Auto);
    m.def("mean", &Engine::mean, py::arg("column"), py::arg("device") = DeviceType::Auto);
    m.def("min", &Engine::min, py::arg("column"), py::arg("device") = DeviceType::Auto);
    m.def("max", &Engine::max, py::arg("column"), py::arg("device") = DeviceType::Auto);
    m.def("var", &Engine::var, py::arg("column"), py::arg("ddof") = 1, py::arg("device") = DeviceType::Auto);
    m.def("std", &Engine::std, py::arg("column"), py::arg("ddof") = 1, py::arg("device") = DeviceType::Auto);

    // Unary Math
    m.def("abs", &Engine::abs, py::arg("column"), py::arg("device") = DeviceType::Auto);
    m.def("sqrt", &Engine::sqrt, py::arg("column"), py::arg("device") = DeviceType::Auto);
    m.def("exp", &Engine::exp, py::arg("column"), py::arg("device") = DeviceType::Auto);
    m.def("log", &Engine::log, py::arg("column"), py::arg("device") = DeviceType::Auto);

    // Cumulative
    m.def("cumsum", &Engine::cumsum, py::arg("column"), py::arg("device") = DeviceType::Auto);

    // Binary Arithmetic
    m.def("add", &Engine::add, py::arg("a"), py::arg("b"), py::arg("device") = DeviceType::Auto);
    m.def("subtract", &Engine::subtract, py::arg("a"), py::arg("b"), py::arg("device") = DeviceType::Auto);
    m.def("multiply", &Engine::multiply, py::arg("a"), py::arg("b"), py::arg("device") = DeviceType::Auto);
    m.def("divide", &Engine::divide, py::arg("a"), py::arg("b"), py::arg("device") = DeviceType::Auto);
    m.def("modulo", &Engine::modulo, py::arg("a"), py::arg("b"), py::arg("device") = DeviceType::Auto);
    m.def("power", &Engine::power, py::arg("a"), py::arg("b"), py::arg("device") = DeviceType::Auto);

    // Scalar Arithmetic
    m.def("add_scalar", &Engine::add_scalar, py::arg("column"), py::arg("scalar"), py::arg("device") = DeviceType::Auto);
    m.def("subtract_scalar", &Engine::subtract_scalar, py::arg("column"), py::arg("scalar"), py::arg("device") = DeviceType::Auto);
    m.def("rsubtract_scalar", &Engine::rsubtract_scalar, py::arg("column"), py::arg("scalar"), py::arg("device") = DeviceType::Auto);
    m.def("multiply_scalar", &Engine::multiply_scalar, py::arg("column"), py::arg("scalar"), py::arg("device") = DeviceType::Auto);
    m.def("divide_scalar", &Engine::divide_scalar, py::arg("column"), py::arg("scalar"), py::arg("device") = DeviceType::Auto);
    m.def("rdivide_scalar", &Engine::rdivide_scalar, py::arg("column"), py::arg("scalar"), py::arg("device") = DeviceType::Auto);
    m.def("modulo_scalar", &Engine::modulo_scalar, py::arg("column"), py::arg("scalar"), py::arg("device") = DeviceType::Auto);
    m.def("power_scalar", &Engine::power_scalar, py::arg("column"), py::arg("scalar"), py::arg("device") = DeviceType::Auto);
    m.def("rpower_scalar", &Engine::rpower_scalar, py::arg("column"), py::arg("scalar"), py::arg("device") = DeviceType::Auto);

    // Comparisons (scalar & binary overloads)
    m.def("greater_than", py::overload_cast<const Column&, double, DeviceType>(&Engine::greater_than),
          py::arg("column"), py::arg("threshold"), py::arg("device") = DeviceType::Auto);
    m.def("greater_than", py::overload_cast<const Column&, const Column&, DeviceType>(&Engine::greater_than),
          py::arg("a"), py::arg("b"), py::arg("device") = DeviceType::Auto);

    m.def("greater_equal", py::overload_cast<const Column&, double, DeviceType>(&Engine::greater_equal),
          py::arg("column"), py::arg("threshold"), py::arg("device") = DeviceType::Auto);
    m.def("greater_equal", py::overload_cast<const Column&, const Column&, DeviceType>(&Engine::greater_equal),
          py::arg("a"), py::arg("b"), py::arg("device") = DeviceType::Auto);

    m.def("less_than", py::overload_cast<const Column&, double, DeviceType>(&Engine::less_than),
          py::arg("column"), py::arg("threshold"), py::arg("device") = DeviceType::Auto);
    m.def("less_than", py::overload_cast<const Column&, const Column&, DeviceType>(&Engine::less_than),
          py::arg("a"), py::arg("b"), py::arg("device") = DeviceType::Auto);

    m.def("less_equal", py::overload_cast<const Column&, double, DeviceType>(&Engine::less_equal),
          py::arg("column"), py::arg("threshold"), py::arg("device") = DeviceType::Auto);
    m.def("less_equal", py::overload_cast<const Column&, const Column&, DeviceType>(&Engine::less_equal),
          py::arg("a"), py::arg("b"), py::arg("device") = DeviceType::Auto);

    m.def("equal", py::overload_cast<const Column&, double, DeviceType>(&Engine::equal),
          py::arg("column"), py::arg("threshold"), py::arg("device") = DeviceType::Auto);
    m.def("equal", py::overload_cast<const Column&, const Column&, DeviceType>(&Engine::equal),
          py::arg("a"), py::arg("b"), py::arg("device") = DeviceType::Auto);

    m.def("not_equal", py::overload_cast<const Column&, double, DeviceType>(&Engine::not_equal),
          py::arg("column"), py::arg("threshold"), py::arg("device") = DeviceType::Auto);
    m.def("not_equal", py::overload_cast<const Column&, const Column&, DeviceType>(&Engine::not_equal),
          py::arg("a"), py::arg("b"), py::arg("device") = DeviceType::Auto);

    // Boolean & Bitwise
    m.def("bitwise_and", &Engine::bitwise_and, py::arg("a"), py::arg("b"), py::arg("device") = DeviceType::Auto);
    m.def("bitwise_or", &Engine::bitwise_or, py::arg("a"), py::arg("b"), py::arg("device") = DeviceType::Auto);
    m.def("bitwise_xor", &Engine::bitwise_xor, py::arg("a"), py::arg("b"), py::arg("device") = DeviceType::Auto);
    m.def("bitwise_not", &Engine::bitwise_not, py::arg("column"), py::arg("device") = DeviceType::Auto);

    // Filtering
    m.def("filter", &Engine::filter, py::arg("column"), py::arg("mask"));

    // File I/O
    m.def("read_csv", [](const std::string& filepath, char delimiter, bool has_header,
                          const std::vector<std::string>& columns, DeviceType device) {
        io::CSVReadOptions opts;
        opts.delimiter = delimiter;
        opts.has_header = has_header;
        opts.columns = columns;
        opts.device = device;
        return io::read_csv(filepath, opts);
    }, py::arg("filepath"), py::arg("delimiter") = ',', py::arg("has_header") = true,
       py::arg("columns") = std::vector<std::string>{}, py::arg("device") = DeviceType::CPU);

    m.def("write_csv", &io::write_csv, py::arg("table"), py::arg("filepath"), py::arg("delimiter") = ',');

    // Relational Enums
    py::enum_<JoinType>(m, "JoinType")
        .value("Inner", JoinType::Inner)
        .value("Left", JoinType::Left)
        .value("Right", JoinType::Right)
        .value("Outer", JoinType::Outer)
        .export_values();

    py::enum_<AggType>(m, "AggType")
        .value("Sum", AggType::Sum)
        .value("Mean", AggType::Mean)
        .value("Count", AggType::Count)
        .value("Min", AggType::Min)
        .value("Max", AggType::Max)
        .value("Std", AggType::Std)
        .value("Var", AggType::Var)
        .export_values();

    // Relational Operators (Take, Argsort, Sort)
    m.def("take", [](const Column& col, py::array_t<uint64_t> indices) {
        py::buffer_info info = indices.request();
        return relational::take(col, static_cast<const uint64_t*>(info.ptr), info.shape[0]);
    }, py::arg("column"), py::arg("indices"));

    m.def("take", [](const Table& table, py::array_t<uint64_t> indices) {
        py::buffer_info info = indices.request();
        return relational::take(table, static_cast<const uint64_t*>(info.ptr), info.shape[0]);
    }, py::arg("table"), py::arg("indices"));

    m.def("argsort", py::overload_cast<const Column&, bool>(&relational::argsort),
          py::arg("column"), py::arg("ascending") = true);

    m.def("argsort", py::overload_cast<const Table&, const std::vector<std::string>&, const std::vector<bool>&>(&relational::argsort),
          py::arg("table"), py::arg("by"), py::arg("ascending"));

    m.def("sort", py::overload_cast<const Column&, bool>(&relational::sort),
          py::arg("column"), py::arg("ascending") = true);

    m.def("sort", py::overload_cast<const Table&, const std::vector<std::string>&, const std::vector<bool>&>(&relational::sort),
          py::arg("table"), py::arg("by"), py::arg("ascending"));

    // GroupBy
    py::class_<relational::GroupBy>(m, "GroupBy")
        .def(py::init<std::shared_ptr<Table>, std::vector<std::string>>(), py::arg("table"), py::arg("by"))
        .def_property_readonly("num_groups", &relational::GroupBy::num_groups)
        .def_property_readonly("by_columns", &relational::GroupBy::by_columns)
        .def_property_readonly("group_ids", &relational::GroupBy::group_ids)
        .def_property_readonly("group_sizes", &relational::GroupBy::group_sizes)
        .def("agg", &relational::GroupBy::agg, py::arg("aggs"))
        .def("sum", &relational::GroupBy::sum)
        .def("mean", &relational::GroupBy::mean)
        .def("min", &relational::GroupBy::min)
        .def("max", &relational::GroupBy::max)
        .def("count", &relational::GroupBy::count)
        .def("std", &relational::GroupBy::std)
        .def("var", &relational::GroupBy::var)
        .def("shift", &relational::GroupBy::shift, py::arg("column"), py::arg("periods") = 1, py::arg("fill_value") = std::numeric_limits<double>::quiet_NaN())
        .def("diff", &relational::GroupBy::diff, py::arg("column"), py::arg("periods") = 1)
        .def("pct_change", &relational::GroupBy::pct_change, py::arg("column"), py::arg("periods") = 1)
        .def("cumsum", &relational::GroupBy::cumsum, py::arg("column"))
        .def("cumprod", &relational::GroupBy::cumprod, py::arg("column"))
        .def("cummin", &relational::GroupBy::cummin, py::arg("column"))
        .def("cummax", &relational::GroupBy::cummax, py::arg("column"))
        .def("rank", &relational::GroupBy::rank, py::arg("column"), py::arg("method") = "average", py::arg("ascending") = true)
        .def("rolling_mean", &relational::GroupBy::rolling_mean, py::arg("column"), py::arg("window"), py::arg("min_periods") = 0)
        .def("rolling_sum", &relational::GroupBy::rolling_sum, py::arg("column"), py::arg("window"), py::arg("min_periods") = 0)
        .def("rolling_min", &relational::GroupBy::rolling_min, py::arg("column"), py::arg("window"), py::arg("min_periods") = 0)
        .def("rolling_max", &relational::GroupBy::rolling_max, py::arg("column"), py::arg("window"), py::arg("min_periods") = 0)
        .def("rolling_std", &relational::GroupBy::rolling_std, py::arg("column"), py::arg("window"), py::arg("min_periods") = 0, py::arg("ddof") = 1)
        .def("rolling_var", &relational::GroupBy::rolling_var, py::arg("column"), py::arg("window"), py::arg("min_periods") = 0, py::arg("ddof") = 1);

    // Merge / Joins
    m.def("merge", py::overload_cast<const Table&, const Table&, const std::string&, const std::string&, JoinType, const std::string&, const std::string&>(&relational::merge),
          py::arg("left"), py::arg("right"), py::arg("left_on"), py::arg("right_on"),
          py::arg("type") = JoinType::Inner, py::arg("suffix_left") = "_x", py::arg("suffix_right") = "_y");

    m.def("merge", py::overload_cast<const Table&, const Table&, const std::string&, JoinType, const std::string&, const std::string&>(&relational::merge),
          py::arg("left"), py::arg("right"), py::arg("on"),
          py::arg("type") = JoinType::Inner, py::arg("suffix_left") = "_x", py::arg("suffix_right") = "_y");

    // Vectorized String Kernels
    m.def("str_len", &strings::str_len, py::arg("column"));
    m.def("str_contains", &strings::str_contains, py::arg("column"), py::arg("pattern"));
    m.def("str_startswith", &strings::str_startswith, py::arg("column"), py::arg("prefix"));
    m.def("str_endswith", &strings::str_endswith, py::arg("column"), py::arg("suffix"));
    m.def("str_lower", &strings::str_lower, py::arg("column"));
    m.def("str_upper", &strings::str_upper, py::arg("column"));
    m.def("str_replace", &strings::str_replace, py::arg("column"), py::arg("from"), py::arg("to"));

    // Window Functions & Analytical Rollups
    py::enum_<window::RankMethod>(m, "RankMethod")
        .value("Average", window::RankMethod::Average)
        .value("Min", window::RankMethod::Min)
        .value("Max", window::RankMethod::Max)
        .value("Dense", window::RankMethod::Dense)
        .value("First", window::RankMethod::First)
        .export_values();

    m.def("shift", &window::shift, py::arg("column"), py::arg("periods") = 1, py::arg("fill_value") = std::numeric_limits<double>::quiet_NaN());
    m.def("diff", &window::diff, py::arg("column"), py::arg("periods") = 1);
    m.def("pct_change", &window::pct_change, py::arg("column"), py::arg("periods") = 1);
    m.def("rank", &window::rank, py::arg("column"), py::arg("method") = window::RankMethod::Average, py::arg("ascending") = true);
    m.def("rolling_sum", &window::rolling_sum, py::arg("column"), py::arg("window"), py::arg("min_periods") = 0);
    m.def("rolling_mean", &window::rolling_mean, py::arg("column"), py::arg("window"), py::arg("min_periods") = 0);
    m.def("rolling_min", &window::rolling_min, py::arg("column"), py::arg("window"), py::arg("min_periods") = 0);
    m.def("rolling_max", &window::rolling_max, py::arg("column"), py::arg("window"), py::arg("min_periods") = 0);
    m.def("rolling_std", &window::rolling_std, py::arg("column"), py::arg("window"), py::arg("min_periods") = 0, py::arg("ddof") = 1);
    m.def("rolling_var", &window::rolling_var, py::arg("column"), py::arg("window"), py::arg("min_periods") = 0, py::arg("ddof") = 1);
    m.def("cum_sum", &window::cumsum, py::arg("column"));
    m.def("cum_prod", &window::cumprod, py::arg("column"));
    m.def("cum_min", &window::cummin, py::arg("column"));
    m.def("cum_max", &window::cummax, py::arg("column"));

    // Table Concatenation
    m.def("concat_tables", &Table::concat, py::arg("tables"));

    // Out-of-Core Spill-to-Disk Processing
    m.def("write_table_spill", &spill::write_table, py::arg("table"), py::arg("filepath"));
    m.def("read_table_spill", &spill::read_table, py::arg("filepath"), py::arg("device") = DeviceType::CPU);

    m.def("external_sort", [](const Table& table, const std::vector<std::string>& by, const std::vector<bool>& ascending, size_t max_chunk_rows, const std::string& temp_dir) {
        spill::ExternalSortOptions opts;
        opts.max_chunk_rows = max_chunk_rows;
        opts.temp_dir = temp_dir;
        return spill::external_sort(table, by, ascending, opts);
    }, py::arg("table"), py::arg("by"), py::arg("ascending"), py::arg("max_chunk_rows") = 100000, py::arg("temp_dir") = "");

    m.def("external_merge", [](const Table& left, const Table& right, const std::string& left_on, const std::string& right_on, JoinType type, const std::string& suffix_left, const std::string& suffix_right, size_t num_partitions, const std::string& temp_dir) {
        spill::ExternalJoinOptions opts;
        opts.num_partitions = num_partitions;
        opts.temp_dir = temp_dir;
        return spill::external_merge(left, right, left_on, right_on, type, suffix_left, suffix_right, opts);
    }, py::arg("left"), py::arg("right"), py::arg("left_on"), py::arg("right_on"), py::arg("type") = JoinType::Inner, py::arg("suffix_left") = "_x", py::arg("suffix_right") = "_y", py::arg("num_partitions") = 8, py::arg("temp_dir") = "");

    // Temporal Engine & Time-Series Analytics
    m.def("to_timestamp_column", &temporal::to_timestamp_column, py::arg("col"));
    m.def("temporal_extract_year", &temporal::extract_year, py::arg("col"));
    m.def("temporal_extract_month", &temporal::extract_month, py::arg("col"));
    m.def("temporal_extract_day", &temporal::extract_day, py::arg("col"));
    m.def("temporal_extract_hour", &temporal::extract_hour, py::arg("col"));
    m.def("temporal_extract_minute", &temporal::extract_minute, py::arg("col"));
    m.def("temporal_extract_second", &temporal::extract_second, py::arg("col"));
    m.def("temporal_extract_microsecond", &temporal::extract_microsecond, py::arg("col"));
    m.def("temporal_extract_nanosecond", &temporal::extract_nanosecond, py::arg("col"));
    m.def("temporal_extract_dayofweek", &temporal::extract_dayofweek, py::arg("col"));
    m.def("temporal_extract_dayofyear", &temporal::extract_dayofyear, py::arg("col"));
    m.def("temporal_extract_quarter", &temporal::extract_quarter, py::arg("col"));
    m.def("temporal_extract_is_leap_year", &temporal::extract_is_leap_year, py::arg("col"));
    m.def("temporal_floor", &temporal::floor_timestamp, py::arg("col"), py::arg("unit_ns"));
    m.def("temporal_ceil", &temporal::ceil_timestamp, py::arg("col"), py::arg("unit_ns"));
    m.def("temporal_round", &temporal::round_timestamp, py::arg("col"), py::arg("unit_ns"));
    m.def("temporal_parse_iso8601", &temporal::parse_iso8601, py::arg("str"));
    m.def("temporal_format_iso8601", &temporal::format_iso8601, py::arg("epoch_nanos"), py::arg("include_nanos") = false);
    m.def("merge_asof", &temporal::merge_asof,
          py::arg("left"), py::arg("right"),
          py::arg("on_col"), py::arg("by_col") = "",
          py::arg("direction") = "backward",
          py::arg("tolerance_ns") = -1,
          py::arg("left_suffix") = "_x",
          py::arg("right_suffix") = "_y");

    // Phase 13: JIT Compilation & Custom Python UDF Execution
    m.def("apply_udf", [](const Column& col, py::function func, DataType out_type) {
        return jit::apply_udf(col, [func](double x) -> double {
            py::gil_scoped_acquire acquire;
            return func(x).cast<double>();
        }, out_type);
    }, py::arg("col"), py::arg("func"), py::arg("out_type") = DataType::Float64);

    m.def("apply_udf_binary", [](const Column& a, const Column& b, py::function func, DataType out_type) {
        return jit::apply_udf_binary(a, b, [func](double x, double y) -> double {
            py::gil_scoped_acquire acquire;
            return func(x, y).cast<double>();
        }, out_type);
    }, py::arg("a"), py::arg("b"), py::arg("func"), py::arg("out_type") = DataType::Float64);

    m.def("apply_row_udf", [](const Table& table, const std::vector<std::string>& col_names, py::function func, DataType out_type) {
        return jit::apply_row_udf(table, col_names, [func](const std::vector<double>& row) -> double {
            py::gil_scoped_acquire acquire;
            py::list l;
            for (double v : row) l.append(v);
            return func(l).cast<double>();
        }, out_type);
    }, py::arg("table"), py::arg("col_names"), py::arg("func"), py::arg("out_type") = DataType::Float64);

    m.def("compile_and_eval_metal_unary", &jit::compile_and_eval_metal_unary,
          py::arg("col"), py::arg("msl_expr"), py::arg("out_type") = DataType::Float32);

    m.def("compile_and_eval_metal_binary", &jit::compile_and_eval_metal_binary,
          py::arg("a"), py::arg("b"), py::arg("msl_expr"), py::arg("out_type") = DataType::Float32);

    m.def("compile_and_eval_metal_multi", &jit::compile_and_eval_metal_multi,
          py::arg("table"), py::arg("col_names"), py::arg("msl_expr"), py::arg("out_type") = DataType::Float32);

    // Phase 14: Lakehouse Connectors (Delta Lake & Apache Iceberg)
    m.def("lakehouse_inspect_delta", [](const std::string& table_dir) {
        auto meta = lakehouse::inspect_delta_metadata(table_dir);
        py::dict d;
        d["id"] = meta.id;
        d["name"] = meta.name;
        d["format"] = meta.format_provider;
        d["version"] = meta.version;
        d["active_files"] = meta.active_data_files;
        return d;
    }, py::arg("table_dir"));

    m.def("lakehouse_inspect_iceberg", &lakehouse::inspect_iceberg_manifest_files,
          py::arg("metadata_dir"));

    // Phase 15: Multi-GPU Parallelism & Hardware Device Orchestration
    m.def("get_available_devices", []() {
        auto list = multi_device::enumerate_devices();
        py::list py_list;
        for (const auto& d : list) {
            py::dict item;
            item["device_id"] = d.device_id;
            item["name"] = d.name;
            item["type"] = (d.type == DeviceType::Metal ? "Metal" : (d.type == DeviceType::CUDA ? "CUDA" : "CPU"));
            item["total_memory_bytes"] = d.total_memory_bytes;
            item["is_default"] = d.is_default;
            py_list.append(item);
        }
        return py_list;
    });

    m.def("get_accelerator_count", &multi_device::get_accelerator_count);
    m.def("multi_device_sum", &multi_device::multi_device_sum, py::arg("col"), py::arg("num_devices") = 0);
    m.def("multi_device_add", &multi_device::multi_device_add, py::arg("a"), py::arg("b"), py::arg("num_devices") = 0);
    m.def("scatter_table", &multi_device::scatter_table, py::arg("table"), py::arg("num_devices"));
    m.def("gather_tables", &multi_device::gather_tables, py::arg("tables"));

    // Phase 18: GPUDirect Storage (GDS) & NVMe Direct Streaming
    py::class_<nvme::NVMeStreamStats>(m, "NVMeStreamStats")
        .def_readonly("total_rows_streamed", &nvme::NVMeStreamStats::total_rows_streamed)
        .def_readonly("total_bytes_read", &nvme::NVMeStreamStats::total_bytes_read)
        .def_readonly("total_time_sec", &nvme::NVMeStreamStats::total_time_sec)
        .def_readonly("throughput_gb_sec", &nvme::NVMeStreamStats::throughput_gb_sec)
        .def_readonly("peak_ram_bytes", &nvme::NVMeStreamStats::peak_ram_bytes)
        .def_readonly("gpu_direct_used", &nvme::NVMeStreamStats::gpu_direct_used)
        .def_readonly("io_uring_used", &nvme::NVMeStreamStats::io_uring_used);

    py::class_<nvme::NVMeDirectStreamer>(m, "NVMeDirectStreamer")
        .def(py::init([](const std::string& path, size_t batch_size_rows, bool direct_io, bool enable_gpu_direct, const std::vector<std::string>& proj) {
            nvme::NVMeStreamOptions opt;
            opt.batch_size_rows = batch_size_rows;
            opt.direct_io = direct_io;
            opt.enable_gpu_direct = enable_gpu_direct;
            opt.projection = proj;
            return std::make_unique<nvme::NVMeDirectStreamer>(path, opt);
        }), py::arg("filepath"), py::arg("batch_size_rows") = 100000, py::arg("direct_io") = true, py::arg("enable_gpu_direct") = true, py::arg("projection") = std::vector<std::string>())
        .def("has_next", &nvme::NVMeDirectStreamer::has_next)
        .def("next_batch", &nvme::NVMeDirectStreamer::next_batch)
        .def("stats", &nvme::NVMeDirectStreamer::stats)
        .def("total_rows", &nvme::NVMeDirectStreamer::total_rows)
        .def("column_names", &nvme::NVMeDirectStreamer::column_names)
        .def("reset", &nvme::NVMeDirectStreamer::reset);

    m.def("write_nvme_dataset", &nvme::write_nvme_dataset, py::arg("filepath"), py::arg("table"));
    m.def("generate_nvme_bench_dataset", &nvme::generate_nvme_bench_dataset, py::arg("filepath"), py::arg("num_rows"));
    m.def("run_tpch_q6_nvme", [](const std::string& filepath, size_t batch_size_rows, bool direct_io, bool enable_gpu_direct) {
        nvme::NVMeStreamOptions opt;
        opt.batch_size_rows = batch_size_rows;
        opt.direct_io = direct_io;
        opt.enable_gpu_direct = enable_gpu_direct;
        double rev = 0.0;
        auto stats = nvme::run_tpch_q6_nvme(filepath, &rev, opt);
        py::dict d;
        d["revenue"] = rev;
        d["total_rows"] = stats.total_rows_streamed;
        d["total_bytes"] = stats.total_bytes_read;
        d["throughput_gb_sec"] = stats.throughput_gb_sec;
        d["peak_ram_bytes"] = stats.peak_ram_bytes;
        d["gpu_direct_used"] = stats.gpu_direct_used;
        return d;
    }, py::arg("filepath"), py::arg("batch_size_rows") = 100000, py::arg("direct_io") = true, py::arg("enable_gpu_direct") = true);

    // Phase 19: AI & LLM Native Vector Analytics
    py::enum_<vector_engine::VectorMetric>(m, "VectorMetric")
        .value("Cosine", vector_engine::VectorMetric::Cosine)
        .value("DotProduct", vector_engine::VectorMetric::DotProduct)
        .value("L2Distance", vector_engine::VectorMetric::L2Distance)
        .value("SquaredL2", vector_engine::VectorMetric::SquaredL2)
        .export_values();

    py::class_<vector_engine::VectorSearchResult>(m, "VectorSearchResult")
        .def_readonly("index", &vector_engine::VectorSearchResult::index)
        .def_readonly("score", &vector_engine::VectorSearchResult::score);

    m.def("vector_cosine_similarity", &vector_engine::cosine_similarity,
          py::arg("vec_col"), py::arg("query"), py::arg("device") = DeviceType::Auto);
    m.def("vector_dot_product", &vector_engine::dot_product,
          py::arg("vec_col"), py::arg("query"), py::arg("device") = DeviceType::Auto);
    m.def("vector_l2_distance", &vector_engine::l2_distance,
          py::arg("vec_col"), py::arg("query"), py::arg("device") = DeviceType::Auto);

    m.def("vector_top_k", [](const Column& col, const std::vector<float>& query, size_t k,
                             const std::string& metric_name, const Column* filter_mask, DeviceType device) {
        auto m = vector_engine::parse_vector_metric(metric_name);
        auto results = vector_engine::top_k(col, query, k, m, filter_mask, device);
        py::list py_results;
        for (const auto& r : results) {
            py::dict item;
            item["index"] = r.index;
            item["score"] = r.score;
            py_results.append(item);
        }
        return py_results;
    }, py::arg("vec_col"), py::arg("query"), py::arg("k") = 10,
       py::arg("metric") = "cosine", py::arg("filter_mask") = nullptr, py::arg("device") = DeviceType::Auto);

    py::class_<vector_engine::VectorIndex>(m, "VectorIndex")
        .def(py::init([](const std::string& type_str, const std::string& metric_str) {
            auto m = vector_engine::parse_vector_metric(metric_str);
            vector_engine::VectorIndex::IndexType idx_type = vector_engine::VectorIndex::IndexType::IVFFlat;
            if (type_str == "flat") idx_type = vector_engine::VectorIndex::IndexType::Flat;
            else if (type_str == "hnsw") idx_type = vector_engine::VectorIndex::IndexType::HNSW;
            return std::make_unique<vector_engine::VectorIndex>(idx_type, m);
        }), py::arg("index_type") = "ivf", py::arg("metric") = "cosine")
        .def("build", &vector_engine::VectorIndex::build, py::arg("vec_col"), py::arg("nlist") = 16)
        .def("search", [](const vector_engine::VectorIndex& idx, const std::vector<float>& query, size_t k, size_t nprobe, const Column* filter_mask) {
            auto results = idx.search(query, k, nprobe, filter_mask);
            py::list py_results;
            for (const auto& r : results) {
                py::dict item;
                item["index"] = r.index;
                item["score"] = r.score;
                py_results.append(item);
            }
            return py_results;
        }, py::arg("query"), py::arg("k") = 10, py::arg("nprobe") = 4, py::arg("filter_mask") = nullptr)
        .def_property_readonly("size", &vector_engine::VectorIndex::size)
        .def_property_readonly("dimension", &vector_engine::VectorIndex::dimension);

    // Phase 38: JIT Dynamic Shader & Kernel Code Generation (Apple Metal MSL & CUDA PTX / C++)
    py::enum_<codegen::ShaderTarget>(m, "ShaderTarget")
        .value("Auto", codegen::ShaderTarget::Auto)
        .value("MetalMSL", codegen::ShaderTarget::MetalMSL)
        .value("CUDAPTX", codegen::ShaderTarget::CUDAPTX)
        .value("CPPCStyle", codegen::ShaderTarget::CPPCStyle)
        .export_values();

    py::enum_<codegen::AggOp>(m, "AggOp")
        .value("Sum", codegen::AggOp::Sum)
        .value("Min", codegen::AggOp::Min)
        .value("Max", codegen::AggOp::Max)
        .value("Count", codegen::AggOp::Count)
        .value("Avg", codegen::AggOp::Avg)
        .export_values();

    py::class_<codegen::ASTNode, std::shared_ptr<codegen::ASTNode>>(m, "ASTNode")
        .def_static("col", &codegen::ASTNode::col, py::arg("col_name"), py::arg("dt") = DataType::Float32)
        .def_static("lit", &codegen::ASTNode::lit, py::arg("val"), py::arg("dt") = DataType::Float64)
        .def_static("lit_int", &codegen::ASTNode::lit_int, py::arg("val"), py::arg("dt") = DataType::Int64)
        .def_static("lit_bool", &codegen::ASTNode::lit_bool, py::arg("val"))
        .def_static("binary", &codegen::ASTNode::binary, py::arg("left"), py::arg("op"), py::arg("right"))
        .def_static("unary", &codegen::ASTNode::unary, py::arg("op"), py::arg("child"))
        .def_static("select", &codegen::ASTNode::select, py::arg("cond"), py::arg("if_true"), py::arg("if_false"))
        .def_static("cast", &codegen::ASTNode::cast, py::arg("child"), py::arg("target_type"))
        .def("__str__", &codegen::ASTNode::to_string)
        .def("__repr__", &codegen::ASTNode::to_string)
        .def("__add__", [](std::shared_ptr<codegen::ASTNode> a, std::shared_ptr<codegen::ASTNode> b) { return a + b; })
        .def("__add__", [](std::shared_ptr<codegen::ASTNode> a, double val) { return a + codegen::ASTNode::lit(val); })
        .def("__radd__", [](std::shared_ptr<codegen::ASTNode> a, double val) { return codegen::ASTNode::lit(val) + a; })
        .def("__sub__", [](std::shared_ptr<codegen::ASTNode> a, std::shared_ptr<codegen::ASTNode> b) { return a - b; })
        .def("__sub__", [](std::shared_ptr<codegen::ASTNode> a, double val) { return a - codegen::ASTNode::lit(val); })
        .def("__rsub__", [](std::shared_ptr<codegen::ASTNode> a, double val) { return codegen::ASTNode::lit(val) - a; })
        .def("__mul__", [](std::shared_ptr<codegen::ASTNode> a, std::shared_ptr<codegen::ASTNode> b) { return a * b; })
        .def("__mul__", [](std::shared_ptr<codegen::ASTNode> a, double val) { return a * codegen::ASTNode::lit(val); })
        .def("__rmul__", [](std::shared_ptr<codegen::ASTNode> a, double val) { return codegen::ASTNode::lit(val) * a; })
        .def("__truediv__", [](std::shared_ptr<codegen::ASTNode> a, std::shared_ptr<codegen::ASTNode> b) { return a / b; })
        .def("__truediv__", [](std::shared_ptr<codegen::ASTNode> a, double val) { return a / codegen::ASTNode::lit(val); })
        .def("__rtruediv__", [](std::shared_ptr<codegen::ASTNode> a, double val) { return codegen::ASTNode::lit(val) / a; })
        .def("__lt__", [](std::shared_ptr<codegen::ASTNode> a, std::shared_ptr<codegen::ASTNode> b) { return codegen::lt(a, b); })
        .def("__lt__", [](std::shared_ptr<codegen::ASTNode> a, double val) { return codegen::lt(a, codegen::ASTNode::lit(val)); })
        .def("__le__", [](std::shared_ptr<codegen::ASTNode> a, std::shared_ptr<codegen::ASTNode> b) { return codegen::le(a, b); })
        .def("__le__", [](std::shared_ptr<codegen::ASTNode> a, double val) { return codegen::le(a, codegen::ASTNode::lit(val)); })
        .def("__gt__", [](std::shared_ptr<codegen::ASTNode> a, std::shared_ptr<codegen::ASTNode> b) { return codegen::gt(a, b); })
        .def("__gt__", [](std::shared_ptr<codegen::ASTNode> a, double val) { return codegen::gt(a, codegen::ASTNode::lit(val)); })
        .def("__ge__", [](std::shared_ptr<codegen::ASTNode> a, std::shared_ptr<codegen::ASTNode> b) { return codegen::ge(a, b); })
        .def("__ge__", [](std::shared_ptr<codegen::ASTNode> a, double val) { return codegen::ge(a, codegen::ASTNode::lit(val)); })
        .def("__eq__", [](std::shared_ptr<codegen::ASTNode> a, std::shared_ptr<codegen::ASTNode> b) { return codegen::eq(a, b); })
        .def("__eq__", [](std::shared_ptr<codegen::ASTNode> a, double val) { return codegen::eq(a, codegen::ASTNode::lit(val)); })
        .def("__ne__", [](std::shared_ptr<codegen::ASTNode> a, std::shared_ptr<codegen::ASTNode> b) { return codegen::ne(a, b); })
        .def("__ne__", [](std::shared_ptr<codegen::ASTNode> a, double val) { return codegen::ne(a, codegen::ASTNode::lit(val)); })
        .def("__and__", [](std::shared_ptr<codegen::ASTNode> a, std::shared_ptr<codegen::ASTNode> b) { return codegen::and_expr(a, b); })
        .def("__or__", [](std::shared_ptr<codegen::ASTNode> a, std::shared_ptr<codegen::ASTNode> b) { return codegen::or_expr(a, b); })
        .def("__invert__", [](std::shared_ptr<codegen::ASTNode> a) { return codegen::not_expr(a); });

    py::class_<codegen::AggSpec>(m, "AggSpec")
        .def(py::init([](const std::string& name, codegen::AggOp op, std::shared_ptr<codegen::ASTNode> expr) {
            auto s = std::make_unique<codegen::AggSpec>();
            s->name = name;
            s->op = op;
            s->expr = expr;
            return s;
        }), py::arg("name"), py::arg("op") = codegen::AggOp::Sum, py::arg("expr") = nullptr)
        .def_readwrite("name", &codegen::AggSpec::name)
        .def_readwrite("op", &codegen::AggSpec::op)
        .def_readwrite("expr", &codegen::AggSpec::expr)
        .def("__str__", &codegen::AggSpec::to_string)
        .def("__repr__", &codegen::AggSpec::to_string);

    py::class_<codegen::KernelSpec>(m, "KernelSpec")
        .def(py::init<>())
        .def_readwrite("kernel_name", &codegen::KernelSpec::kernel_name)
        .def_readwrite("input_cols", &codegen::KernelSpec::input_cols)
        .def_readwrite("filter_condition", &codegen::KernelSpec::filter_condition)
        .def_readwrite("projections", &codegen::KernelSpec::projections)
        .def_readwrite("aggregates", &codegen::KernelSpec::aggregates)
        .def_readwrite("target", &codegen::KernelSpec::target)
        .def_readwrite("fast_math", &codegen::KernelSpec::fast_math)
        .def_readwrite("unroll_factor", &codegen::KernelSpec::unroll_factor)
        .def_readwrite("branchless_predication", &codegen::KernelSpec::branchless_predication)
        .def("fingerprint", &codegen::KernelSpec::fingerprint);

    py::class_<codegen::KernelExecutionResult>(m, "KernelExecutionResult")
        .def_readonly("projected_table", &codegen::KernelExecutionResult::projected_table)
        .def_readonly("aggregates", &codegen::KernelExecutionResult::aggregates)
        .def_readonly("generated_source", &codegen::KernelExecutionResult::generated_source)
        .def_readonly("resolved_target", &codegen::KernelExecutionResult::resolved_target)
        .def_readonly("compile_time_ms", &codegen::KernelExecutionResult::compile_time_ms)
        .def_readonly("exec_time_ms", &codegen::KernelExecutionResult::exec_time_ms)
        .def_readonly("cache_hit", &codegen::KernelExecutionResult::cache_hit)
        .def_readonly("rows_processed", &codegen::KernelExecutionResult::rows_processed)
        .def_readonly("rows_passed_filter", &codegen::KernelExecutionResult::rows_passed_filter);

    py::class_<codegen::CodeGenEngine>(m, "CodeGenEngine")
        .def_static("generate_source", &codegen::CodeGenEngine::generate_source, py::arg("spec"), py::arg("target"))
        .def_static("generate_metal_msl", &codegen::CodeGenEngine::generate_metal_msl, py::arg("spec"))
        .def_static("generate_cuda_ptx", &codegen::CodeGenEngine::generate_cuda_ptx, py::arg("spec"))
        .def_static("generate_cpp_source", &codegen::CodeGenEngine::generate_cpp_source, py::arg("spec"))
        .def_static("execute", &codegen::CodeGenEngine::execute, py::arg("spec"), py::arg("table"))
        .def_static("clear_cache", &codegen::CodeGenEngine::clear_cache)
        .def_static("cache_size", &codegen::CodeGenEngine::cache_size);

    // Phase 39: Zero-Copy WebGPU & WebAssembly (Wasm 2.0 / SIMD128) Browser Lakehouse Engine
    py::class_<web::WebGPUWorkgroupSize>(m, "WebGPUWorkgroupSize")
        .def(py::init<uint32_t, uint32_t, uint32_t>(), py::arg("x") = 64, py::arg("y") = 1, py::arg("z") = 1)
        .def_readwrite("x", &web::WebGPUWorkgroupSize::x)
        .def_readwrite("y", &web::WebGPUWorkgroupSize::y)
        .def_readwrite("z", &web::WebGPUWorkgroupSize::z);

    py::class_<web::WGSLShaderGenerator>(m, "WGSLShaderGenerator")
        .def_static("generate_fused_wgsl", &web::WGSLShaderGenerator::generate_fused_wgsl,
                    py::arg("spec"), py::arg("wg_size") = web::WebGPUWorkgroupSize{64, 1, 1})
        .def_static("generate_vector_arithmetic_wgsl", &web::WGSLShaderGenerator::generate_vector_arithmetic_wgsl,
                    py::arg("op"), py::arg("num_inputs") = 2, py::arg("wg_size") = web::WebGPUWorkgroupSize{64, 1, 1})
        .def_static("generate_reduction_wgsl", &web::WGSLShaderGenerator::generate_reduction_wgsl,
                    py::arg("agg_op"), py::arg("wg_size") = web::WebGPUWorkgroupSize{64, 1, 1})
        .def_static("generate_filter_project_wgsl", &web::WGSLShaderGenerator::generate_filter_project_wgsl,
                    py::arg("filter_expr"), py::arg("projections"), py::arg("input_cols"), py::arg("wg_size") = web::WebGPUWorkgroupSize{64, 1, 1});

    py::class_<web::WebQueryTelemetry>(m, "WebQueryTelemetry")
        .def_readonly("query_sql", &web::WebQueryTelemetry::query_sql)
        .def_readonly("latency_ms", &web::WebQueryTelemetry::latency_ms)
        .def_readonly("rows_scanned", &web::WebQueryTelemetry::rows_scanned)
        .def_readonly("rows_returned", &web::WebQueryTelemetry::rows_returned)
        .def_readonly("range_requests_issued", &web::WebQueryTelemetry::range_requests_issued)
        .def_readonly("bytes_streamed_via_range", &web::WebQueryTelemetry::bytes_streamed_via_range)
        .def_readonly("wasm_simd_active", &web::WebQueryTelemetry::wasm_simd_active)
        .def_readonly("webgpu_dispatched", &web::WebQueryTelemetry::webgpu_dispatched)
        .def_readonly("wgsl_kernel_used", &web::WebQueryTelemetry::wgsl_kernel_used);

    py::class_<web::WebViewerOptions>(m, "WebViewerOptions")
        .def(py::init<>())
        .def_readwrite("title", &web::WebViewerOptions::title)
        .def_readwrite("enable_webgpu", &web::WebViewerOptions::enable_webgpu)
        .def_readwrite("enable_wasm_simd", &web::WebViewerOptions::enable_wasm_simd)
        .def_readwrite("page_size", &web::WebViewerOptions::page_size)
        .def_readwrite("theme", &web::WebViewerOptions::theme)
        .def_readwrite("include_charts", &web::WebViewerOptions::include_charts);

    py::class_<web::WebLakehouseSession, std::shared_ptr<web::WebLakehouseSession>>(m, "WebLakehouseSession")
        .def(py::init<>())
        .def("register_table", &web::WebLakehouseSession::register_table, py::arg("name"), py::arg("table"))
        .def("register_remote_parquet", &web::WebLakehouseSession::register_remote_parquet, py::arg("name"), py::arg("url"))
        .def("execute_query", [](web::WebLakehouseSession& sess, const std::string& query) {
            web::WebQueryTelemetry tel;
            auto tbl = sess.execute_query(query, &tel);
            return py::make_tuple(tbl, tel);
        }, py::arg("query"))
        .def("get_last_telemetry", &web::WebLakehouseSession::get_last_telemetry)
        .def("export_standalone_html", &web::WebLakehouseSession::export_standalone_html,
             py::arg("table_name"), py::arg("options") = web::WebViewerOptions())
        .def("has_table", &web::WebLakehouseSession::has_table, py::arg("name"))
        .def("list_tables", &web::WebLakehouseSession::list_tables)
        .def("get_table", &web::WebLakehouseSession::get_table, py::arg("name"));
}


