#include "openkl/core/allocation_budget.hpp"
#include <cstring>

#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include <pybind11/functional.h>
#include <pybind11/operators.h>

#include "openkl/openkl.hpp"
#include "openkl/linalg.hpp"
#include "openkl/random.hpp"
#include "openkl/fft.hpp"
#include "openkl/plot.hpp"
#include "openkl/dlpack.hpp"
#include "openkl/compute/mesh.hpp"
#include "openkl/wasm/simd128.hpp"
#include "openkl/wasm/wgsl.hpp"
#include "openkl/wasm/typed_array.hpp"
#include "openkl/wasm/wasm_c_api.h"
#include "openkl/storage/hdf5.hpp"
#include "openkl/storage/zstd_array.hpp"
#include "openkl/storage/cloud_tensor.hpp"
#include "openkl/storage/mmap_array.hpp"
#include "openkl/storage/arrow_tensor.hpp"
#include "openkl/storage/parquet_tensor.hpp"
#include "openkl/storage/shm_tensor.hpp"
#include "openkl/ipc/shm_ring_buffer.hpp"
#include "openkl/engine/heterogeneous_splitter.hpp"
#include "openkl/transformer.hpp"
#include "openkl/vector.hpp"
#include "openkl/jit.hpp"
#include "openkl/multimodal.hpp"
#include "openkl/mamba.hpp"
#include "openkl/diffusion.hpp"
#include "openkl/edge.hpp"
#include "openkl/device/dispatcher.hpp"
#include "openkl/device/coexec.hpp"
#include "openkl/device/context.hpp"
#include "openkl/device/profiler.hpp"
#include "openkl/device/stream.hpp"
#include "openkl/device/cpu.hpp"
#include "openkl/analytics/workflow.hpp"
#include "openkl/analytics/batch.hpp"
#include "openkl/device/memory_pool.hpp"
#ifdef OPENKL_ENABLE_METAL
#include "../src/metal/metal_engine.h"
#endif
#ifdef OPENKL_ENABLE_CUDA
#include "../src/cuda/cuda_engine.h"
#endif
#ifdef OPENKL_ENABLE_HIP
#include "../src/hip/hip_engine.h"
#endif
#include "openkl/bridge/tabular_tensor_bridge.hpp"
#include "openkl/sql/tensor_virtual_table.hpp"
#include "openkl/sql/tensor_sql_scanner.hpp"
#include "openkl/column/vector_column.hpp"
#include "openkl/kernels/vector_distance.hpp"
#include "openkl/autograd/relational_nodes.hpp"
#include "openkl/memory/virtual_page_table.hpp"
#include "openkl/memory/tier_manager.hpp"
#include "openkl/io/direct_nvme_io.hpp"
#include "openkl/kernels/bitnet_gemm.hpp"
#include "openkl/llm/paged_radix_kv_cache.hpp"
#include "openkl/io/fast_model_loader.hpp"
#include "openkl/text/fast_tokenizer.hpp"
#include "openkl/media/hardware_media_decoder.hpp"
#include "openkl/pack/packager.hpp"
#include "openkl/serve/micro_server.hpp"
#include "openkl/snapshot/cow_checkpoint.hpp"
#include "openkl/polyhedral/symbolic_fusion.hpp"
#include "openkl/reproducibility/bit_exact_engine.hpp"
#include "openkl/debug/hardware_trap.hpp"
#include "openkl/viz/terminal_visualizer.hpp"

namespace py = pybind11;
using namespace openkl;

static bool python_is_shutting_down() {
    if (!Py_IsInitialized()) return true;
#if PY_VERSION_HEX >= 0x030D0000
    return Py_IsFinalizing();
#else
    return _Py_IsFinalizing();
#endif
}

// Native owners can disappear on worker threads or during static teardown.
// Keep raw Python references out of C++ closure copy/destruction operations.
static std::shared_ptr<void> retain_python_owner(py::handle object) {
    PyObject* pointer = object.ptr();
    Py_INCREF(pointer);
    return std::shared_ptr<void>(pointer, [](void* value) {
        if (python_is_shutting_down()) return; // Interpreter teardown owns cleanup.
        py::gil_scoped_acquire gil;
        Py_DECREF(static_cast<PyObject*>(value));
    });
}

static py::capsule numpy_buffer_owner(const std::shared_ptr<Buffer>& buffer) {
    auto owner = std::make_unique<std::shared_ptr<Buffer>>(buffer);
    py::capsule capsule(owner.get(), [](void* value) {
        delete static_cast<std::shared_ptr<Buffer>*>(value);
    });
    owner.release();
    return capsule;
}

static std::shared_ptr<Column> column_from_numpy(py::buffer b, DeviceType device, const std::string& name, bool copy = false) {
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
    } else if (info.itemsize == 2 && info.format == "e") {
        dt = DataType::Float16;
    } else if (info.itemsize == 1 && info.format == "b") {
        dt = DataType::Int8;
    } else if (info.itemsize == 2 && info.format == "h") {
        dt = DataType::Int16;
    } else if (info.itemsize == 2 && info.format == "H") {
        dt = DataType::UInt16;
    } else if (info.itemsize == 4 && (info.format == "I" || info.format == "L")) {
        dt = DataType::UInt32;
    } else if (info.itemsize == 8 && (info.format == "Q" || info.format == "L")) {
        dt = DataType::UInt64;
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
    if (copy) {
        auto buf = Buffer::from_data(info.ptr, byte_size, device);
        return std::make_shared<Column>(dt, length, std::move(buf), nullptr, name);
    } else {
        auto owner = retain_python_owner(b);
        auto buf = Buffer::from_unowned(info.ptr, byte_size, device, [owner]() {});
        return std::make_shared<Column>(dt, length, std::move(buf), nullptr, name);
    }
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
            ptr,
            numpy_buffer_owner(col.buffer())
        );
    }

    if (col.type() == DataType::Decimal128) {
        auto dbl_col = decimal::to_float64(col);
        return column_to_numpy(*dbl_col);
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
            ptr,
            numpy_buffer_owner(col.buffer())
        );
        return raw.attr("view")(np.attr("dtype")("datetime64[ns]"));
    }

    std::string format;
    size_t itemsize = data_type_size(col.type());
    switch (col.type()) {
        case DataType::Float32: format = py::format_descriptor<float>::format(); break;
        case DataType::Float64: format = py::format_descriptor<double>::format(); break;
        case DataType::Float16: format = "e"; break;
        case DataType::Int8: format = py::format_descriptor<int8_t>::format(); break;
        case DataType::Int16: format = py::format_descriptor<int16_t>::format(); break;
        case DataType::UInt16: format = py::format_descriptor<uint16_t>::format(); break;
        case DataType::UInt32: format = py::format_descriptor<uint32_t>::format(); break;
        case DataType::UInt64: format = py::format_descriptor<uint64_t>::format(); break;
        case DataType::Int32: format = py::format_descriptor<int32_t>::format(); break;
        case DataType::Int64: format = py::format_descriptor<int64_t>::format(); break;
        case DataType::UInt8: format = py::format_descriptor<uint8_t>::format(); break;
        case DataType::Bool: format = py::format_descriptor<bool>::format(); break;
        default: break;
    }

    const void* ptr = col.buffer() ? col.buffer()->data() : nullptr;
    if (!ptr) {
        return py::array(py::dtype(format), {0}, {itemsize});
    }
    py::capsule base = numpy_buffer_owner(col.buffer());
    return py::array(
        py::dtype(format),
        {col.size()},
        {itemsize},
        ptr,
        base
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
        case DataType::Float16: {
#if OPENKL_HAS_NATIVE_FP16
            const fp16_t* p = col.data<fp16_t>();
            for (size_t i = 0; i < n; ++i) l.append(static_cast<float>(p[i]));
#else
            const uint16_t* p = col.data<uint16_t>();
            for (size_t i = 0; i < n; ++i) l.append(static_cast<float>(p[i]));
#endif
            break;
        }
        case DataType::BFloat16: {
            const bf16_t* p = col.data<bf16_t>();
            for (size_t i = 0; i < n; ++i) l.append(static_cast<float>(p[i]));
            break;
        }
        case DataType::FP8_E4M3: {
            const fp8_e4m3_t* p = col.data<fp8_e4m3_t>();
            for (size_t i = 0; i < n; ++i) l.append(static_cast<float>(p[i]));
            break;
        }
        case DataType::FP8_E5M2: {
            const fp8_e5m2_t* p = col.data<fp8_e5m2_t>();
            for (size_t i = 0; i < n; ++i) l.append(static_cast<float>(p[i]));
            break;
        }
        case DataType::Int8: {
            const int8_t* p = col.data<int8_t>();
            for (size_t i = 0; i < n; ++i) l.append(p[i]);
            break;
        }
        case DataType::Int16: {
            const int16_t* p = col.data<int16_t>();
            for (size_t i = 0; i < n; ++i) l.append(p[i]);
            break;
        }
        case DataType::UInt16: {
            const uint16_t* p = col.data<uint16_t>();
            for (size_t i = 0; i < n; ++i) l.append(p[i]);
            break;
        }
        case DataType::UInt32: {
            const uint32_t* p = col.data<uint32_t>();
            for (size_t i = 0; i < n; ++i) l.append(p[i]);
            break;
        }
        case DataType::UInt64: {
            const uint64_t* p = col.data<uint64_t>();
            for (size_t i = 0; i < n; ++i) l.append(p[i]);
            break;
        }
        case DataType::Int4: {
            const uint8_t* p = col.data<uint8_t>();
            for (size_t i = 0; i < n; ++i) l.append(p[i]);
            break;
        }
        case DataType::Decimal128: {
            const __int128_t* p = col.data<__int128_t>();
            for (size_t i = 0; i < n; ++i) {
                decimal::Decimal128 d(p ? p[i] : 0, col.decimal_precision(), col.decimal_scale());
                l.append(d.to_string());
            }
            break;
        }
    }
    return l;
}

void bind_file_operations(py::module_& m);

PYBIND11_MODULE(_openkl, m) {
    bind_file_operations(m);
    m.attr("_gather_preserves_nulls") = true;
    m.doc() = "OpenKL hardware-accelerated columnar data engine C++ extension";

    // Enums
    py::enum_<DataType>(m, "DataType")
        .value("Float32", DataType::Float32)
        .value("Float64", DataType::Float64)
        .value("Float16", DataType::Float16)
        .value("BFloat16", DataType::BFloat16)
        .value("FP8_E4M3", DataType::FP8_E4M3)
        .value("FP8_E5M2", DataType::FP8_E5M2)
        .value("Int8", DataType::Int8)
        .value("Int16", DataType::Int16)
        .value("Int32", DataType::Int32)
        .value("Int64", DataType::Int64)
        .value("UInt8", DataType::UInt8)
        .value("UInt16", DataType::UInt16)
        .value("UInt32", DataType::UInt32)
        .value("UInt64", DataType::UInt64)
        .value("Int4", DataType::Int4)
        .value("Int1_58", DataType::Int1_58)
        .value("Bool", DataType::Bool)
        .value("String", DataType::String)
        .value("Categorical", DataType::Categorical)
        .value("Timestamp", DataType::Timestamp)
        .value("Vector", DataType::Vector)
        .value("Decimal128", DataType::Decimal128)
        .export_values();

    py::enum_<DeviceType>(m, "DeviceType")
        .value("CPU", DeviceType::CPU)
        .value("Metal", DeviceType::Metal)
        .value("CUDA", DeviceType::CUDA)
        .value("HIP", DeviceType::HIP)
        .value("Auto", DeviceType::Auto)
        .value("HeterogeneousSplit", DeviceType::HeterogeneousSplit)
        .export_values();

    py::enum_<sql::TensorTableLayout>(m, "TensorTableLayout")
        .value("Auto", sql::TensorTableLayout::Auto)
        .value("Wide", sql::TensorTableLayout::Wide)
        .value("Coordinate", sql::TensorTableLayout::Coordinate)
        .export_values();

    // Buffer
    py::register_exception<BudgetExceeded>(m, "AllocationBudgetExceeded", PyExc_MemoryError);
    py::class_<AllocationBudget, std::shared_ptr<AllocationBudget>>(m, "_AllocationBudget")
        .def(py::init<size_t>())
        .def("enter", &AllocationBudget::enter)
        .def("leave", &AllocationBudget::leave)
        .def_readonly("limit_bytes", &AllocationBudget::limit)
        .def_property_readonly("live_bytes", [](const AllocationBudget& b) { return b.live.load(); })
        .def_property_readonly("peak_bytes", [](const AllocationBudget& b) { return b.peak.load(); })
        .def_property_readonly("rejections", [](const AllocationBudget& b) { return b.rejected.load(); });

    py::class_<Buffer, std::shared_ptr<Buffer>>(m, "Buffer")
        .def(py::init<size_t, DeviceType>(),
             py::arg("size_in_bytes"), py::arg("device") = DeviceType::CPU)
        .def("size", &Buffer::size)
        .def("device", &Buffer::device)
        .def("data_ptr", [](const Buffer& b) -> uintptr_t {
            return reinterpret_cast<uintptr_t>(b.data());
        });

    // Column
    py::class_<Column, std::shared_ptr<Column>>(m, "Column")
        .def(py::init(&Column::create),
             py::arg("type"), py::arg("length"), py::arg("device") = DeviceType::CPU, py::arg("name") = "")
        .def_static("from_numpy", &column_from_numpy,
                    py::arg("array"), py::arg("device") = DeviceType::CPU, py::arg("name") = "", py::arg("copy") = false)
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
        .def("is_decimal", &Column::is_decimal)
        .def("decimal_precision", &Column::decimal_precision)
        .def("decimal_scale", &Column::decimal_scale)
        .def("get_string", [](const Column& col, size_t idx) {
            return std::string(col.get_string(idx));
        })
        .def_property_readonly("categories", &Column::categories)
        .def_property("is_ordered", &Column::is_ordered, &Column::set_ordered)
        .def("size", &Column::size)
        .def("type", &Column::type)
        .def("device", &Column::device)
        .def("name", &Column::name)
        .def("set_name", &Column::set_name)
        .def("buffer", &Column::buffer)
        .def("data_ptr", [](const Column& col) -> uintptr_t {
            return col.buffer() ? reinterpret_cast<uintptr_t>(col.buffer()->data()) : 0;
        })
        .def("to_tensor_view", [](std::shared_ptr<Column> col) {
            return bridge::column_to_tensor_view(col);
        })
        .def("to_string", &Column::to_string, py::arg("max_rows") = 10)
        .def("search_top_k", [](const Column& col, py::buffer q, size_t k, const std::string& metric) {
            if (col.type() != DataType::Vector) {
                throw std::runtime_error("search_top_k only supported on DataType::Vector columns");
            }
            py::buffer_info info = q.request();
            if (info.ndim != 1) throw std::runtime_error("Query must be 1D array");
            size_t q_dim = static_cast<size_t>(info.shape[0]);
            if (q_dim != col.dimension()) {
                throw std::runtime_error("Query dimension (" + std::to_string(q_dim) + ") != column dimension (" + std::to_string(col.dimension()) + ")");
            }
            const float* q_ptr = reinterpret_cast<const float*>(info.ptr);
            const float* v_ptr = col.data<float>();
            auto m = kernels::parse_metric(metric);
            return kernels::select_top_k(q_ptr, v_ptr, col.size(), col.dimension(), k, m, nullptr);
        }, py::arg("query"), py::arg("k") = 10, py::arg("metric") = "cosine")
        .def("compute_similarity", [](const Column& col, py::buffer q, const std::string& metric) {
            if (col.type() != DataType::Vector) {
                throw std::runtime_error("compute_similarity only supported on DataType::Vector columns");
            }
            py::buffer_info info = q.request();
            if (info.ndim != 1) throw std::runtime_error("Query must be 1D array");
            size_t q_dim = static_cast<size_t>(info.shape[0]);
            if (q_dim != col.dimension()) {
                throw std::runtime_error("Query dimension (" + std::to_string(q_dim) + ") != column dimension (" + std::to_string(col.dimension()) + ")");
            }
            const float* q_ptr = reinterpret_cast<const float*>(info.ptr);
            const float* v_ptr = col.data<float>();
            auto m = kernels::parse_metric(metric);
            std::vector<float> scores(col.size());
            kernels::compute_batch_distances(q_ptr, v_ptr, col.size(), col.dimension(), m, scores.data(), nullptr);
            return scores;
        }, py::arg("query"), py::arg("metric") = "cosine")
        .def("__len__", &Column::size)
        .def("__repr__", [](const Column& col) { return col.to_string(10); });

    // TopKEntry
    py::class_<kernels::TopKEntry>(m, "TopKEntry")
        .def_readonly("index", &kernels::TopKEntry::index)
        .def_readonly("score", &kernels::TopKEntry::score)
        .def("__repr__", [](const kernels::TopKEntry& e) {
            return "<TopKEntry index=" + std::to_string(e.index) + " score=" + std::to_string(e.score) + ">";
        });

    // VectorColumn
    py::class_<VectorColumn, std::shared_ptr<VectorColumn>>(m, "VectorColumn")
        .def(py::init<std::shared_ptr<Column>>(), py::arg("column"))
        .def(py::init<size_t, size_t, DeviceType, const std::string&>(),
             py::arg("num_vectors"), py::arg("dim"), py::arg("device") = DeviceType::CPU, py::arg("name") = "")
        .def_static("from_column", &VectorColumn::from_column, py::arg("column"))
        .def_static("from_data", [](py::buffer b, size_t num_vectors, size_t dim, DeviceType device, const std::string& name) {
            py::buffer_info info = b.request();
            return VectorColumn::from_data(reinterpret_cast<const float*>(info.ptr), num_vectors, dim, device, name);
        }, py::arg("data"), py::arg("num_vectors"), py::arg("dim"), py::arg("device") = DeviceType::CPU, py::arg("name") = "")
        .def("size", &VectorColumn::size)
        .def("dimension", &VectorColumn::dimension)
        .def("num_vectors", &VectorColumn::num_vectors)
        .def("to_column", &VectorColumn::to_column)
        .def("column", &VectorColumn::column)
        .def("name", &VectorColumn::name)
        .def("set_name", &VectorColumn::set_name)
        .def("compute_similarity", [](const VectorColumn& self, py::buffer q, const std::string& metric) {
            py::buffer_info info = q.request();
            if (info.ndim != 1) throw std::runtime_error("Query must be 1D buffer");
            return self.compute_similarity(reinterpret_cast<const float*>(info.ptr), static_cast<size_t>(info.shape[0]), metric);
        }, py::arg("query"), py::arg("metric") = "cosine")
        .def("search_top_k", [](const VectorColumn& self, py::buffer q, size_t k, const std::string& metric) {
            py::buffer_info info = q.request();
            if (info.ndim != 1) throw std::runtime_error("Query must be 1D buffer");
            return self.search_top_k(reinterpret_cast<const float*>(info.ptr), static_cast<size_t>(info.shape[0]), k, metric, nullptr);
        }, py::arg("query"), py::arg("k"), py::arg("metric") = "cosine")
        .def("__len__", &VectorColumn::size);

    // Relational Autograd Kernels
    m.def("autograd_groupby_sum_backward", [](py::buffer group_ids, py::buffer grad_out, size_t num_rows) {
        py::buffer_info g_info = group_ids.request();
        py::buffer_info go_info = grad_out.request();
        py::array_t<float> grad_in(num_rows);
        py::buffer_info gi_info = grad_in.request();
        autograd::groupby_sum_backward(
            reinterpret_cast<const uint64_t*>(g_info.ptr),
            reinterpret_cast<const float*>(go_info.ptr),
            reinterpret_cast<float*>(gi_info.ptr),
            num_rows
        );
        return grad_in;
    }, py::arg("group_ids"), py::arg("grad_out"), py::arg("num_rows"));

    m.def("autograd_groupby_mean_backward", [](py::buffer group_ids, py::buffer grad_out, py::buffer group_counts, size_t num_rows) {
        py::buffer_info g_info = group_ids.request();
        py::buffer_info go_info = grad_out.request();
        py::buffer_info gc_info = group_counts.request();
        py::array_t<float> grad_in(num_rows);
        py::buffer_info gi_info = grad_in.request();
        autograd::groupby_mean_backward(
            reinterpret_cast<const uint64_t*>(g_info.ptr),
            reinterpret_cast<const float*>(go_info.ptr),
            reinterpret_cast<const int64_t*>(gc_info.ptr),
            reinterpret_cast<float*>(gi_info.ptr),
            num_rows
        );
        return grad_in;
    }, py::arg("group_ids"), py::arg("grad_out"), py::arg("group_counts"), py::arg("num_rows"));

    m.def("autograd_join_inner_backward", [](py::buffer left_indices, py::buffer right_indices, py::buffer grad_out, size_t left_rows, size_t right_rows) {
        py::buffer_info li_info = left_indices.request();
        py::buffer_info ri_info = right_indices.request();
        py::buffer_info go_info = grad_out.request();
        size_t join_rows = static_cast<size_t>(go_info.shape[0]);

        py::array_t<float> grad_left(left_rows);
        py::array_t<float> grad_right(right_rows);
        autograd::join_inner_backward(
            reinterpret_cast<const uint64_t*>(li_info.ptr),
            reinterpret_cast<const uint64_t*>(ri_info.ptr),
            reinterpret_cast<const float*>(go_info.ptr),
            join_rows,
            reinterpret_cast<float*>(grad_left.request().ptr),
            left_rows,
            reinterpret_cast<float*>(grad_right.request().ptr),
            right_rows
        );
        return py::make_tuple(grad_left, grad_right);
    }, py::arg("left_indices"), py::arg("right_indices"), py::arg("grad_out"), py::arg("left_rows"), py::arg("right_rows"));

    m.def("autograd_filter_backward", [](py::buffer selected_indices, py::buffer grad_out, size_t total_rows) {
        py::buffer_info si_info = selected_indices.request();
        py::buffer_info go_info = grad_out.request();
        size_t num_selected = static_cast<size_t>(go_info.shape[0]);
        py::array_t<float> grad_in(total_rows);
        autograd::filter_backward(
            reinterpret_cast<const uint64_t*>(si_info.ptr),
            reinterpret_cast<const float*>(go_info.ptr),
            reinterpret_cast<float*>(grad_in.request().ptr),
            num_selected,
            total_rows
        );
        return grad_in;
    }, py::arg("selected_indices"), py::arg("grad_out"), py::arg("total_rows"));

    m.def("autograd_soft_filter_forward", [](py::buffer x, py::buffer cond, float beta, float threshold) {
        py::buffer_info x_info = x.request();
        py::buffer_info c_info = cond.request();
        size_t n = static_cast<size_t>(x_info.shape[0]);
        py::array_t<float> y(n);
        py::array_t<float> weights(n);
        autograd::soft_filter_forward(
            reinterpret_cast<const float*>(x_info.ptr),
            reinterpret_cast<const float*>(c_info.ptr),
            reinterpret_cast<float*>(y.request().ptr),
            reinterpret_cast<float*>(weights.request().ptr),
            n, beta, threshold
        );
        return py::make_tuple(y, weights);
    }, py::arg("x"), py::arg("cond"), py::arg("beta"), py::arg("threshold"));

    m.def("autograd_soft_filter_backward", [](py::buffer grad_out, py::buffer x, py::buffer weights, float beta) {
        py::buffer_info go_info = grad_out.request();
        py::buffer_info x_info = x.request();
        py::buffer_info w_info = weights.request();
        size_t n = static_cast<size_t>(go_info.shape[0]);
        py::array_t<float> grad_x(n);
        py::array_t<float> grad_cond(n);
        autograd::soft_filter_backward(
            reinterpret_cast<const float*>(go_info.ptr),
            reinterpret_cast<const float*>(x_info.ptr),
            reinterpret_cast<const float*>(w_info.ptr),
            reinterpret_cast<float*>(grad_x.request().ptr),
            reinterpret_cast<float*>(grad_cond.request().ptr),
            n, beta
        );
        return py::make_tuple(grad_x, grad_cond);
    }, py::arg("grad_out"), py::arg("x"), py::arg("weights"), py::arg("beta"));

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
        .def("to_tensor_view", [](std::shared_ptr<Table> self, const std::vector<std::string>& col_names, bool copy, DeviceType dev) {
            return bridge::table_to_tensor_view(self, col_names, copy, dev);
        }, py::arg("column_names") = std::vector<std::string>{}, py::arg("copy") = false, py::arg("device") = DeviceType::Auto)
        .def("can_zero_copy_tensor_view", [](std::shared_ptr<Table> self, const std::vector<std::string>& col_names) {
            return bridge::can_zero_copy_tensor_view(self, col_names);
        }, py::arg("column_names") = std::vector<std::string>{})
        .def_static("from_tensor_view", [](std::shared_ptr<NDArray> tensor, const std::vector<std::string>& col_names, bool copy) {
            return bridge::tensor_to_table_view(tensor, col_names, copy);
        }, py::arg("tensor"), py::arg("column_names") = std::vector<std::string>{}, py::arg("copy") = false)
        .def_static("create_contiguous", &bridge::create_contiguous_table,
                    py::arg("num_rows"), py::arg("column_names"), py::arg("dtype") = DataType::Float64, py::arg("device") = DeviceType::CPU)
        .def("__len__", &Table::num_rows)
        .def("__repr__", [](const Table& tbl) { return tbl.to_string(10); });

    // Engine device checks
    m.def("is_metal_available", &Engine::is_metal_available);
    m.def("is_cuda_available", &Engine::is_cuda_available);
    m.def("is_hip_available", &Engine::is_hip_available);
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
    m.def("equal", py::overload_cast<const Column&, const std::string&, DeviceType>(&Engine::equal),
          py::arg("column"), py::arg("value"), py::arg("device") = DeviceType::Auto);
    m.def("equal", py::overload_cast<const Column&, const Column&, DeviceType>(&Engine::equal),
          py::arg("a"), py::arg("b"), py::arg("device") = DeviceType::Auto);

    m.def("not_equal", py::overload_cast<const Column&, double, DeviceType>(&Engine::not_equal),
          py::arg("column"), py::arg("threshold"), py::arg("device") = DeviceType::Auto);
    m.def("not_equal", py::overload_cast<const Column&, const std::string&, DeviceType>(&Engine::not_equal),
          py::arg("column"), py::arg("value"), py::arg("device") = DeviceType::Auto);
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
        .value("Cross", JoinType::Cross)
        .value("Semi", JoinType::Semi)
        .value("Anti", JoinType::Anti)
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

    m.def("workflow_column_summary", [](const Column& column) {
        workflow::ColumnSummary summary;
        {
            py::gil_scoped_release release;
            summary = workflow::summarize_column(column);
        }
        py::dict result;
        result["supported"] = summary.supported;
        result["numeric"] = summary.numeric;
        result["count"] = summary.count;
        result["missing_count"] = summary.missing_count;
        result["distinct_count"] = summary.distinct_count;
        result["nonfinite_count"] = summary.nonfinite_count;
        if (!summary.has_range) {
            result["min"] = py::none();
            result["max"] = py::none();
        } else if (summary.range_is_float) {
            result["min"] = summary.float_min;
            result["max"] = summary.float_max;
        } else if (summary.range_is_unsigned) {
            result["min"] = py::reinterpret_steal<py::object>(PyLong_FromUnsignedLongLong(summary.uint_min));
            result["max"] = py::reinterpret_steal<py::object>(PyLong_FromUnsignedLongLong(summary.uint_max));
        } else {
            result["min"] = summary.int_min;
            result["max"] = summary.int_max;
        }
        return result;
    }, py::arg("column"));

    m.def("parse_numeric_text", [](const Column& column, std::string decimal, std::string thousands) {
        if (decimal.size() != 1) throw std::invalid_argument("decimal must be one character");
        char group = 0;
        if (!thousands.empty()) {
            if (thousands.size() != 1) throw std::invalid_argument("thousands must be one character");
            group = thousands[0];
        }
        workflow::NumericParse parsed;
        {
            py::gil_scoped_release release;
            parsed = workflow::parse_numeric_text(column, decimal[0], group);
        }
        py::array_t<double> values(parsed.values.size());
        py::array_t<uint8_t> nulls(parsed.is_null.size());
        if (!parsed.values.empty()) {
            std::memcpy(values.mutable_data(), parsed.values.data(), parsed.values.size() * sizeof(double));
            std::memcpy(nulls.mutable_data(), parsed.is_null.data(), parsed.is_null.size());
        }
        return py::make_tuple(values, nulls, parsed.invalid_rows, parsed.deferred_rows,
                              parsed.first_invalid_row, parsed.first_invalid_text);
    }, py::arg("column"), py::arg("decimal"), py::arg("thousands"));

    m.def("argsort", [](const Column& column, bool ascending) {
        std::vector<uint64_t> indices;
        {
            py::gil_scoped_release release;
            indices = relational::argsort(column, ascending);
        }
        py::array_t<uint64_t> result(indices.size());
        if (!indices.empty()) {
            std::memcpy(result.mutable_data(), indices.data(), indices.size() * sizeof(uint64_t));
        }
        return result;
    }, py::arg("column"), py::arg("ascending") = true);

    m.def("argsort", [](const Table& table, const std::vector<std::string>& by,
                         const std::vector<bool>& ascending) {
        std::vector<uint64_t> indices;
        {
            py::gil_scoped_release release;
            indices = relational::argsort(table, by, ascending);
        }
        py::array_t<uint64_t> result(indices.size());
        if (!indices.empty()) {
            std::memcpy(result.mutable_data(), indices.data(), indices.size() * sizeof(uint64_t));
        }
        return result;
    }, py::arg("table"), py::arg("by"), py::arg("ascending"));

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
        // NumPy int64 copies; the list properties above stay for compatibility.
        .def("group_ids_array", [](const relational::GroupBy& gb) {
            const auto& ids = gb.group_ids();
            py::array_t<int64_t> out(static_cast<py::ssize_t>(ids.size()));
            if (!ids.empty()) std::memcpy(out.mutable_data(), ids.data(), ids.size() * sizeof(int64_t));
            return out;
        })
        .def("group_sizes_array", [](const relational::GroupBy& gb) {
            const auto& sizes = gb.group_sizes();
            py::array_t<int64_t> out(static_cast<py::ssize_t>(sizes.size()));
            if (!sizes.empty()) std::memcpy(out.mutable_data(), sizes.data(), sizes.size() * sizeof(int64_t));
            return out;
        })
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
    m.def("str_contains", &strings::str_contains, py::arg("column"), py::arg("pattern"), py::arg("is_regex") = false);
    m.def("str_startswith", &strings::str_startswith, py::arg("column"), py::arg("prefix"));
    m.def("str_endswith", &strings::str_endswith, py::arg("column"), py::arg("suffix"));
    m.def("str_lower", &strings::str_lower, py::arg("column"));
    m.def("str_upper", &strings::str_upper, py::arg("column"));
    m.def("str_replace", &strings::str_replace, py::arg("column"), py::arg("from"), py::arg("to"));
    m.def("str_extract", &strings::str_extract, py::arg("column"), py::arg("regex_pat"), py::arg("group_index") = 1);
    m.def("str_extract_all", &strings::str_extract_all, py::arg("column"), py::arg("regex_pat"));
    m.def("str_extract_groups", &strings::str_extract_groups, py::arg("column"), py::arg("regex_pat"), py::arg("group_names"));
    m.def("str_replace_all_regex", &strings::str_replace_all_regex, py::arg("column"), py::arg("regex_pat"), py::arg("replacement"));
    m.def("str_split", &strings::str_split, py::arg("column"), py::arg("delimiter"));
    m.def("str_split_expand", &strings::str_split_expand, py::arg("column"), py::arg("delimiter"), py::arg("max_splits") = -1);
    m.def("str_slice", &strings::str_slice, py::arg("column"), py::arg("offset"), py::arg("length"));
    m.def("str_strip", &strings::str_strip, py::arg("column"), py::arg("chars") = " \t\r\n");
    m.def("str_lstrip", &strings::str_lstrip, py::arg("column"), py::arg("chars") = " \t\r\n");
    m.def("str_rstrip", &strings::str_rstrip, py::arg("column"), py::arg("chars") = " \t\r\n");
    m.def("str_pad_start", &strings::str_pad_start, py::arg("column"), py::arg("target_len"), py::arg("fill_char") = ' ');
    m.def("str_pad_end", &strings::str_pad_end, py::arg("column"), py::arg("target_len"), py::arg("fill_char") = ' ');
    m.def("str_zfill", &strings::str_zfill, py::arg("column"), py::arg("width"));
    m.def("str_count_matches", &strings::str_count_matches, py::arg("column"), py::arg("pattern"), py::arg("is_regex") = false);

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

    // EWM & Quantiles
    m.def("ewm_mean", &window::ewm_mean,
          py::arg("column"), py::arg("alpha"), py::arg("adjust") = true,
          py::arg("min_periods") = 0, py::arg("ignore_na") = false);
    m.def("ewm_var", &window::ewm_var,
          py::arg("column"), py::arg("alpha"), py::arg("adjust") = true,
          py::arg("bias") = false, py::arg("min_periods") = 0, py::arg("ignore_na") = false);
    m.def("ewm_std", &window::ewm_std,
          py::arg("column"), py::arg("alpha"), py::arg("adjust") = true,
          py::arg("bias") = false, py::arg("min_periods") = 0, py::arg("ignore_na") = false);
    m.def("column_quantile", &window::quantile,
          py::arg("column"), py::arg("q"), py::arg("interpolation") = "linear");
    m.def("rolling_quantile", &window::rolling_quantile,
          py::arg("column"), py::arg("window"), py::arg("quantile"),
          py::arg("min_periods") = 0, py::arg("interpolation") = "linear");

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

    // JIT Compilation & Custom Python UDF Execution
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

    // Lakehouse Connectors (Delta Lake & Apache Iceberg)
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

    // Multi-GPU Parallelism & Hardware Device Orchestration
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

    // GPUDirect Storage (GDS) & NVMe Direct Streaming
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

    // AI & LLM Native Vector Analytics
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

    // JIT Dynamic Shader & Kernel Code Generation (Apple Metal MSL & CUDA PTX / C++)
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

    // Zero-Copy WebGPU & WebAssembly (Wasm 2.0 / SIMD128) Browser Lakehouse Engine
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

    // Distributed Consensus & Multi-Master ACID Metadata Coordinator
    py::enum_<consensus::RaftRole>(m, "RaftRole")
        .value("Follower", consensus::RaftRole::Follower)
        .value("Candidate", consensus::RaftRole::Candidate)
        .value("Leader", consensus::RaftRole::Leader)
        .export_values();

    py::enum_<consensus::TxStatus>(m, "TxStatus")
        .value("Initiated", consensus::TxStatus::Initiated)
        .value("Preparing", consensus::TxStatus::Preparing)
        .value("Prepared", consensus::TxStatus::Prepared)
        .value("Committed", consensus::TxStatus::Committed)
        .value("Aborted", consensus::TxStatus::Aborted)
        .export_values();

    py::class_<consensus::LogEntry>(m, "LogEntry")
        .def(py::init<>())
        .def_readwrite("term", &consensus::LogEntry::term)
        .def_readwrite("index", &consensus::LogEntry::index)
        .def_readwrite("command", &consensus::LogEntry::command)
        .def_readwrite("payload", &consensus::LogEntry::payload);

    py::class_<consensus::TableMetadataRecord>(m, "TableMetadataRecord")
        .def(py::init<>())
        .def_readwrite("name", &consensus::TableMetadataRecord::name)
        .def_readwrite("column_names", &consensus::TableMetadataRecord::column_names)
        .def_readwrite("column_types", &consensus::TableMetadataRecord::column_types)
        .def_readwrite("version", &consensus::TableMetadataRecord::version)
        .def_readwrite("storage_location", &consensus::TableMetadataRecord::storage_location);

    py::class_<consensus::CatalogStateMachine, std::shared_ptr<consensus::CatalogStateMachine>>(m, "CatalogStateMachine")
        .def(py::init<>())
        .def("apply", &consensus::CatalogStateMachine::apply, py::arg("entry"))
        .def("has_table", &consensus::CatalogStateMachine::has_table, py::arg("name"))
        .def("get_table", &consensus::CatalogStateMachine::get_table, py::arg("name"))
        .def("list_tables", &consensus::CatalogStateMachine::list_tables)
        .def_property_readonly("last_applied_index", &consensus::CatalogStateMachine::last_applied_index);

    py::class_<consensus::TwoPhaseCommitTx>(m, "TwoPhaseCommitTx")
        .def(py::init<>())
        .def_readwrite("tx_id", &consensus::TwoPhaseCommitTx::tx_id)
        .def_readwrite("participants", &consensus::TwoPhaseCommitTx::participants)
        .def_readwrite("metadata_delta", &consensus::TwoPhaseCommitTx::metadata_delta)
        .def_readwrite("status", &consensus::TwoPhaseCommitTx::status)
        .def_readwrite("votes", &consensus::TwoPhaseCommitTx::votes);

    py::class_<consensus::TwoPhaseCommitCoordinator>(m, "TwoPhaseCommitCoordinator")
        .def(py::init<>())
        .def("begin_transaction", &consensus::TwoPhaseCommitCoordinator::begin_transaction,
             py::arg("tx_id"), py::arg("participants"), py::arg("metadata_delta"))
        .def("vote_prepare", &consensus::TwoPhaseCommitCoordinator::vote_prepare,
             py::arg("tx_id"), py::arg("participant_id"), py::arg("vote"))
        .def("can_commit", &consensus::TwoPhaseCommitCoordinator::can_commit, py::arg("tx_id"))
        .def("execute_commit", &consensus::TwoPhaseCommitCoordinator::execute_commit, py::arg("tx_id"))
        .def("execute_abort", &consensus::TwoPhaseCommitCoordinator::execute_abort, py::arg("tx_id"))
        .def("get_status", &consensus::TwoPhaseCommitCoordinator::get_status, py::arg("tx_id"))
        .def("get_transaction", &consensus::TwoPhaseCommitCoordinator::get_transaction, py::arg("tx_id"));

    py::class_<consensus::RaftNode, std::shared_ptr<consensus::RaftNode>>(m, "RaftNode")
        .def(py::init<std::string, std::vector<std::string>>(), py::arg("node_id"), py::arg("peers") = std::vector<std::string>{})
        .def_property_readonly("node_id", &consensus::RaftNode::node_id)
        .def_property_readonly("role", &consensus::RaftNode::role)
        .def_property_readonly("current_term", &consensus::RaftNode::current_term)
        .def_property_readonly("voted_for", &consensus::RaftNode::voted_for)
        .def_property_readonly("commit_index", &consensus::RaftNode::commit_index)
        .def("last_log_index", &consensus::RaftNode::last_log_index)
        .def("last_log_term", &consensus::RaftNode::last_log_term)
        .def("log_size", &consensus::RaftNode::log_size)
        .def("get_log", &consensus::RaftNode::get_log)
        .def("add_peer", &consensus::RaftNode::add_peer, py::arg("peer_id"))
        .def("set_role", &consensus::RaftNode::set_role, py::arg("role"))
        .def("start_election", &consensus::RaftNode::start_election)
        .def("propose", &consensus::RaftNode::propose, py::arg("command"), py::arg("payload"))
        .def("advance_commit_index", &consensus::RaftNode::advance_commit_index, py::arg("new_commit_index"))
        .def("broadcast_heartbeats", &consensus::RaftNode::broadcast_heartbeats)
        .def_property_readonly("state_machine", &consensus::RaftNode::state_machine);

    py::class_<consensus::RaftCluster, std::shared_ptr<consensus::RaftCluster>>(m, "RaftCluster")
        .def(py::init<size_t>(), py::arg("node_count") = 3)
        .def("get_node", &consensus::RaftCluster::get_node, py::arg("node_id"))
        .def("node_ids", &consensus::RaftCluster::node_ids)
        .def("leader_id", &consensus::RaftCluster::leader_id)
        .def("elect_leader", &consensus::RaftCluster::elect_leader, py::arg("candidate_id") = "")
        .def("propose", &consensus::RaftCluster::propose, py::arg("command"), py::arg("payload"))
        .def("sync_cluster", &consensus::RaftCluster::sync_cluster)
        .def("partition_node", &consensus::RaftCluster::partition_node, py::arg("node_id"))
        .def("heal_node", &consensus::RaftCluster::heal_node, py::arg("node_id"))
        .def("is_partitioned", &consensus::RaftCluster::is_partitioned, py::arg("node_id"))
        .def("commit_distributed_transaction", &consensus::RaftCluster::commit_distributed_transaction,
             py::arg("tx_id"), py::arg("participants"), py::arg("table_name"), py::arg("cols"), py::arg("types"))
        .def("tpc_coordinator", &consensus::RaftCluster::tpc_coordinator, py::return_value_policy::reference);

    // Vectorized Geospatial H3 / S2 Hierarchical Hexagonal Indexing
    m.def("geo_to_h3", &h3::geo_to_h3, py::arg("lat"), py::arg("lon"), py::arg("resolution") = 8);
    m.def("h3_to_geo", &h3::h3_to_geo, py::arg("h3"));
    m.def("is_valid_h3", &h3::is_valid_h3, py::arg("h3"));
    m.def("get_resolution", &h3::get_resolution, py::arg("h3"));
    m.def("get_base_cell", &h3::get_base_cell, py::arg("h3"));
    m.def("h3_to_string", &h3::h3_to_string, py::arg("h3"));
    m.def("string_to_h3", &h3::string_to_h3, py::arg("h3_str"));
    m.def("h3_to_parent", &h3::h3_to_parent, py::arg("h3"), py::arg("parent_res"));
    m.def("h3_to_children", &h3::h3_to_children, py::arg("h3"), py::arg("child_res"));
    m.def("k_ring", &h3::k_ring, py::arg("origin"), py::arg("k"));
    m.def("h3_distance", &h3::h3_distance, py::arg("origin"), py::arg("target"));

    m.def("geo_to_s2", &h3::geo_to_s2, py::arg("lat"), py::arg("lon"), py::arg("level") = 13);
    m.def("s2_to_geo", &h3::s2_to_geo, py::arg("s2_id"));
    m.def("s2_parent", &h3::s2_parent, py::arg("s2_id"), py::arg("level"));

    py::class_<h3::H3ColumnOps>(m, "H3ColumnOps")
        .def_static("geo_to_h3", &h3::H3ColumnOps::geo_to_h3,
                    py::arg("lat_col"), py::arg("lon_col"), py::arg("resolution") = 8)
        .def_static("h3_to_parent", &h3::H3ColumnOps::h3_to_parent,
                    py::arg("h3_col"), py::arg("parent_res"))
        .def_static("spatial_bin_aggregate", &h3::H3ColumnOps::spatial_bin_aggregate,
                    py::arg("table"), py::arg("lat_col_name"), py::arg("lon_col_name"),
                    py::arg("resolution"), py::arg("agg_col_name"), py::arg("agg_op") = "count");

    // Hardware-Accelerated Dynamic Codec & Compressed Execution
    py::enum_<codec::CompressionType>(m, "CompressionType")
        .value("Uncompressed", codec::CompressionType::Uncompressed)
        .value("BitPacking", codec::CompressionType::BitPacking)
        .value("FOR", codec::CompressionType::FOR)
        .value("PFOR", codec::CompressionType::PFOR)
        .value("DeltaOfDelta", codec::CompressionType::DeltaOfDelta)
        .value("Dictionary", codec::CompressionType::Dictionary)
        .value("Auto", codec::CompressionType::Auto);

    m.def("compression_type_to_string", &codec::compression_type_to_string, py::arg("type"));
    m.def("string_to_compression_type", &codec::string_to_compression_type, py::arg("str"));

    py::class_<codec::CompressedColumn, std::shared_ptr<codec::CompressedColumn>>(m, "CompressedColumn")
        .def(py::init<>())
        .def_property_readonly("type", &codec::CompressedColumn::type)
        .def_property_readonly("length", &codec::CompressedColumn::length)
        .def_property_readonly("name", &codec::CompressedColumn::name)
        .def_property_readonly("uncompressed_bytes", &codec::CompressedColumn::uncompressed_bytes)
        .def_property_readonly("compressed_bytes", &codec::CompressedColumn::compressed_bytes)
        .def_property_readonly("compression_ratio", &codec::CompressedColumn::compression_ratio)
        .def_readonly("base_value", &codec::CompressedColumn::base_value)
        .def_readonly("bit_width", &codec::CompressedColumn::bit_width)
        .def_readonly("dictionary_int", &codec::CompressedColumn::dictionary_int)
        .def_readonly("dictionary_str", &codec::CompressedColumn::dictionary_str)
        .def("decompress", &codec::CompressedColumn::decompress)
        .def("filter", &codec::CompressedColumn::filter, py::arg("op"), py::arg("scalar_val"))
        .def("sum", &codec::CompressedColumn::sum)
        .def("min", &codec::CompressedColumn::min)
        .def("max", &codec::CompressedColumn::max)
        .def("mean", &codec::CompressedColumn::mean);

    py::class_<codec::CompressedTable, std::shared_ptr<codec::CompressedTable>>(m, "CompressedTable")
        .def(py::init<>())
        .def("add_column", &codec::CompressedTable::add_column, py::arg("col"))
        .def("get_column", py::overload_cast<const std::string&>(&codec::CompressedTable::get_column, py::const_), py::arg("name"))
        .def("get_column_by_index", py::overload_cast<size_t>(&codec::CompressedTable::get_column, py::const_), py::arg("index"))
        .def_property_readonly("num_columns", &codec::CompressedTable::num_columns)
        .def_property_readonly("num_rows", &codec::CompressedTable::num_rows)
        .def_property_readonly("column_names", &codec::CompressedTable::column_names)
        .def_property_readonly("uncompressed_bytes", &codec::CompressedTable::uncompressed_bytes)
        .def_property_readonly("compressed_bytes", &codec::CompressedTable::compressed_bytes)
        .def_property_readonly("compression_ratio", &codec::CompressedTable::compression_ratio)
        .def("decompress", &codec::CompressedTable::decompress);

    py::class_<codec::DynamicCodecEngine>(m, "DynamicCodecEngine")
        .def_static("compress", &codec::DynamicCodecEngine::compress,
                    py::arg("col"), py::arg("type") = codec::CompressionType::Auto)
        .def_static("compress_table", &codec::DynamicCodecEngine::compress_table,
                    py::arg("table"), py::arg("type") = codec::CompressionType::Auto)
        .def_static("recommend_codec", &codec::DynamicCodecEngine::recommend_codec, py::arg("col"));

    // Autonomous Workload Auto-Tuner & Self-Driving Secondary Indices
    py::enum_<tuner::IndexType>(m, "IndexType")
        .value("None", tuner::IndexType::None)
        .value("Zonemap", tuner::IndexType::Zonemap)
        .value("Bitmap", tuner::IndexType::Bitmap)
        .value("BTree", tuner::IndexType::BTree)
        .value("InvertedHash", tuner::IndexType::InvertedHash);

    m.def("index_type_to_string", &tuner::index_type_to_string, py::arg("type"));
    m.def("string_to_index_type", &tuner::string_to_index_type, py::arg("str"));

    py::class_<tuner::ColumnAccessStats>(m, "ColumnAccessStats")
        .def_readonly("table_name", &tuner::ColumnAccessStats::table_name)
        .def_readonly("column_name", &tuner::ColumnAccessStats::column_name)
        .def_readonly("scan_count", &tuner::ColumnAccessStats::scan_count)
        .def_readonly("filter_count", &tuner::ColumnAccessStats::filter_count)
        .def_readonly("sort_count", &tuner::ColumnAccessStats::sort_count)
        .def_readonly("join_count", &tuner::ColumnAccessStats::join_count)
        .def_readonly("total_runtime_ms", &tuner::ColumnAccessStats::total_runtime_ms)
        .def("average_selectivity", &tuner::ColumnAccessStats::average_selectivity);

    py::class_<tuner::IndexRecommendation>(m, "IndexRecommendation")
        .def_readonly("column_name", &tuner::IndexRecommendation::column_name)
        .def_readonly("recommended_index", &tuner::IndexRecommendation::recommended_index)
        .def_readonly("estimated_benefit", &tuner::IndexRecommendation::estimated_benefit)
        .def_readonly("estimated_storage_kb", &tuner::IndexRecommendation::estimated_storage_kb)
        .def_readonly("net_utility", &tuner::IndexRecommendation::net_utility)
        .def_readonly("rationale", &tuner::IndexRecommendation::rationale);

    py::class_<tuner::QueryTelemetryCollector>(m, "QueryTelemetryCollector")
        .def_static("instance", &tuner::QueryTelemetryCollector::instance, py::return_value_policy::reference)
        .def("record_scan", &tuner::QueryTelemetryCollector::record_scan,
             py::arg("table"), py::arg("col"), py::arg("rows"), py::arg("runtime_ms"))
        .def("record_filter", &tuner::QueryTelemetryCollector::record_filter,
             py::arg("table"), py::arg("col"), py::arg("op"), py::arg("selectivity"), py::arg("runtime_ms"))
        .def("record_sort", &tuner::QueryTelemetryCollector::record_sort,
             py::arg("table"), py::arg("col"), py::arg("runtime_ms"))
        .def("record_join", &tuner::QueryTelemetryCollector::record_join,
             py::arg("table"), py::arg("col"), py::arg("partner_table"), py::arg("partner_col"))
        .def("get_stats", &tuner::QueryTelemetryCollector::get_stats, py::arg("table"), py::arg("col"))
        .def("all_stats", &tuner::QueryTelemetryCollector::all_stats)
        .def("reset", &tuner::QueryTelemetryCollector::reset);

    py::class_<tuner::BaseSecondaryIndex, std::shared_ptr<tuner::BaseSecondaryIndex>>(m, "BaseSecondaryIndex")
        .def_property_readonly("type", &tuner::BaseSecondaryIndex::type)
        .def_property_readonly("column_name", &tuner::BaseSecondaryIndex::column_name)
        .def_property_readonly("size_bytes", &tuner::BaseSecondaryIndex::size_bytes)
        .def("lookup", &tuner::BaseSecondaryIndex::lookup, py::arg("op"), py::arg("val"));

    py::class_<tuner::ZonemapIndex, tuner::BaseSecondaryIndex, std::shared_ptr<tuner::ZonemapIndex>>(m, "ZonemapIndex")
        .def(py::init<const Column&, size_t>(), py::arg("col"), py::arg("block_size") = 1024)
        .def_property_readonly("blocks_count", &tuner::ZonemapIndex::blocks_count)
        .def("pruned_blocks_count", &tuner::ZonemapIndex::pruned_blocks_count, py::arg("op"), py::arg("val"));

    py::class_<tuner::BitmapIndex, tuner::BaseSecondaryIndex, std::shared_ptr<tuner::BitmapIndex>>(m, "BitmapIndex")
        .def(py::init<const Column&>(), py::arg("col"))
        .def_property_readonly("distinct_cardinality", &tuner::BitmapIndex::distinct_cardinality);

    py::class_<tuner::BTreeIndex, tuner::BaseSecondaryIndex, std::shared_ptr<tuner::BTreeIndex>>(m, "BTreeIndex")
        .def(py::init<const Column&>(), py::arg("col"));

    py::class_<tuner::WorkloadAutoTuner>(m, "WorkloadAutoTuner")
        .def_static("recommend_indices", &tuner::WorkloadAutoTuner::recommend_indices,
                    py::arg("table"), py::arg("min_utility_threshold") = 1.0, py::arg("table_name") = "default")
        .def_static("recommend_sort_key", &tuner::WorkloadAutoTuner::recommend_sort_key,
                    py::arg("table"), py::arg("table_name") = "default");

    py::class_<tuner::SelfDrivingTable, std::shared_ptr<tuner::SelfDrivingTable>>(m, "SelfDrivingTable")
        .def(py::init<std::shared_ptr<Table>, std::string>(), py::arg("table"), py::arg("table_name") = "default")
        .def_property_readonly("table", &tuner::SelfDrivingTable::table)
        .def_property_readonly("table_name", &tuner::SelfDrivingTable::table_name)
        .def("add_index", &tuner::SelfDrivingTable::add_index, py::arg("idx"))
        .def("has_index", &tuner::SelfDrivingTable::has_index, py::arg("col"))
        .def("get_index", &tuner::SelfDrivingTable::get_index, py::arg("col"))
        .def("drop_index", &tuner::SelfDrivingTable::drop_index, py::arg("col"))
        .def_property_readonly("indexed_columns", &tuner::SelfDrivingTable::indexed_columns)
        .def("indexed_filter", &tuner::SelfDrivingTable::indexed_filter, py::arg("col"), py::arg("op"), py::arg("val"))
        .def("auto_tune", &tuner::SelfDrivingTable::auto_tune, py::arg("min_utility") = 1.0);

    // Real-Time Vector Similarity Search & GPU Hybrid RAG Indexing (openkl.rag)
    py::enum_<rag::HybridFusionMode>(m, "HybridFusionMode")
        .value("RRF", rag::HybridFusionMode::RRF)
        .value("LinearCombination", rag::HybridFusionMode::LinearCombination)
        .value("DenseOnly", rag::HybridFusionMode::DenseOnly)
        .value("SparseOnly", rag::HybridFusionMode::SparseOnly)
        .export_values();

    py::class_<rag::BM25Config>(m, "BM25Config")
        .def(py::init<double, double>(), py::arg("k1") = 1.5, py::arg("b") = 0.75)
        .def_readwrite("k1", &rag::BM25Config::k1)
        .def_readwrite("b", &rag::BM25Config::b);

    py::class_<rag::HybridSearchConfig>(m, "HybridSearchConfig")
        .def(py::init([](const std::string& mode_str, float alpha, float rrf_k, size_t candidate_pool, const std::string& metric_str) {
            rag::HybridSearchConfig cfg;
            cfg.mode = rag::parse_fusion_mode(mode_str);
            cfg.alpha = alpha;
            cfg.rrf_k = rrf_k;
            cfg.candidate_pool = candidate_pool;
            cfg.metric = vector_engine::parse_vector_metric(metric_str);
            return cfg;
        }), py::arg("mode") = "rrf", py::arg("alpha") = 0.5f, py::arg("rrf_k") = 60.0f,
            py::arg("candidate_pool") = 100, py::arg("metric") = "cosine")
        .def_readwrite("mode", &rag::HybridSearchConfig::mode)
        .def_readwrite("alpha", &rag::HybridSearchConfig::alpha)
        .def_readwrite("rrf_k", &rag::HybridSearchConfig::rrf_k)
        .def_readwrite("candidate_pool", &rag::HybridSearchConfig::candidate_pool)
        .def_readwrite("metric", &rag::HybridSearchConfig::metric);

    py::class_<rag::RAGSearchResult>(m, "RAGSearchResult")
        .def_readonly("index", &rag::RAGSearchResult::index)
        .def_readonly("doc_id", &rag::RAGSearchResult::doc_id)
        .def_readonly("text", &rag::RAGSearchResult::text)
        .def_readonly("dense_score", &rag::RAGSearchResult::dense_score)
        .def_readonly("sparse_score", &rag::RAGSearchResult::sparse_score)
        .def_readonly("hybrid_score", &rag::RAGSearchResult::hybrid_score)
        .def_readonly("dense_rank", &rag::RAGSearchResult::dense_rank)
        .def_readonly("sparse_rank", &rag::RAGSearchResult::sparse_rank);

    py::class_<rag::BM25Index, std::shared_ptr<rag::BM25Index>>(m, "BM25Index")
        .def(py::init<double, double>(), py::arg("k1") = 1.5, py::arg("b") = 0.75)
        .def("build", py::overload_cast<const Column&>(&rag::BM25Index::build), py::arg("text_col"))
        .def("build_corpus", py::overload_cast<const std::vector<std::string>&>(&rag::BM25Index::build), py::arg("corpus"))
        .def("search", &rag::BM25Index::search, py::arg("query"), py::arg("top_k") = 10, py::arg("filter_mask") = nullptr)
        .def_property_readonly("num_documents", &rag::BM25Index::num_documents)
        .def_property_readonly("avg_doc_len", &rag::BM25Index::avg_doc_len)
        .def_property_readonly("vocab_size", &rag::BM25Index::vocab_size)
        .def_property_readonly("k1", &rag::BM25Index::k1)
        .def_property_readonly("b", &rag::BM25Index::b)
        .def_static("tokenize", &rag::BM25Index::tokenize, py::arg("text"));

    py::class_<rag::HybridRAGIndex, std::shared_ptr<rag::HybridRAGIndex>>(m, "HybridRAGIndex")
        .def(py::init<>())
        .def("build", [](rag::HybridRAGIndex& self, std::shared_ptr<Table> table, const std::string& vector_col,
                         const std::string& text_col, const std::string& id_col, double k1, double b,
                         const std::string& metric_str) {
            rag::BM25Config cfg{k1, b};
            auto metric = vector_engine::parse_vector_metric(metric_str);
            self.build(table, vector_col, text_col, id_col, cfg, metric);
        }, py::arg("table"), py::arg("vector_col"), py::arg("text_col"), py::arg("id_col") = "",
           py::arg("k1") = 1.5, py::arg("b") = 0.75, py::arg("metric") = "cosine")
        .def("search", [](const rag::HybridRAGIndex& self, const std::vector<float>& query_vec,
                          const std::string& query_text, size_t top_k, const std::string& mode_str,
                          float alpha, float rrf_k, size_t candidate_pool, const Column* filter_mask) {
            rag::HybridSearchConfig cfg;
            cfg.mode = rag::parse_fusion_mode(mode_str);
            cfg.alpha = alpha;
            cfg.rrf_k = rrf_k;
            cfg.candidate_pool = candidate_pool;
            cfg.metric = self.metric();
            return self.search(query_vec, query_text, top_k, cfg, filter_mask);
        }, py::arg("query_vec"), py::arg("query_text"), py::arg("top_k") = 10,
           py::arg("mode") = "rrf", py::arg("alpha") = 0.5f, py::arg("rrf_k") = 60.0f,
           py::arg("candidate_pool") = 100, py::arg("filter_mask") = nullptr)
        .def("search_dense", &rag::HybridRAGIndex::search_dense,
             py::arg("query_vec"), py::arg("top_k") = 10, py::arg("filter_mask") = nullptr)
        .def("search_sparse", &rag::HybridRAGIndex::search_sparse,
             py::arg("query_text"), py::arg("top_k") = 10, py::arg("filter_mask") = nullptr)
        .def("search_to_table", &rag::HybridRAGIndex::search_to_table,
             py::arg("results"), py::arg("metadata_cols") = std::vector<std::string>())
        .def_property_readonly("size", &rag::HybridRAGIndex::size)
        .def_property_readonly("dimension", &rag::HybridRAGIndex::dimension)
        .def_property_readonly("vector_column_name", &rag::HybridRAGIndex::vector_column_name)
        .def_property_readonly("text_column_name", &rag::HybridRAGIndex::text_column_name)
        .def_property_readonly("id_column_name", &rag::HybridRAGIndex::id_column_name)
        .def_property_readonly("table", &rag::HybridRAGIndex::table);

    m.def("fuse_rrf", &rag::fuse_rrf, py::arg("dense_results"), py::arg("sparse_results"),
          py::arg("top_k") = 10, py::arg("rrf_k") = 60.0f);
    m.def("fuse_linear", &rag::fuse_linear, py::arg("dense_results"), py::arg("sparse_results"),
          py::arg("top_k") = 10, py::arg("alpha") = 0.5f);

    // Zero-Copy Arrow Database Connectivity (ADBC) (openkl.adbc)
    py::enum_<adbc::AdbcDriverType>(m, "AdbcDriverType")
        .value("Memory", adbc::AdbcDriverType::Memory)
        .value("SQLite", adbc::AdbcDriverType::SQLite)
        .value("DuckDB", adbc::AdbcDriverType::DuckDB)
        .value("PostgreSQL", adbc::AdbcDriverType::PostgreSQL)
        .export_values();

    py::enum_<adbc::AdbcIngestMode>(m, "AdbcIngestMode")
        .value("Create", adbc::AdbcIngestMode::Create)
        .value("Append", adbc::AdbcIngestMode::Append)
        .value("Replace", adbc::AdbcIngestMode::Replace)
        .export_values();

    py::class_<adbc::AdbcTableStats>(m, "AdbcTableStats")
        .def_readonly("rows_read", &adbc::AdbcTableStats::rows_read)
        .def_readonly("bytes_read", &adbc::AdbcTableStats::bytes_read)
        .def_readonly("batches_read", &adbc::AdbcTableStats::batches_read)
        .def_readonly("duration_ms", &adbc::AdbcTableStats::duration_ms)
        .def_readonly("throughput_mb_s", &adbc::AdbcTableStats::throughput_mb_s);

    py::class_<adbc::AdbcRecordBatchReader, std::shared_ptr<adbc::AdbcRecordBatchReader>>(m, "AdbcRecordBatchReader")
        .def("has_next", &adbc::AdbcRecordBatchReader::has_next)
        .def("next_batch", &adbc::AdbcRecordBatchReader::next_batch)
        .def("read_all", &adbc::AdbcRecordBatchReader::read_all)
        .def_property_readonly("total_rows_read", &adbc::AdbcRecordBatchReader::total_rows_read)
        .def_property_readonly("total_batches_read", &adbc::AdbcRecordBatchReader::total_batches_read)
        .def_property_readonly("remaining_batches", &adbc::AdbcRecordBatchReader::remaining_batches)
        .def_property_readonly("stats", &adbc::AdbcRecordBatchReader::stats);

    py::class_<adbc::AdbcOptions>(m, "AdbcOptions")
        .def(py::init<>())
        .def_readwrite("uri", &adbc::AdbcOptions::uri)
        .def_readwrite("batch_size", &adbc::AdbcOptions::batch_size)
        .def_readwrite("read_only", &adbc::AdbcOptions::read_only);

    py::class_<adbc::AdbcConnection, std::shared_ptr<adbc::AdbcConnection>>(m, "AdbcConnection")
        .def(py::init([](const std::string& uri) {
            return std::make_shared<adbc::AdbcConnection>(uri);
        }), py::arg("uri"))
        .def_property_readonly("uri", &adbc::AdbcConnection::uri)
        .def_property_readonly("driver_type", &adbc::AdbcConnection::driver_type)
        .def("execute_query", &adbc::AdbcConnection::execute_query,
             py::arg("sql"), py::arg("batch_size") = 65536)
        .def("execute_update", &adbc::AdbcConnection::execute_update, py::arg("sql"))
        .def("write_table", [](adbc::AdbcConnection& self, const std::string& table_name,
                               const Table& table, const std::string& mode_str) {
            auto mode = adbc::string_to_ingest_mode(mode_str);
            return self.write_table(table_name, table, mode);
        }, py::arg("table_name"), py::arg("table"), py::arg("mode") = "create")
        .def("has_table", &adbc::AdbcConnection::has_table, py::arg("table_name"))
        .def("list_tables", &adbc::AdbcConnection::list_tables)
        .def("get_table", &adbc::AdbcConnection::get_table, py::arg("table_name"))
        .def("drop_table", &adbc::AdbcConnection::drop_table, py::arg("table_name"));

    m.def("adbc_connect", [](const std::string& uri, size_t batch_size) {
        adbc::AdbcOptions opts;
        opts.batch_size = batch_size;
        return adbc::AdbcEngine::connect(uri, opts);
    }, py::arg("uri"), py::arg("batch_size") = 65536);

    m.def("adbc_read", [](const std::string& uri, const std::string& query, size_t batch_size) {
        adbc::AdbcOptions opts;
        opts.batch_size = batch_size;
        return adbc::AdbcEngine::read_adbc(uri, query, opts);
    }, py::arg("uri"), py::arg("query"), py::arg("batch_size") = 65536);

    m.def("adbc_write", [](const std::string& uri, const std::string& table_name,
                           const Table& table, const std::string& mode_str) {
        auto mode = adbc::string_to_ingest_mode(mode_str);
        return adbc::AdbcEngine::to_adbc(uri, table_name, table, mode);
    }, py::arg("uri"), py::arg("table_name"), py::arg("table"), py::arg("mode") = "create");

    // High-Performance Data Reshaping & Pivoting Engine (openkl.reshape)
    m.def("melt", [](const Table& table, const std::vector<std::string>& id_vars,
                     const std::vector<std::string>& value_vars, const std::string& var_name,
                     const std::string& value_name) {
        return reshape::melt(table, id_vars, value_vars, var_name, value_name);
    }, py::arg("table"), py::arg("id_vars"), py::arg("value_vars") = std::vector<std::string>{},
       py::arg("var_name") = "variable", py::arg("value_name") = "value");

    m.def("pivot_table", [](const Table& table, const std::string& index_col,
                            const std::string& columns_col, const std::string& values_col,
                            const std::string& agg_str, double fill_value) {
        AggType agg = AggType::Mean;
        if (agg_str == "sum") agg = AggType::Sum;
        else if (agg_str == "count") agg = AggType::Count;
        else if (agg_str == "min") agg = AggType::Min;
        else if (agg_str == "max") agg = AggType::Max;
        return reshape::pivot_table(table, index_col, columns_col, values_col, agg, fill_value);
    }, py::arg("table"), py::arg("index_col"), py::arg("columns_col"), py::arg("values_col"),
       py::arg("agg") = "mean", py::arg("fill_value") = 0.0);

    m.def("crosstab", &reshape::crosstab,
          py::arg("table"), py::arg("index_col"), py::arg("columns_col"),
          py::arg("margins") = false, py::arg("margins_name") = "All");

    m.def("explode", [](const Table& table, const std::string& column_name, const std::string& sep) {
        char delimiter = sep.empty() ? ',' : sep[0];
        return reshape::explode(table, column_name, delimiter);
    }, py::arg("table"), py::arg("column_name"), py::arg("delimiter") = ",");

    // Native Nested & Semi-Structured Columnar Engine (openkl.nested)
    py::class_<nested::ListColumn, std::shared_ptr<nested::ListColumn>>(m, "ListColumn")
        .def(py::init<const std::string&, std::vector<uint32_t>, std::shared_ptr<Column>>(),
             py::arg("name"), py::arg("offsets"), py::arg("values"))
        .def_property("name", &nested::ListColumn::name, &nested::ListColumn::set_name)
        .def_property_readonly("size", &nested::ListColumn::size)
        .def_property_readonly("offsets", &nested::ListColumn::offsets)
        .def_property_readonly("values", &nested::ListColumn::values)
        .def_static("from_int64s", &nested::ListColumn::from_int64s, py::arg("name"), py::arg("data"))
        .def_static("from_doubles", &nested::ListColumn::from_doubles, py::arg("name"), py::arg("data"))
        .def_static("from_strings", &nested::ListColumn::from_strings, py::arg("name"), py::arg("data"))
        .def("lengths", &nested::ListColumn::lengths)
        .def("get", &nested::ListColumn::get, py::arg("index"))
        .def("contains_int", &nested::ListColumn::contains_int, py::arg("target"))
        .def("contains_double", &nested::ListColumn::contains_double, py::arg("target"))
        .def("contains_string", &nested::ListColumn::contains_string, py::arg("target"))
        .def("slice", &nested::ListColumn::slice, py::arg("offset"), py::arg("length"))
        .def("sum", &nested::ListColumn::sum)
        .def("mean", &nested::ListColumn::mean)
        .def("min", &nested::ListColumn::min)
        .def("max", &nested::ListColumn::max)
        .def("get_as_strings", &nested::ListColumn::get_as_strings, py::arg("row"))
        .def("__repr__", [](const nested::ListColumn& col) { return col.to_string(10); })
        .def("__len__", &nested::ListColumn::size);

    py::class_<nested::StructColumn, std::shared_ptr<nested::StructColumn>>(m, "StructColumn")
        .def(py::init<const std::string&, std::vector<std::shared_ptr<Column>>>(),
             py::arg("name"), py::arg("fields"))
        .def_property("name", &nested::StructColumn::name, &nested::StructColumn::set_name)
        .def_property_readonly("size", &nested::StructColumn::size)
        .def_property_readonly("num_fields", &nested::StructColumn::num_fields)
        .def_property_readonly("field_names", &nested::StructColumn::field_names)
        .def("field", py::overload_cast<const std::string&>(&nested::StructColumn::field, py::const_), py::arg("field_name"))
        .def("field_at", py::overload_cast<size_t>(&nested::StructColumn::field, py::const_), py::arg("idx"))
        .def("has_field", &nested::StructColumn::has_field, py::arg("field_name"))
        .def("unnest", &nested::StructColumn::unnest, py::arg("prefix") = "")
        .def("__repr__", [](const nested::StructColumn& col) { return col.to_string(10); })
        .def("__len__", &nested::StructColumn::size);

    m.def("parse_ndjson", &nested::NestedEngine::parse_ndjson, py::arg("json_text"));
    m.def("read_json_file", &nested::NestedEngine::read_json_file, py::arg("filepath"));
    m.def("unnest_struct", &nested::NestedEngine::unnest_struct,
          py::arg("table"), py::arg("struct_col"), py::arg("prefix") = "");

    // Polars-Parity Vectorized Expression Engine (openkl.expr)
    py::class_<expr::ExprNode, std::shared_ptr<expr::ExprNode>>(m, "ExprNode")
        .def_property_readonly("name", &expr::ExprNode::name)
        .def("alias", &expr::ExprNode::alias, py::arg("new_name"))
        .def("evaluate", &expr::ExprNode::evaluate, py::arg("table"))
        .def("__repr__", &expr::ExprNode::to_string);

    py::class_<BatchPipeline>(m, "_BatchPipeline")
        .def(py::init<size_t>())
        .def("filter", &BatchPipeline::filter)
        .def("project", &BatchPipeline::project)
        .def("limit", &BatchPipeline::limit)
        .def_property_readonly("done", &BatchPipeline::done)
        .def("run", &BatchPipeline::run)
        .def("next", &BatchPipeline::next);

    m.def("expr_col", &expr::col, py::arg("name"));
    m.def("expr_lit_double", py::overload_cast<double>(&expr::lit), py::arg("value"));
    m.def("expr_lit_int", py::overload_cast<int64_t>(&expr::lit), py::arg("value"));
    m.def("expr_lit_string", py::overload_cast<const std::string&>(&expr::lit), py::arg("value"));

    m.def("expr_binary_op", [](const std::string& op_str, std::shared_ptr<expr::ExprNode> left, std::shared_ptr<expr::ExprNode> right) {
        expr::BinaryOpType op = expr::BinaryOpType::Add;
        if (op_str == "+") op = expr::BinaryOpType::Add;
        else if (op_str == "-") op = expr::BinaryOpType::Sub;
        else if (op_str == "*") op = expr::BinaryOpType::Mul;
        else if (op_str == "/") op = expr::BinaryOpType::Div;
        else if (op_str == "%") op = expr::BinaryOpType::Mod;
        else if (op_str == "**") op = expr::BinaryOpType::Pow;
        else if (op_str == ">") op = expr::BinaryOpType::Gt;
        else if (op_str == ">=") op = expr::BinaryOpType::Ge;
        else if (op_str == "<") op = expr::BinaryOpType::Lt;
        else if (op_str == "<=") op = expr::BinaryOpType::Le;
        else if (op_str == "==") op = expr::BinaryOpType::Eq;
        else if (op_str == "!=") op = expr::BinaryOpType::Ne;
        else if (op_str == "&") op = expr::BinaryOpType::And;
        else if (op_str == "|") op = expr::BinaryOpType::Or;
        else if (op_str == "^") op = expr::BinaryOpType::Xor;
        return expr::binary_op(op, left, right);
    }, py::arg("op"), py::arg("left"), py::arg("right"));

    m.def("expr_unary_op", [](const std::string& op_str, std::shared_ptr<expr::ExprNode> operand) {
        expr::UnaryOpType op = expr::UnaryOpType::Neg;
        if (op_str == "neg" || op_str == "-") op = expr::UnaryOpType::Neg;
        else if (op_str == "not" || op_str == "!") op = expr::UnaryOpType::Not;
        else if (op_str == "abs") op = expr::UnaryOpType::Abs;
        else if (op_str == "sqrt") op = expr::UnaryOpType::Sqrt;
        else if (op_str == "exp") op = expr::UnaryOpType::Exp;
        else if (op_str == "log") op = expr::UnaryOpType::Log;
        return expr::unary_op(op, operand);
    }, py::arg("op"), py::arg("operand"));

    m.def("expr_when", &expr::when, py::arg("condition"), py::arg("then_val"), py::arg("otherwise_val"));
    m.def("expr_agg", [](const std::string& agg_str, std::shared_ptr<expr::ExprNode> operand) {
        expr::ExprAggType agg = expr::ExprAggType::Sum;
        if (agg_str == "sum") agg = expr::ExprAggType::Sum;
        else if (agg_str == "mean" || agg_str == "avg") agg = expr::ExprAggType::Mean;
        else if (agg_str == "min") agg = expr::ExprAggType::Min;
        else if (agg_str == "max") agg = expr::ExprAggType::Max;
        else if (agg_str == "count") agg = expr::ExprAggType::Count;
        else if (agg_str == "first") agg = expr::ExprAggType::First;
        else if (agg_str == "last") agg = expr::ExprAggType::Last;
        return expr::agg(agg, operand);
    }, py::arg("agg"), py::arg("operand"));

    m.def("expr_filter", &expr::filter, py::arg("operand"), py::arg("predicate"));
    m.def("expr_over", &expr::over, py::arg("operand"), py::arg("partition_cols"));

    m.def("table_select", &expr::select, py::arg("table"), py::arg("exprs"));
    m.def("table_with_columns", &expr::with_columns, py::arg("table"), py::arg("exprs"));
    m.def("table_group_by_agg", &expr::group_by_agg,
          py::arg("table"), py::arg("group_by_cols"), py::arg("agg_exprs"));

    // Advanced Time-Series Resampling, Imputation & Trend Analytics (openkl.resample)
    m.def("resample_ffill", &resample::ffill, py::arg("col"), py::arg("limit") = -1);
    m.def("resample_bfill", &resample::bfill, py::arg("col"), py::arg("limit") = -1);
    m.def("resample_interpolate", &resample::interpolate, py::arg("col"), py::arg("method") = "linear");

    m.def("rolling_time_mean", &resample::rolling_time_mean,
          py::arg("ts_col"), py::arg("val_col"), py::arg("window_ns"), py::arg("min_periods") = 1);
    m.def("rolling_time_sum", &resample::rolling_time_sum,
          py::arg("ts_col"), py::arg("val_col"), py::arg("window_ns"), py::arg("min_periods") = 1);
    m.def("rolling_time_min", &resample::rolling_time_min,
          py::arg("ts_col"), py::arg("val_col"), py::arg("window_ns"), py::arg("min_periods") = 1);
    m.def("rolling_time_max", &resample::rolling_time_max,
          py::arg("ts_col"), py::arg("val_col"), py::arg("window_ns"), py::arg("min_periods") = 1);
    m.def("rolling_time_std", &resample::rolling_time_std,
          py::arg("ts_col"), py::arg("val_col"), py::arg("window_ns"), py::arg("min_periods") = 1, py::arg("ddof") = 1);
    m.def("rolling_time_var", &resample::rolling_time_var,
          py::arg("ts_col"), py::arg("val_col"), py::arg("window_ns"), py::arg("min_periods") = 1, py::arg("ddof") = 1);
    m.def("rolling_time_count", &resample::rolling_time_count,
          py::arg("ts_col"), py::arg("val_col"), py::arg("window_ns"), py::arg("min_periods") = 1);

    m.def("resample_ohlc", &resample::resample_ohlc,
          py::arg("ts_col"), py::arg("val_col"), py::arg("rule_ns"),
          py::arg("closed") = "left", py::arg("label") = "left");
    m.def("resample_table", &resample::resample_table,
          py::arg("table"), py::arg("ts_col_name"), py::arg("rule_ns"), py::arg("aggs"),
          py::arg("closed") = "left", py::arg("label") = "left");

    // Concurrent Multi-File Parquet Scanner & Hive Directory Pruning (openkl.scan)
    py::class_<scan::HivePartition>(m, "HivePartition")
        .def_readonly("key", &scan::HivePartition::key)
        .def_readonly("value", &scan::HivePartition::value)
        .def("__repr__", [](const scan::HivePartition& p) {
            return "<HivePartition " + p.key + "=" + p.value + ">";
        });

    py::class_<scan::PartitionedFile>(m, "PartitionedFile")
        .def(py::init<>())
        .def_readwrite("path", &scan::PartitionedFile::path)
        .def_readwrite("file_size", &scan::PartitionedFile::file_size)
        .def_readwrite("num_rows", &scan::PartitionedFile::num_rows)
        .def_readwrite("partitions", &scan::PartitionedFile::partitions)
        .def("get_partition_val", &scan::PartitionedFile::get_partition_val, py::arg("key"))
        .def("has_partition", &scan::PartitionedFile::has_partition, py::arg("key"))
        .def("__repr__", [](const scan::PartitionedFile& f) {
            return "<PartitionedFile " + f.path + " rows=" + std::to_string(f.num_rows) + ">";
        });

    py::class_<scan::RowGroupStats>(m, "RowGroupStats")
        .def(py::init<>())
        .def_readwrite("index", &scan::RowGroupStats::index)
        .def_readwrite("num_rows", &scan::RowGroupStats::num_rows)
        .def_readwrite("min_double", &scan::RowGroupStats::min_double)
        .def_readwrite("max_double", &scan::RowGroupStats::max_double)
        .def_readwrite("min_str", &scan::RowGroupStats::min_str)
        .def_readwrite("max_str", &scan::RowGroupStats::max_str)
        .def("can_match", &scan::RowGroupStats::can_match, py::arg("col"), py::arg("op"), py::arg("val"))
        .def("can_match_str", &scan::RowGroupStats::can_match_str, py::arg("col"), py::arg("op"), py::arg("val"));

    py::class_<scan::MultiFileScanSession, std::shared_ptr<scan::MultiFileScanSession>>(m, "MultiFileScanSession")
        .def(py::init<>())
        .def("add_file", &scan::MultiFileScanSession::add_file,
             py::arg("path"), py::arg("file_size") = 0, py::arg("num_rows") = 0)
        .def("set_projection", &scan::MultiFileScanSession::set_projection, py::arg("columns"))
        .def("add_partition_filter", &scan::MultiFileScanSession::add_partition_filter,
             py::arg("key"), py::arg("op"), py::arg("value"))
        .def("all_files", &scan::MultiFileScanSession::all_files)
        .def("get_active_files", &scan::MultiFileScanSession::get_active_files)
        .def("projection", &scan::MultiFileScanSession::projection)
        .def("assemble_tables", &scan::MultiFileScanSession::assemble_tables,
             py::arg("tables"), py::arg("source_files"));

    m.def("parse_hive_partitions", &scan::parse_hive_partitions, py::arg("path"));
    m.def("prune_hive_files", &scan::prune_hive_files,
          py::arg("files"), py::arg("key"), py::arg("op"), py::arg("value"));
    m.def("prune_row_groups", &scan::prune_row_groups,
          py::arg("row_groups"), py::arg("col"), py::arg("op"), py::arg("val"));

    // Categorical Engine
    m.def("make_categorical", &categorical::make_categorical,
          py::arg("strings"), py::arg("fixed_categories") = std::vector<std::string>{},
          py::arg("ordered") = false, py::arg("device") = DeviceType::CPU, py::arg("name") = "");
    m.def("cat_get_codes", &categorical::get_codes, py::arg("cat_col"));
    m.def("cat_reorder_categories", &categorical::reorder_categories,
          py::arg("cat_col"), py::arg("new_categories"), py::arg("ordered") = false);
    m.def("cat_add_categories", &categorical::add_categories,
          py::arg("cat_col"), py::arg("extra_categories"));
    m.def("cat_remove_categories", &categorical::remove_categories,
          py::arg("cat_col"), py::arg("to_remove"));
    m.def("cat_set_categories", &categorical::set_categories,
          py::arg("cat_col"), py::arg("new_categories"), py::arg("ordered") = false);
    m.def("cat_fast_groupby_sum", &categorical::fast_categorical_groupby_sum,
          py::arg("cat_col"), py::arg("val_col"));
    m.def("cat_fast_groupby_count", &categorical::fast_categorical_groupby_count,
          py::arg("cat_col"));

    // Advanced Join & As-Of Engine
    m.def("join_asof", &join::join_asof,
          py::arg("left"), py::arg("right"), py::arg("on_col"),
          py::arg("by_cols") = std::vector<std::string>{},
          py::arg("direction") = "backward",
          py::arg("tolerance") = -1.0,
          py::arg("allow_exact_matches") = true,
          py::arg("suffix_left") = "_x",
          py::arg("suffix_right") = "_y");
    m.def("cross_join", &join::cross_join,
          py::arg("left"), py::arg("right"),
          py::arg("suffix_left") = "_x", py::arg("suffix_right") = "_y");
    m.def("semi_join", &join::semi_join,
          py::arg("left"), py::arg("right"),
          py::arg("left_on"), py::arg("right_on"));
    m.def("anti_join", &join::anti_join,
          py::arg("left"), py::arg("right"),
          py::arg("left_on"), py::arg("right_on"));
    m.def("merge_sorted", &join::merge_sorted,
          py::arg("left"), py::arg("right"),
          py::arg("left_on"), py::arg("right_on"),
          py::arg("type") = JoinType::Inner,
          py::arg("suffix_left") = "_x", py::arg("suffix_right") = "_y");

    // Multi-Format Serialization & Zero-Copy Interop Engine
    m.def("serialize_table_ipc", [](const Table& table) {
        auto bytes = interop::serialize_table_ipc(table);
        return py::bytes(reinterpret_cast<const char*>(bytes.data()), bytes.size());
    }, py::arg("table"));

    m.def("deserialize_table_ipc", [](py::bytes data, DeviceType device) {
        std::string s = data;
        return interop::deserialize_table_ipc(reinterpret_cast<const uint8_t*>(s.data()), s.size(), device);
    }, py::arg("data"), py::arg("device") = DeviceType::CPU);

    m.def("write_table_ipc_file", &interop::write_table_ipc_file,
          py::arg("table"), py::arg("filepath"));

    m.def("read_table_ipc_file", &interop::read_table_ipc_file,
          py::arg("filepath"), py::arg("device") = DeviceType::CPU);

    m.def("export_table_buffers", [](const Table& table) {
        auto descs = interop::export_table_buffers(table);
        py::list result;
        for (const auto& d : descs) {
            py::dict item;
            item["column_name"] = d.column_name;
            item["type"] = d.type;
            item["num_elements"] = d.num_elements;
            item["element_size_bytes"] = d.element_size_bytes;
            item["total_bytes"] = d.total_bytes;
            item["data_ptr"] = reinterpret_cast<uintptr_t>(d.data_ptr);
            result.append(item);
        }
        return result;
    }, py::arg("table"));

    // Vectorized Missing Data Imputation, Null Propagation & Masking Engine
    m.def("is_null", py::overload_cast<const Column&>(&nulls::is_null), py::arg("col"));
    m.def("is_null_at", py::overload_cast<const Column&, size_t>(&nulls::is_null), py::arg("col"), py::arg("index"));
    m.def("is_not_null", &nulls::is_not_null, py::arg("col"));
    m.def("null_count", &nulls::null_count, py::arg("col"));
    m.def("fill_null_scalar", &nulls::fill_null_scalar, py::arg("col"), py::arg("value"));
    m.def("fill_null_string", &nulls::fill_null_string, py::arg("col"), py::arg("value"));
    m.def("fill_null_strategy", &nulls::fill_null_strategy, py::arg("col"), py::arg("strategy"));
    m.def("drop_nulls_column", py::overload_cast<const Column&>(&nulls::drop_nulls), py::arg("col"));
    m.def("drop_nulls_table", py::overload_cast<const Table&, const std::vector<std::string>&>(&nulls::drop_nulls),
          py::arg("tbl"), py::arg("subset") = std::vector<std::string>());
    m.def("set_null_mask", &nulls::set_null_mask, py::arg("col"), py::arg("mask"));

    // Out-of-Core Spillable GroupBy & Hybrid Radix/Hash Aggregator
    m.def("spillable_groupby_agg", [](const Table& table,
                                      const std::vector<std::string>& group_keys,
                                      const std::vector<std::tuple<std::string, std::string, std::string>>& aggs,
                                      size_t max_in_memory_keys,
                                      size_t num_radix_bits,
                                      const std::string& spill_dir,
                                      bool cleanup_temp) {
        std::vector<groupby_spill::AggregationSpec> specs;
        specs.reserve(aggs.size());
        for (const auto& a : aggs) {
            specs.push_back({std::get<0>(a), std::get<1>(a), std::get<2>(a)});
        }
        groupby_spill::SpillableGroupByOptions opt;
        opt.max_in_memory_keys = max_in_memory_keys;
        opt.num_radix_bits = num_radix_bits;
        opt.spill_dir = spill_dir;
        opt.cleanup_temp = cleanup_temp;
        return groupby_spill::SpillableGroupByEngine::aggregate(table, group_keys, specs, opt);
    }, py::arg("table"), py::arg("group_keys"), py::arg("aggs"),
       py::arg("max_in_memory_keys") = 10000,
       py::arg("num_radix_bits") = 8,
       py::arg("spill_dir") = "",
       py::arg("cleanup_temp") = true);

    // Hierarchical Indexing & Multi-Level Slicing Engine
    py::class_<multiindex::MultiIndex, std::shared_ptr<multiindex::MultiIndex>>(m, "NativeMultiIndex")
        .def(py::init<>())
        .def("length", &multiindex::MultiIndex::length)
        .def("nlevels", &multiindex::MultiIndex::nlevels)
        .def("names", &multiindex::MultiIndex::names)
        .def("get_tuple", &multiindex::MultiIndex::get_tuple, py::arg("row_idx"))
        .def("get_value", &multiindex::MultiIndex::get_value, py::arg("row_idx"), py::arg("level_idx"))
        .def("get_level", &multiindex::MultiIndex::get_level, py::arg("level_idx"))
        .def("find_matches", &multiindex::MultiIndex::find_matches, py::arg("key"), py::arg("level_idx"))
        .def("slice", &multiindex::MultiIndex::slice, py::arg("indices"))
        .def("drop_level", &multiindex::MultiIndex::drop_level, py::arg("level_idx"))
        .def_static("from_tuples", &multiindex::MultiIndex::from_tuples, py::arg("tuples"), py::arg("names") = std::vector<std::string>())
        .def_static("from_arrays", &multiindex::MultiIndex::from_arrays, py::arg("arrays"), py::arg("names") = std::vector<std::string>());

    m.def("multiindex_xs", [](const Table& table, const multiindex::MultiIndex& index, const std::string& key, size_t level_idx) {
        auto res = multiindex::xs(table, index, key, level_idx);
        return py::make_tuple(res.table, res.index);
    }, py::arg("table"), py::arg("index"), py::arg("key"), py::arg("level_idx") = 0);

    m.def("multiindex_unstack", [](const Table& table, const multiindex::MultiIndex& index, size_t level_idx) {
        auto res = multiindex::unstack(table, index, level_idx);
        return py::make_tuple(res.table, res.index);
    }, py::arg("table"), py::arg("index"), py::arg("level_idx") = 1);

    m.def("multiindex_stack", [](const Table& table, const multiindex::MultiIndex& index, const std::vector<std::string>& columns_to_stack) {
        auto res = multiindex::stack(table, index, columns_to_stack);
        return py::make_tuple(res.table, res.index);
    }, py::arg("table"), py::arg("index"), py::arg("columns_to_stack"));

    // Zero-Copy Arrow C Data Interface & PyCapsule Bridge
    m.def("export_column_to_c_capsule", [](const Column& col) {
        auto* schema = new c_data::ArrowSchema();
        std::memset(schema, 0, sizeof(c_data::ArrowSchema));
        auto* array = new c_data::ArrowArray();
        std::memset(array, 0, sizeof(c_data::ArrowArray));

        c_data::export_column_to_c(col, schema, array);

        py::capsule s_cap(schema, "arrow_schema", [](PyObject* cap) {
            const char* name = PyCapsule_GetName(cap);
            void* ptr = PyCapsule_GetPointer(cap, name);
            PyErr_Clear();
            if (ptr) {
                auto* s = static_cast<c_data::ArrowSchema*>(ptr);
                if (s->release) s->release(s);
                delete s;
            }
        });

        py::capsule a_cap(array, "arrow_array", [](PyObject* cap) {
            const char* name = PyCapsule_GetName(cap);
            void* ptr = PyCapsule_GetPointer(cap, name);
            PyErr_Clear();
            if (ptr) {
                auto* a = static_cast<c_data::ArrowArray*>(ptr);
                if (a->release) a->release(a);
                delete a;
            }
        });

        return py::make_tuple(s_cap, a_cap);
    }, py::arg("col"));

    m.def("import_column_from_c_capsule", [](py::capsule schema_cap, py::capsule array_cap, DeviceType device) {
        const char* s_name = PyCapsule_GetName(schema_cap.ptr());
        const char* a_name = PyCapsule_GetName(array_cap.ptr());
        void* s_ptr = PyCapsule_GetPointer(schema_cap.ptr(), s_name);
        void* a_ptr = PyCapsule_GetPointer(array_cap.ptr(), a_name);
        if (!s_ptr || !a_ptr) {
            throw std::runtime_error("Invalid Arrow C Data capsules for column import");
        }
        auto* schema = static_cast<c_data::ArrowSchema*>(s_ptr);
        auto* array = static_cast<c_data::ArrowArray*>(a_ptr);

        auto col = c_data::import_column_from_c(schema, array, device);
        return col;
    }, py::arg("schema_capsule"), py::arg("array_capsule"), py::arg("device") = DeviceType::CPU);

    m.def("export_table_to_c_array_capsule", [](const Table& tbl) {
        auto* schema = new c_data::ArrowSchema();
        std::memset(schema, 0, sizeof(c_data::ArrowSchema));
        auto* array = new c_data::ArrowArray();
        std::memset(array, 0, sizeof(c_data::ArrowArray));

        c_data::export_table_to_c_array(tbl, schema, array);

        py::capsule s_cap(schema, "arrow_schema", [](PyObject* cap) {
            const char* name = PyCapsule_GetName(cap);
            void* ptr = PyCapsule_GetPointer(cap, name);
            PyErr_Clear();
            if (ptr) {
                auto* s = static_cast<c_data::ArrowSchema*>(ptr);
                if (s->release) s->release(s);
                delete s;
            }
        });

        py::capsule a_cap(array, "arrow_array", [](PyObject* cap) {
            const char* name = PyCapsule_GetName(cap);
            void* ptr = PyCapsule_GetPointer(cap, name);
            PyErr_Clear();
            if (ptr) {
                auto* a = static_cast<c_data::ArrowArray*>(ptr);
                if (a->release) a->release(a);
                delete a;
            }
        });

        return py::make_tuple(s_cap, a_cap);
    }, py::arg("table"));

    m.def("import_table_from_c_array_capsule", [](py::capsule schema_cap, py::capsule array_cap, DeviceType device) {
        const char* s_name = PyCapsule_GetName(schema_cap.ptr());
        const char* a_name = PyCapsule_GetName(array_cap.ptr());
        void* s_ptr = PyCapsule_GetPointer(schema_cap.ptr(), s_name);
        void* a_ptr = PyCapsule_GetPointer(array_cap.ptr(), a_name);
        if (!s_ptr || !a_ptr) {
            throw std::runtime_error("Invalid Arrow C Data capsules for table import");
        }
        auto* schema = static_cast<c_data::ArrowSchema*>(s_ptr);
        auto* array = static_cast<c_data::ArrowArray*>(a_ptr);

        auto tbl = c_data::import_table_from_c_array(schema, array, device);
        return tbl;
    }, py::arg("schema_capsule"), py::arg("array_capsule"), py::arg("device") = DeviceType::CPU);

    m.def("export_table_to_c_stream_capsule", [](const Table& tbl) {
        auto* stream = new c_data::ArrowArrayStream();
        std::memset(stream, 0, sizeof(c_data::ArrowArrayStream));

        c_data::export_table_to_c_stream(tbl, stream);

        return py::capsule(stream, "arrow_array_stream", [](PyObject* cap) {
            const char* name = PyCapsule_GetName(cap);
            void* ptr = PyCapsule_GetPointer(cap, name);
            PyErr_Clear();
            if (ptr) {
                auto* st = static_cast<c_data::ArrowArrayStream*>(ptr);
                if (st->release) st->release(st);
                delete st;
            }
        });
    }, py::arg("table"));

    m.def("import_table_from_c_stream_capsule", [](py::capsule stream_cap, DeviceType device) {
        const char* st_name = PyCapsule_GetName(stream_cap.ptr());
        void* st_ptr = PyCapsule_GetPointer(stream_cap.ptr(), st_name);
        if (!st_ptr) {
            throw std::runtime_error("Invalid ArrowArrayStream capsule for stream import");
        }
        auto* stream = static_cast<c_data::ArrowArrayStream*>(st_ptr);

        auto tbl = c_data::import_table_from_c_stream(stream, device);
        return tbl;
    }, py::arg("stream_capsule"), py::arg("device") = DeviceType::CPU);

    m.def("is_arrow_schema_struct", [](py::capsule schema_cap) {
        const char* s_name = PyCapsule_GetName(schema_cap.ptr());
        void* s_ptr = PyCapsule_GetPointer(schema_cap.ptr(), s_name);
        if (!s_ptr) return false;
        auto* schema = static_cast<c_data::ArrowSchema*>(s_ptr);
        return schema->format && std::strncmp(schema->format, "+s", 2) == 0;
    }, py::arg("schema_capsule"));

    // Vectorized Fixed-Point Decimal & Currency Analytics Engine
    py::enum_<decimal::RoundingMode>(m, "RoundingMode")
        .value("HalfEven", decimal::RoundingMode::HalfEven)
        .value("HalfUp", decimal::RoundingMode::HalfUp)
        .value("Down", decimal::RoundingMode::Down)
        .value("Up", decimal::RoundingMode::Up)
        .value("Floor", decimal::RoundingMode::Floor)
        .value("Ceil", decimal::RoundingMode::Ceil)
        .export_values();

    py::class_<decimal::Decimal128>(m, "NativeDecimal128")
        .def(py::init<>())
        .def(py::init([](int64_t val, int32_t precision, int32_t scale) {
            return decimal::Decimal128::from_int64(val, precision, scale);
        }), py::arg("val"), py::arg("precision") = 38, py::arg("scale") = 0)
        .def(py::init([](double val, int32_t precision, int32_t scale) {
            return decimal::Decimal128::from_double(val, scale, precision);
        }), py::arg("val"), py::arg("precision") = 38, py::arg("scale") = 2)
        .def_property_readonly("precision", [](const decimal::Decimal128& d) { return d.precision; })
        .def_property_readonly("scale", [](const decimal::Decimal128& d) { return d.scale; })
        .def("to_string", &decimal::Decimal128::to_string)
        .def("to_double", &decimal::Decimal128::to_double)
        .def("format_currency", &decimal::Decimal128::format_currency,
             py::arg("symbol") = "$", py::arg("decimals") = 2, py::arg("grouping") = true)
        .def("rescale", &decimal::Decimal128::rescale, py::arg("new_scale"), py::arg("mode") = decimal::RoundingMode::HalfEven)
        .def("round", &decimal::Decimal128::round, py::arg("decimals"), py::arg("mode") = decimal::RoundingMode::HalfEven)
        .def_static("from_string", &decimal::Decimal128::from_string,
                    py::arg("str"), py::arg("target_scale") = -1, py::arg("precision") = 38)
        .def_static("from_double", &decimal::Decimal128::from_double,
                    py::arg("val"), py::arg("target_scale") = 2, py::arg("precision") = 38)
        .def(py::self + py::self)
        .def(py::self - py::self)
        .def(py::self * py::self)
        .def(py::self / py::self)
        .def(py::self == py::self)
        .def(py::self != py::self)
        .def(py::self < py::self)
        .def(py::self <= py::self)
        .def(py::self > py::self)
        .def(py::self >= py::self)
        .def("__str__", &decimal::Decimal128::to_string)
        .def("__repr__", [](const decimal::Decimal128& d) {
            return "Decimal128('" + d.to_string() + "')";
        })
        .def("__float__", &decimal::Decimal128::to_double);

    m.def("decimal_from_strings", &decimal::from_strings,
          py::arg("strings"), py::arg("precision") = 38, py::arg("scale") = 2,
          py::arg("device") = DeviceType::CPU, py::arg("name") = "");
    m.def("decimal_from_doubles", &decimal::from_doubles,
          py::arg("values"), py::arg("precision") = 38, py::arg("scale") = 2,
          py::arg("device") = DeviceType::CPU, py::arg("name") = "");
    m.def("decimal_from_int64", &decimal::from_int64, py::arg("col"), py::arg("scale") = 0);
    m.def("decimal_from_float64", &decimal::from_float64, py::arg("col"), py::arg("precision") = 38, py::arg("scale") = 2);
    m.def("decimal_to_float64", &decimal::to_float64, py::arg("col"));
    m.def("decimal_to_strings", &decimal::to_strings, py::arg("col"));
    m.def("decimal_format_currency", &decimal::format_currency,
          py::arg("col"), py::arg("symbol") = "$", py::arg("decimals") = 2, py::arg("grouping") = true);

    m.def("decimal_add", &decimal::add, py::arg("a"), py::arg("b"));
    m.def("decimal_subtract", &decimal::subtract, py::arg("a"), py::arg("b"));
    m.def("decimal_multiply", &decimal::multiply, py::arg("a"), py::arg("b"),
          py::arg("target_scale") = -1, py::arg("mode") = decimal::RoundingMode::HalfEven);
    m.def("decimal_divide", &decimal::divide, py::arg("a"), py::arg("b"),
          py::arg("target_scale") = -1, py::arg("mode") = decimal::RoundingMode::HalfEven);

    m.def("decimal_add_scalar", &decimal::add_scalar, py::arg("a"), py::arg("scalar"));
    m.def("decimal_subtract_scalar", &decimal::subtract_scalar, py::arg("a"), py::arg("scalar"));
    m.def("decimal_multiply_scalar", &decimal::multiply_scalar, py::arg("a"), py::arg("scalar"),
          py::arg("target_scale") = -1, py::arg("mode") = decimal::RoundingMode::HalfEven);
    m.def("decimal_divide_scalar", &decimal::divide_scalar, py::arg("a"), py::arg("scalar"),
          py::arg("target_scale") = -1, py::arg("mode") = decimal::RoundingMode::HalfEven);

    m.def("decimal_round", &decimal::round, py::arg("col"), py::arg("decimals"),
          py::arg("mode") = decimal::RoundingMode::HalfEven);
    m.def("decimal_rescale", &decimal::rescale, py::arg("col"), py::arg("new_scale"),
          py::arg("mode") = decimal::RoundingMode::HalfEven);

    m.def("decimal_equal", &decimal::equal, py::arg("a"), py::arg("b"));
    m.def("decimal_not_equal", &decimal::not_equal, py::arg("a"), py::arg("b"));
    m.def("decimal_less_than", &decimal::less_than, py::arg("a"), py::arg("b"));
    m.def("decimal_less_equal", &decimal::less_equal, py::arg("a"), py::arg("b"));
    m.def("decimal_greater_than", &decimal::greater_than, py::arg("a"), py::arg("b"));
    m.def("decimal_greater_equal", &decimal::greater_equal, py::arg("a"), py::arg("b"));

    m.def("decimal_sum", &decimal::sum, py::arg("col"));
    m.def("decimal_mean", &decimal::mean, py::arg("col"), py::arg("target_scale") = -1);
    m.def("decimal_min", &decimal::min, py::arg("col"));
    m.def("decimal_max", &decimal::max, py::arg("col"));

    // =========================================================================
    // Module 1: Hardware-Accelerated NDArray
    // =========================================================================
    auto parse_ndarray_dtype = [](const std::string& str) -> DataType {
        if (str == "float64" || str == "f8" || str == "double") return DataType::Float64;
        if (str == "float32" || str == "f4" || str == "float")  return DataType::Float32;
        if (str == "float16" || str == "f2" || str == "half")   return DataType::Float16;
        if (str == "bfloat16" || str == "bf16" || str == "b2")  return DataType::BFloat16;
        if (str == "fp8_e4m3" || str == "fp8_e4m3fn" || str == "e4m3") return DataType::FP8_E4M3;
        if (str == "fp8_e5m2" || str == "e5m2") return DataType::FP8_E5M2;
        if (str == "int4"    || str == "qint4")                 return DataType::Int4;
        if (str == "int64"   || str == "i8" || str == "long")   return DataType::Int64;
        if (str == "int32"   || str == "i4" || str == "int")    return DataType::Int32;
        if (str == "int16"   || str == "i2" || str == "short")  return DataType::Int16;
        if (str == "int8"    || str == "i1")                    return DataType::Int8;
        if (str == "uint64"  || str == "u8")                    return DataType::UInt64;
        if (str == "uint32"  || str == "u4")                    return DataType::UInt32;
        if (str == "uint16"  || str == "u2")                    return DataType::UInt16;
        if (str == "uint8"   || str == "u1")                    return DataType::UInt8;
        if (str == "bool"    || str == "b1" || str == "?")      return DataType::Bool;
        return DataType::Float64;
    };

    auto parse_ndarray_device = [](const std::string& str) -> DeviceType {
        std::string s = str;
        for (auto& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        if (s == "metal") return DeviceType::Metal;
        if (s == "cuda")  return DeviceType::CUDA;
        if (s == "hip" || s == "rocm") return DeviceType::HIP;
        if (s == "gpu") {
            if (Engine::is_metal_available()) return DeviceType::Metal;
            if (Engine::is_cuda_available()) return DeviceType::CUDA;
            if (Engine::is_hip_available()) return DeviceType::HIP;
            return DeviceType::CPU;
        }
        if (s == "auto") return DeviceType::Auto;
        return DeviceType::CPU;
    };

    py::class_<NDArray, std::shared_ptr<NDArray>>(m, "_NDArray", py::buffer_protocol())
        .def_buffer([](NDArray& arr) -> py::buffer_info {
            std::vector<ssize_t> py_shape(arr.shape().begin(), arr.shape().end());
            std::vector<ssize_t> py_strides(arr.strides().begin(), arr.strides().end());
            return py::buffer_info(
                arr.raw_data(),
                static_cast<ssize_t>(arr.itemsize()),
                arr.format_descriptor(),
                static_cast<ssize_t>(arr.ndim()),
                py_shape,
                py_strides
            );
        })
        .def_property_readonly("shape", [](const NDArray& arr) {
            return py::cast(arr.shape());
        })
        .def_property_readonly("strides", [](const NDArray& arr) {
            return py::cast(arr.strides());
        })
        .def_property_readonly("ndim", &NDArray::ndim)
        .def_property_readonly("size", &NDArray::size)
        .def_property_readonly("itemsize", &NDArray::itemsize)
        .def_property_readonly("nbytes", &NDArray::nbytes)
        .def_property_readonly("offset_bytes", &NDArray::offset_bytes)
        .def_property_readonly("dtype_name", [](const NDArray& arr) {
            return data_type_name(arr.dtype());
        })
        .def_property_readonly("device_name", [](const NDArray& arr) {
            return device_type_name(arr.device());
        })
        .def_property_readonly("is_c_contiguous", &NDArray::is_c_contiguous)
        .def_property_readonly("is_f_contiguous", &NDArray::is_f_contiguous)
        .def("is_aligned", &NDArray::is_aligned, py::arg("alignment") = 64)
        .def_property_readonly("data_ptr", [](const NDArray& arr) {
            return reinterpret_cast<uintptr_t>(arr.raw_data());
        })
        .def_property_readonly("format_descriptor", &NDArray::format_descriptor)
        .def_property_readonly("typestr", &NDArray::typestr)
        .def_property_readonly("has_base", [](const NDArray& arr) {
            return arr.base() != nullptr;
        })
        .def_property_readonly("__array_interface__", [](const NDArray& arr) {
            py::dict d;
            py::tuple py_shape(arr.ndim());
            py::tuple py_strides(arr.ndim());
            for (size_t i = 0; i < arr.ndim(); ++i) {
                py_shape[i] = py::cast(arr.shape()[i]);
                py_strides[i] = py::cast(arr.strides()[i]);
            }
            d["shape"] = py_shape;
            d["typestr"] = arr.typestr();
            d["data"] = py::make_tuple(reinterpret_cast<uintptr_t>(arr.raw_data()), false);
            d["strides"] = py_strides;
            d["version"] = 3;
            return d;
        })
        .def("__dlpack__", [](std::shared_ptr<NDArray> self, py::object stream, py::object max_version, py::object dl_device, py::object copy) {
            (void)stream; (void)max_version; (void)dl_device;
            if (!copy.is_none() && copy.cast<bool>()) {
                self = self->ascontiguousarray();
            }
            DLManagedTensor* dlmt = dlpack::export_ndarray_to_dlpack(self);
            PyObject* cap = PyCapsule_New(dlmt, "dltensor", [](PyObject* capsule) {
                const char* name = PyCapsule_GetName(capsule);
                if (name && std::string(name) == "used_dltensor") {
                    return;
                }
                void* ptr = PyCapsule_GetPointer(capsule, "dltensor");
                if (ptr) {
                    DLManagedTensor* self_dlmt = static_cast<DLManagedTensor*>(ptr);
                    if (self_dlmt->deleter) {
                        self_dlmt->deleter(self_dlmt);
                    }
                } else {
                    PyErr_Clear();
                }
            });
            if (!cap) {
                throw py::error_already_set();
            }
            return py::reinterpret_steal<py::object>(cap);
        }, py::arg("stream") = py::none(), py::arg("max_version") = py::none(), py::arg("dl_device") = py::none(), py::arg("copy") = py::none())
        .def("__dlpack_device__", [](const std::shared_ptr<NDArray>& self) {
            auto dev = dlpack::get_dlpack_device(self);
            return py::make_tuple(dev.first, dev.second);
        })
        .def_static("from_dlpack", [](py::object obj) -> std::shared_ptr<NDArray> {
            py::object cap;
            if (py::hasattr(obj, "__dlpack__")) {
                cap = obj.attr("__dlpack__")();
            } else {
                cap = obj;
            }
            PyObject* cap_ptr = cap.ptr();
            if (!PyCapsule_CheckExact(cap_ptr)) {
                throw std::invalid_argument("Expected a PyCapsule or an object with __dlpack__()");
            }
            const char* name = PyCapsule_GetName(cap_ptr);
            if (!name || std::string(name) != "dltensor") {
                throw std::invalid_argument("Invalid capsule name for DLPack tensor");
            }
            void* ptr = PyCapsule_GetPointer(cap_ptr, "dltensor");
            if (!ptr) {
                throw std::invalid_argument("Null DLPack pointer in capsule");
            }
            DLManagedTensor* dlmt = static_cast<DLManagedTensor*>(ptr);
            PyCapsule_SetName(cap_ptr, "used_dltensor");
            return dlpack::import_ndarray_from_dlpack(dlmt);
        }, py::arg("obj"))
        .def("reshape", &NDArray::reshape, py::arg("new_shape"))
        .def("transpose", &NDArray::transpose, py::arg("axes") = std::vector<int64_t>{})
        .def("ascontiguousarray", &NDArray::ascontiguousarray)
        .def("_slice", [](const NDArray& arr, py::object key) {
            std::vector<Slice> slices;
            std::vector<py::object> items;
            if (py::isinstance<py::tuple>(key)) {
                auto tup = key.cast<py::tuple>();
                for (size_t i = 0; i < tup.size(); ++i) items.push_back(tup[i]);
            } else {
                items.push_back(key);
            }
            for (size_t dim = 0; dim < items.size(); ++dim) {
                py::object item = items[dim];
                int64_t dim_size = (dim < arr.ndim()) ? arr.shape()[dim] : 1;
                if (py::isinstance<py::slice>(item)) {
                    py::slice s = item.cast<py::slice>();
                    Py_ssize_t start, stop, step, slicelength;
                    if (PySlice_GetIndicesEx(s.ptr(), dim_size, &start, &stop, &step, &slicelength) < 0) {
                        throw py::error_already_set();
                    }
                    Slice sl;
                    sl.start = static_cast<int64_t>(start);
                    sl.stop = static_cast<int64_t>(stop);
                    sl.step = static_cast<int64_t>(step);
                    sl.is_index = false;
                    slices.push_back(sl);
                } else if (py::isinstance<py::int_>(item)) {
                    int64_t idx = item.cast<int64_t>();
                    Slice sl;
                    sl.start = idx;
                    sl.is_index = true;
                    slices.push_back(sl);
                } else {
                    throw std::invalid_argument("Unsupported index/slice type in NDArray slice");
                }
            }
            return arr.slice(slices);
        })
        .def("to_device", [parse_ndarray_device](const NDArray& arr, const std::string& dev_str) {
            return arr.to_device(parse_ndarray_device(dev_str));
        }, py::arg("device"))
        .def("astype", [parse_ndarray_dtype](const NDArray& arr, const std::string& dtype_str, bool copy, const std::string& casting) {
            return arr.astype(parse_ndarray_dtype(dtype_str), copy, casting);
        }, py::arg("dtype"), py::arg("copy") = true, py::arg("casting") = "unsafe")
        .def("swapaxes", &NDArray::swapaxes, py::arg("axis1"), py::arg("axis2"))
        .def("asfortranarray", &NDArray::asfortranarray)
        .def("broadcast_to", &NDArray::broadcast_to, py::arg("target_shape"))
        .def("add", &NDArray::add, py::arg("other"))
        .def("subtract", &NDArray::subtract, py::arg("other"))
        .def("multiply", &NDArray::multiply, py::arg("other"))
        .def("divide", &NDArray::divide, py::arg("other"))
        .def("floor_divide", &NDArray::floor_divide, py::arg("other"))
        .def("remainder", &NDArray::remainder, py::arg("other"))
        .def("power", &NDArray::power, py::arg("other"))
        .def("negative", &NDArray::negative)
        .def("abs", &NDArray::abs)
        .def("add_scalar", &NDArray::add_scalar, py::arg("scalar"))
        .def("subtract_scalar", &NDArray::subtract_scalar, py::arg("scalar"))
        .def("rsubtract_scalar", &NDArray::rsubtract_scalar, py::arg("scalar"))
        .def("multiply_scalar", &NDArray::multiply_scalar, py::arg("scalar"))
        .def("divide_scalar", &NDArray::divide_scalar, py::arg("scalar"))
        .def("rdivide_scalar", &NDArray::rdivide_scalar, py::arg("scalar"))
        .def("power_scalar", &NDArray::power_scalar, py::arg("scalar"))
        .def("rpower_scalar", &NDArray::rpower_scalar, py::arg("scalar"))
        .def("__add__", [](const NDArray& a, const NDArray& b) { return a.add(b); })
        .def("__add__", [](const NDArray& a, double s) { return a.add_scalar(s); })
        .def("__radd__", [](const NDArray& a, double s) { return a.add_scalar(s); })
        .def("__sub__", [](const NDArray& a, const NDArray& b) { return a.subtract(b); })
        .def("__sub__", [](const NDArray& a, double s) { return a.subtract_scalar(s); })
        .def("__rsub__", [](const NDArray& a, double s) { return a.rsubtract_scalar(s); })
        .def("__mul__", [](const NDArray& a, const NDArray& b) { return a.multiply(b); })
        .def("__mul__", [](const NDArray& a, double s) { return a.multiply_scalar(s); })
        .def("__rmul__", [](const NDArray& a, double s) { return a.multiply_scalar(s); })
        .def("__truediv__", [](const NDArray& a, const NDArray& b) { return a.divide(b); })
        .def("__truediv__", [](const NDArray& a, double s) { return a.divide_scalar(s); })
        .def("__rtruediv__", [](const NDArray& a, double s) { return a.rdivide_scalar(s); })
        .def("__floordiv__", [](const NDArray& a, const NDArray& b) { return a.floor_divide(b); })
        .def("__mod__", [](const NDArray& a, const NDArray& b) { return a.remainder(b); })
        .def("__pow__", [](const NDArray& a, const NDArray& b) { return a.power(b); })
        .def("__pow__", [](const NDArray& a, double s) { return a.power_scalar(s); })
        .def("__rpow__", [](const NDArray& a, double s) { return a.rpower_scalar(s); })
        .def("__neg__", [](const NDArray& a) { return a.negative(); })
        .def("__abs__", [](const NDArray& a) { return a.abs(); })
        // Transcendental Math
        .def("sin", &NDArray::sin)
        .def("cos", &NDArray::cos)
        .def("tan", &NDArray::tan)
        .def("arcsin", &NDArray::arcsin)
        .def("arccos", &NDArray::arccos)
        .def("arctan", &NDArray::arctan)
        .def("exp", &NDArray::exp)
        .def("log", &NDArray::log)
        .def("log2", &NDArray::log2)
        .def("log10", &NDArray::log10)
        .def("sqrt", &NDArray::sqrt)
        .def("sinh", &NDArray::sinh)
        .def("cosh", &NDArray::cosh)
        .def("tanh", &NDArray::tanh)
        // Comparisons & Bitwise
        .def("equal", &NDArray::equal, py::arg("other"))
        .def("not_equal", &NDArray::not_equal, py::arg("other"))
        .def("less", &NDArray::less, py::arg("other"))
        .def("less_equal", &NDArray::less_equal, py::arg("other"))
        .def("greater", &NDArray::greater, py::arg("other"))
        .def("greater_equal", &NDArray::greater_equal, py::arg("other"))
        .def("__eq__", [](const NDArray& a, const NDArray& b) { return a.equal(b); })
        .def("__eq__", [](const NDArray& a, double s) { return a.equal_scalar(s); })
        .def("__ne__", [](const NDArray& a, const NDArray& b) { return a.not_equal(b); })
        .def("__ne__", [](const NDArray& a, double s) { return a.not_equal_scalar(s); })
        .def("__lt__", [](const NDArray& a, const NDArray& b) { return a.less(b); })
        .def("__lt__", [](const NDArray& a, double s) { return a.less_scalar(s); })
        .def("__le__", [](const NDArray& a, const NDArray& b) { return a.less_equal(b); })
        .def("__le__", [](const NDArray& a, double s) { return a.less_equal_scalar(s); })
        .def("__gt__", [](const NDArray& a, const NDArray& b) { return a.greater(b); })
        .def("__gt__", [](const NDArray& a, double s) { return a.greater_scalar(s); })
        .def("__ge__", [](const NDArray& a, const NDArray& b) { return a.greater_equal(b); })
        .def("__ge__", [](const NDArray& a, double s) { return a.greater_equal_scalar(s); })
        .def("bitwise_and", &NDArray::bitwise_and, py::arg("other"))
        .def("bitwise_or", &NDArray::bitwise_or, py::arg("other"))
        .def("bitwise_xor", &NDArray::bitwise_xor, py::arg("other"))
        .def("bitwise_not", &NDArray::bitwise_not)
        .def("left_shift", &NDArray::left_shift, py::arg("other"))
        .def("right_shift", &NDArray::right_shift, py::arg("other"))
        .def("__and__", [](const NDArray& a, const NDArray& b) { return a.bitwise_and(b); })
        .def("__or__", [](const NDArray& a, const NDArray& b) { return a.bitwise_or(b); })
        .def("__xor__", [](const NDArray& a, const NDArray& b) { return a.bitwise_xor(b); })
        .def("__invert__", [](const NDArray& a) { return a.bitwise_not(); })
        .def("__lshift__", [](const NDArray& a, const NDArray& b) { return a.left_shift(b); })
        .def("__rshift__", [](const NDArray& a, const NDArray& b) { return a.right_shift(b); })
        // Rounding & Clipping
        .def("floor", &NDArray::floor)
        .def("ceil", &NDArray::ceil)
        .def("trunc", &NDArray::trunc)
        .def("round", &NDArray::round)
        .def("clip", &NDArray::clip, py::arg("a_min"), py::arg("a_max"))
        .def("copysign", &NDArray::copysign, py::arg("other"))
        // In-Place Arithmetic
        .def("shares_memory_with", &NDArray::shares_memory_with, py::arg("other"))
        .def("add_inplace", &NDArray::add_inplace, py::arg("other"))
        .def("subtract_inplace", &NDArray::subtract_inplace, py::arg("other"))
        .def("multiply_inplace", &NDArray::multiply_inplace, py::arg("other"))
        .def("divide_inplace", &NDArray::divide_inplace, py::arg("other"))
        .def("__iadd__", [](NDArray& a, const NDArray& b) -> NDArray& { a.add_inplace(b); return a; })
        .def("__isub__", [](NDArray& a, const NDArray& b) -> NDArray& { a.subtract_inplace(b); return a; })
        .def("__imul__", [](NDArray& a, const NDArray& b) -> NDArray& { a.multiply_inplace(b); return a; })
        .def("__itruediv__", [](NDArray& a, const NDArray& b) -> NDArray& { a.divide_inplace(b); return a; })
        // Generalized Reductions
        .def("sum", &NDArray::sum, py::arg("axes") = std::vector<int64_t>{}, py::arg("keepdims") = false)
        .def("prod", &NDArray::prod, py::arg("axes") = std::vector<int64_t>{}, py::arg("keepdims") = false)
        .def("min", &NDArray::min, py::arg("axes") = std::vector<int64_t>{}, py::arg("keepdims") = false)
        .def("max", &NDArray::max, py::arg("axes") = std::vector<int64_t>{}, py::arg("keepdims") = false)
        .def("mean", &NDArray::mean, py::arg("axes") = std::vector<int64_t>{}, py::arg("keepdims") = false)
        .def("cumsum", &NDArray::cumsum, py::arg("axis") = -1)
        // Matrix Multiplication & Contractions
        .def("matmul", &NDArray::matmul, py::arg("other"))
        .def("dot", &NDArray::dot, py::arg("other"))
        .def("trace", &NDArray::trace, py::arg("offset") = 0, py::arg("axis1") = 0, py::arg("axis2") = 1)
        .def("__matmul__", [](const NDArray& a, const NDArray& b) { return a.matmul(b); })
        // Hardware Tensor Cores & Co-Processing
        .def("fma_gemm", &NDArray::fma_gemm, py::arg("other"))
        .def("morton_gemm", &NDArray::morton_gemm, py::arg("other"), py::arg("leaf_threshold") = 64)
        .def("tensordot", py::overload_cast<const NDArray&, int64_t>(&NDArray::tensordot, py::const_), py::arg("other"), py::arg("axes") = 2)
        .def("tensordot", py::overload_cast<const NDArray&, const std::vector<int64_t>&, const std::vector<int64_t>&>(&NDArray::tensordot, py::const_), py::arg("other"), py::arg("axes_a"), py::arg("axes_b"))
        .def("matmul_act", &NDArray::matmul_act, py::arg("other"), py::arg("bias") = nullptr, py::arg("activation") = "identity", py::arg("alpha") = 0.01f)
        // Fancy Indexing & Take / Put
        .def("take", &NDArray::take, py::arg("indices"), py::arg("axis") = -1)
        .def("put", &NDArray::put, py::arg("indices"), py::arg("values"), py::arg("axis") = -1)
        .def("fancy_index", &NDArray::fancy_index, py::arg("index_arrays"))
        .def("fancy_assign", &NDArray::fancy_assign, py::arg("index_arrays"), py::arg("values"))
        // Boolean Masking
        .def("boolean_mask", &NDArray::boolean_mask, py::arg("mask"))
        .def("boolean_assign", &NDArray::boolean_assign, py::arg("mask"), py::arg("values"))
        .def("boolean_assign_scalar", &NDArray::boolean_assign_scalar, py::arg("mask"), py::arg("value"))
        // Multi-Axis Reductions
        .def("var", &NDArray::var, py::arg("axes") = std::vector<int64_t>{}, py::arg("ddof") = 0, py::arg("keepdims") = false)
        .def("std", &NDArray::std_dev, py::arg("axes") = std::vector<int64_t>{}, py::arg("ddof") = 0, py::arg("keepdims") = false)
        // Extremum & Search Kernels
        .def("argmin", &NDArray::argmin, py::arg("axis") = -1, py::arg("keepdims") = false)
        .def("argmax", &NDArray::argmax, py::arg("axis") = -1, py::arg("keepdims") = false)
        .def("nanmin", &NDArray::nanmin, py::arg("axes") = std::vector<int64_t>{}, py::arg("keepdims") = false)
        .def("nanmax", &NDArray::nanmax, py::arg("axes") = std::vector<int64_t>{}, py::arg("keepdims") = false)
        .def("nanargmin", &NDArray::nanargmin, py::arg("axis") = -1, py::arg("keepdims") = false)
        .def("nanargmax", &NDArray::nanargmax, py::arg("axis") = -1, py::arg("keepdims") = false)
        // Sorting
        .def("sort", &NDArray::sort, py::arg("axis") = -1, py::arg("kind") = "quicksort")
        .def("argsort", &NDArray::argsort, py::arg("axis") = -1, py::arg("kind") = "quicksort")
        // Quantiles
        .def("quantile", &NDArray::quantile, py::arg("q"), py::arg("axes") = std::vector<int64_t>{}, py::arg("keepdims") = false)
        .def("percentile", &NDArray::percentile, py::arg("q"), py::arg("axes") = std::vector<int64_t>{}, py::arg("keepdims") = false)
        .def("median", &NDArray::median, py::arg("axes") = std::vector<int64_t>{}, py::arg("keepdims") = false)
        // Cumulative
        .def("cumprod", &NDArray::cumprod, py::arg("axis") = -1)
        .def("cummin", &NDArray::cummin, py::arg("axis") = -1)
        .def("cummax", &NDArray::cummax, py::arg("axis") = -1)
        // Reshaping & Squeezing
        .def("ravel", &NDArray::ravel)
        .def("flatten", &NDArray::flatten)
        .def("squeeze", &NDArray::squeeze, py::arg("axes") = std::vector<int64_t>{})
        .def("expand_dims", &NDArray::expand_dims, py::arg("axes"))
        // Splitting
        .def("split_sections", py::overload_cast<int64_t, int64_t>(&NDArray::split, py::const_), py::arg("sections"), py::arg("axis") = 0)
        .def("split_indices", py::overload_cast<const std::vector<int64_t>&, int64_t>(&NDArray::split, py::const_), py::arg("indices"), py::arg("axis") = 0)
        // Unique
        .def("unique", [](const NDArray& self, bool return_index, bool return_inverse, bool return_counts) {
            auto [u, idx, inv, cnt] = self.unique(return_index, return_inverse, return_counts);
            return py::make_tuple(u, idx, inv, cnt);
        }, py::arg("return_index") = false, py::arg("return_inverse") = false, py::arg("return_counts") = false)
        // Tabular-Tensor Bridge
        .def("to_table_view", [](std::shared_ptr<NDArray> self, const std::vector<std::string>& col_names, bool copy) {
            return bridge::tensor_to_table_view(self, col_names, copy);
        }, py::arg("column_names") = std::vector<std::string>{}, py::arg("copy") = false)
        // Embedded Tensor SQL Virtual Table
        .def("to_virtual_table", [](std::shared_ptr<NDArray> self, const std::string& name, sql::TensorTableLayout layout) {
            return std::make_shared<sql::TensorVirtualTable>(self, name, layout);
        }, py::arg("name") = "tensor", py::arg("layout") = sql::TensorTableLayout::Auto)
        .def("__repr__", &NDArray::to_string, py::arg("max_elements") = 20);

    m.def("ndarray_create", [parse_ndarray_dtype, parse_ndarray_device](
            const std::vector<int64_t>& shape,
            const std::string& dtype_str,
            const std::string& device_str,
            bool fortran_order) {
        DataType dt = parse_ndarray_dtype(dtype_str);
        DeviceType dev = parse_ndarray_device(device_str);
        return NDArray::create(shape, dt, dev, fortran_order);
    }, py::arg("shape"), py::arg("dtype") = "float64", py::arg("device") = "cpu", py::arg("fortran_order") = false);

    m.def("ndarray_zeros", [parse_ndarray_dtype, parse_ndarray_device](
            const std::vector<int64_t>& shape,
            const std::string& dtype_str,
            const std::string& device_str,
            bool fortran_order) {
        DataType dt = parse_ndarray_dtype(dtype_str);
        DeviceType dev = parse_ndarray_device(device_str);
        return NDArray::zeros(shape, dt, dev, fortran_order);
    }, py::arg("shape"), py::arg("dtype") = "float64", py::arg("device") = "cpu", py::arg("fortran_order") = false);

    m.def("ndarray_ones", [parse_ndarray_dtype, parse_ndarray_device](
            const std::vector<int64_t>& shape,
            const std::string& dtype_str,
            const std::string& device_str,
            bool fortran_order) {
        DataType dt = parse_ndarray_dtype(dtype_str);
        DeviceType dev = parse_ndarray_device(device_str);
        return NDArray::ones(shape, dt, dev, fortran_order);
    }, py::arg("shape"), py::arg("dtype") = "float64", py::arg("device") = "cpu", py::arg("fortran_order") = false);

    m.def("ndarray_from_buffer", [parse_ndarray_dtype, parse_ndarray_device](
            py::buffer b,
            const std::string& dtype_str,
            const std::string& device_str,
            bool copy) -> std::shared_ptr<NDArray> {
        py::buffer_info info = b.request();
        std::vector<int64_t> shape;
        std::vector<int64_t> strides;
        for (ssize_t s : info.shape) shape.push_back(static_cast<int64_t>(s));
        for (ssize_t s : info.strides) strides.push_back(static_cast<int64_t>(s));

        DataType dt;
        if (!dtype_str.empty()) {
            dt = parse_ndarray_dtype(dtype_str);
        } else {
            if (info.format == "d") dt = DataType::Float64;
            else if (info.format == "f") dt = DataType::Float32;
            else if (info.format == "e") dt = DataType::Float16;
            else if (info.format == "q" || info.format == "l") dt = DataType::Int64;
            else if (info.format == "i") dt = DataType::Int32;
            else if (info.format == "h") dt = DataType::Int16;
            else if (info.format == "b") dt = DataType::Int8;
            else if (info.format == "Q") dt = DataType::UInt64;
            else if (info.format == "I") dt = DataType::UInt32;
            else if (info.format == "H") dt = DataType::UInt16;
            else if (info.format == "B") dt = DataType::UInt8;
            else if (info.format == "?") dt = DataType::Bool;
            else dt = DataType::Float64;
        }

        DeviceType dev = parse_ndarray_device(device_str);
        size_t total_bytes = static_cast<size_t>(info.itemsize);
        for (auto d : shape) total_bytes *= static_cast<size_t>(d);

        if (copy) {
            auto arr = NDArray::create(shape, dt, dev, false);
            if (arr->raw_data() && info.ptr) {
                std::memcpy(arr->raw_data(), info.ptr, std::min(arr->nbytes(), total_bytes));
            }
            return arr;
        } else {
            auto owner = retain_python_owner(b);
            auto deleter = [owner]() {};
            if (dev == DeviceType::Auto) {
                size_t num_elems = 1;
                for (auto d : shape) num_elems *= static_cast<size_t>(d);
                dev = DeviceDispatcher::instance().resolve_creation_device(num_elems, dt);
            }
            auto buf = Buffer::from_unowned(info.ptr, total_bytes, dev, deleter);
            return NDArray::from_buffer(buf, shape, strides, 0, dt, nullptr);
        }
    }, py::arg("buffer"), py::arg("dtype") = "", py::arg("device") = "cpu", py::arg("copy") = false);

    m.def("promote_types", [parse_ndarray_dtype](const std::string& t1, const std::string& t2) {
        return data_type_name(NDArray::promote_types(parse_ndarray_dtype(t1), parse_ndarray_dtype(t2)));
    }, py::arg("type1"), py::arg("type2"));

    m.def("can_cast", [parse_ndarray_dtype](const std::string& from_t, const std::string& to_t, const std::string& casting) {
        return NDArray::can_cast(parse_ndarray_dtype(from_t), parse_ndarray_dtype(to_t), casting);
    }, py::arg("from_type"), py::arg("to_type"), py::arg("casting") = "safe");

    m.def("save_npy", [](const std::string& filepath, const NDArray& arr) {
        NDArray::save_npy(filepath, arr);
    }, py::arg("filepath"), py::arg("arr"));

    m.def("load_npy", [](const std::string& filepath, bool use_mmap) {
        return NDArray::load_npy(filepath, use_mmap);
    }, py::arg("filepath"), py::arg("use_mmap") = true);

    m.def("device_dispatcher_get_thresholds", []() {
        py::dict d;
        const auto& t = DeviceDispatcher::instance().thresholds();
        d["elementwise"] = t.elementwise_threshold;
        d["reduction"] = t.reduction_threshold;
        d["gemm"] = t.gemm_threshold;
        d["allocation"] = t.allocation_threshold;
        return d;
    });

    m.def("device_dispatcher_set_thresholds", [](size_t elem, size_t red, size_t gemm, size_t alloc) {
        DeviceDispatcher::instance().set_thresholds(elem, red, gemm, alloc);
    }, py::arg("elementwise") = 65536, py::arg("reduction") = 16384, py::arg("gemm") = 262144, py::arg("allocation") = 1024);

    m.def("device_dispatcher_reset_thresholds", []() {
        DeviceDispatcher::instance().reset_thresholds();
    });

    m.def("resolve_device", [parse_ndarray_dtype](size_t total_elements, const std::string& dtype_str) {
        DataType dt = parse_ndarray_dtype(dtype_str);
        return device_type_name(DeviceDispatcher::instance().resolve_creation_device(total_elements, dt));
    }, py::arg("total_elements"), py::arg("dtype") = "float64");

    m.def("promote_device", [parse_ndarray_device](const std::string& d1_str, const std::string& d2_str) {
        DeviceType d1 = parse_ndarray_device(d1_str);
        DeviceType d2 = parse_ndarray_device(d2_str);
        return device_type_name(DeviceCoExecutionManager::promote_device(d1, d2));
    }, py::arg("device1"), py::arg("device2"));

    // Thread-Isolated Device Context Manager
    m.def("set_thread_device", [](const std::string& d) {
        DeviceContextManager::set_thread_device(DeviceContextManager::parse_device(d));
    }, py::arg("device"));

    m.def("get_thread_device", []() {
        return DeviceContextManager::device_to_string(DeviceContextManager::get_thread_device());
    });

    m.def("push_thread_device", [](const std::string& d) {
        DeviceContextManager::push_thread_device(DeviceContextManager::parse_device(d));
    }, py::arg("device"));

    m.def("pop_thread_device", []() {
        DeviceContextManager::pop_thread_device();
    });

    m.def("reset_thread_device", []() {
        DeviceContextManager::reset_thread_device();
    });

    m.def("set_global_default_device", [](const std::string& d) {
        DeviceContextManager::set_global_default_device(DeviceContextManager::parse_device(d));
    }, py::arg("device"));

    m.def("set_strict_device", &DeviceContextManager::set_strict_device);
    m.def("get_strict_device", &DeviceContextManager::strict_device);

    m.def("get_global_default_device", []() {
        return DeviceContextManager::device_to_string(DeviceContextManager::get_global_default_device());
    });

    m.def("set_reduction_threads", &cpu::set_reduction_threads, py::arg("threads"));
    m.def("get_reduction_threads", &cpu::get_reduction_threads);
    m.def("set_reduction_threshold", &cpu::set_reduction_threshold, py::arg("elements"));
    m.def("get_reduction_threshold", &cpu::get_reduction_threshold);
    m.def("set_dispatch_cost_model", [parse_ndarray_device](const std::string& device, const py::dict& values) {
        DispatchCostModel model;
        const std::vector<std::string> allowed = {"cpu_gflops", "gpu_gflops", "cpu_bandwidth_gbps", "gpu_bandwidth_gbps", "transfer_bandwidth_gbps", "launch_ns"};
        for (auto item : values) {
            std::string key = py::cast<std::string>(item.first);
            if (std::find(allowed.begin(), allowed.end(), key) == allowed.end()) throw std::invalid_argument("Unknown dispatch rate: " + key);
        }
        auto read = [&](const char* key, double& value) { if (values.contains(key)) value = py::cast<double>(values[key]); };
        read("cpu_gflops", model.cpu_gflops); read("gpu_gflops", model.gpu_gflops);
        read("cpu_bandwidth_gbps", model.cpu_bandwidth_gbps); read("gpu_bandwidth_gbps", model.gpu_bandwidth_gbps);
        read("transfer_bandwidth_gbps", model.transfer_bandwidth_gbps); read("launch_ns", model.launch_ns);
        DeviceDispatcher::instance().set_cost_model(parse_ndarray_device(device), model);
    }, py::arg("device"), py::arg("rates"));
    m.def("get_dispatch_cost_model", [parse_ndarray_device](const std::string& device) {
        auto model = DeviceDispatcher::instance().cost_model(parse_ndarray_device(device));
        py::dict values;
        values["cpu_gflops"] = model.cpu_gflops; values["gpu_gflops"] = model.gpu_gflops;
        values["cpu_bandwidth_gbps"] = model.cpu_bandwidth_gbps; values["gpu_bandwidth_gbps"] = model.gpu_bandwidth_gbps;
        values["transfer_bandwidth_gbps"] = model.transfer_bandwidth_gbps; values["launch_ns"] = model.launch_ns;
        return values;
    }, py::arg("device"));
    m.def("reset_dispatch_cost_models", [] { DeviceDispatcher::instance().reset_cost_models(); });

    m.def("profiler_set_capacity", [](size_t capacity) { DeviceProfiler::instance().set_capacity(capacity); });
    m.def("profiler_dropped_events", [] { return DeviceProfiler::instance().dropped_events(); });
    auto pool_stats_dict = [](const MemoryPoolStats& stats) {
        py::dict result;
        result["allocations"] = stats.allocations; result["hits"] = stats.hits;
        result["cached_bytes"] = stats.cached_bytes; result["active_bytes"] = stats.active_bytes;
        result["peak_active_bytes"] = stats.peak_active_bytes;
        return result;
    };
    m.def("gpu_memory_pool_stats", [pool_stats_dict](const std::string& device, bool managed) {
#ifdef OPENKL_ENABLE_METAL
        if (device == "metal") return pool_stats_dict(metal::scratch_pool_stats());
#endif
#ifdef OPENKL_ENABLE_CUDA
        if (device == "cuda") return pool_stats_dict(cuda::temporary_pool_stats(managed));
#endif
#ifdef OPENKL_ENABLE_HIP
        if (device == "hip") return pool_stats_dict(hip::temporary_pool_stats(managed));
#endif
        throw std::invalid_argument("Requested GPU backend was not compiled");
    }, py::arg("device") = "metal", py::arg("managed") = false);
    m.def("trim_gpu_memory_pool", [](const std::string& device) {
#ifdef OPENKL_ENABLE_METAL
        if (device == "metal") { metal::trim_scratch_pool(); return; }
#endif
#ifdef OPENKL_ENABLE_CUDA
        if (device == "cuda") { cuda::trim_temporary_pools(); return; }
#endif
#ifdef OPENKL_ENABLE_HIP
        if (device == "hip") { hip::trim_temporary_pools(); return; }
#endif
        throw std::invalid_argument("Requested GPU backend was not compiled");
    }, py::arg("device") = "metal");
    m.def("set_gpu_memory_pool_limit", [](size_t bytes, const std::string& device, bool managed) {
#ifdef OPENKL_ENABLE_METAL
        if (device == "metal") { metal::set_scratch_pool_limit(bytes); return; }
#endif
#ifdef OPENKL_ENABLE_CUDA
        if (device == "cuda") { cuda::set_temporary_pool_limit(bytes, managed); return; }
#endif
#ifdef OPENKL_ENABLE_HIP
        if (device == "hip") { hip::set_temporary_pool_limit(bytes, managed); return; }
#endif
        throw std::invalid_argument("Requested GPU backend was not compiled");
    }, py::arg("bytes"), py::arg("device") = "metal", py::arg("managed") = false);
    m.def("set_pinned_transfers_enabled", [](bool enabled, const std::string& device) {
#ifdef OPENKL_ENABLE_CUDA
        if (device == "cuda") { cuda::set_pinned_transfers_enabled(enabled); return; }
#endif
#ifdef OPENKL_ENABLE_HIP
        if (device == "hip") { hip::set_pinned_transfers_enabled(enabled); return; }
#endif
        throw std::invalid_argument("Pinned transfers require a compiled CUDA or HIP backend");
    }, py::arg("enabled"), py::arg("device") = "cuda");
    m.def("pinned_transfer_pool_stats", [pool_stats_dict](const std::string& device) {
#ifdef OPENKL_ENABLE_CUDA
        if (device == "cuda") return pool_stats_dict(cuda::pinned_transfer_pool_stats());
#endif
#ifdef OPENKL_ENABLE_HIP
        if (device == "hip") return pool_stats_dict(hip::pinned_transfer_pool_stats());
#endif
        throw std::invalid_argument("Pinned transfers require a compiled CUDA or HIP backend");
    }, py::arg("device") = "cuda");
    m.def("gpu_runtime_identity", [](const std::string& device) {
#ifdef OPENKL_ENABLE_METAL
        if (device == "metal") return metal::get_device_name();
#endif
#ifdef OPENKL_ENABLE_CUDA
        if (device == "cuda") return cuda::runtime_info();
#endif
#ifdef OPENKL_ENABLE_HIP
        if (device == "hip") return hip::runtime_info();
#endif
        throw std::invalid_argument("Requested GPU backend was not compiled");
    });

    // Hardware Telemetry & Micro-Profiler
    m.def("profiler_start", []() {
        DeviceProfiler::instance().start();
    });

    m.def("profiler_stop", []() {
        DeviceProfiler::instance().stop();
    });

    m.def("profiler_is_active", []() {
        return DeviceProfiler::instance().is_active();
    });

    m.def("profiler_clear", []() {
        DeviceProfiler::instance().clear();
    });

    m.def("profiler_record_event", [parse_ndarray_device, parse_ndarray_dtype](
        const std::string& op_name,
        const std::vector<int64_t>& shape,
        const std::string& dtype_str,
        const std::string& device_str,
        uint64_t duration_ns,
        size_t flops,
        size_t bytes_transferred
    ) {
        DeviceProfiler::instance().record_event(
            op_name, shape,
            parse_ndarray_dtype(dtype_str),
            parse_ndarray_device(device_str),
            duration_ns, flops, bytes_transferred
        );
    }, py::arg("op_name"), py::arg("shape"), py::arg("dtype") = "float32",
       py::arg("device") = "cpu", py::arg("duration_ns") = 0,
       py::arg("flops") = 0, py::arg("bytes_transferred") = 0);

    m.def("profiler_summary", []() {
        return DeviceProfiler::instance().generate_summary_report();
    });

    m.def("profiler_roofline", []() {
        return DeviceProfiler::instance().export_ascii_roofline();
    });

    m.def("profiler_events", []() {
        py::list list;
        for (const auto& ev : DeviceProfiler::instance().events()) {
            py::dict d;
            d["op_name"] = ev.op_name;
            d["dtype"] = data_type_name(ev.dtype);
            d["shape"] = ev.shape;
            d["duration_ns"] = ev.duration_ns;
            d["flops"] = ev.flops;
            d["bytes_transferred"] = ev.bytes_transferred;
            d["device_id"] = ev.device_id;
            d["requested_device"] = device_type_name(ev.requested_device);
            d["dispatch_reason"] = ev.dispatch_reason;
            d["fallback_reason"] = ev.fallback_reason;
            d["timing_source"] = ev.timing_source;
            d["device_duration_ns"] = ev.device_duration_ns ? py::cast(*ev.device_duration_ns) : py::none();
            d["transfer_duration_ns"] = ev.transfer_duration_ns ? py::cast(*ev.transfer_duration_ns) : py::none();
            d["transfer_bytes_known"] = ev.transfer_bytes_known;
            d["estimated_transfer_bytes"] = ev.estimated_transfer_bytes;
            d["batch_id"] = ev.batch_id;
            d["operation_count"] = ev.operation_count;
            d["device_clock"] = ev.device_clock;
            d["transfer_direction"] = ev.transfer_direction;
            d["device_start_ns"] = ev.device_start_ns ? py::cast(*ev.device_start_ns) : py::none();
            d["device_end_ns"] = ev.device_end_ns ? py::cast(*ev.device_end_ns) : py::none();
            d["host_enqueue_ns"] = ev.host_enqueue_ns ? py::cast(*ev.host_enqueue_ns) : py::none();
            d["synchronization_wait_ns"] = ev.synchronization_wait_ns ? py::cast(*ev.synchronization_wait_ns) : py::none();

            d["device"] = device_type_name(ev.device);
            list.append(d);
        }
        return list;
    });

    // Non-Blocking Asynchronous Command Queues & Stream Pipelining
    py::class_<Stream, std::shared_ptr<Stream>>(m, "Stream")
        .def(py::init([parse_ndarray_device](const std::string& dev_str) {
            return std::shared_ptr<Stream>(new Stream(parse_ndarray_device(dev_str)), [](Stream* stream) {
                if (Py_IsInitialized() && PyGILState_Check()) { py::gil_scoped_release release; delete stream; }
                else delete stream;
            });
        }), py::arg("device") = "cpu")
        .def_property_readonly("device", [](const Stream& s) {
            return device_type_name(s.device());
        })
        .def_property_readonly("stream_id", &Stream::stream_id)
        .def("launch", [](Stream& s, py::object func) {
            auto holder = retain_python_owner(func);
            s.launch([holder]() {
                if (python_is_shutting_down()) throw std::runtime_error("Python is shutting down");
                py::gil_scoped_acquire acquire;
                try {
                    py::reinterpret_borrow<py::object>(py::handle(static_cast<PyObject*>(holder.get())))();
                } catch (py::error_already_set& e) {
                    throw std::runtime_error(e.what());
                }
            });
        }, py::arg("task"))
        .def("synchronize", [](Stream& s) {
            py::gil_scoped_release release;
            s.synchronize();
        })
        .def("query", &Stream::query)
        .def("batch", [](std::shared_ptr<Stream> s) { return StreamBatch(std::move(s)); })
        .def("record_event", &Stream::record_event, py::arg("event"))
        .def("wait_event", &Stream::wait_event, py::arg("event"))
        .def("__enter__", [](std::shared_ptr<Stream> s) {
            StreamContext::push_stream(s);
            return s;
        })
        .def("__exit__", [](std::shared_ptr<Stream> /*s*/, py::args) {
            StreamContext::pop_stream();
        })
        .def("__repr__", [](const Stream& s) {
            return "<openkl.Stream id=" + std::to_string(s.stream_id()) + " device=" + device_type_name(s.device()) + ">";
        });

    py::class_<StreamBatch>(m, "StreamBatch")
        .def("__enter__", [](StreamBatch& batch) { batch.enter(); })
        .def("__exit__", [](StreamBatch& batch, py::args) { batch.exit(); });

    py::class_<Event, std::shared_ptr<Event>>(m, "Event")
        .def(py::init([parse_ndarray_device](const std::string& dev_str) {
            return Event::create(parse_ndarray_device(dev_str));
        }), py::arg("device") = "cpu")
        .def_property_readonly("device", [](const Event& e) {
            return device_type_name(e.device());
        })
        .def_property_readonly("event_id", &Event::event_id)
        .def("record", [](std::shared_ptr<Event> e, std::shared_ptr<Stream> s) {
            if (s) {
                s->record_event(e);
            } else {
                e->record(nullptr);
            }
        }, py::arg("stream") = nullptr)
        .def("synchronize", [](std::shared_ptr<Event> e) {
            py::gil_scoped_release release;
            e->synchronize();
        })
        .def("query", [](std::shared_ptr<Event> e) {
            return e->query();
        })
        .def("elapsed_time", [](std::shared_ptr<Event> e, std::shared_ptr<Event> end) {
            return e->elapsed_time(*end);
        }, py::arg("end"))
        .def("__repr__", [](const Event& e) {
            return "<openkl.Event id=" + std::to_string(e.event_id()) + " device=" + device_type_name(e.device()) + ">";
        });

    m.def("current_stream", &StreamContext::current_stream);
    m.def("default_stream", []() {
        return Stream::get_current_stream();
    });

    m.def("ndarray_from_column", [](const Column& col) {
        return NDArray::from_column(col.buffer(), col.size(), col.type(), col.device());
    }, py::arg("col"));

    m.def("export_column_to_dlpack", [](const Column& col) {
        auto arr = NDArray::from_column(col.buffer(), col.size(), col.type(), col.device());
        DLManagedTensor* dlmt = dlpack::export_ndarray_to_dlpack(arr);
        PyObject* cap = PyCapsule_New(dlmt, "dltensor", [](PyObject* capsule) {
            const char* name = PyCapsule_GetName(capsule);
            if (name && std::string(name) == "used_dltensor") {
                return;
            }
            void* ptr = PyCapsule_GetPointer(capsule, "dltensor");
            if (ptr) {
                DLManagedTensor* self_dlmt = static_cast<DLManagedTensor*>(ptr);
                if (self_dlmt->deleter) {
                    self_dlmt->deleter(self_dlmt);
                }
            } else {
                PyErr_Clear();
            }
        });
        if (!cap) throw py::error_already_set();
        return py::reinterpret_steal<py::object>(cap);
    }, py::arg("col"));

    m.def("broadcast_shapes", [](const std::vector<int64_t>& s1, const std::vector<int64_t>& s2) {
        return NDArray::broadcast_shapes(s1, s2);
    }, py::arg("shape1"), py::arg("shape2"));

    m.def("broadcast_arrays", [](const NDArray& a, const NDArray& b) {
        auto [a_bc, b_bc] = NDArray::broadcast_arrays(a, b);
        return py::make_tuple(a_bc, b_bc);
    }, py::arg("a"), py::arg("b"));

    m.def("ndarray_where", &NDArray::where, py::arg("condition"), py::arg("x"), py::arg("y"));
    m.def("ndarray_outer", &NDArray::outer, py::arg("a"), py::arg("b"));

    // Module 3: Linear Algebra & Matrix Acceleration
    m.def("linalg_matmul", &linalg::matmul, py::arg("a"), py::arg("b"));
    m.def("linalg_dot", &linalg::dot, py::arg("a"), py::arg("b"));
    m.def("linalg_bmm", &linalg::bmm, py::arg("a"), py::arg("b"));
    m.def("linalg_cholesky", &linalg::cholesky, py::arg("a"), py::arg("upper") = false);
    m.def("linalg_has_lapack", []() {
#ifdef OPENKL_HAS_LAPACK
        return true;
#else
        return false;
#endif
    });
    m.def("linalg_lu", &linalg::lu, py::arg("a"));
    m.def("linalg_svd", &linalg::svd, py::arg("a"), py::arg("full_matrices") = true, py::arg("compute_uv") = true);
    m.def("linalg_qr", &linalg::qr, py::arg("a"), py::arg("mode") = "reduced");
    m.def("linalg_eigh", &linalg::eigh, py::arg("a"), py::arg("uplo") = "L");
    m.def("linalg_eig", &linalg::eig, py::arg("a"));
    m.def("linalg_inv", &linalg::inv, py::arg("a"));
    m.def("linalg_pinv", &linalg::pinv, py::arg("a"), py::arg("rcond") = 1e-15);
    m.def("linalg_det", &linalg::det, py::arg("a"));
    m.def("linalg_matrix_rank", &linalg::matrix_rank, py::arg("a"), py::arg("tol") = -1.0);
    m.def("linalg_cond", &linalg::cond, py::arg("a"), py::arg("p") = "2");
    m.def("linalg_solve", &linalg::solve, py::arg("a"), py::arg("b"));
    m.def("linalg_lstsq", &linalg::lstsq, py::arg("a"), py::arg("b"), py::arg("rcond") = -1.0);
    m.def("linalg_norm", &linalg::norm, py::arg("a"), py::arg("ord") = "fro", py::arg("axis") = std::vector<int64_t>{}, py::arg("keepdims") = false);
    m.def("linalg_einsum", &linalg::einsum, py::arg("subscripts"), py::arg("operands"));

    // Module 8: Hardware Tensor Core & Matrix Co-Processing
    m.def("linalg_amx_is_available", &linalg::amx_is_available);
    m.def("linalg_amx_matmul", &linalg::amx_matmul, py::arg("a"), py::arg("b"));
    m.def("linalg_wmma_is_available", &linalg::wmma_is_available);
    m.def("linalg_wmma_gemm", &linalg::wmma_gemm, py::arg("a"), py::arg("b"));
    m.def("linalg_fma_gemm", &linalg::fma_gemm, py::arg("a"), py::arg("b"));
    m.def("linalg_morton_gemm", &linalg::morton_gemm, py::arg("a"), py::arg("b"), py::arg("leaf_threshold") = 64);
    m.def("linalg_q_gemm", &linalg::q_gemm, py::arg("a"), py::arg("b"), py::arg("scale_a") = 1.0f, py::arg("scale_b") = 1.0f, py::arg("bias") = nullptr);
    m.def("linalg_async_double_buffered_gemm", &linalg::async_double_buffered_gemm, py::arg("a"), py::arg("b"), py::arg("num_buffers") = 2);
    m.def("linalg_randomized_svd", &linalg::randomized_svd, py::arg("a"), py::arg("k"), py::arg("n_iter") = 2, py::arg("seed") = 42);
    m.def("linalg_fast_pca", &linalg::fast_pca, py::arg("a"), py::arg("n_components"), py::arg("n_iter") = 2, py::arg("seed") = 42);
    m.def("linalg_im2col", &linalg::im2col, py::arg("x"), py::arg("kernel_h"), py::arg("kernel_w"), py::arg("stride_h") = 1, py::arg("stride_w") = 1, py::arg("pad_h") = 0, py::arg("pad_w") = 0);
    m.def("linalg_col2im", &linalg::col2im, py::arg("cols"), py::arg("output_shape"), py::arg("kernel_h"), py::arg("kernel_w"), py::arg("stride_h") = 1, py::arg("stride_w") = 1, py::arg("pad_h") = 0, py::arg("pad_w") = 0);
    m.def("linalg_tensordot_axes", py::overload_cast<const NDArray&, const NDArray&, int64_t>(&linalg::tensordot), py::arg("a"), py::arg("b"), py::arg("axes") = 2);
    m.def("linalg_tensordot", py::overload_cast<const NDArray&, const NDArray&, const std::vector<int64_t>&, const std::vector<int64_t>&>(&linalg::tensordot), py::arg("a"), py::arg("b"), py::arg("axes_a"), py::arg("axes_b"));
    m.def("linalg_matmul_act", &linalg::matmul_act, py::arg("a"), py::arg("b"), py::arg("bias") = nullptr, py::arg("activation") = "identity", py::arg("alpha") = 0.01f);


    // Module 4: Structural Array Functions
    m.def("ndarray_concatenate", &NDArray::concatenate, py::arg("arrays"), py::arg("axis") = 0);
    m.def("ndarray_stack", &NDArray::stack, py::arg("arrays"), py::arg("axis") = 0);
    m.def("ndarray_vstack", &NDArray::vstack, py::arg("arrays"));
    m.def("ndarray_hstack", &NDArray::hstack, py::arg("arrays"));
    m.def("ndarray_dstack", &NDArray::dstack, py::arg("arrays"));
    m.def("ndarray_intersect1d", &NDArray::intersect1d, py::arg("ar1"), py::arg("ar2"), py::arg("assume_unique") = false);
    m.def("ndarray_isin", &NDArray::isin, py::arg("element"), py::arg("test_elements"));
    m.def("ndarray_setdiff1d", &NDArray::setdiff1d, py::arg("ar1"), py::arg("ar2"), py::arg("assume_unique") = false);
    m.def("ndarray_union1d", &NDArray::union1d, py::arg("ar1"), py::arg("ar2"));

    // Module 5: Random, FFT & Signal Processing
    m.def("random_seed", &random::seed, py::arg("seed"));
    m.def("random_uniform", [parse_ndarray_dtype](double low, double high, const std::vector<int64_t>& size, const std::string& dtype_str) {
        return random::uniform(low, high, size, parse_ndarray_dtype(dtype_str));
    }, py::arg("low") = 0.0, py::arg("high") = 1.0, py::arg("size") = std::vector<int64_t>{}, py::arg("dtype") = "float64");
    m.def("random_random", &random::random, py::arg("size") = std::vector<int64_t>{});
    m.def("random_randn", &random::randn, py::arg("size") = std::vector<int64_t>{});
    m.def("random_normal", &random::normal, py::arg("loc") = 0.0, py::arg("scale") = 1.0, py::arg("size") = std::vector<int64_t>{});
    m.def("random_randint", [parse_ndarray_dtype](int64_t low, int64_t high, const std::vector<int64_t>& size, const std::string& dtype_str) {
        return random::randint(low, high, size, parse_ndarray_dtype(dtype_str));
    }, py::arg("low"), py::arg("high"), py::arg("size") = std::vector<int64_t>{}, py::arg("dtype") = "int64");
    m.def("random_poisson", &random::poisson, py::arg("lam") = 1.0, py::arg("size") = std::vector<int64_t>{});
    m.def("random_binomial", &random::binomial, py::arg("n"), py::arg("p"), py::arg("size") = std::vector<int64_t>{});
    m.def("random_exponential", &random::exponential, py::arg("scale") = 1.0, py::arg("size") = std::vector<int64_t>{});
    m.def("random_gamma", &random::gamma, py::arg("shape"), py::arg("scale") = 1.0, py::arg("size") = std::vector<int64_t>{});
    m.def("random_geometric", &random::geometric, py::arg("p"), py::arg("size") = std::vector<int64_t>{});
    m.def("random_permutation_n", py::overload_cast<int64_t>(&random::permutation), py::arg("n"));
    m.def("random_permutation_arr", py::overload_cast<const NDArray&>(&random::permutation), py::arg("x"));
    m.def("random_shuffle", &random::shuffle, py::arg("x"));
    m.def("random_choice", &random::choice, py::arg("a"), py::arg("size"), py::arg("replace") = true, py::arg("p") = nullptr);

    // FFT
    m.def("fft_fft", &fft::fft, py::arg("a"), py::arg("n") = -1, py::arg("axis") = -1);
    m.def("fft_ifft", &fft::ifft, py::arg("a"), py::arg("n") = -1, py::arg("axis") = -1);
    m.def("fft_rfft", &fft::rfft, py::arg("a"), py::arg("n") = -1, py::arg("axis") = -1);
    m.def("fft_irfft", &fft::irfft, py::arg("a"), py::arg("n") = -1, py::arg("axis") = -1);
    m.def("fft_fft2", &fft::fft2, py::arg("a"));
    m.def("fft_ifft2", &fft::ifft2, py::arg("a"));
    m.def("fft_fftshift", &fft::fftshift, py::arg("x"), py::arg("axes") = std::vector<int64_t>{});
    m.def("fft_ifftshift", &fft::ifftshift, py::arg("x"), py::arg("axes") = std::vector<int64_t>{});

    // Numerical, Signal & Stencils
    m.def("signal_convolve", &convolve, py::arg("a"), py::arg("v"), py::arg("mode") = "full");
    m.def("signal_correlate", &correlate, py::arg("a"), py::arg("v"), py::arg("mode") = "valid");
    m.def("polyval", &polyval, py::arg("p"), py::arg("x"));
    m.def("polyfit", &polyfit, py::arg("x"), py::arg("y"), py::arg("deg"));
    m.def("roots", &roots, py::arg("p"));
    m.def("diff", &diff, py::arg("a"), py::arg("n") = 1, py::arg("axis") = -1);
    m.def("ediff1d", &ediff1d, py::arg("ary"));
    m.def("gradient", &gradient, py::arg("f"));
    m.def("interp", &interp, py::arg("x"), py::arg("xp"), py::arg("fp"), py::arg("left") = 0.0, py::arg("right") = 0.0);

    // Module 6 & 7 & 8 & 9: GPU Hardware Rasterization & Matplotlib Drop-In Pipeline (openkl.plot)
    py::class_<plot::Framebuffer>(m, "Framebuffer")
        .def_property_readonly("width", &plot::Framebuffer::width)
        .def_property_readonly("height", &plot::Framebuffer::height)
        .def_property_readonly("size_bytes", &plot::Framebuffer::size_bytes)
        .def("to_ndarray", &plot::Framebuffer::to_ndarray)
        .def("encode_png", [](const plot::Framebuffer& fb) {
            auto b = fb.encode_png();
            return py::bytes(reinterpret_cast<const char*>(b.data()), b.size());
        })
        .def("encode_bmp", [](const plot::Framebuffer& fb) {
            auto b = fb.encode_bmp();
            return py::bytes(reinterpret_cast<const char*>(b.data()), b.size());
        })
        .def("encode_ppm", [](const plot::Framebuffer& fb) {
            auto b = fb.encode_ppm();
            return py::bytes(reinterpret_cast<const char*>(b.data()), b.size());
        })
        .def("save_png", &plot::Framebuffer::save_png, py::arg("filepath"))
        .def("save_bmp", &plot::Framebuffer::save_bmp, py::arg("filepath"))
        .def("save_ppm", &plot::Framebuffer::save_ppm, py::arg("filepath"));

    py::class_<plot::Figure>(m, "Figure")
        .def(py::init<int, int, double>(), py::arg("width") = 800, py::arg("height") = 600, py::arg("dpi") = 100.0)
        .def_property_readonly("framebuffer", &plot::Figure::framebuffer, py::return_value_policy::reference)
        .def_property_readonly("width", &plot::Figure::width)
        .def_property_readonly("height", &plot::Figure::height)
        .def_property_readonly("dpi", &plot::Figure::dpi)
        .def("plot", &plot::Figure::plot, py::arg("x"), py::arg("y"), py::arg("label") = "", py::arg("color") = "blue", py::arg("line_width") = 1.5)
        .def("scatter", &plot::Figure::scatter, py::arg("x"), py::arg("y"), py::arg("s") = 4.0, py::arg("color") = "red", py::arg("alpha") = 1.0, py::arg("label") = "")
        .def("bar", [](plot::Figure& fig, const NDArray& x, const NDArray& height, double width, py::object bottom, const std::string& color, const std::string& label) {
            const NDArray* b_ptr = bottom.is_none() ? nullptr : &bottom.cast<const NDArray&>();
            fig.bar(x, height, width, b_ptr, color, label);
        }, py::arg("x"), py::arg("height"), py::arg("width") = 0.8, py::arg("bottom") = py::none(), py::arg("color") = "blue", py::arg("label") = "")
        .def("barh", [](plot::Figure& fig, const NDArray& y, const NDArray& width, double height, py::object left, const std::string& color, const std::string& label) {
            const NDArray* l_ptr = left.is_none() ? nullptr : &left.cast<const NDArray&>();
            fig.barh(y, width, height, l_ptr, color, label);
        }, py::arg("y"), py::arg("width"), py::arg("height") = 0.8, py::arg("left") = py::none(), py::arg("color") = "blue", py::arg("label") = "")
        .def("hist", &plot::Figure::hist, py::arg("x"), py::arg("bins") = 10, py::arg("density") = false, py::arg("cumulative") = false, py::arg("color") = "blue", py::arg("label") = "")
        .def("hist2d", &plot::Figure::hist2d, py::arg("x"), py::arg("y"), py::arg("bins_x") = 50, py::arg("bins_y") = 50, py::arg("cmap") = "viridis")
        .def("candlestick", &plot::Figure::candlestick, py::arg("x"), py::arg("open"), py::arg("high"), py::arg("low"), py::arg("close"), py::arg("width") = 0.6)
        .def("waveform", &plot::Figure::waveform, py::arg("y"), py::arg("color") = "blue")
        .def("fill_between", &plot::Figure::fill_between, py::arg("x"), py::arg("y1"), py::arg("y2"), py::arg("color") = "blue", py::arg("alpha") = 0.3, py::arg("label") = "")
        .def("axvline", &plot::Figure::axvline, py::arg("x"), py::arg("color") = "gray", py::arg("width") = 1.0)
        .def("axhline", &plot::Figure::axhline, py::arg("y"), py::arg("color") = "gray", py::arg("width") = 1.0)
        .def("axvspan", &plot::Figure::axvspan, py::arg("xmin"), py::arg("xmax"), py::arg("color") = "blue", py::arg("alpha") = 0.2)
        .def("axhspan", &plot::Figure::axhspan, py::arg("ymin"), py::arg("ymax"), py::arg("color") = "blue", py::arg("alpha") = 0.2)
        .def("text", &plot::Figure::text, py::arg("x"), py::arg("y"), py::arg("s"), py::arg("color") = "black", py::arg("size") = 12)
        .def("imshow", &plot::Figure::imshow, py::arg("img"), py::arg("cmap") = "viridis", py::arg("vmin") = 0.0, py::arg("vmax") = 0.0)
        .def("set_title", &plot::Figure::set_title, py::arg("title"))
        .def("set_xlabel", &plot::Figure::set_xlabel, py::arg("label"))
        .def("set_ylabel", &plot::Figure::set_ylabel, py::arg("label"))
        .def("set_xlim", &plot::Figure::set_xlim, py::arg("min_val"), py::arg("max_val"))
        .def("set_ylim", &plot::Figure::set_ylim, py::arg("min_val"), py::arg("max_val"))
        .def("grid", &plot::Figure::grid, py::arg("enable") = true)
        .def("legend", &plot::Figure::legend, py::arg("loc") = "best")
        .def("render", &plot::Figure::render)
        .def("to_numpy", &plot::Figure::to_numpy)
        .def("to_png_bytes", [](plot::Figure& fig) {
            auto b = fig.to_png_bytes();
            return py::bytes(reinterpret_cast<const char*>(b.data()), b.size());
        })
        .def("to_svg", &plot::Figure::to_svg)
        .def("scatter3d", &plot::Figure::scatter3d, py::arg("x"), py::arg("y"), py::arg("z"), py::arg("s") = 4.0, py::arg("color") = "blue", py::arg("elev") = 30.0, py::arg("azim") = -60.0)
        .def("surface3d", &plot::Figure::surface3d, py::arg("X"), py::arg("Y"), py::arg("Z"), py::arg("cmap") = "viridis", py::arg("elev") = 30.0, py::arg("azim") = -60.0)
        .def("hit_test", &plot::Figure::hit_test, py::arg("screen_x"), py::arg("screen_y"), py::arg("max_dist") = 10.0)
        .def("select_rect", &plot::Figure::select_rect, py::arg("x0"), py::arg("y0"), py::arg("x1"), py::arg("y1"))
        .def("savefig", &plot::Figure::savefig, py::arg("filepath"))
        .def("save_svg", &plot::Figure::save_svg, py::arg("filepath"))
        .def("save_pdf", &plot::Figure::save_pdf, py::arg("filepath"))
        .def("save_eps", &plot::Figure::save_eps, py::arg("filepath"))
        .def("save_html", &plot::Figure::save_html, py::arg("filepath"));

    // Distributed Multi-Node SPMD & Mesh Device Topologies
    py::enum_<PlacementType>(m, "PlacementType")
        .value("Replicate", PlacementType::Replicate)
        .value("Shard", PlacementType::Shard)
        .value("Partial", PlacementType::Partial);

    py::class_<Placement>(m, "Placement")
        .def(py::init<PlacementType, int64_t, std::string>(), py::arg("type"), py::arg("shard_axis") = 0, py::arg("reduce_op") = "sum")
        .def_readwrite("type", &Placement::type)
        .def_readwrite("shard_axis", &Placement::shard_axis)
        .def_readwrite("reduce_op", &Placement::reduce_op)
        .def_property_readonly("is_replicated", &Placement::is_replicated)
        .def_property_readonly("is_sharded", &Placement::is_sharded)
        .def_property_readonly("is_partial", &Placement::is_partial)
        .def_static("replicate", &Placement::replicate)
        .def_static("shard", &Placement::shard, py::arg("axis"))
        .def_static("partial", &Placement::partial, py::arg("op") = "sum")
        .def("__repr__", &Placement::to_string);

    py::class_<DeviceMesh, std::shared_ptr<DeviceMesh>>(m, "DeviceMesh")
        .def(py::init<const std::vector<int64_t>&, const std::vector<int>&, const std::vector<std::string>&>(),
             py::arg("shape"), py::arg("device_ids") = std::vector<int>{}, py::arg("mesh_dim_names") = std::vector<std::string>{})
        .def_property_readonly("size", &DeviceMesh::size)
        .def_property_readonly("ndim", &DeviceMesh::ndim)
        .def_property_readonly("shape", &DeviceMesh::shape)
        .def_property_readonly("device_ids", &DeviceMesh::device_ids)
        .def_property_readonly("mesh_dim_names", &DeviceMesh::mesh_dim_names)
        .def("dim_size", py::overload_cast<size_t>(&DeviceMesh::dim_size, py::const_), py::arg("dim"))
        .def("dim_size", py::overload_cast<const std::string&>(&DeviceMesh::dim_size, py::const_), py::arg("dim_name"))
        .def("get_coords", &DeviceMesh::get_coords, py::arg("device_id"))
        .def("get_device_id", &DeviceMesh::get_device_id, py::arg("coords"))
        .def("get_dim_device_ids", &DeviceMesh::get_dim_device_ids, py::arg("dim_idx"), py::arg("slice_idx"))
        .def("__repr__", &DeviceMesh::to_string);

    m.def("mesh_shard_tensor", [](const NDArray& tensor, int num_shards, int64_t axis) {
        return shard_tensor(tensor, num_shards, axis);
    }, py::arg("tensor"), py::arg("num_shards"), py::arg("axis") = 0);

    m.def("mesh_gather_shards", &gather_shards, py::arg("shards"), py::arg("axis") = 0);
    m.def("mesh_all_reduce", &all_reduce, py::arg("tensors"), py::arg("op") = "sum");
    m.def("mesh_all_gather", &all_gather, py::arg("shards"), py::arg("axis") = 0);
    m.def("mesh_reduce_scatter", &reduce_scatter, py::arg("tensors"), py::arg("op") = "sum", py::arg("axis") = 0);
    m.def("mesh_broadcast", &broadcast, py::arg("tensor"), py::arg("root_idx"), py::arg("world_size"));

    // WebAssembly (Wasm 2.0) SIMD128 & In-Browser WebGPU (WGSL) Shaders
    // SIMD128 Kernels
    m.def("simd128_vector_add", [](const NDArray& a, const NDArray& b) {
        if (a.size() != b.size() || a.dtype() != DataType::Float32 || b.dtype() != DataType::Float32) {
            throw std::runtime_error("SIMD128 vector add requires Float32 arrays of identical size");
        }
        auto out = NDArray::create(a.shape(), DataType::Float32, DeviceType::CPU);
        wasm::simd128_vector_add_f32(a.data<float>(), b.data<float>(), out->data<float>(), a.size());
        return out;
    }, py::arg("a"), py::arg("b"));

    m.def("simd128_vector_sub", [](const NDArray& a, const NDArray& b) {
        if (a.size() != b.size() || a.dtype() != DataType::Float32 || b.dtype() != DataType::Float32) {
            throw std::runtime_error("SIMD128 vector sub requires Float32 arrays of identical size");
        }
        auto out = NDArray::create(a.shape(), DataType::Float32, DeviceType::CPU);
        wasm::simd128_vector_sub_f32(a.data<float>(), b.data<float>(), out->data<float>(), a.size());
        return out;
    }, py::arg("a"), py::arg("b"));

    m.def("simd128_vector_mul", [](const NDArray& a, const NDArray& b) {
        if (a.size() != b.size() || a.dtype() != DataType::Float32 || b.dtype() != DataType::Float32) {
            throw std::runtime_error("SIMD128 vector mul requires Float32 arrays of identical size");
        }
        auto out = NDArray::create(a.shape(), DataType::Float32, DeviceType::CPU);
        wasm::simd128_vector_mul_f32(a.data<float>(), b.data<float>(), out->data<float>(), a.size());
        return out;
    }, py::arg("a"), py::arg("b"));

    m.def("simd128_vector_div", [](const NDArray& a, const NDArray& b) {
        if (a.size() != b.size() || a.dtype() != DataType::Float32 || b.dtype() != DataType::Float32) {
            throw std::runtime_error("SIMD128 vector div requires Float32 arrays of identical size");
        }
        auto out = NDArray::create(a.shape(), DataType::Float32, DeviceType::CPU);
        wasm::simd128_vector_div_f32(a.data<float>(), b.data<float>(), out->data<float>(), a.size());
        return out;
    }, py::arg("a"), py::arg("b"));

    m.def("simd128_vector_fma", [](const NDArray& a, const NDArray& b, const NDArray& c) {
        if (a.size() != b.size() || a.size() != c.size() || a.dtype() != DataType::Float32) {
            throw std::runtime_error("SIMD128 vector fma requires Float32 arrays of identical size");
        }
        auto out = NDArray::create(a.shape(), DataType::Float32, DeviceType::CPU);
        wasm::simd128_vector_fma_f32(a.data<float>(), b.data<float>(), c.data<float>(), out->data<float>(), a.size());
        return out;
    }, py::arg("a"), py::arg("b"), py::arg("c"));

    m.def("simd128_reduce_sum", [](const NDArray& a) -> double {
        if (a.dtype() == DataType::Float32) {
            return static_cast<double>(wasm::simd128_reduce_sum_f32(a.data<float>(), a.size()));
        } else if (a.dtype() == DataType::Float64) {
            return wasm::simd128_reduce_sum_f64(a.data<double>(), a.size());
        }
        throw std::runtime_error("SIMD128 reduce_sum requires Float32 or Float64");
    }, py::arg("a"));

    m.def("simd128_reduce_dot", [](const NDArray& a, const NDArray& b) -> float {
        if (a.size() != b.size() || a.dtype() != DataType::Float32 || b.dtype() != DataType::Float32) {
            throw std::runtime_error("SIMD128 reduce_dot requires Float32 arrays of identical size");
        }
        return wasm::simd128_reduce_dot_f32(a.data<float>(), b.data<float>(), a.size());
    }, py::arg("a"), py::arg("b"));

    m.def("simd128_reduce_min", [](const NDArray& a) -> float {
        if (a.dtype() != DataType::Float32) throw std::runtime_error("SIMD128 reduce_min requires Float32");
        return wasm::simd128_reduce_min_f32(a.data<float>(), a.size());
    }, py::arg("a"));

    m.def("simd128_reduce_max", [](const NDArray& a) -> float {
        if (a.dtype() != DataType::Float32) throw std::runtime_error("SIMD128 reduce_max requires Float32");
        return wasm::simd128_reduce_max_f32(a.data<float>(), a.size());
    }, py::arg("a"));

    m.def("simd128_gemm", [](const NDArray& A, const NDArray& B, float alpha, float beta) {
        if (A.ndim() != 2 || B.ndim() != 2 || A.shape()[1] != B.shape()[0]) {
            throw std::runtime_error("simd128_gemm dimension mismatch");
        }
        size_t M = A.shape()[0];
        size_t K = A.shape()[1];
        size_t N = B.shape()[1];
        auto C = NDArray::zeros({static_cast<int64_t>(M), static_cast<int64_t>(N)}, DataType::Float32, DeviceType::CPU);
        wasm::simd128_gemm_f32(A.data<float>(), B.data<float>(), C->data<float>(), M, N, K, alpha, beta);
        return C;
    }, py::arg("A"), py::arg("B"), py::arg("alpha") = 1.0f, py::arg("beta") = 0.0f);

    // In-Browser WebGPU WGSL Compute Shaders
    py::class_<wasm::WGSLBindEntry>(m, "WGSLBindEntry")
        .def_readwrite("binding", &wasm::WGSLBindEntry::binding)
        .def_readwrite("name", &wasm::WGSLBindEntry::name)
        .def_readwrite("type", &wasm::WGSLBindEntry::type)
        .def_readwrite("access", &wasm::WGSLBindEntry::access);

    py::class_<wasm::WGSLPipelineDescriptor>(m, "WGSLPipelineDescriptor")
        .def_readwrite("name", &wasm::WGSLPipelineDescriptor::name)
        .def_readwrite("shader_code", &wasm::WGSLPipelineDescriptor::shader_code)
        .def_readwrite("bindings", &wasm::WGSLPipelineDescriptor::bindings)
        .def_readwrite("workgroup_size_x", &wasm::WGSLPipelineDescriptor::workgroup_size_x)
        .def_readwrite("workgroup_size_y", &wasm::WGSLPipelineDescriptor::workgroup_size_y)
        .def_readwrite("workgroup_size_z", &wasm::WGSLPipelineDescriptor::workgroup_size_z)
        .def_readwrite("dispatch_x", &wasm::WGSLPipelineDescriptor::dispatch_x)
        .def_readwrite("dispatch_y", &wasm::WGSLPipelineDescriptor::dispatch_y)
        .def_readwrite("dispatch_z", &wasm::WGSLPipelineDescriptor::dispatch_z);

    m.def("wgsl_generate_tiled_gemm", &wasm::WGSLShaderGenerator::generate_tiled_gemm_wgsl, py::arg("tile_size") = 16);
    m.def("wgsl_generate_elementwise", &wasm::WGSLShaderGenerator::generate_elementwise_wgsl, py::arg("op"));
    m.def("wgsl_generate_reduction", &wasm::WGSLShaderGenerator::generate_reduction_wgsl, py::arg("op") = "sum");

    m.def("wgsl_get_gemm_pipeline", &wasm::WGSLShaderGenerator::get_gemm_pipeline,
          py::arg("M"), py::arg("N"), py::arg("K"), py::arg("tile_size") = 16);
    m.def("wgsl_get_elementwise_pipeline", &wasm::WGSLShaderGenerator::get_elementwise_pipeline,
          py::arg("length"), py::arg("op"));
    m.def("wgsl_get_reduction_pipeline", &wasm::WGSLShaderGenerator::get_reduction_pipeline,
          py::arg("length"), py::arg("op") = "sum");

    m.def("wgsl_simulate_gemm", [](const NDArray& A, const NDArray& B, float alpha, float beta) {
        if (A.ndim() != 2 || B.ndim() != 2 || A.shape()[1] != B.shape()[0]) {
            throw std::runtime_error("wgsl_simulate_gemm dimension mismatch");
        }
        size_t M = A.shape()[0];
        size_t K = A.shape()[1];
        size_t N = B.shape()[1];
        auto C = NDArray::zeros({static_cast<int64_t>(M), static_cast<int64_t>(N)}, DataType::Float32, DeviceType::CPU);
        wasm::WGSLShaderGenerator::simulate_gemm(A.data<float>(), B.data<float>(), C->data<float>(), M, N, K, alpha, beta);
        return C;
    }, py::arg("A"), py::arg("B"), py::arg("alpha") = 1.0f, py::arg("beta") = 0.0f);

    m.def("wgsl_simulate_elementwise", [](const NDArray& A, const NDArray* B, const std::string& op) {
        auto out = NDArray::create(A.shape(), DataType::Float32, DeviceType::CPU);
        const float* b_ptr = B ? B->data<float>() : nullptr;
        wasm::WGSLShaderGenerator::simulate_elementwise(A.data<float>(), b_ptr, out->data<float>(), A.size(), op);
        return out;
    }, py::arg("A"), py::arg("B") = nullptr, py::arg("op") = "add");

    m.def("wgsl_simulate_reduction", [](const NDArray& input, const std::string& op) {
        return wasm::WGSLShaderGenerator::simulate_reduction(input.data<float>(), input.size(), op);
    }, py::arg("input"), py::arg("op") = "sum");

    // Zero-Copy JavaScript TypedArray Bridge
    py::class_<wasm::JSTypedArrayDescriptor>(m, "JSTypedArrayDescriptor")
        .def_readwrite("type_name", &wasm::JSTypedArrayDescriptor::type_name)
        .def_readwrite("byte_offset", &wasm::JSTypedArrayDescriptor::byte_offset)
        .def_readwrite("length", &wasm::JSTypedArrayDescriptor::length)
        .def_readwrite("byte_length", &wasm::JSTypedArrayDescriptor::byte_length)
        .def_readwrite("bytes_per_element", &wasm::JSTypedArrayDescriptor::bytes_per_element);

    m.def("typed_array_create_view", &wasm::JSTypedArrayBridge::create_view, py::arg("array"));
    m.def("typed_array_from_view", &wasm::JSTypedArrayBridge::from_view, py::arg("desc"), py::arg("shape"));
    m.def("typed_array_generate_js", &wasm::JSTypedArrayBridge::generate_js_instantiation,
          py::arg("desc"), py::arg("buffer_name") = "wasmMemory.buffer");

    // ==============================================================================
    // Scientific Storage & Enterprise I/O Acceleration
    // ==============================================================================

    // Zero-Copy Scientific HDF5 Connector
    py::class_<storage::HDF5DatasetInfo>(m, "HDF5DatasetInfo")
        .def_readwrite("path", &storage::HDF5DatasetInfo::path)
        .def_readwrite("shape", &storage::HDF5DatasetInfo::shape)
        .def_readwrite("dtype", &storage::HDF5DatasetInfo::dtype)
        .def_readwrite("data_offset", &storage::HDF5DatasetInfo::data_offset)
        .def_readwrite("data_bytes", &storage::HDF5DatasetInfo::data_bytes);

    m.def("hdf5_write", &storage::HDF5Connector::write_hdf5, py::arg("filepath"), py::arg("datasets"));
    m.def("hdf5_inspect", &storage::HDF5Connector::inspect_hdf5, py::arg("filepath"));
    m.def("hdf5_read", &storage::HDF5Connector::read_hdf5, py::arg("filepath"), py::arg("dataset_name"));
    m.def("hdf5_read_slice", &storage::HDF5Connector::read_hdf5_slice,
          py::arg("filepath"), py::arg("dataset_name"), py::arg("row_start"), py::arg("row_end"));

    // SIMD Zstandard-Compressed Tensor Archives
    py::class_<storage::ZstdHeaderInfo>(m, "ZstdHeaderInfo")
        .def_readwrite("shape", &storage::ZstdHeaderInfo::shape)
        .def_readwrite("dtype", &storage::ZstdHeaderInfo::dtype)
        .def_readwrite("uncompressed_bytes", &storage::ZstdHeaderInfo::uncompressed_bytes)
        .def_readwrite("compressed_bytes", &storage::ZstdHeaderInfo::compressed_bytes)
        .def_readwrite("byte_shuffled", &storage::ZstdHeaderInfo::byte_shuffled)
        .def_readwrite("block_size", &storage::ZstdHeaderInfo::block_size);

    m.def("zstd_save", &storage::ZstdArrayConnector::save_zstd,
          py::arg("filepath"), py::arg("arr"), py::arg("compression_level") = 3, py::arg("use_byte_shuffle") = true);
    m.def("zstd_load", &storage::ZstdArrayConnector::load_zstd, py::arg("filepath"));
    m.def("zstd_inspect", &storage::ZstdArrayConnector::inspect_zstd, py::arg("filepath"));
    m.def("zstd_compress_bytes", [](const NDArray& arr, int level, bool shuffle) {
        auto vec = storage::ZstdArrayConnector::compress_to_buffer(arr, level, shuffle);
        return py::bytes(reinterpret_cast<const char*>(vec.data()), vec.size());
    }, py::arg("arr"), py::arg("compression_level") = 3, py::arg("use_byte_shuffle") = true);
    m.def("zstd_decompress_bytes", [](py::bytes b) {
        std::string s = b;
        return storage::ZstdArrayConnector::decompress_from_buffer(reinterpret_cast<const uint8_t*>(s.data()), s.size());
    }, py::arg("bytes"));

    // Cloud Storage Direct Streaming Tensor I/O
    py::class_<storage::CloudTensorMetadata>(m, "CloudTensorMetadata")
        .def_readwrite("shape", &storage::CloudTensorMetadata::shape)
        .def_readwrite("dtype", &storage::CloudTensorMetadata::dtype)
        .def_readwrite("data_offset", &storage::CloudTensorMetadata::data_offset)
        .def_readwrite("total_bytes", &storage::CloudTensorMetadata::total_bytes);

    m.def("cloud_upload_tensor", &storage::CloudTensorIO::upload_tensor,
          py::arg("uri"), py::arg("arr"), py::arg("chunk_size") = 4 * 1024 * 1024);
    m.def("cloud_inspect_tensor", &storage::CloudTensorIO::inspect_tensor, py::arg("uri"));
    m.def("cloud_download_tensor", &storage::CloudTensorIO::download_tensor, py::arg("uri"));
    m.def("cloud_download_tensor_slice", &storage::CloudTensorIO::download_tensor_slice,
          py::arg("uri"), py::arg("row_start"), py::arg("row_end"));
    m.def("cloud_tensor_stats", []() {
        auto stats = storage::CloudTensorIO::get_last_stats();
        py::dict d;
        d["total_requests"] = stats.total_requests;
        d["total_bytes_downloaded"] = stats.total_bytes_downloaded;
        d["ranges_requested"] = stats.ranges_requested;
        d["total_time_ms"] = stats.total_time_ms;
        d["throughput_mb_per_sec"] = stats.throughput_mb_per_sec;
        return d;
    });
    m.def("cloud_tensor_reset_stats", &storage::CloudTensorIO::reset_stats);

    // High-Performance Memory-Mapped Disk Array
    py::class_<storage::MMapArray, std::shared_ptr<storage::MMapArray>>(m, "MMapArray")
        .def_static("create", &storage::MMapArray::create,
                    py::arg("filepath"), py::arg("shape"), py::arg("dtype"), py::arg("mode") = "w+")
        .def_static("open", &storage::MMapArray::open,
                    py::arg("filepath"), py::arg("shape"), py::arg("dtype"), py::arg("mode") = "r")
        .def("as_ndarray", &storage::MMapArray::as_ndarray)
        .def("sync", &storage::MMapArray::sync, py::arg("async") = false)
        .def("prefetch", &storage::MMapArray::prefetch, py::arg("offset_bytes") = 0, py::arg("length_bytes") = 0)
        .def("dontneed", &storage::MMapArray::dontneed, py::arg("offset_bytes") = 0, py::arg("length_bytes") = 0)
        .def("close", &storage::MMapArray::close)
        .def_property_readonly("filepath", &storage::MMapArray::filepath)
        .def_property_readonly("shape", &storage::MMapArray::shape)
        .def_property_readonly("dtype", &storage::MMapArray::dtype)
        .def_property_readonly("size_bytes", &storage::MMapArray::size_bytes)
        .def_property_readonly("is_open", &storage::MMapArray::is_open);

    // Apache Arrow Tensor IPC Stream Bridge
    py::class_<storage::ArrowTensorMetadata>(m, "ArrowTensorMetadata")
        .def_readwrite("shape", &storage::ArrowTensorMetadata::shape)
        .def_readwrite("strides", &storage::ArrowTensorMetadata::strides)
        .def_readwrite("dim_names", &storage::ArrowTensorMetadata::dim_names)
        .def_readwrite("dtype", &storage::ArrowTensorMetadata::dtype)
        .def_readwrite("body_bytes", &storage::ArrowTensorMetadata::body_bytes);

    m.def("arrow_to_ipc_bytes", [](const NDArray& arr, const std::vector<std::string>& dim_names) {
        auto vec = storage::ArrowTensorBridge::to_arrow_ipc(arr, dim_names);
        return py::bytes(reinterpret_cast<const char*>(vec.data()), vec.size());
    }, py::arg("arr"), py::arg("dim_names") = std::vector<std::string>{});

    m.def("arrow_to_ipc_file", &storage::ArrowTensorBridge::to_arrow_ipc_file,
          py::arg("filepath"), py::arg("arr"), py::arg("dim_names") = std::vector<std::string>{});

    m.def("arrow_from_ipc_bytes", [](py::bytes b) {
        std::string s = b;
        return storage::ArrowTensorBridge::from_arrow_ipc(s.data(), s.size());
    }, py::arg("bytes"));

    m.def("arrow_from_ipc_file", &storage::ArrowTensorBridge::from_arrow_ipc_file, py::arg("filepath"));
    m.def("arrow_inspect_ipc_bytes", [](py::bytes b) {
        std::string s = b;
        return storage::ArrowTensorBridge::inspect_arrow_ipc(s.data(), s.size());
    }, py::arg("bytes"));

    // Parquet Multi-Dimensional Tensor Column I/O
    py::class_<storage::ParquetTensorInfo>(m, "ParquetTensorInfo")
        .def_readwrite("name", &storage::ParquetTensorInfo::name)
        .def_readwrite("shape", &storage::ParquetTensorInfo::shape)
        .def_readwrite("dtype", &storage::ParquetTensorInfo::dtype)
        .def_readwrite("offset", &storage::ParquetTensorInfo::offset)
        .def_readwrite("bytes", &storage::ParquetTensorInfo::bytes);

    m.def("parquet_write_tensors", &storage::ParquetTensorConnector::write_parquet_tensors,
          py::arg("filepath"), py::arg("tensors"));
    m.def("parquet_read_tensor", &storage::ParquetTensorConnector::read_parquet_tensor,
          py::arg("filepath"), py::arg("tensor_name"));
    m.def("parquet_inspect_tensors", &storage::ParquetTensorConnector::inspect_parquet_tensors,
          py::arg("filepath"));

    // Shared-Memory Tensor Ring-Buffer for IPC
    py::class_<storage::SharedTensorRingBuffer, std::shared_ptr<storage::SharedTensorRingBuffer>>(m, "SharedTensorRingBuffer")
        .def_static("create", &storage::SharedTensorRingBuffer::create,
                    py::arg("name"), py::arg("shape"), py::arg("dtype"), py::arg("capacity") = 4)
        .def_static("attach", &storage::SharedTensorRingBuffer::attach, py::arg("name"))
        .def("write_tensor", &storage::SharedTensorRingBuffer::write_tensor,
             py::arg("arr"), py::arg("block") = true, py::arg("timeout_ms") = 1000)
        .def("read_tensor", &storage::SharedTensorRingBuffer::read_tensor,
             py::arg("block") = true, py::arg("timeout_ms") = 1000)
        .def("close", &storage::SharedTensorRingBuffer::close)
        .def_property_readonly("name", &storage::SharedTensorRingBuffer::name)
        .def_property_readonly("is_owner", &storage::SharedTensorRingBuffer::is_owner)
        .def_property_readonly("capacity", &storage::SharedTensorRingBuffer::capacity)
        .def_property_readonly("shape", &storage::SharedTensorRingBuffer::shape)
        .def_property_readonly("dtype", &storage::SharedTensorRingBuffer::dtype)
        .def_property_readonly("slot_bytes", &storage::SharedTensorRingBuffer::slot_bytes)
        .def_property_readonly("write_count", &storage::SharedTensorRingBuffer::write_count)
        .def_property_readonly("read_count", &storage::SharedTensorRingBuffer::read_count);

    // ========================================================================
    // Sparse Tensors, Compressed Formats & Graph Neural Algebra
    // ========================================================================

    // Sparse Compressed Formats
    py::class_<sparse::CSRMatrix, std::shared_ptr<sparse::CSRMatrix>>(m, "CSRMatrix")
        .def(py::init(&sparse::CSRMatrix::create),
             py::arg("rows"), py::arg("cols"), py::arg("values"), py::arg("indices"), py::arg("indptr"))
        .def_static("create", &sparse::CSRMatrix::create,
                    py::arg("rows"), py::arg("cols"), py::arg("values"), py::arg("indices"), py::arg("indptr"))
        .def_static("from_dense", &sparse::CSRMatrix::from_dense, py::arg("dense"), py::arg("atol") = 1e-9)
        .def_static("eye", &sparse::CSRMatrix::eye, py::arg("n"), py::arg("dtype") = DataType::Float64)
        .def_static("diags", &sparse::CSRMatrix::diags, py::arg("diag_vals"), py::arg("offset") = 0)
        .def_property_readonly("rows", &sparse::CSRMatrix::rows)
        .def_property_readonly("cols", &sparse::CSRMatrix::cols)
        .def_property_readonly("shape", &sparse::CSRMatrix::shape)
        .def_property_readonly("nnz", &sparse::CSRMatrix::nnz)
        .def_property_readonly("dtype", &sparse::CSRMatrix::dtype)
        .def_property_readonly("values", &sparse::CSRMatrix::values)
        .def_property_readonly("indices", &sparse::CSRMatrix::indices)
        .def_property_readonly("indptr", &sparse::CSRMatrix::indptr)
        .def("to_dense", &sparse::CSRMatrix::to_dense)
        .def("to_coo", &sparse::CSRMatrix::to_coo)
        .def("to_csc", &sparse::CSRMatrix::to_csc)
        .def("to_bsr", &sparse::CSRMatrix::to_bsr, py::arg("block_r"), py::arg("block_c"))
        .def("transpose", &sparse::CSRMatrix::transpose)
        .def("scale", &sparse::CSRMatrix::scale, py::arg("alpha"))
        .def("add", &sparse::CSRMatrix::add, py::arg("other"), py::arg("alpha") = 1.0, py::arg("beta") = 1.0)
        .def("slice_rows", &sparse::CSRMatrix::slice_rows, py::arg("start_row"), py::arg("end_row"))
        .def("__repr__", [](const sparse::CSRMatrix& mat) {
            std::ostringstream ss;
            ss << "<openkl.sparse.CSRMatrix shape=(" << mat.rows() << ", " << mat.cols()
               << "), nnz=" << mat.nnz() << ", dtype=" << data_type_name(mat.dtype()) << ">";
            return ss.str();
        });

    py::class_<sparse::CSCMatrix, std::shared_ptr<sparse::CSCMatrix>>(m, "CSCMatrix")
        .def(py::init(&sparse::CSCMatrix::create),
             py::arg("rows"), py::arg("cols"), py::arg("values"), py::arg("indices"), py::arg("indptr"))
        .def_static("create", &sparse::CSCMatrix::create,
                    py::arg("rows"), py::arg("cols"), py::arg("values"), py::arg("indices"), py::arg("indptr"))
        .def_static("from_dense", &sparse::CSCMatrix::from_dense, py::arg("dense"), py::arg("atol") = 1e-9)
        .def_property_readonly("rows", &sparse::CSCMatrix::rows)
        .def_property_readonly("cols", &sparse::CSCMatrix::cols)
        .def_property_readonly("shape", &sparse::CSCMatrix::shape)
        .def_property_readonly("nnz", &sparse::CSCMatrix::nnz)
        .def_property_readonly("dtype", &sparse::CSCMatrix::dtype)
        .def_property_readonly("values", &sparse::CSCMatrix::values)
        .def_property_readonly("indices", &sparse::CSCMatrix::indices)
        .def_property_readonly("indptr", &sparse::CSCMatrix::indptr)
        .def("to_dense", &sparse::CSCMatrix::to_dense)
        .def("to_csr", &sparse::CSCMatrix::to_csr)
        .def("to_coo", &sparse::CSCMatrix::to_coo)
        .def("__repr__", [](const sparse::CSCMatrix& mat) {
            std::ostringstream ss;
            ss << "<openkl.sparse.CSCMatrix shape=(" << mat.rows() << ", " << mat.cols()
               << "), nnz=" << mat.nnz() << ", dtype=" << data_type_name(mat.dtype()) << ">";
            return ss.str();
        });

    py::class_<sparse::COOMatrix, std::shared_ptr<sparse::COOMatrix>>(m, "COOMatrix")
        .def(py::init(&sparse::COOMatrix::create),
             py::arg("rows"), py::arg("cols"), py::arg("data"), py::arg("row"), py::arg("col"))
        .def_static("create", &sparse::COOMatrix::create,
                    py::arg("rows"), py::arg("cols"), py::arg("data"), py::arg("row"), py::arg("col"))
        .def_static("from_dense", &sparse::COOMatrix::from_dense, py::arg("dense"), py::arg("atol") = 1e-9)
        .def_property_readonly("rows", &sparse::COOMatrix::rows)
        .def_property_readonly("cols", &sparse::COOMatrix::cols)
        .def_property_readonly("shape", &sparse::COOMatrix::shape)
        .def_property_readonly("nnz", &sparse::COOMatrix::nnz)
        .def_property_readonly("dtype", &sparse::COOMatrix::dtype)
        .def_property_readonly("data", &sparse::COOMatrix::data)
        .def_property_readonly("row", &sparse::COOMatrix::row)
        .def_property_readonly("col", &sparse::COOMatrix::col)
        .def("to_dense", &sparse::COOMatrix::to_dense)
        .def("to_csr", &sparse::COOMatrix::to_csr)
        .def("to_csc", &sparse::COOMatrix::to_csc)
        .def("__repr__", [](const sparse::COOMatrix& mat) {
            std::ostringstream ss;
            ss << "<openkl.sparse.COOMatrix shape=(" << mat.rows() << ", " << mat.cols()
               << "), nnz=" << mat.nnz() << ", dtype=" << data_type_name(mat.dtype()) << ">";
            return ss.str();
        });

    py::class_<sparse::BSRMatrix, std::shared_ptr<sparse::BSRMatrix>>(m, "BSRMatrix")
        .def(py::init(&sparse::BSRMatrix::create),
             py::arg("rows"), py::arg("cols"), py::arg("block_r"), py::arg("block_c"),
             py::arg("data"), py::arg("indices"), py::arg("indptr"))
        .def_static("create", &sparse::BSRMatrix::create,
                    py::arg("rows"), py::arg("cols"), py::arg("block_r"), py::arg("block_c"),
                    py::arg("data"), py::arg("indices"), py::arg("indptr"))
        .def_property_readonly("rows", &sparse::BSRMatrix::rows)
        .def_property_readonly("cols", &sparse::BSRMatrix::cols)
        .def_property_readonly("shape", &sparse::BSRMatrix::shape)
        .def_property_readonly("block_r", &sparse::BSRMatrix::block_r)
        .def_property_readonly("block_c", &sparse::BSRMatrix::block_c)
        .def_property_readonly("block_size", &sparse::BSRMatrix::block_size)
        .def_property_readonly("num_blocks", &sparse::BSRMatrix::num_blocks)
        .def_property_readonly("dtype", &sparse::BSRMatrix::dtype)
        .def_property_readonly("data", &sparse::BSRMatrix::data)
        .def_property_readonly("indices", &sparse::BSRMatrix::indices)
        .def_property_readonly("indptr", &sparse::BSRMatrix::indptr)
        .def("to_dense", &sparse::BSRMatrix::to_dense)
        .def("to_csr", &sparse::BSRMatrix::to_csr)
        .def("__repr__", [](const sparse::BSRMatrix& mat) {
            std::ostringstream ss;
            ss << "<openkl.sparse.BSRMatrix shape=(" << mat.rows() << ", " << mat.cols()
               << "), block_size=(" << mat.block_r() << ", " << mat.block_c()
               << "), num_blocks=" << mat.num_blocks() << ">";
            return ss.str();
        });

    // SpMM and SpMV
    m.def("sparse_spmv", &sparse::spmv, py::arg("A"), py::arg("x"));
    m.def("sparse_spmm", &sparse::spmm, py::arg("A"), py::arg("B"));
    m.def("sparse_spmm_dense_sparse", &sparse::spmm_dense_sparse, py::arg("B"), py::arg("A"));
    m.def("sparse_bsr_spmm", &sparse::bsr_spmm, py::arg("A"), py::arg("B"));

    // SpGEMM and Sparse Add
    m.def("sparse_spgemm", &sparse::spgemm, py::arg("A"), py::arg("B"));
    m.def("sparse_add", &sparse::sparse_add, py::arg("A"), py::arg("B"), py::arg("alpha") = 1.0, py::arg("beta") = 1.0);

    // Krylov Solvers
    m.def("sparse_solve_cg", [](const sparse::CSRMatrix& A, const NDArray& b,
                                 const NDArray* x0, double tol, int64_t maxiter, const std::string& precond) {
        auto res = sparse::conjugate_gradient(A, b, x0, tol, maxiter, precond);
        py::dict d;
        d["x"] = res.x;
        d["iterations"] = res.iterations;
        d["residual_norm"] = res.residual_norm;
        d["converged"] = res.converged;
        return d;
    }, py::arg("A"), py::arg("b"), py::arg("x0") = nullptr, py::arg("tol") = 1e-6,
       py::arg("maxiter") = 1000, py::arg("precond") = "none");

    m.def("sparse_solve_bicgstab", [](const sparse::CSRMatrix& A, const NDArray& b,
                                     const NDArray* x0, double tol, int64_t maxiter, const std::string& precond) {
        auto res = sparse::bicgstab(A, b, x0, tol, maxiter, precond);
        py::dict d;
        d["x"] = res.x;
        d["iterations"] = res.iterations;
        d["residual_norm"] = res.residual_norm;
        d["converged"] = res.converged;
        return d;
    }, py::arg("A"), py::arg("b"), py::arg("x0") = nullptr, py::arg("tol") = 1e-6,
       py::arg("maxiter") = 1000, py::arg("precond") = "none");

    // Graph Neural Algebra
    m.def("sparse_graph_laplacian", &sparse::graph_laplacian, py::arg("adj"), py::arg("normalized") = true);
    m.def("sparse_gcn_norm", &sparse::gcn_norm, py::arg("adj"), py::arg("add_self_loops") = true);
    m.def("sparse_adjacency_from_edges", &sparse::adjacency_from_edges,
          py::arg("src"), py::arg("dst"), py::arg("weights") = nullptr,
          py::arg("num_nodes") = -1, py::arg("symmetric") = false);

    // ==============================================================================
    // Transformer Acceleration & LLM Serving
    // ==============================================================================

    // FlashAttention-2/3
    py::class_<transformer::FlashAttentionConfig>(m, "FlashAttentionConfig")
        .def(py::init<>())
        .def_readwrite("scale", &transformer::FlashAttentionConfig::scale)
        .def_readwrite("is_causal", &transformer::FlashAttentionConfig::is_causal)
        .def_readwrite("block_r", &transformer::FlashAttentionConfig::block_r)
        .def_readwrite("block_c", &transformer::FlashAttentionConfig::block_c)
        .def_readwrite("dropout_p", &transformer::FlashAttentionConfig::dropout_p)
        .def_readwrite("softcap", &transformer::FlashAttentionConfig::softcap);

    py::class_<transformer::FlashAttentionForwardResult>(m, "FlashAttentionForwardResult")
        .def_readonly("output", &transformer::FlashAttentionForwardResult::output)
        .def_readonly("logsumexp", &transformer::FlashAttentionForwardResult::logsumexp);

    py::class_<transformer::FlashAttentionBackwardResult>(m, "FlashAttentionBackwardResult")
        .def_readonly("grad_q", &transformer::FlashAttentionBackwardResult::grad_q)
        .def_readonly("grad_k", &transformer::FlashAttentionBackwardResult::grad_k)
        .def_readonly("grad_v", &transformer::FlashAttentionBackwardResult::grad_v);

    m.def("flash_attention_forward", &transformer::flash_attention_forward,
          py::arg("q"), py::arg("k"), py::arg("v"),
          py::arg("config") = transformer::FlashAttentionConfig{});

    m.def("flash_attention_backward", &transformer::flash_attention_backward,
          py::arg("grad_out"), py::arg("q"), py::arg("k"), py::arg("v"),
          py::arg("out"), py::arg("logsumexp"),
          py::arg("config") = transformer::FlashAttentionConfig{});

    // Rotary Position Embeddings (RoPE) & ALiBi
    py::class_<transformer::RoPEFreqs>(m, "RoPEFreqs")
        .def_readonly("cos", &transformer::RoPEFreqs::cos)
        .def_readonly("sin", &transformer::RoPEFreqs::sin);

    m.def("compute_rope_freqs", &transformer::compute_rope_freqs,
          py::arg("max_seq_len"), py::arg("dim"), py::arg("base") = 10000.0, py::arg("scale") = 1.0);

    m.def("apply_rotary_pos_emb", &transformer::apply_rotary_pos_emb,
          py::arg("x"), py::arg("cos"), py::arg("sin"), py::arg("mode") = "split_half");

    m.def("rope_backward", &transformer::rope_backward,
          py::arg("grad_out"), py::arg("cos"), py::arg("sin"), py::arg("mode") = "split_half");

    m.def("compute_alibi_bias", &transformer::compute_alibi_bias,
          py::arg("num_heads"), py::arg("seq_len_q"), py::arg("seq_len_k"), py::arg("causal") = true);

    // PagedAttention & Continuous Virtual Memory KV-Cache
    py::class_<transformer::PagedCacheConfig>(m, "PagedCacheConfig")
        .def(py::init<>())
        .def_readwrite("num_blocks", &transformer::PagedCacheConfig::num_blocks)
        .def_readwrite("block_size", &transformer::PagedCacheConfig::block_size)
        .def_readwrite("num_heads", &transformer::PagedCacheConfig::num_heads)
        .def_readwrite("head_dim", &transformer::PagedCacheConfig::head_dim)
        .def_readwrite("dtype", &transformer::PagedCacheConfig::dtype);

    py::class_<transformer::PagedKVCache, std::shared_ptr<transformer::PagedKVCache>>(m, "PagedKVCache")
        .def(py::init<const transformer::PagedCacheConfig&>(), py::arg("config"))
        .def("create_sequence", &transformer::PagedKVCache::create_sequence)
        .def("free_sequence", &transformer::PagedKVCache::free_sequence, py::arg("seq_id"))
        .def("fork_sequence", &transformer::PagedKVCache::fork_sequence, py::arg("parent_seq_id"))
        .def("append_token", &transformer::PagedKVCache::append_token, py::arg("seq_id"), py::arg("key_token"), py::arg("val_token"))
        .def("append_sequence", &transformer::PagedKVCache::append_sequence, py::arg("seq_id"), py::arg("keys"), py::arg("values"))
        .def("get_seq_length", &transformer::PagedKVCache::get_seq_length, py::arg("seq_id"))
        .def("get_block_table", &transformer::PagedKVCache::get_block_table, py::arg("seq_id"))
        .def("num_free_blocks", &transformer::PagedKVCache::num_free_blocks)
        .def("total_blocks", &transformer::PagedKVCache::total_blocks)
        .def("block_size", &transformer::PagedKVCache::block_size)
        .def("num_heads", &transformer::PagedKVCache::num_heads)
        .def("head_dim", &transformer::PagedKVCache::head_dim)
        .def("key_pool", &transformer::PagedKVCache::key_pool)
        .def("val_pool", &transformer::PagedKVCache::val_pool)
        .def("paged_attention_decode", &transformer::PagedKVCache::paged_attention_decode,
             py::arg("query"), py::arg("seq_ids"), py::arg("scale") = 0.0f);

    // Quantized KV Cache
    py::enum_<transformer::CacheQuantMode>(m, "CacheQuantMode")
        .value("None", transformer::CacheQuantMode::None)
        .value("INT8", transformer::CacheQuantMode::INT8)
        .value("FP8_E4M3", transformer::CacheQuantMode::FP8_E4M3)
        .value("FP8_E5M2", transformer::CacheQuantMode::FP8_E5M2)
        .export_values();

    py::class_<transformer::QuantizedPagedKVCache, transformer::PagedKVCache, std::shared_ptr<transformer::QuantizedPagedKVCache>>(m, "QuantizedPagedKVCache")
        .def(py::init<const transformer::PagedCacheConfig&, transformer::CacheQuantMode>(),
             py::arg("config"), py::arg("quant_mode") = transformer::CacheQuantMode::INT8)
        .def("quant_mode", &transformer::QuantizedPagedKVCache::quant_mode)
        .def("compression_ratio", &transformer::QuantizedPagedKVCache::compression_ratio)
        .def("append_token_quantized", &transformer::QuantizedPagedKVCache::append_token_quantized,
             py::arg("seq_id"), py::arg("key_token"), py::arg("val_token"))
        .def("paged_attention_decode_quantized", &transformer::QuantizedPagedKVCache::paged_attention_decode_quantized,
             py::arg("query"), py::arg("seq_ids"), py::arg("scale") = 0.0f)
        .def("key_scales", &transformer::QuantizedPagedKVCache::key_scales)
        .def("val_scales", &transformer::QuantizedPagedKVCache::val_scales);

    // Fused SwiGLU / GeGLU & Speculative Decoding
    m.def("fused_swiglu", &transformer::fused_swiglu,
          py::arg("x"), py::arg("w_gate"), py::arg("w_up"), py::arg("w_down"),
          py::arg("b_down") = nullptr);

    m.def("fused_geglu", &transformer::fused_geglu,
          py::arg("x"), py::arg("w_gate"), py::arg("w_up"), py::arg("w_down"),
          py::arg("b_down") = nullptr);

    py::class_<transformer::SpeculativeResult>(m, "SpeculativeResult")
        .def_readonly("num_accepted", &transformer::SpeculativeResult::num_accepted)
        .def_readonly("accepted_tokens", &transformer::SpeculativeResult::accepted_tokens)
        .def_readonly("bonus_token", &transformer::SpeculativeResult::bonus_token)
        .def_readonly("acceptance_rate", &transformer::SpeculativeResult::acceptance_rate);

    m.def("speculative_verify", &transformer::speculative_verify,
          py::arg("target_logits"), py::arg("draft_tokens"), py::arg("draft_probs"),
          py::arg("temperature") = 1.0, py::arg("random_seed") = 0);

    // ==============================================================================
    // Vector Search, Quantized Embeddings & Hybrid RAG
    // ==============================================================================

    // Distance Kernels & Metric Engine
    py::enum_<vector::DistanceMetric>(m, "DistanceMetric")
        .value("Cosine", vector::DistanceMetric::Cosine)
        .value("DotProduct", vector::DistanceMetric::DotProduct)
        .value("Euclidean", vector::DistanceMetric::Euclidean)
        .value("SquaredL2", vector::DistanceMetric::SquaredL2)
        .value("Manhattan", vector::DistanceMetric::Manhattan)
        .export_values();

    py::class_<vector::TopKResult>(m, "TopKResult")
        .def_readonly("indices", &vector::TopKResult::indices)
        .def_readonly("scores", &vector::TopKResult::scores);

    m.def("compute_vector_distance", &vector::compute_vector_distance,
          py::arg("u"), py::arg("v"), py::arg("metric") = vector::DistanceMetric::Cosine);

    m.def("compute_query_distances", &vector::compute_query_distances,
          py::arg("query"), py::arg("vectors"), py::arg("metric") = vector::DistanceMetric::Cosine);

    m.def("compute_pairwise_distances", &vector::compute_pairwise_distances,
          py::arg("queries"), py::arg("vectors"), py::arg("metric") = vector::DistanceMetric::Cosine);

    m.def("batch_top_k", &vector::batch_top_k,
          py::arg("queries"), py::arg("vectors"), py::arg("k"),
          py::arg("metric") = vector::DistanceMetric::Cosine,
          py::arg("filter_mask") = nullptr);

    // Product Quantization (PQ) & IVF-PQ
    py::class_<vector::ProductQuantizer, std::shared_ptr<vector::ProductQuantizer>>(m, "ProductQuantizer")
        .def(py::init<int64_t, int64_t, int64_t>(),
             py::arg("dim"), py::arg("num_subvectors"), py::arg("num_centroids") = 256)
        .def("train", &vector::ProductQuantizer::train, py::arg("vectors"), py::arg("max_iters") = 25)
        .def("is_trained", &vector::ProductQuantizer::is_trained)
        .def("encode", &vector::ProductQuantizer::encode, py::arg("vectors"))
        .def("decode", &vector::ProductQuantizer::decode, py::arg("codes"))
        .def("compute_adc_table", &vector::ProductQuantizer::compute_adc_table, py::arg("query"))
        .def("adc_distances", &vector::ProductQuantizer::adc_distances, py::arg("query"), py::arg("codes"))
        .def("compression_ratio", &vector::ProductQuantizer::compression_ratio)
        .def("centroids", &vector::ProductQuantizer::centroids)
        .def_property_readonly("dim", &vector::ProductQuantizer::dim)
        .def_property_readonly("num_subvectors", &vector::ProductQuantizer::num_subvectors)
        .def_property_readonly("sub_dim", &vector::ProductQuantizer::sub_dim)
        .def_property_readonly("num_centroids", &vector::ProductQuantizer::num_centroids);

    py::class_<vector::IVFPQIndex, std::shared_ptr<vector::IVFPQIndex>>(m, "IVFPQIndex")
        .def(py::init<int64_t, int64_t, int64_t, vector::DistanceMetric>(),
             py::arg("dim"), py::arg("nlist") = 16, py::arg("num_subvectors") = 8,
             py::arg("metric") = vector::DistanceMetric::SquaredL2)
        .def("build", &vector::IVFPQIndex::build, py::arg("vectors"), py::arg("max_iters") = 20)
        .def("search", &vector::IVFPQIndex::search,
             py::arg("queries"), py::arg("k"), py::arg("nprobe") = 4, py::arg("filter_mask") = nullptr)
        .def("compression_ratio", &vector::IVFPQIndex::compression_ratio)
        .def_property_readonly("size", &vector::IVFPQIndex::size)
        .def_property_readonly("dim", &vector::IVFPQIndex::dim)
        .def_property_readonly("nlist", &vector::IVFPQIndex::nlist)
        .def_property_readonly("num_subvectors", &vector::IVFPQIndex::num_subvectors)
        .def_property_readonly("metric", &vector::IVFPQIndex::metric);

    // HNSW Index
    py::class_<vector::HNSWConfig>(m, "HNSWConfig")
        .def(py::init<>())
        .def_readwrite("M", &vector::HNSWConfig::M)
        .def_readwrite("M0", &vector::HNSWConfig::M0)
        .def_readwrite("ef_construction", &vector::HNSWConfig::ef_construction)
        .def_readwrite("ef_search", &vector::HNSWConfig::ef_search)
        .def_readwrite("metric", &vector::HNSWConfig::metric)
        .def_readwrite("random_seed", &vector::HNSWConfig::random_seed);

    py::class_<vector::HNSWIndex, std::shared_ptr<vector::HNSWIndex>>(m, "HNSWIndex")
        .def(py::init<int64_t, const vector::HNSWConfig&>(),
             py::arg("dim"), py::arg("config") = vector::HNSWConfig{})
        .def("build", &vector::HNSWIndex::build, py::arg("vectors"))
        .def("add", &vector::HNSWIndex::add, py::arg("vector"), py::arg("id") = -1)
        .def("add_batch", &vector::HNSWIndex::add_batch, py::arg("vectors"))
        .def("search", &vector::HNSWIndex::search,
             py::arg("queries"), py::arg("k"), py::arg("ef") = -1, py::arg("filter_mask") = nullptr)
        .def_property_readonly("size", &vector::HNSWIndex::size)
        .def_property_readonly("dim", &vector::HNSWIndex::dim)
        .def_property_readonly("max_level", &vector::HNSWIndex::max_level)
        .def_property_readonly("entry_point", &vector::HNSWIndex::entry_point)
        .def_property_readonly("metric", &vector::HNSWIndex::metric);

    // Hybrid Dense-Sparse RAG Index
    py::enum_<vector::VectorFusionMode>(m, "VectorFusionMode")
        .value("RRF", vector::VectorFusionMode::RRF)
        .value("LinearCombination", vector::VectorFusionMode::LinearCombination)
        .value("DenseOnly", vector::VectorFusionMode::DenseOnly)
        .value("SparseOnly", vector::VectorFusionMode::SparseOnly);

    py::class_<vector::HybridRAGHit>(m, "VectorRAGHit")
        .def_readonly("doc_id", &vector::HybridRAGHit::doc_id)
        .def_readonly("text", &vector::HybridRAGHit::text)
        .def_readonly("dense_score", &vector::HybridRAGHit::dense_score)
        .def_readonly("sparse_score", &vector::HybridRAGHit::sparse_score)
        .def_readonly("fused_score", &vector::HybridRAGHit::fused_score)
        .def_readonly("dense_rank", &vector::HybridRAGHit::dense_rank)
        .def_readonly("sparse_rank", &vector::HybridRAGHit::sparse_rank);

    py::class_<vector::HybridRAGConfig>(m, "VectorRAGConfig")
        .def(py::init<>())
        .def_readwrite("bm25_k1", &vector::HybridRAGConfig::bm25_k1)
        .def_readwrite("bm25_b", &vector::HybridRAGConfig::bm25_b)
        .def_readwrite("mode", &vector::HybridRAGConfig::mode)
        .def_readwrite("alpha", &vector::HybridRAGConfig::alpha)
        .def_readwrite("rrf_k", &vector::HybridRAGConfig::rrf_k)
        .def_readwrite("candidate_pool", &vector::HybridRAGConfig::candidate_pool)
        .def_readwrite("metric", &vector::HybridRAGConfig::metric);

    py::class_<vector::BM25LexicalIndex, std::shared_ptr<vector::BM25LexicalIndex>>(m, "VectorBM25Index")
        .def(py::init<double, double>(), py::arg("k1") = 1.5, py::arg("b") = 0.75)
        .def("build", &vector::BM25LexicalIndex::build, py::arg("corpus"))
        .def("add_document", &vector::BM25LexicalIndex::add_document, py::arg("doc_id"), py::arg("text"))
        .def("search", [](const vector::BM25LexicalIndex& idx, const std::string& query, int64_t top_k) {
            return idx.search(query, top_k);
        }, py::arg("query"), py::arg("top_k"))
        .def_property_readonly("num_documents", &vector::BM25LexicalIndex::num_documents)
        .def_property_readonly("avg_doc_len", &vector::BM25LexicalIndex::avg_doc_len)
        .def_property_readonly("vocab_size", &vector::BM25LexicalIndex::vocab_size)
        .def_static("tokenize", &vector::BM25LexicalIndex::tokenize, py::arg("text"));

    py::class_<vector::HybridRAGIndex, std::shared_ptr<vector::HybridRAGIndex>>(m, "VectorHybridRAGIndex")
        .def(py::init<int64_t, const vector::HybridRAGConfig&>(),
             py::arg("dim"), py::arg("config") = vector::HybridRAGConfig{})
        .def("build", &vector::HybridRAGIndex::build, py::arg("documents"), py::arg("vectors"))
        .def("add", &vector::HybridRAGIndex::add, py::arg("doc_id"), py::arg("text"), py::arg("vector"))
        .def("search", &vector::HybridRAGIndex::search,
             py::arg("query_text"), py::arg("query_vector"), py::arg("k"),
             py::arg("mode") = vector::VectorFusionMode::RRF,
             py::arg("alpha") = 0.5f, py::arg("rrf_k") = 60.0f,
             py::arg("candidate_pool") = 64,
             py::arg("filter_mask") = nullptr)
        .def_property_readonly("size", &vector::HybridRAGIndex::size)
        .def_property_readonly("dim", &vector::HybridRAGIndex::dim);

    // Unified Vector Search Engine
    py::enum_<vector::IndexAlgorithm>(m, "IndexAlgorithm")
        .value("Flat", vector::IndexAlgorithm::Flat)
        .value("IVFFlat", vector::IndexAlgorithm::IVFFlat)
        .value("IVFPQ", vector::IndexAlgorithm::IVFPQ)
        .value("HNSW", vector::IndexAlgorithm::HNSW)
        .export_values();

    py::class_<vector::IndexOptions>(m, "IndexOptions")
        .def(py::init<>())
        .def_readwrite("algorithm", &vector::IndexOptions::algorithm)
        .def_readwrite("metric", &vector::IndexOptions::metric)
        .def_readwrite("nlist", &vector::IndexOptions::nlist)
        .def_readwrite("nprobe", &vector::IndexOptions::nprobe)
        .def_readwrite("num_subvectors", &vector::IndexOptions::num_subvectors)
        .def_readwrite("M", &vector::IndexOptions::M)
        .def_readwrite("ef_construction", &vector::IndexOptions::ef_construction)
        .def_readwrite("ef_search", &vector::IndexOptions::ef_search);

    py::class_<vector::UnifiedVectorIndex, std::shared_ptr<vector::UnifiedVectorIndex>>(m, "UnifiedVectorIndex")
        .def(py::init<int64_t, const vector::IndexOptions&>(),
             py::arg("dim"), py::arg("options") = vector::IndexOptions{})
        .def("build", &vector::UnifiedVectorIndex::build, py::arg("vectors"))
        .def("add", &vector::UnifiedVectorIndex::add, py::arg("vector"), py::arg("id") = -1)
        .def("add_batch", &vector::UnifiedVectorIndex::add_batch, py::arg("vectors"))
        .def("remove", &vector::UnifiedVectorIndex::remove, py::arg("id"))
        .def("search", &vector::UnifiedVectorIndex::search,
             py::arg("queries"), py::arg("k"), py::arg("filter_mask") = nullptr)
        .def_property_readonly("size", &vector::UnifiedVectorIndex::size)
        .def_property_readonly("dim", &vector::UnifiedVectorIndex::dim)
        .def_property_readonly("algorithm", &vector::UnifiedVectorIndex::algorithm)
        .def_property_readonly("metric", &vector::UnifiedVectorIndex::metric);

    // =========================================================================
    //JIT Compilation, Kernel Fusion & Computational Graph Engine
    // =========================================================================
    py::enum_<jit::JITOpCode>(m, "JITOpCode")
        .value("Input", jit::JITOpCode::Input)
        .value("Constant", jit::JITOpCode::Constant)
        .value("Add", jit::JITOpCode::Add)
        .value("Sub", jit::JITOpCode::Sub)
        .value("Mul", jit::JITOpCode::Mul)
        .value("Div", jit::JITOpCode::Div)
        .value("Mod", jit::JITOpCode::Mod)
        .value("Pow", jit::JITOpCode::Pow)
        .value("Maximum", jit::JITOpCode::Maximum)
        .value("Minimum", jit::JITOpCode::Minimum)
        .value("Neg", jit::JITOpCode::Neg)
        .value("Abs", jit::JITOpCode::Abs)
        .value("Exp", jit::JITOpCode::Exp)
        .value("Log", jit::JITOpCode::Log)
        .value("Sqrt", jit::JITOpCode::Sqrt)
        .value("Sin", jit::JITOpCode::Sin)
        .value("Cos", jit::JITOpCode::Cos)
        .value("Tanh", jit::JITOpCode::Tanh)
        .value("Relu", jit::JITOpCode::Relu)
        .value("Gelu", jit::JITOpCode::Gelu)
        .value("Silu", jit::JITOpCode::Silu)
        .value("Sigmoid", jit::JITOpCode::Sigmoid)
        .value("Where", jit::JITOpCode::Where)
        .value("FMA", jit::JITOpCode::FMA)
        .value("Clamp", jit::JITOpCode::Clamp)
        .value("Sum", jit::JITOpCode::Sum)
        .value("Mean", jit::JITOpCode::Mean)
        .value("Min", jit::JITOpCode::Min)
        .value("Max", jit::JITOpCode::Max)
        .value("Reshape", jit::JITOpCode::Reshape)
        .value("BroadcastTo", jit::JITOpCode::BroadcastTo)
        .export_values();

    py::enum_<jit::FusionPattern>(m, "FusionPattern")
        .value("Elementwise", jit::FusionPattern::Elementwise)
        .value("FusedReduction", jit::FusionPattern::FusedReduction)
        .value("Generic", jit::FusionPattern::Generic)
        .export_values();

    py::class_<jit::JITNode>(m, "JITNode")
        .def_readonly("id", &jit::JITNode::id)
        .def_readonly("op", &jit::JITNode::op)
        .def_readonly("name", &jit::JITNode::name)
        .def_readonly("inputs", &jit::JITNode::inputs)
        .def_readonly("outputs", &jit::JITNode::outputs)
        .def_readonly("shape", &jit::JITNode::shape)
        .def_readonly("dtype", &jit::JITNode::dtype)
        .def_readonly("const_val", &jit::JITNode::const_val)
        .def_readonly("is_output", &jit::JITNode::is_output)
        .def_readonly("buffer_id", &jit::JITNode::buffer_id);

    py::class_<jit::FusedGroup>(m, "FusedGroup")
        .def_readonly("group_id", &jit::FusedGroup::group_id)
        .def_readonly("pattern", &jit::FusedGroup::pattern)
        .def_readonly("node_ids", &jit::FusedGroup::node_ids)
        .def_readonly("input_node_ids", &jit::FusedGroup::input_node_ids)
        .def_readonly("output_node_ids", &jit::FusedGroup::output_node_ids)
        .def_readonly("output_shape", &jit::FusedGroup::output_shape);

    py::class_<jit::BufferAllocation>(m, "BufferAllocation")
        .def_readonly("buffer_id", &jit::BufferAllocation::buffer_id)
        .def_readonly("capacity_bytes", &jit::BufferAllocation::capacity_bytes)
        .def_readonly("assigned_nodes", &jit::BufferAllocation::assigned_nodes);

    py::class_<jit::GraphIR, std::shared_ptr<jit::GraphIR>>(m, "GraphIR")
        .def(py::init<>())
        .def("add_input", &jit::GraphIR::add_input,
             py::arg("name"), py::arg("shape"), py::arg("dtype") = DataType::Float32)
        .def("add_constant", &jit::GraphIR::add_constant,
             py::arg("val"), py::arg("shape") = std::vector<int64_t>{}, py::arg("dtype") = DataType::Float32)
        .def("add_op", &jit::GraphIR::add_op,
             py::arg("op"), py::arg("inputs"), py::arg("shape") = std::vector<int64_t>{}, py::arg("dtype") = DataType::Float32)
        .def("mark_output", &jit::GraphIR::mark_output, py::arg("node_id"))
        .def("get_outputs", &jit::GraphIR::get_outputs)
        .def("get_inputs", &jit::GraphIR::get_inputs)
        .def("get_node", &jit::GraphIR::get_node, py::arg("id"))
        .def("num_nodes", &jit::GraphIR::num_nodes)
        .def("topological_sort", &jit::GraphIR::topological_sort)
        .def("dead_code_elimination", &jit::GraphIR::dead_code_elimination)
        .def("dump_ir", &jit::GraphIR::dump_ir);

    py::class_<jit::FusionPass>(m, "FusionPass")
        .def(py::init<>())
        .def("partition", &jit::FusionPass::partition, py::arg("graph"))
        .def("dump_fusion_plan", &jit::FusionPass::dump_fusion_plan, py::arg("graph"), py::arg("groups"));

    py::class_<jit::StaticMemoryPlanner>(m, "StaticMemoryPlanner")
        .def(py::init<>())
        .def("plan", &jit::StaticMemoryPlanner::plan, py::arg("graph"), py::arg("groups"))
        .def("get_buffer_id", &jit::StaticMemoryPlanner::get_buffer_id, py::arg("node_id"))
        .def_property_readonly("total_unfused_bytes", &jit::StaticMemoryPlanner::total_unfused_bytes)
        .def_property_readonly("total_planned_bytes", &jit::StaticMemoryPlanner::total_planned_bytes)
        .def_property_readonly("memory_savings_ratio", &jit::StaticMemoryPlanner::memory_savings_ratio)
        .def_property_readonly("allocations", &jit::StaticMemoryPlanner::allocations)
        .def("dump_memory_plan", &jit::StaticMemoryPlanner::dump_memory_plan);

    py::class_<jit::CompiledKernel, std::shared_ptr<jit::CompiledKernel>>(m, "CompiledKernel")
        .def("execute", &jit::CompiledKernel::execute, py::arg("inputs"))
        .def("execute_single", &jit::CompiledKernel::execute_single, py::arg("inputs"))
        .def_property_readonly("last_execution_time_ms", &jit::CompiledKernel::last_execution_time_ms)
        .def("emit_cpp_code", &jit::CompiledKernel::emit_cpp_code)
        .def("emit_metal_msl", &jit::CompiledKernel::emit_metal_msl);

    py::class_<jit::JITCompiler>(m, "JITCompiler")
        .def_static("compile", &jit::JITCompiler::compile, py::arg("graph"))
        .def_static("emit_cpp", &jit::JITCompiler::emit_cpp, py::arg("graph"))
        .def_static("emit_metal_msl", &jit::JITCompiler::emit_metal_msl, py::arg("graph"));

    // =========================================================================
    //Multi-Modal Vision & Audio Tensor Pipeline
    // =========================================================================
    py::enum_<multimodal::WindowType>(m, "WindowType")
        .value("Hann", multimodal::WindowType::Hann)
        .value("Hamming", multimodal::WindowType::Hamming)
        .value("Blackman", multimodal::WindowType::Blackman)
        .value("Bartlett", multimodal::WindowType::Bartlett)
        .value("Kaiser", multimodal::WindowType::Kaiser)
        .export_values();

    py::enum_<multimodal::PadMode>(m, "PadMode")
        .value("Reflect", multimodal::PadMode::Reflect)
        .value("Constant", multimodal::PadMode::Constant)
        .value("Replicate", multimodal::PadMode::Replicate)
        .export_values();

    py::enum_<multimodal::InterpolationMode>(m, "InterpolationMode")
        .value("Bilinear", multimodal::InterpolationMode::Bilinear)
        .value("Bicubic", multimodal::InterpolationMode::Bicubic)
        .value("Nearest", multimodal::InterpolationMode::Nearest)
        .export_values();

    py::enum_<multimodal::GridPadMode>(m, "GridPadMode")
        .value("Zeros", multimodal::GridPadMode::Zeros)
        .value("Border", multimodal::GridPadMode::Border)
        .value("Reflection", multimodal::GridPadMode::Reflection)
        .export_values();

    py::enum_<multimodal::ColorSpace>(m, "ColorSpace")
        .value("RGB", multimodal::ColorSpace::RGB)
        .value("BGR", multimodal::ColorSpace::BGR)
        .value("Grayscale", multimodal::ColorSpace::Grayscale)
        .value("HSV", multimodal::ColorSpace::HSV)
        .value("YCbCr", multimodal::ColorSpace::YCbCr)
        .export_values();

    // Audio Windowing, STFT & ISTFT
    m.def("hann_window", &multimodal::hann_window, py::arg("window_length"), py::arg("periodic") = true);
    m.def("hamming_window", &multimodal::hamming_window, py::arg("window_length"), py::arg("periodic") = true);
    m.def("blackman_window", &multimodal::blackman_window, py::arg("window_length"), py::arg("periodic") = true);
    m.def("bartlett_window", &multimodal::bartlett_window, py::arg("window_length"));
    m.def("kaiser_window", &multimodal::kaiser_window, py::arg("window_length"), py::arg("beta") = 12.0);

    m.def("stft", &multimodal::stft,
          py::arg("signal"), py::arg("n_fft") = 512, py::arg("hop_length") = 128,
          py::arg("win_length") = -1, py::arg("window") = nullptr, py::arg("center") = true,
          py::arg("pad_mode") = multimodal::PadMode::Reflect, py::arg("normalized") = false,
          py::arg("onesided") = true);

    m.def("istft", &multimodal::istft,
          py::arg("stft_tensor"), py::arg("n_fft") = 512, py::arg("hop_length") = 128,
          py::arg("win_length") = -1, py::arg("window") = nullptr, py::arg("center") = true,
          py::arg("normalized") = false, py::arg("onesided") = true,
          py::arg("target_length") = -1);

    m.def("magnitude_spectrogram", &multimodal::magnitude_spectrogram, py::arg("stft_tensor"));
    m.def("power_spectrogram", &multimodal::power_spectrogram, py::arg("stft_tensor"));

    // Mel Filterbanks & MFCC
    m.def("mel_filterbank", &multimodal::mel_filterbank,
          py::arg("n_mels"), py::arg("n_fft"), py::arg("sample_rate") = 16000.0,
          py::arg("f_min") = 0.0, py::arg("f_max") = -1.0, py::arg("norm") = true);

    m.def("mel_spectrogram", &multimodal::mel_spectrogram,
          py::arg("spectrogram"), py::arg("mel_basis"));

    m.def("log_mel_spectrogram", &multimodal::log_mel_spectrogram,
          py::arg("mel_spec"), py::arg("eps") = 1e-6);

    m.def("mfcc", &multimodal::mfcc, py::arg("log_mel_spec"), py::arg("n_mfcc") = 13);
    m.def("compute_deltas", &multimodal::compute_deltas,
          py::arg("features"), py::arg("order") = 1, py::arg("width") = 5);

    // Spatial Transformations & Grid Sampling
    m.def("affine_grid", &multimodal::affine_grid,
          py::arg("theta"), py::arg("size"), py::arg("align_corners") = false);

    m.def("grid_sample", &multimodal::grid_sample,
          py::arg("input"), py::arg("grid"),
          py::arg("mode") = multimodal::InterpolationMode::Bilinear,
          py::arg("pad_mode") = multimodal::GridPadMode::Zeros,
          py::arg("align_corners") = false);

    m.def("resize", &multimodal::resize,
          py::arg("input"), py::arg("out_h"), py::arg("out_w"),
          py::arg("mode") = multimodal::InterpolationMode::Bilinear);

    m.def("rotate", &multimodal::rotate,
          py::arg("input"), py::arg("angle_degrees"),
          py::arg("mode") = multimodal::InterpolationMode::Bilinear);

    m.def("translate", &multimodal::translate,
          py::arg("input"), py::arg("dx"), py::arg("dy"),
          py::arg("mode") = multimodal::InterpolationMode::Bilinear);

    m.def("scale", &multimodal::scale,
          py::arg("input"), py::arg("sx"), py::arg("sy"),
          py::arg("mode") = multimodal::InterpolationMode::Bilinear);

    // Color Space Conversions & Augmentations
    m.def("convert_color", &multimodal::convert_color,
          py::arg("input"), py::arg("src"), py::arg("dst"));
    m.def("rgb_to_grayscale", &multimodal::rgb_to_grayscale, py::arg("input"));
    m.def("grayscale_to_rgb", &multimodal::grayscale_to_rgb, py::arg("input"));
    m.def("rgb_to_bgr", &multimodal::rgb_to_bgr, py::arg("input"));
    m.def("bgr_to_rgb", &multimodal::bgr_to_rgb, py::arg("input"));
    m.def("rgb_to_hsv", &multimodal::rgb_to_hsv, py::arg("input"));
    m.def("hsv_to_rgb", &multimodal::hsv_to_rgb, py::arg("input"));
    m.def("color_jitter", &multimodal::color_jitter,
          py::arg("input"), py::arg("brightness") = 0.0, py::arg("contrast") = 0.0,
          py::arg("saturation") = 0.0, py::arg("hue") = 0.0);
    m.def("normalize", &multimodal::normalize,
          py::arg("input"), py::arg("mean"), py::arg("std"));
    m.def("horizontal_flip", &multimodal::horizontal_flip, py::arg("input"));
    m.def("vertical_flip", &multimodal::vertical_flip, py::arg("input"));
    m.def("crop", &multimodal::crop,
          py::arg("input"), py::arg("top"), py::arg("left"),
          py::arg("height"), py::arg("width"));

    // Multi-Modal Dataset & DataLoader
    py::class_<multimodal::MultiModalSample>(m, "MultiModalSample")
        .def(py::init<>())
        .def_readwrite("tensors", &multimodal::MultiModalSample::tensors)
        .def_readwrite("scalar_ints", &multimodal::MultiModalSample::scalar_ints)
        .def_readwrite("scalar_floats", &multimodal::MultiModalSample::scalar_floats)
        .def_readwrite("strings", &multimodal::MultiModalSample::strings);

    py::class_<multimodal::Dataset, std::shared_ptr<multimodal::Dataset>>(m, "Dataset");

    py::class_<multimodal::TensorDataset, multimodal::Dataset, std::shared_ptr<multimodal::TensorDataset>>(m, "TensorDataset")
        .def(py::init<const std::unordered_map<std::string, std::shared_ptr<NDArray>>&>(), py::arg("tensors"))
        .def("__len__", &multimodal::TensorDataset::size)
        .def("__getitem__", &multimodal::TensorDataset::get_item, py::arg("index"));

    py::class_<multimodal::DataLoaderConfig>(m, "DataLoaderConfig")
        .def(py::init<>())
        .def_readwrite("batch_size", &multimodal::DataLoaderConfig::batch_size)
        .def_readwrite("shuffle", &multimodal::DataLoaderConfig::shuffle)
        .def_readwrite("drop_last", &multimodal::DataLoaderConfig::drop_last)
        .def_readwrite("prefetch_batches", &multimodal::DataLoaderConfig::prefetch_batches)
        .def_readwrite("seed", &multimodal::DataLoaderConfig::seed);

    py::class_<multimodal::DataLoader, std::shared_ptr<multimodal::DataLoader>>(m, "DataLoader")
        .def(py::init<std::shared_ptr<multimodal::Dataset>, const multimodal::DataLoaderConfig&>(),
             py::arg("dataset"), py::arg("config") = multimodal::DataLoaderConfig{})
        .def("reset", &multimodal::DataLoader::reset)
        .def("has_next", &multimodal::DataLoader::has_next)
        .def("next_batch", &multimodal::DataLoader::next_batch)
        .def("__len__", &multimodal::DataLoader::num_batches)
        .def_property_readonly("batch_size", &multimodal::DataLoader::batch_size)
        .def_property_readonly("num_batches", &multimodal::DataLoader::num_batches);

    // =========================================================================
    //State-Space Models (SSM/Mamba) & Sequence Algebra
    // =========================================================================
    py::enum_<mamba::ScanOp>(m, "ScanOp")
        .value("Sum", mamba::ScanOp::Sum)
        .value("Prod", mamba::ScanOp::Prod)
        .value("Min", mamba::ScanOp::Min)
        .value("Max", mamba::ScanOp::Max)
        .export_values();

    py::enum_<mamba::DiscretizeMethod>(m, "DiscretizeMethod")
        .value("ZOH", mamba::DiscretizeMethod::ZOH)
        .value("Bilinear", mamba::DiscretizeMethod::Bilinear)
        .value("Euler", mamba::DiscretizeMethod::Euler)
        .export_values();

    m.def("parallel_prefix_scan", &mamba::parallel_prefix_scan,
          py::arg("input"), py::arg("axis") = -1,
          py::arg("op") = mamba::ScanOp::Sum, py::arg("exclusive") = false);

    m.def("parallel_associative_recurrence", &mamba::parallel_associative_recurrence,
          py::arg("a"), py::arg("b"), py::arg("axis") = -1);

    m.def("discretize_A", &mamba::discretize_A,
          py::arg("delta"), py::arg("A"),
          py::arg("method") = mamba::DiscretizeMethod::ZOH);

    m.def("discretize_B", &mamba::discretize_B,
          py::arg("delta"), py::arg("A"), py::arg("B"));

    m.def("selective_scan", &mamba::selective_scan,
          py::arg("u"), py::arg("delta"), py::arg("A"), py::arg("B"), py::arg("C"),
          py::arg("D") = nullptr, py::arg("z") = nullptr, py::arg("delta_softplus") = false);

    m.def("selective_state_update", &mamba::selective_state_update,
          py::arg("state"), py::arg("u_t"), py::arg("delta_t"),
          py::arg("A"), py::arg("B_t"), py::arg("C_t"),
          py::arg("D") = nullptr, py::arg("z_t") = nullptr, py::arg("delta_softplus") = false);

    m.def("causal_conv1d", &mamba::causal_conv1d,
          py::arg("input"), py::arg("weight"),
          py::arg("bias") = nullptr, py::arg("activation") = "silu");

    m.def("causal_conv1d_update", &mamba::causal_conv1d_update,
          py::arg("x_t"), py::arg("conv_state"), py::arg("weight"),
          py::arg("bias") = nullptr, py::arg("activation") = "silu");

    py::class_<mamba::MambaConfig>(m, "MambaConfig")
        .def(py::init<>())
        .def_readwrite("d_model", &mamba::MambaConfig::d_model)
        .def_readwrite("d_state", &mamba::MambaConfig::d_state)
        .def_readwrite("d_conv", &mamba::MambaConfig::d_conv)
        .def_readwrite("expand", &mamba::MambaConfig::expand)
        .def_readwrite("dt_rank", &mamba::MambaConfig::dt_rank)
        .def_readwrite("bias", &mamba::MambaConfig::bias)
        .def_readwrite("conv_bias", &mamba::MambaConfig::conv_bias)
        .def_readwrite("dt_min", &mamba::MambaConfig::dt_min)
        .def_readwrite("dt_max", &mamba::MambaConfig::dt_max)
        .def_readwrite("dt_init_floor", &mamba::MambaConfig::dt_init_floor)
        .def_property_readonly("d_inner", &mamba::MambaConfig::d_inner);

    py::class_<mamba::MambaWeights>(m, "MambaWeights")
        .def(py::init<>())
        .def_readwrite("in_proj", &mamba::MambaWeights::in_proj)
        .def_readwrite("in_proj_bias", &mamba::MambaWeights::in_proj_bias)
        .def_readwrite("conv1d_weight", &mamba::MambaWeights::conv1d_weight)
        .def_readwrite("conv1d_bias", &mamba::MambaWeights::conv1d_bias)
        .def_readwrite("x_proj", &mamba::MambaWeights::x_proj)
        .def_readwrite("dt_proj", &mamba::MambaWeights::dt_proj)
        .def_readwrite("dt_proj_bias", &mamba::MambaWeights::dt_proj_bias)
        .def_readwrite("A_log", &mamba::MambaWeights::A_log)
        .def_readwrite("D", &mamba::MambaWeights::D)
        .def_readwrite("out_proj", &mamba::MambaWeights::out_proj)
        .def_readwrite("out_proj_bias", &mamba::MambaWeights::out_proj_bias);

    py::class_<mamba::MambaBlockState, std::shared_ptr<mamba::MambaBlockState>>(m, "MambaBlockState")
        .def(py::init<int64_t, int64_t, int64_t, int64_t>(),
             py::arg("batch_size"), py::arg("d_inner"), py::arg("d_state"), py::arg("d_conv"))
        .def("reset", &mamba::MambaBlockState::reset)
        .def_readwrite("conv_state", &mamba::MambaBlockState::conv_state)
        .def_readwrite("ssm_state", &mamba::MambaBlockState::ssm_state);

    m.def("mamba_forward", &mamba::mamba_forward,
          py::arg("hidden_states"), py::arg("config"), py::arg("weights"));

    m.def("mamba_step", &mamba::mamba_step,
          py::arg("token_state"), py::arg("block_state"), py::arg("config"), py::arg("weights"));

    // =========================================================================
    //Diffusion Models, Flow Matching & Generative Tensor Operations
    // =========================================================================
    py::enum_<diffusion::ODESolverMethod>(m, "ODESolverMethod")
        .value("Euler", diffusion::ODESolverMethod::Euler)
        .value("Midpoint", diffusion::ODESolverMethod::Midpoint)
        .value("Heun", diffusion::ODESolverMethod::Heun)
        .value("RK4", diffusion::ODESolverMethod::RK4)
        .export_values();

    py::enum_<diffusion::ScheduleType>(m, "ScheduleType")
        .value("Linear", diffusion::ScheduleType::Linear)
        .value("Cosine", diffusion::ScheduleType::Cosine)
        .value("Sigmoid", diffusion::ScheduleType::Sigmoid)
        .value("ScaledLinear", diffusion::ScheduleType::ScaledLinear)
        .export_values();

    // Continuous Flow Matching ODE Solvers & OT Interpolants
    m.def("ot_interpolate", &diffusion::ot_interpolate,
          py::arg("x0"), py::arg("x1"), py::arg("t"));
    m.def("ot_interpolate_batched", &diffusion::ot_interpolate_batched,
          py::arg("x0"), py::arg("x1"), py::arg("t"));
    m.def("ot_target_velocity", &diffusion::ot_target_velocity,
          py::arg("x0"), py::arg("x1"));
    m.def("flow_step_euler", &diffusion::flow_step_euler,
          py::arg("x"), py::arg("v"), py::arg("dt"));
    m.def("flow_step_midpoint", &diffusion::flow_step_midpoint,
          py::arg("x"), py::arg("t"), py::arg("dt"), py::arg("model_fn"));
    m.def("flow_step_heun", &diffusion::flow_step_heun,
          py::arg("x"), py::arg("t"), py::arg("dt"), py::arg("model_fn"));
    m.def("flow_step_rk4", &diffusion::flow_step_rk4,
          py::arg("x"), py::arg("t"), py::arg("dt"), py::arg("model_fn"));
    m.def("flow_integrate", &diffusion::flow_integrate,
          py::arg("x_init"), py::arg("num_steps"), py::arg("model_fn"),
          py::arg("method") = diffusion::ODESolverMethod::Midpoint,
          py::arg("t_start") = 0.0f, py::arg("t_end") = 1.0f,
          py::arg("callback") = nullptr);

    // Discrete Noise Schedules & SDE Diffusion Integrators
    py::class_<diffusion::DiffusionSchedule>(m, "DiffusionSchedule")
        .def(py::init<>())
        .def_readwrite("num_timesteps", &diffusion::DiffusionSchedule::num_timesteps)
        .def_readwrite("betas", &diffusion::DiffusionSchedule::betas)
        .def_readwrite("alphas", &diffusion::DiffusionSchedule::alphas)
        .def_readwrite("alphas_cumprod", &diffusion::DiffusionSchedule::alphas_cumprod)
        .def_readwrite("alphas_cumprod_prev", &diffusion::DiffusionSchedule::alphas_cumprod_prev)
        .def_readwrite("sqrt_alphas_cumprod", &diffusion::DiffusionSchedule::sqrt_alphas_cumprod)
        .def_readwrite("sqrt_one_minus_alphas_cumprod", &diffusion::DiffusionSchedule::sqrt_one_minus_alphas_cumprod)
        .def_readwrite("posterior_variance", &diffusion::DiffusionSchedule::posterior_variance)
        .def("get_beta", &diffusion::DiffusionSchedule::get_beta, py::arg("t"))
        .def("get_alpha", &diffusion::DiffusionSchedule::get_alpha, py::arg("t"))
        .def("get_alpha_cumprod", &diffusion::DiffusionSchedule::get_alpha_cumprod, py::arg("t"))
        .def("get_alpha_cumprod_prev", &diffusion::DiffusionSchedule::get_alpha_cumprod_prev, py::arg("t"));

    m.def("make_linear_schedule", &diffusion::make_linear_schedule,
          py::arg("num_timesteps") = 1000, py::arg("beta_start") = 1e-4f, py::arg("beta_end") = 0.02f);
    m.def("make_cosine_schedule", &diffusion::make_cosine_schedule,
          py::arg("num_timesteps") = 1000, py::arg("s") = 0.008f, py::arg("max_beta") = 0.999f);
    m.def("make_sigmoid_schedule", &diffusion::make_sigmoid_schedule,
          py::arg("num_timesteps") = 1000, py::arg("start") = -3.0f, py::arg("end") = 3.0f, py::arg("tau") = 1.0f);
    m.def("make_scaled_linear_schedule", &diffusion::make_scaled_linear_schedule,
          py::arg("num_timesteps") = 1000, py::arg("beta_start") = 0.00085f, py::arg("beta_end") = 0.012f);

    m.def("q_sample", &diffusion::q_sample,
          py::arg("x0"), py::arg("noise"), py::arg("alpha_cumprod"));
    m.def("q_sample_batched", &diffusion::q_sample_batched,
          py::arg("x0"), py::arg("noise"), py::arg("alphas_cumprod"));
    m.def("ddpm_step", &diffusion::ddpm_step,
          py::arg("x_t"), py::arg("eps_pred"), py::arg("t"), py::arg("sched"), py::arg("noise") = nullptr);
    m.def("ddim_step", &diffusion::ddim_step,
          py::arg("x_t"), py::arg("eps_pred"), py::arg("alpha_bar_t"), py::arg("alpha_bar_prev"),
          py::arg("eta") = 0.0f, py::arg("noise") = nullptr);
    m.def("apply_cfg", &diffusion::apply_cfg,
          py::arg("eps_uncond"), py::arg("eps_cond"), py::arg("guidance_scale"));

    // Spatial Cross-Attention & adaLN-Zero Modulation
    m.def("adaln_modulate", &diffusion::adaln_modulate,
          py::arg("x"), py::arg("gamma"), py::arg("beta"), py::arg("eps") = 1e-5f);
    m.def("adaln_scale_shift", &diffusion::adaln_scale_shift,
          py::arg("norm_x"), py::arg("gamma"), py::arg("beta"));
    m.def("gated_residual", &diffusion::gated_residual,
          py::arg("x"), py::arg("branch_output"), py::arg("alpha"));
    m.def("spatial_cross_attention", &diffusion::spatial_cross_attention,
          py::arg("Q"), py::arg("K"), py::arg("V"), py::arg("num_heads"),
          py::arg("scale") = -1.0f, py::arg("mask") = nullptr);
    m.def("spatial_self_attention", &diffusion::spatial_self_attention,
          py::arg("x"), py::arg("num_heads"),
          py::arg("scale") = -1.0f, py::arg("mask") = nullptr);

    // Tensor Patchification & De-Patchification
    m.def("patchify_2d", &diffusion::patchify_2d,
          py::arg("input"), py::arg("patch_h"), py::arg("patch_w"), py::arg("channels_first") = true);
    m.def("unpatchify_2d", &diffusion::unpatchify_2d,
          py::arg("patches"), py::arg("H"), py::arg("W"), py::arg("patch_h"), py::arg("patch_w"),
          py::arg("C"), py::arg("channels_first") = true);
    m.def("patchify_3d", &diffusion::patchify_3d,
          py::arg("input"), py::arg("pt"), py::arg("ph"), py::arg("pw"), py::arg("channels_first") = true);
    m.def("unpatchify_3d", &diffusion::unpatchify_3d,
          py::arg("patches"), py::arg("T"), py::arg("H"), py::arg("W"),
          py::arg("pt"), py::arg("ph"), py::arg("pw"), py::arg("C"), py::arg("channels_first") = true);
    m.def("patch_embed", &diffusion::patch_embed,
          py::arg("input"), py::arg("weight"), py::arg("bias") = nullptr,
          py::arg("patch_h") = 2, py::arg("patch_w") = 2,
          py::arg("pos_embed") = nullptr, py::arg("channels_first") = true);

    // High-Level DiffusionPipeline & Samplers
    py::class_<diffusion::DiffusionPipelineConfig>(m, "DiffusionPipelineConfig")
        .def(py::init<>())
        .def_readwrite("height", &diffusion::DiffusionPipelineConfig::height)
        .def_readwrite("width", &diffusion::DiffusionPipelineConfig::width)
        .def_readwrite("channels", &diffusion::DiffusionPipelineConfig::channels)
        .def_readwrite("patch_size", &diffusion::DiffusionPipelineConfig::patch_size)
        .def_readwrite("num_inference_steps", &diffusion::DiffusionPipelineConfig::num_inference_steps)
        .def_readwrite("guidance_scale", &diffusion::DiffusionPipelineConfig::guidance_scale)
        .def_readwrite("scheduler_type", &diffusion::DiffusionPipelineConfig::scheduler_type)
        .def_readwrite("ode_method", &diffusion::DiffusionPipelineConfig::ode_method)
        .def_readwrite("eta", &diffusion::DiffusionPipelineConfig::eta);

    py::class_<diffusion::FlowMatchingSampler>(m, "FlowMatchingSampler")
        .def(py::init<diffusion::ODESolverMethod>(), py::arg("method") = diffusion::ODESolverMethod::Midpoint)
        .def_property("method", &diffusion::FlowMatchingSampler::method, &diffusion::FlowMatchingSampler::set_method)
        .def("sample", &diffusion::FlowMatchingSampler::sample,
             py::arg("x_init"), py::arg("num_steps"), py::arg("velocity_fn"),
             py::arg("guidance_scale") = 1.0f, py::arg("cond") = nullptr,
             py::arg("uncond") = nullptr, py::arg("callback") = nullptr,
             py::arg("t_start") = 0.0f, py::arg("t_end") = 1.0f);

    py::class_<diffusion::DiffusionSampler>(m, "DiffusionSampler")
        .def(py::init<>())
        .def("sample_ddim", &diffusion::DiffusionSampler::sample_ddim,
             py::arg("x_init"), py::arg("timesteps"), py::arg("sched"), py::arg("eps_fn"),
             py::arg("guidance_scale") = 1.0f, py::arg("cond") = nullptr,
             py::arg("uncond") = nullptr, py::arg("eta") = 0.0f,
             py::arg("callback") = nullptr)
        .def("sample_ddpm", &diffusion::DiffusionSampler::sample_ddpm,
             py::arg("x_init"), py::arg("sched"), py::arg("eps_fn"),
             py::arg("guidance_scale") = 1.0f, py::arg("cond") = nullptr,
             py::arg("uncond") = nullptr, py::arg("callback") = nullptr);

    // =========================================================================
    //Advanced Low-Bit Quantization & Weight-Only Kernels
    // =========================================================================
    py::enum_<quant::QuantMethod>(m, "QuantMethod")
        .value("AWQ", quant::QuantMethod::AWQ)
        .value("GPTQ", quant::QuantMethod::GPTQ)
        .value("SmoothQuant", quant::QuantMethod::SmoothQuant)
        .value("GGUF", quant::QuantMethod::GGUF)
        .export_values();

    py::class_<quant::AWQQuantResult>(m, "AWQQuantResult")
        .def(py::init<>())
        .def_readwrite("qweight", &quant::AWQQuantResult::qweight)
        .def_readwrite("scales", &quant::AWQQuantResult::scales)
        .def_readwrite("zeros", &quant::AWQQuantResult::zeros)
        .def_readwrite("channel_scales", &quant::AWQQuantResult::channel_scales)
        .def_readwrite("bits", &quant::AWQQuantResult::bits)
        .def_readwrite("group_size", &quant::AWQQuantResult::group_size)
        .def_readwrite("in_features", &quant::AWQQuantResult::in_features)
        .def_readwrite("out_features", &quant::AWQQuantResult::out_features);

    py::class_<quant::GPTQQuantResult>(m, "GPTQQuantResult")
        .def(py::init<>())
        .def_readwrite("qweight", &quant::GPTQQuantResult::qweight)
        .def_readwrite("scales", &quant::GPTQQuantResult::scales)
        .def_readwrite("zeros", &quant::GPTQQuantResult::zeros)
        .def_readwrite("bits", &quant::GPTQQuantResult::bits)
        .def_readwrite("group_size", &quant::GPTQQuantResult::group_size)
        .def_readwrite("in_features", &quant::GPTQQuantResult::in_features)
        .def_readwrite("out_features", &quant::GPTQQuantResult::out_features);

    py::class_<quant::SmoothQuantResult>(m, "SmoothQuantResult")
        .def(py::init<>())
        .def_readwrite("smoothed_W", &quant::SmoothQuantResult::smoothed_W)
        .def_readwrite("smoothing_scales", &quant::SmoothQuantResult::smoothing_scales)
        .def_readwrite("W_int8", &quant::SmoothQuantResult::W_int8)
        .def_readwrite("W_scales", &quant::SmoothQuantResult::W_scales);

    py::class_<quant::QuantizedLinearWeights>(m, "QuantizedLinearWeights")
        .def(py::init<>())
        .def_readwrite("qweight", &quant::QuantizedLinearWeights::qweight)
        .def_readwrite("scales", &quant::QuantizedLinearWeights::scales)
        .def_readwrite("zeros", &quant::QuantizedLinearWeights::zeros)
        .def_readwrite("bias", &quant::QuantizedLinearWeights::bias)
        .def_readwrite("in_features", &quant::QuantizedLinearWeights::in_features)
        .def_readwrite("out_features", &quant::QuantizedLinearWeights::out_features)
        .def_readwrite("bits", &quant::QuantizedLinearWeights::bits)
        .def_readwrite("group_size", &quant::QuantizedLinearWeights::group_size)
        .def_readwrite("method", &quant::QuantizedLinearWeights::method);

    py::class_<quant::QuantizedModelArchive>(m, "QuantizedModelArchive")
        .def(py::init<>())
        .def("add_layer", &quant::QuantizedModelArchive::add_layer, py::arg("name"), py::arg("layer"))
        .def("get_layer", &quant::QuantizedModelArchive::get_layer, py::arg("name"))
        .def("has_layer", &quant::QuantizedModelArchive::has_layer, py::arg("name"))
        .def("layer_names", &quant::QuantizedModelArchive::layer_names)
        .def("num_layers", &quant::QuantizedModelArchive::num_layers);

    // AWQ
    m.def("awq_profile_activations", &quant::awq_profile_activations,
          py::arg("X"), py::arg("top_k_ratio") = 0.01f);
    m.def("awq_compute_scale_factors", &quant::awq_compute_scale_factors,
          py::arg("W"), py::arg("s_X"), py::arg("alpha") = 0.5f, py::arg("group_size") = 128);
    m.def("awq_quantize", &quant::awq_quantize,
          py::arg("W"), py::arg("channel_scales"), py::arg("bits") = 4, py::arg("group_size") = 128);
    m.def("awq_quantize_layer", &quant::awq_quantize_layer,
          py::arg("W"), py::arg("X_calib"), py::arg("bits") = 4, py::arg("group_size") = 128, py::arg("alpha") = 0.5f);

    // GPTQ
    m.def("gptq_compute_hessian", &quant::gptq_compute_hessian,
          py::arg("X"));
    m.def("gptq_invert_hessian", &quant::gptq_invert_hessian,
          py::arg("H"), py::arg("damping") = 0.01f);
    m.def("gptq_quantize", &quant::gptq_quantize,
          py::arg("W"), py::arg("H"), py::arg("bits") = 4, py::arg("group_size") = 128, py::arg("damping") = 0.01f);
    m.def("gptq_quantize_layer", &quant::gptq_quantize_layer,
          py::arg("W"), py::arg("X_calib"), py::arg("bits") = 4, py::arg("group_size") = 128, py::arg("damping") = 0.01f);

    // SmoothQuant
    m.def("smoothquant_compute_scales", &quant::smoothquant_compute_scales,
          py::arg("act_max"), py::arg("weight_max"), py::arg("alpha") = 0.5f);
    m.def("smoothquant_transform", &quant::smoothquant_transform,
          py::arg("X"), py::arg("W"), py::arg("scales"));
    m.def("quantize_int8_per_tensor", &quant::quantize_int8_per_tensor,
          py::arg("X"));
    m.def("quantize_int8_per_channel", &quant::quantize_int8_per_channel,
          py::arg("W"));
    m.def("w8a8_gemm", &quant::w8a8_gemm,
          py::arg("X_int8"), py::arg("W_int8"), py::arg("x_scale"), py::arg("w_scales"), py::arg("bias") = nullptr);

    // GEMV Micro-Kernels & Packing
    m.def("pack_int4", &quant::pack_int4, py::arg("int_tensor"));
    m.def("unpack_int4", &quant::unpack_int4, py::arg("packed_tensor"), py::arg("original_k"));
    m.def("pack_int2", &quant::pack_int2, py::arg("int_tensor"));
    m.def("unpack_int2", &quant::unpack_int2, py::arg("packed_tensor"), py::arg("original_k"));
    m.def("pack_int3", &quant::pack_int3, py::arg("int_tensor"));
    m.def("unpack_int3", &quant::unpack_int3, py::arg("packed_tensor"), py::arg("original_k"));

    m.def("gemv_int4", &quant::gemv_int4,
          py::arg("x"), py::arg("packed_w"), py::arg("scales"), py::arg("zeros") = nullptr,
          py::arg("group_size") = 128, py::arg("bias") = nullptr);
    m.def("gemv_int3", &quant::gemv_int3,
          py::arg("x"), py::arg("packed_w"), py::arg("scales"), py::arg("zeros") = nullptr,
          py::arg("group_size") = 128, py::arg("bias") = nullptr);
    m.def("gemv_int2", &quant::gemv_int2,
          py::arg("x"), py::arg("packed_w"), py::arg("scales"), py::arg("zeros") = nullptr,
          py::arg("group_size") = 128, py::arg("bias") = nullptr);
    m.def("gemv_lowbit", &quant::gemv_lowbit,
          py::arg("x"), py::arg("packed_w"), py::arg("scales"), py::arg("zeros") = nullptr,
          py::arg("bits") = 4, py::arg("group_size") = 128, py::arg("bias") = nullptr);

    // Serving & Loader
    m.def("quantized_linear_forward", &quant::quantized_linear_forward,
          py::arg("x"), py::arg("weights"));

    // =========================================================================
    // RLHF, DPO & Model Alignment
    // =========================================================================

    // Sequence Log-Likelihood
    py::class_<rlhf::SequenceLogProbResult>(m, "SequenceLogProbResult")
        .def(py::init<>())
        .def_readwrite("token_log_probs", &rlhf::SequenceLogProbResult::token_log_probs)
        .def_readwrite("sequence_log_prob", &rlhf::SequenceLogProbResult::sequence_log_prob)
        .def_readwrite("sequence_lengths", &rlhf::SequenceLogProbResult::sequence_lengths)
        .def_readwrite("average_entropy", &rlhf::SequenceLogProbResult::average_entropy);

    m.def("compute_sequence_log_probs", &rlhf::compute_sequence_log_probs,
          py::arg("logits"), py::arg("targets"), py::arg("mask") = nullptr, py::arg("label_smoothing") = 0.0f);
    m.def("masked_cross_entropy_loss", &rlhf::masked_cross_entropy_loss,
          py::arg("logits"), py::arg("targets"), py::arg("mask") = nullptr, py::arg("label_smoothing") = 0.0f);
    m.def("compute_token_entropy", &rlhf::compute_token_entropy,
          py::arg("logits"));

    // DPO
    py::enum_<rlhf::DPOLossType>(m, "DPOLossType")
        .value("Sigmoid", rlhf::DPOLossType::Sigmoid)
        .value("Hinge", rlhf::DPOLossType::Hinge)
        .value("IPO", rlhf::DPOLossType::IPO)
        .value("KTO", rlhf::DPOLossType::KTO)
        .export_values();

    py::class_<rlhf::DPOResult>(m, "DPOResult")
        .def(py::init<>())
        .def_readwrite("loss", &rlhf::DPOResult::loss)
        .def_readwrite("chosen_rewards", &rlhf::DPOResult::chosen_rewards)
        .def_readwrite("rejected_rewards", &rlhf::DPOResult::rejected_rewards)
        .def_readwrite("reward_margin", &rlhf::DPOResult::reward_margin)
        .def_readwrite("accuracy", &rlhf::DPOResult::accuracy)
        .def_readwrite("mean_loss", &rlhf::DPOResult::mean_loss)
        .def_readwrite("mean_accuracy", &rlhf::DPOResult::mean_accuracy)
        .def_readwrite("mean_reward_margin", &rlhf::DPOResult::mean_reward_margin);

    m.def("compute_dpo_loss", &rlhf::compute_dpo_loss,
          py::arg("pi_chosen_logps"), py::arg("pi_rejected_logps"),
          py::arg("ref_chosen_logps"), py::arg("ref_rejected_logps"),
          py::arg("beta") = 0.1f, py::arg("label_smoothing") = 0.0f,
          py::arg("loss_type") = rlhf::DPOLossType::Sigmoid);
    m.def("dpo_loss_backward", &rlhf::dpo_loss_backward,
          py::arg("pi_chosen_logps"), py::arg("pi_rejected_logps"),
          py::arg("ref_chosen_logps"), py::arg("ref_rejected_logps"),
          py::arg("beta") = 0.1f, py::arg("label_smoothing") = 0.0f,
          py::arg("loss_type") = rlhf::DPOLossType::Sigmoid);

    // GAE
    py::class_<rlhf::GAEResult>(m, "GAEResult")
        .def(py::init<>())
        .def_readwrite("advantages", &rlhf::GAEResult::advantages)
        .def_readwrite("returns", &rlhf::GAEResult::returns)
        .def_readwrite("td_errors", &rlhf::GAEResult::td_errors);

    m.def("compute_gae", &rlhf::compute_gae,
          py::arg("rewards"), py::arg("values"), py::arg("next_values") = nullptr,
          py::arg("dones") = nullptr, py::arg("mask") = nullptr,
          py::arg("gamma") = 0.99f, py::arg("lambda_") = 0.95f, py::arg("normalize") = true);

    // PPO
    py::class_<rlhf::PPOResult>(m, "PPOResult")
        .def(py::init<>())
        .def_readwrite("total_loss", &rlhf::PPOResult::total_loss)
        .def_readwrite("policy_loss", &rlhf::PPOResult::policy_loss)
        .def_readwrite("value_loss", &rlhf::PPOResult::value_loss)
        .def_readwrite("entropy", &rlhf::PPOResult::entropy)
        .def_readwrite("approx_kl", &rlhf::PPOResult::approx_kl)
        .def_readwrite("clip_fraction", &rlhf::PPOResult::clip_fraction)
        .def_readwrite("mean_policy_loss", &rlhf::PPOResult::mean_policy_loss)
        .def_readwrite("mean_value_loss", &rlhf::PPOResult::mean_value_loss)
        .def_readwrite("mean_entropy", &rlhf::PPOResult::mean_entropy)
        .def_readwrite("mean_approx_kl", &rlhf::PPOResult::mean_approx_kl)
        .def_readwrite("mean_clip_frac", &rlhf::PPOResult::mean_clip_frac);

    m.def("compute_ppo_loss", &rlhf::compute_ppo_loss,
          py::arg("log_probs"), py::arg("old_log_probs"), py::arg("advantages"),
          py::arg("values"), py::arg("returns"), py::arg("old_values") = nullptr,
          py::arg("mask") = nullptr, py::arg("clip_range") = 0.2f,
          py::arg("vf_clip_range") = 0.2f, py::arg("vf_coef") = 0.5f,
          py::arg("ent_coef") = 0.01f);
    m.def("compute_kl_divergence", &rlhf::compute_kl_divergence,
          py::arg("log_probs"), py::arg("ref_log_probs"),
          py::arg("mask") = nullptr, py::arg("use_k3_estimator") = false);

    // RLHF Trainer & Coordinator
    py::class_<rlhf::RLHFConfig>(m, "RLHFConfig")
        .def(py::init<>())
        .def_readwrite("beta", &rlhf::RLHFConfig::beta)
        .def_readwrite("gamma", &rlhf::RLHFConfig::gamma)
        .def_readwrite("gae_lambda", &rlhf::RLHFConfig::gae_lambda)
        .def_readwrite("clip_range", &rlhf::RLHFConfig::clip_range)
        .def_readwrite("vf_clip_range", &rlhf::RLHFConfig::vf_clip_range)
        .def_readwrite("vf_coef", &rlhf::RLHFConfig::vf_coef)
        .def_readwrite("ent_coef", &rlhf::RLHFConfig::ent_coef)
        .def_readwrite("learning_rate", &rlhf::RLHFConfig::learning_rate)
        .def_readwrite("ppo_epochs", &rlhf::RLHFConfig::ppo_epochs)
        .def_readwrite("batch_size", &rlhf::RLHFConfig::batch_size)
        .def_readwrite("mini_batch_size", &rlhf::RLHFConfig::mini_batch_size)
        .def_readwrite("normalize_advantages", &rlhf::RLHFConfig::normalize_advantages);

    py::class_<rlhf::RLHFCoordinator::PPORolloutResult>(m, "PPORolloutResult")
        .def_readwrite("gae", &rlhf::RLHFCoordinator::PPORolloutResult::gae)
        .def_readwrite("ppo", &rlhf::RLHFCoordinator::PPORolloutResult::ppo);

    py::class_<rlhf::RLHFCoordinator>(m, "RLHFCoordinator")
        .def(py::init<const rlhf::RLHFConfig&>(), py::arg("config") = rlhf::RLHFConfig{})
        .def("dpo_step", &rlhf::RLHFCoordinator::dpo_step,
             py::arg("pi_chosen_logps"), py::arg("pi_rejected_logps"),
             py::arg("ref_chosen_logps"), py::arg("ref_rejected_logps"),
             py::arg("loss_type") = rlhf::DPOLossType::Sigmoid)
        .def("process_ppo_rollout", &rlhf::RLHFCoordinator::process_ppo_rollout,
             py::arg("log_probs"), py::arg("old_log_probs"), py::arg("rewards"),
             py::arg("values"), py::arg("next_values") = nullptr,
             py::arg("dones") = nullptr, py::arg("mask") = nullptr)
        .def_property_readonly("config", [](const rlhf::RLHFCoordinator& self) { return self.config(); });

    // =========================================================================
    // Autonomous Native Query Optimizer & Adaptive Execution
    // =========================================================================

    // Sketches
    py::class_<optimizer::HyperLogLog64>(m, "HyperLogLog64")
        .def(py::init<uint8_t>(), py::arg("precision") = 12)
        .def("add_int64", &optimizer::HyperLogLog64::add_int64, py::arg("val"))
        .def("add_double", &optimizer::HyperLogLog64::add_double, py::arg("val"))
        .def("add_string", &optimizer::HyperLogLog64::add_string, py::arg("str"))
        .def("add_column", &optimizer::HyperLogLog64::add_column, py::arg("col"))
        .def("add_table_column", &optimizer::HyperLogLog64::add_table_column, py::arg("table"), py::arg("col_name"))
        .def("estimate_cardinality", &optimizer::HyperLogLog64::estimate_cardinality)
        .def("merge", &optimizer::HyperLogLog64::merge, py::arg("other"))
        .def_static("compute_union", &optimizer::HyperLogLog64::compute_union, py::arg("a"), py::arg("b"))
        .def_static("estimate_intersection", &optimizer::HyperLogLog64::estimate_intersection, py::arg("a"), py::arg("b"))
        .def_static("estimate_jaccard", &optimizer::HyperLogLog64::estimate_jaccard, py::arg("a"), py::arg("b"))
        .def_property_readonly("precision", &optimizer::HyperLogLog64::precision)
        .def_property_readonly("num_registers", &optimizer::HyperLogLog64::num_registers)
        .def_property_readonly("standard_error", &optimizer::HyperLogLog64::standard_error)
        .def("clear", &optimizer::HyperLogLog64::clear);

    py::class_<optimizer::HeavyHitter>(m, "HeavyHitter")
        .def_readonly("key", &optimizer::HeavyHitter::key)
        .def_readonly("hash", &optimizer::HeavyHitter::hash)
        .def_readonly("estimated_frequency", &optimizer::HeavyHitter::estimated_frequency);

    py::class_<optimizer::CountMinSketch64>(m, "CountMinSketch64")
        .def(py::init<size_t, size_t, bool>(),
             py::arg("width") = 2048, py::arg("depth") = 5, py::arg("conservative") = true)
        .def("update_string", &optimizer::CountMinSketch64::update_string, py::arg("str"), py::arg("count") = 1)
        .def("update_int64", &optimizer::CountMinSketch64::update_int64, py::arg("val"), py::arg("count") = 1)
        .def("update_column", &optimizer::CountMinSketch64::update_column, py::arg("col"))
        .def("estimate_string", &optimizer::CountMinSketch64::estimate_string, py::arg("str"))
        .def("estimate_int64", &optimizer::CountMinSketch64::estimate_int64, py::arg("val"))
        .def_static("inner_product", &optimizer::CountMinSketch64::inner_product, py::arg("a"), py::arg("b"))
        .def("get_heavy_hitters", &optimizer::CountMinSketch64::get_heavy_hitters, py::arg("threshold_ratio") = 0.01)
        .def("merge", &optimizer::CountMinSketch64::merge, py::arg("other"))
        .def_property_readonly("width", &optimizer::CountMinSketch64::width)
        .def_property_readonly("depth", &optimizer::CountMinSketch64::depth)
        .def_property_readonly("total_count", &optimizer::CountMinSketch64::total_count)
        .def_property_readonly("is_conservative", &optimizer::CountMinSketch64::is_conservative)
        .def("clear", &optimizer::CountMinSketch64::clear);

    // Join Order Optimizer
    py::enum_<optimizer::PhysicalJoinType>(m, "PhysicalJoinType")
        .value("Scan", optimizer::PhysicalJoinType::Scan)
        .value("HashJoinBuildLeft", optimizer::PhysicalJoinType::HashJoinBuildLeft)
        .value("HashJoinBuildRight", optimizer::PhysicalJoinType::HashJoinBuildRight)
        .value("BroadcastHashJoin", optimizer::PhysicalJoinType::BroadcastHashJoin)
        .value("SortMergeJoin", optimizer::PhysicalJoinType::SortMergeJoin)
        .value("CrossJoin", optimizer::PhysicalJoinType::CrossJoin)
        .export_values();

    py::class_<optimizer::JoinTable>(m, "JoinTable")
        .def(py::init<uint32_t, std::string, double, double>(),
             py::arg("id") = 0, py::arg("name") = "", py::arg("estimated_rows") = 1000.0, py::arg("row_width_bytes") = 64.0)
        .def_readwrite("id", &optimizer::JoinTable::id)
        .def_readwrite("name", &optimizer::JoinTable::name)
        .def_readwrite("estimated_rows", &optimizer::JoinTable::estimated_rows)
        .def_readwrite("row_width_bytes", &optimizer::JoinTable::row_width_bytes);

    py::class_<optimizer::JoinPredicate>(m, "JoinPredicate")
        .def(py::init<uint32_t, std::string, uint32_t, std::string, double>(),
             py::arg("left_table") = 0, py::arg("left_col") = "",
             py::arg("right_table") = 0, py::arg("right_col") = "",
             py::arg("selectivity") = 0.05)
        .def_readwrite("left_table", &optimizer::JoinPredicate::left_table)
        .def_readwrite("left_col", &optimizer::JoinPredicate::left_col)
        .def_readwrite("right_table", &optimizer::JoinPredicate::right_table)
        .def_readwrite("right_col", &optimizer::JoinPredicate::right_col)
        .def_readwrite("selectivity", &optimizer::JoinPredicate::selectivity);

    py::class_<optimizer::CostModelConfig>(m, "CostModelConfig")
        .def(py::init<>())
        .def_readwrite("cpu_hash_cost_ns", &optimizer::CostModelConfig::cpu_hash_cost_ns)
        .def_readwrite("cpu_probe_cost_ns", &optimizer::CostModelConfig::cpu_probe_cost_ns)
        .def_readwrite("cpu_comp_cost_ns", &optimizer::CostModelConfig::cpu_comp_cost_ns)
        .def_readwrite("mem_bandwidth_gb_s", &optimizer::CostModelConfig::mem_bandwidth_gb_s)
        .def_readwrite("broadcast_threshold_rows", &optimizer::CostModelConfig::broadcast_threshold_rows)
        .def_readwrite("cross_join_penalty", &optimizer::CostModelConfig::cross_join_penalty);

    py::class_<optimizer::PlanNode, std::shared_ptr<optimizer::PlanNode>>(m, "PlanNode")
        .def_readwrite("subset_mask", &optimizer::PlanNode::subset_mask)
        .def_readwrite("op", &optimizer::PlanNode::op)
        .def_readwrite("table_name", &optimizer::PlanNode::table_name)
        .def_readwrite("estimated_rows", &optimizer::PlanNode::estimated_rows)
        .def_readwrite("total_cost", &optimizer::PlanNode::total_cost)
        .def_readwrite("left", &optimizer::PlanNode::left)
        .def_readwrite("right", &optimizer::PlanNode::right)
        .def("explain", &optimizer::PlanNode::explain, py::arg("depth") = 0);

    py::class_<optimizer::DPJoinOptimizer>(m, "DPJoinOptimizer")
        .def(py::init<optimizer::CostModelConfig>(), py::arg("config") = optimizer::CostModelConfig{})
        .def("add_table", &optimizer::DPJoinOptimizer::add_table,
             py::arg("name"), py::arg("estimated_rows"), py::arg("row_width_bytes") = 64.0)
        .def("add_predicate", &optimizer::DPJoinOptimizer::add_predicate,
             py::arg("left_table"), py::arg("left_col"),
             py::arg("right_table"), py::arg("right_col"),
             py::arg("selectivity") = 0.05)
        .def("optimize", &optimizer::DPJoinOptimizer::optimize)
        .def("clear", &optimizer::DPJoinOptimizer::clear)
        .def_property_readonly("tables", &optimizer::DPJoinOptimizer::tables)
        .def_property_readonly("predicates", &optimizer::DPJoinOptimizer::predicates);

    // Adaptive Query Execution (AQE)
    py::class_<optimizer::PartitionMetric>(m, "PartitionMetric")
        .def(py::init<uint32_t, uint64_t, uint64_t, bool>(),
             py::arg("partition_id") = 0, py::arg("row_count") = 0,
             py::arg("byte_size") = 0, py::arg("is_skewed") = false)
        .def_readwrite("partition_id", &optimizer::PartitionMetric::partition_id)
        .def_readwrite("row_count", &optimizer::PartitionMetric::row_count)
        .def_readwrite("byte_size", &optimizer::PartitionMetric::byte_size)
        .def_readwrite("is_skewed", &optimizer::PartitionMetric::is_skewed);

    py::class_<optimizer::StageMetrics>(m, "StageMetrics")
        .def(py::init<>())
        .def_readwrite("stage_id", &optimizer::StageMetrics::stage_id)
        .def_readwrite("stage_name", &optimizer::StageMetrics::stage_name)
        .def_readwrite("total_rows", &optimizer::StageMetrics::total_rows)
        .def_readwrite("total_bytes", &optimizer::StageMetrics::total_bytes)
        .def_readwrite("partitions", &optimizer::StageMetrics::partitions)
        .def_readwrite("execution_time_ms", &optimizer::StageMetrics::execution_time_ms);

    py::enum_<optimizer::AdaptiveActionType>(m, "AdaptiveActionType")
        .value("None", optimizer::AdaptiveActionType::None)
        .value("ConvertToBroadcastJoin", optimizer::AdaptiveActionType::ConvertToBroadcastJoin)
        .value("SplitSkewedPartition", optimizer::AdaptiveActionType::SplitSkewedPartition)
        .value("CoalesceSmallPartitions", optimizer::AdaptiveActionType::CoalesceSmallPartitions)
        .export_values();

    py::class_<optimizer::AdaptivePlanUpdate>(m, "AdaptivePlanUpdate")
        .def_readwrite("action", &optimizer::AdaptivePlanUpdate::action)
        .def_readwrite("stage_id", &optimizer::AdaptivePlanUpdate::stage_id)
        .def_readwrite("description", &optimizer::AdaptivePlanUpdate::description)
        .def_readwrite("new_join_op", &optimizer::AdaptivePlanUpdate::new_join_op)
        .def_readwrite("affected_partitions", &optimizer::AdaptivePlanUpdate::affected_partitions)
        .def_readwrite("num_splits", &optimizer::AdaptivePlanUpdate::num_splits);

    py::class_<optimizer::ExecutionTask>(m, "ExecutionTask")
        .def_readwrite("task_id", &optimizer::ExecutionTask::task_id)
        .def_readwrite("stage_id", &optimizer::ExecutionTask::stage_id)
        .def_readwrite("source_partitions", &optimizer::ExecutionTask::source_partitions)
        .def_readwrite("estimated_rows", &optimizer::ExecutionTask::estimated_rows)
        .def_readwrite("is_subpartition", &optimizer::ExecutionTask::is_subpartition)
        .def_readwrite("subpartition_index", &optimizer::ExecutionTask::subpartition_index)
        .def_readwrite("total_subpartitions", &optimizer::ExecutionTask::total_subpartitions);

    py::class_<optimizer::AQECoordinator>(m, "AQECoordinator")
        .def(py::init<uint64_t, uint64_t, double, uint64_t, uint64_t>(),
             py::arg("broadcast_threshold_bytes") = 10 * 1024 * 1024,
             py::arg("broadcast_threshold_rows") = 50000,
             py::arg("skew_factor") = 2.5,
             py::arg("min_skew_rows") = 10000,
             py::arg("target_partition_bytes") = 64 * 1024 * 1024)
        .def("register_stage", &optimizer::AQECoordinator::register_stage, py::arg("stage_id"), py::arg("name"))
        .def("record_stage_completion", &optimizer::AQECoordinator::record_stage_completion, py::arg("metrics"))
        .def("check_join_strategy_conversion", &optimizer::AQECoordinator::check_join_strategy_conversion,
             py::arg("build_stage_id"), py::arg("current_join_type"))
        .def("detect_and_split_skew", &optimizer::AQECoordinator::detect_and_split_skew, py::arg("stage_id"))
        .def("coalesce_partitions", &optimizer::AQECoordinator::coalesce_partitions, py::arg("stage_id"))
        .def("schedule_next_stage_tasks", &optimizer::AQECoordinator::schedule_next_stage_tasks, py::arg("stage_id"))
        .def("reset", &optimizer::AQECoordinator::reset);

    // Self-Tuning Secondary Indices & Automatic Materialized Views
    py::class_<optimizer::BitSlicedIndex>(m, "BitSlicedIndex")
        .def(py::init<uint8_t>(), py::arg("bit_width") = 32)
        .def("build", &optimizer::BitSlicedIndex::build, py::arg("col"))
        .def("build_from_numpy", [](optimizer::BitSlicedIndex& self, py::array_t<uint32_t> arr) {
            py::buffer_info info = arr.request();
            if (info.ndim != 1) throw std::runtime_error("Array must be 1D uint32");
            self.build_from_uint32(static_cast<const uint32_t*>(info.ptr), info.shape[0]);
        }, py::arg("array"))
        .def("build_from_list", [](optimizer::BitSlicedIndex& self, const std::vector<uint32_t>& list) {
            self.build_from_uint32(list.data(), list.size());
        }, py::arg("values"))
        .def("evaluate_equal", &optimizer::BitSlicedIndex::evaluate_equal, py::arg("value"))
        .def("evaluate_less_than", &optimizer::BitSlicedIndex::evaluate_less_than, py::arg("value"))
        .def("evaluate_less_equal", &optimizer::BitSlicedIndex::evaluate_less_equal, py::arg("value"))
        .def("evaluate_greater_than", &optimizer::BitSlicedIndex::evaluate_greater_than, py::arg("value"))
        .def("evaluate_greater_equal", &optimizer::BitSlicedIndex::evaluate_greater_equal, py::arg("value"))
        .def("evaluate_between", &optimizer::BitSlicedIndex::evaluate_between, py::arg("low"), py::arg("high"))
        .def("compute_sum", &optimizer::BitSlicedIndex::compute_sum, py::arg("mask"))
        .def("compute_sum_all", &optimizer::BitSlicedIndex::compute_sum_all)
        .def_property_readonly("num_rows", &optimizer::BitSlicedIndex::num_rows)
        .def_property_readonly("bit_width", &optimizer::BitSlicedIndex::bit_width)
        .def_property_readonly("memory_bytes", &optimizer::BitSlicedIndex::memory_bytes);

    py::class_<optimizer::GroupByPattern>(m, "GroupByPattern")
        .def_readwrite("table_name", &optimizer::GroupByPattern::table_name)
        .def_readwrite("group_col", &optimizer::GroupByPattern::group_col)
        .def_readwrite("agg_col", &optimizer::GroupByPattern::agg_col)
        .def_readwrite("agg_op", &optimizer::GroupByPattern::agg_op)
        .def_readwrite("frequency", &optimizer::GroupByPattern::frequency);

    py::class_<optimizer::WorkloadAnalyzer>(m, "WorkloadAnalyzer")
        .def(py::init<>())
        .def("record_filter", &optimizer::WorkloadAnalyzer::record_filter,
             py::arg("table"), py::arg("col"), py::arg("op"), py::arg("sel"))
        .def("record_group_by", &optimizer::WorkloadAnalyzer::record_group_by,
             py::arg("table"), py::arg("group_col"), py::arg("agg_col"), py::arg("agg_op"))
        .def("recommend_indices", &optimizer::WorkloadAnalyzer::recommend_indices,
             py::arg("table"), py::arg("min_frequency") = 5)
        .def("recommend_materialized_views", &optimizer::WorkloadAnalyzer::recommend_materialized_views,
             py::arg("table"), py::arg("min_frequency") = 3)
        .def("clear", &optimizer::WorkloadAnalyzer::clear);

    py::class_<optimizer::ViewDefinition>(m, "ViewDefinition")
        .def(py::init<std::string, std::string, std::string, std::string, std::string>(),
             py::arg("view_name") = "", py::arg("source_table") = "",
             py::arg("group_by_col") = "", py::arg("agg_col") = "",
             py::arg("agg_op") = "SUM")
        .def_readwrite("view_name", &optimizer::ViewDefinition::view_name)
        .def_readwrite("source_table", &optimizer::ViewDefinition::source_table)
        .def_readwrite("group_by_col", &optimizer::ViewDefinition::group_by_col)
        .def_readwrite("agg_col", &optimizer::ViewDefinition::agg_col)
        .def_readwrite("agg_op", &optimizer::ViewDefinition::agg_op);

    py::class_<optimizer::MaterializedView, std::shared_ptr<optimizer::MaterializedView>>(m, "MaterializedView")
        .def(py::init<optimizer::ViewDefinition>(), py::arg("def"))
        .def("build_initial", &optimizer::MaterializedView::build_initial, py::arg("base_table"))
        .def("apply_delta", &optimizer::MaterializedView::apply_delta, py::arg("delta_table"))
        .def_property_readonly("data", &optimizer::MaterializedView::data)
        .def_property_readonly("definition", &optimizer::MaterializedView::definition)
        .def_property_readonly("num_rows", &optimizer::MaterializedView::num_rows)
        .def_property_readonly("total_delta_rows_applied", &optimizer::MaterializedView::total_delta_rows_applied);

    py::class_<optimizer::MaterializedViewEngine>(m, "MaterializedViewEngine")
        .def(py::init<>())
        .def("register_view", &optimizer::MaterializedViewEngine::register_view,
             py::arg("def"), py::arg("base_table"))
        .def("propagate_delta", &optimizer::MaterializedViewEngine::propagate_delta,
             py::arg("source_table"), py::arg("delta_table"))
        .def("get_view", &optimizer::MaterializedViewEngine::get_view, py::arg("view_name"))
        .def("can_rewrite_query", [](const optimizer::MaterializedViewEngine& self,
                                     const std::string& table, const std::string& group_col,
                                     const std::string& agg_col, const std::string& agg_op) {
            std::string view_name;
            bool ok = self.can_rewrite_query(table, group_col, agg_col, agg_op, view_name);
            return std::make_pair(ok, view_name);
        }, py::arg("table"), py::arg("group_col"), py::arg("agg_col"), py::arg("agg_op"))
        .def_property_readonly("view_names", &optimizer::MaterializedViewEngine::view_names);

    // Multi-Query Subexpression Merging
    py::enum_<optimizer::QueryOpType>(m, "QueryOpType")
        .value("Scan", optimizer::QueryOpType::Scan)
        .value("Filter", optimizer::QueryOpType::Filter)
        .value("Project", optimizer::QueryOpType::Project)
        .value("Aggregate", optimizer::QueryOpType::Aggregate)
        .value("Join", optimizer::QueryOpType::Join)
        .export_values();

    py::class_<optimizer::QueryExprNode, std::shared_ptr<optimizer::QueryExprNode>>(m, "QueryExprNode")
        .def(py::init<>())
        .def_readwrite("node_id", &optimizer::QueryExprNode::node_id)
        .def_readwrite("op", &optimizer::QueryExprNode::op)
        .def_readwrite("table_name", &optimizer::QueryExprNode::table_name)
        .def_readwrite("expression", &optimizer::QueryExprNode::expression)
        .def_readwrite("children", &optimizer::QueryExprNode::children)
        .def("canonical_fingerprint", &optimizer::QueryExprNode::canonical_fingerprint)
        .def("explain", &optimizer::QueryExprNode::explain, py::arg("depth") = 0);

    py::class_<optimizer::MergedPlanDAG>(m, "MergedPlanDAG")
        .def_readonly("root_nodes", &optimizer::MergedPlanDAG::root_nodes)
        .def_readonly("total_original_nodes", &optimizer::MergedPlanDAG::total_original_nodes)
        .def_readonly("merged_nodes_count", &optimizer::MergedPlanDAG::merged_nodes_count)
        .def_readonly("shared_subexpressions_found", &optimizer::MergedPlanDAG::shared_subexpressions_found)
        .def_readonly("estimated_bandwidth_savings_pct", &optimizer::MergedPlanDAG::estimated_bandwidth_savings_pct);

    py::class_<optimizer::MultiQueryOptimizer>(m, "MultiQueryOptimizer")
        .def(py::init<>())
        .def("add_query", &optimizer::MultiQueryOptimizer::add_query, py::arg("root"))
        .def("optimize", &optimizer::MultiQueryOptimizer::optimize)
        .def("clear", &optimizer::MultiQueryOptimizer::clear)
        .def_property_readonly("num_queries", &optimizer::MultiQueryOptimizer::num_queries);

    py::class_<optimizer::ConsumerFilter>(m, "ConsumerFilter")
        .def_readonly("consumer_id", &optimizer::ConsumerFilter::consumer_id)
        .def_readonly("col_name", &optimizer::ConsumerFilter::col_name)
        .def_readonly("op", &optimizer::ConsumerFilter::op)
        .def_readonly("threshold", &optimizer::ConsumerFilter::threshold)
        .def_readonly("matched_rows", &optimizer::ConsumerFilter::matched_rows);

    py::class_<optimizer::SharedScanPipeline>(m, "SharedScanPipeline")
        .def(py::init<size_t>(), py::arg("chunk_size") = 1024)
        .def("add_consumer", &optimizer::SharedScanPipeline::add_consumer,
             py::arg("col_name"), py::arg("op"), py::arg("threshold"))
        .def("execute_scan", &optimizer::SharedScanPipeline::execute_scan, py::arg("source_table"))
        .def_property_readonly("consumers", &optimizer::SharedScanPipeline::consumers)
        .def_property_readonly("total_chunks_processed", &optimizer::SharedScanPipeline::total_chunks_processed)
        .def_property_readonly("total_physical_bytes_read", &optimizer::SharedScanPipeline::total_physical_bytes_read)
        .def_property_readonly("total_logical_bytes_consumed", &optimizer::SharedScanPipeline::total_logical_bytes_consumed)
        .def_property_readonly("bandwidth_reduction_factor", &optimizer::SharedScanPipeline::bandwidth_reduction_factor);

    // ========================================================================
    // Edge AI, Mobile Acceleration & Apple Neural Engine Compilation
    // ========================================================================

    // Apple Neural Engine (ANE) MIL Generator
    py::enum_<edge::MILDataType>(m, "MILDataType")
        .value("Float16", edge::MILDataType::Float16)
        .value("Float32", edge::MILDataType::Float32)
        .value("Int8", edge::MILDataType::Int8)
        .value("Int32", edge::MILDataType::Int32)
        .value("Bool", edge::MILDataType::Bool)
        .export_values();

    py::class_<edge::MILTensorType>(m, "MILTensorType")
        .def(py::init<>())
        .def_readwrite("shape", &edge::MILTensorType::shape)
        .def_readwrite("dtype", &edge::MILTensorType::dtype)
        .def("to_string", &edge::MILTensorType::to_string)
        .def("__repr__", &edge::MILTensorType::to_string);

    py::class_<edge::MILOp>(m, "MILOp")
        .def(py::init<>())
        .def_readwrite("op_type", &edge::MILOp::op_type)
        .def_readwrite("output_name", &edge::MILOp::output_name)
        .def_readwrite("output_type", &edge::MILOp::output_type)
        .def_readwrite("inputs", &edge::MILOp::inputs)
        .def_readwrite("attributes", &edge::MILOp::attributes)
        .def("to_string", &edge::MILOp::to_string, py::arg("indent_level") = 2);

    py::class_<edge::MILFunction>(m, "MILFunction")
        .def(py::init<>())
        .def_readwrite("name", &edge::MILFunction::name)
        .def_readwrite("inputs", &edge::MILFunction::inputs)
        .def_readwrite("outputs", &edge::MILFunction::outputs)
        .def_readwrite("operations", &edge::MILFunction::operations)
        .def("to_string", &edge::MILFunction::to_string, py::arg("indent_level") = 1);

    py::class_<edge::MILProgram>(m, "MILProgram")
        .def(py::init<const std::string&>(), py::arg("version") = "1.0")
        .def("set_main_function", &edge::MILProgram::set_main_function)
        .def("main_function", &edge::MILProgram::main_function)
        .def("emit_mil_text", &edge::MILProgram::emit_mil_text);

    py::class_<edge::ANECodeGenerator>(m, "ANECodeGenerator")
        .def(py::init<bool, bool>(), py::arg("force_fp16") = true, py::arg("remap_linear_to_conv") = true)
        .def("lower_to_mil", &edge::ANECodeGenerator::lower_to_mil, py::arg("graph"), py::arg("function_name") = "main")
        .def_static("to_ane_4d_shape", &edge::ANECodeGenerator::to_ane_4d_shape, py::arg("shape"));

    // CoreML Package (.mlpackage) Zero-Copy Exporter
    py::class_<edge::CoreMLPackageConfig>(m, "CoreMLPackageConfig")
        .def(py::init<>())
        .def_readwrite("model_name", &edge::CoreMLPackageConfig::model_name)
        .def_readwrite("author", &edge::CoreMLPackageConfig::author)
        .def_readwrite("description", &edge::CoreMLPackageConfig::description)
        .def_readwrite("version", &edge::CoreMLPackageConfig::version)
        .def_readwrite("compute_unit", &edge::CoreMLPackageConfig::compute_unit)
        .def_readwrite("weight_alignment", &edge::CoreMLPackageConfig::weight_alignment);

    py::class_<edge::CoreMLWeightMetadata>(m, "CoreMLWeightMetadata")
        .def_readonly("name", &edge::CoreMLWeightMetadata::name)
        .def_readonly("shape", &edge::CoreMLWeightMetadata::shape)
        .def_readonly("dtype", &edge::CoreMLWeightMetadata::dtype)
        .def_readonly("offset", &edge::CoreMLWeightMetadata::offset)
        .def_readonly("size_bytes", &edge::CoreMLWeightMetadata::size_bytes);

    py::class_<edge::CoreMLExporter>(m, "CoreMLExporter")
        .def(py::init<edge::CoreMLPackageConfig>(), py::arg("config") = edge::CoreMLPackageConfig())
        .def("set_config", &edge::CoreMLExporter::set_config)
        .def("config", &edge::CoreMLExporter::config)
        .def("set_mil_program", &edge::CoreMLExporter::set_mil_program)
        .def("set_mil_text", &edge::CoreMLExporter::set_mil_text)
        .def_property_readonly("mil_text", &edge::CoreMLExporter::mil_text)
        .def("add_weight", [](edge::CoreMLExporter& self, const std::string& name,
                              const std::vector<int64_t>& shape, DataType dtype, py::buffer b) {
            py::buffer_info info = b.request();
            self.add_weight(name, shape, dtype, info.ptr, info.size * info.itemsize);
        }, py::arg("name"), py::arg("shape"), py::arg("dtype"), py::arg("data"))
        .def("generate_manifest_json", &edge::CoreMLExporter::generate_manifest_json)
        .def("serialize_weights", [](const edge::CoreMLExporter& self) {
            std::vector<edge::CoreMLWeightMetadata> meta;
            auto bytes = self.serialize_weights(meta);
            return py::make_tuple(py::bytes(reinterpret_cast<const char*>(bytes.data()), bytes.size()), meta);
        })
        .def("export_package", [](const edge::CoreMLExporter& self, const std::string& path) {
            std::string err;
            bool ok = self.export_package(path, &err);
            if (!ok) throw std::runtime_error(err);
            return true;
        }, py::arg("path"))
        .def_property_readonly("total_weight_bytes", &edge::CoreMLExporter::total_weight_bytes)
        .def_property_readonly("num_weights", &edge::CoreMLExporter::num_weights)
        .def_property_readonly("weight_metadata", &edge::CoreMLExporter::get_weight_metadata);

    // Arm Ethos & MicroNPU Fixed-Point Tensor Lowerer
    py::class_<edge::QuantizationParams>(m, "QuantizationParams")
        .def(py::init<>())
        .def_readwrite("scale", &edge::QuantizationParams::scale)
        .def_readwrite("zero_point", &edge::QuantizationParams::zero_point)
        .def_readwrite("qmin", &edge::QuantizationParams::qmin)
        .def_readwrite("qmax", &edge::QuantizationParams::qmax)
        .def_readwrite("quantized_multiplier", &edge::QuantizationParams::quantized_multiplier)
        .def_readwrite("shift", &edge::QuantizationParams::shift)
        .def("compute_multiplier_and_shift", &edge::QuantizationParams::compute_multiplier_and_shift)
        .def("quantize", &edge::QuantizationParams::quantize)
        .def("dequantize", &edge::QuantizationParams::dequantize);

    py::enum_<edge::EthosOpCode>(m, "EthosOpCode")
        .value("Conv2D", edge::EthosOpCode::Conv2D)
        .value("DepthwiseConv2D", edge::EthosOpCode::DepthwiseConv2D)
        .value("FullyConnected", edge::EthosOpCode::FullyConnected)
        .value("Add", edge::EthosOpCode::Add)
        .value("Sub", edge::EthosOpCode::Sub)
        .value("Mul", edge::EthosOpCode::Mul)
        .value("Relu", edge::EthosOpCode::Relu)
        .value("Relu6", edge::EthosOpCode::Relu6)
        .value("Softmax", edge::EthosOpCode::Softmax)
        .value("Reshape", edge::EthosOpCode::Reshape)
        .value("AveragePool2D", edge::EthosOpCode::AveragePool2D)
        .value("MaxPool2D", edge::EthosOpCode::MaxPool2D)
        .value("Identity", edge::EthosOpCode::Identity)
        .export_values();

    py::class_<edge::EthosQuantizedOp>(m, "EthosQuantizedOp")
        .def_readonly("opcode", &edge::EthosQuantizedOp::opcode)
        .def_readonly("name", &edge::EthosQuantizedOp::name)
        .def_readonly("inputs", &edge::EthosQuantizedOp::inputs)
        .def_readonly("output", &edge::EthosQuantizedOp::output)
        .def_readonly("input_quant", &edge::EthosQuantizedOp::input_quant)
        .def_readonly("weight_quant", &edge::EthosQuantizedOp::weight_quant)
        .def_readonly("output_quant", &edge::EthosQuantizedOp::output_quant)
        .def_readonly("output_shape", &edge::EthosQuantizedOp::output_shape);

    py::class_<edge::EthosQuantizedGraph>(m, "EthosQuantizedGraph")
        .def_readonly("inputs", &edge::EthosQuantizedGraph::inputs)
        .def_readonly("outputs", &edge::EthosQuantizedGraph::outputs)
        .def_readonly("operations", &edge::EthosQuantizedGraph::operations);

    py::class_<edge::EthosLowerer>(m, "EthosLowerer")
        .def(py::init<bool, bool>(), py::arg("symmetric") = true, py::arg("use_int8") = true)
        .def("calibrate_from_minmax", &edge::EthosLowerer::calibrate_from_minmax, py::arg("min_val"), py::arg("max_val"))
        .def("calibrate_tensor", [](const edge::EthosLowerer& self, py::buffer b) {
            py::buffer_info info = b.request();
            if (info.format != py::format_descriptor<float>::format() && info.format != "f") {
                throw std::runtime_error("calibrate_tensor expects float32 array");
            }
            return self.calibrate_tensor(reinterpret_cast<const float*>(info.ptr), info.size);
        }, py::arg("tensor"))
        .def("lower_graph", &edge::EthosLowerer::lower_graph, py::arg("graph"), py::arg("calibrations") = std::unordered_map<std::string, edge::QuantizationParams>{})
        .def("emit_cmsis_nn_c_code", &edge::EthosLowerer::emit_cmsis_nn_c_code, py::arg("graph"), py::arg("function_name") = "openkl_ethos_inference")
        .def("emit_tflite_flatbuffer", [](const edge::EthosLowerer& self, const edge::EthosQuantizedGraph& qgraph) {
            auto fb = self.emit_tflite_flatbuffer(qgraph);
            return py::bytes(reinterpret_cast<const char*>(fb.data()), fb.size());
        }, py::arg("graph"));

    // Android NNAPI & Qualcomm Hexagon NPU Code Generator
    py::enum_<edge::NNAPIDevicePreference>(m, "NNAPIDevicePreference")
        .value("FastSingleAnswer", edge::NNAPIDevicePreference::FastSingleAnswer)
        .value("SustainedSpeed", edge::NNAPIDevicePreference::SustainedSpeed)
        .value("LowPower", edge::NNAPIDevicePreference::LowPower)
        .export_values();

    py::enum_<edge::NNAPIOperandType>(m, "NNAPIOperandType")
        .value("Float32", edge::NNAPIOperandType::Float32)
        .value("Int32", edge::NNAPIOperandType::Int32)
        .value("TensorFloat32", edge::NNAPIOperandType::TensorFloat32)
        .value("TensorQuant8Asymm", edge::NNAPIOperandType::TensorQuant8Asymm)
        .value("TensorInt32", edge::NNAPIOperandType::TensorInt32)
        .value("TensorFloat16", edge::NNAPIOperandType::TensorFloat16)
        .value("Bool", edge::NNAPIOperandType::Bool)
        .export_values();

    py::class_<edge::NNAPIOperand>(m, "NNAPIOperand")
        .def_readonly("index", &edge::NNAPIOperand::index)
        .def_readonly("name", &edge::NNAPIOperand::name)
        .def_readonly("type", &edge::NNAPIOperand::type)
        .def_readonly("dimensions", &edge::NNAPIOperand::dimensions)
        .def_readonly("scale", &edge::NNAPIOperand::scale)
        .def_readonly("zero_point", &edge::NNAPIOperand::zero_point)
        .def_readonly("is_constant", &edge::NNAPIOperand::is_constant);

    py::class_<edge::NNAPIOperation>(m, "NNAPIOperation")
        .def_readonly("op_type", &edge::NNAPIOperation::op_type)
        .def_readonly("op_name", &edge::NNAPIOperation::op_name)
        .def_readonly("input_indices", &edge::NNAPIOperation::input_indices)
        .def_readonly("output_indices", &edge::NNAPIOperation::output_indices);

    py::class_<edge::NNAPIModelDescription>(m, "NNAPIModelDescription")
        .def_readonly("operands", &edge::NNAPIModelDescription::operands)
        .def_readonly("operations", &edge::NNAPIModelDescription::operations)
        .def_readonly("input_indices", &edge::NNAPIModelDescription::input_indices)
        .def_readonly("output_indices", &edge::NNAPIModelDescription::output_indices)
        .def_readonly("preference", &edge::NNAPIModelDescription::preference)
        .def_readonly("use_hardware_buffer", &edge::NNAPIModelDescription::use_hardware_buffer);

    py::class_<edge::NNAPICodeGenerator>(m, "NNAPICodeGenerator")
        .def(py::init<edge::NNAPIDevicePreference, bool>(),
             py::arg("preference") = edge::NNAPIDevicePreference::FastSingleAnswer,
             py::arg("use_hardware_buffer") = true)
        .def("lower_graph", &edge::NNAPICodeGenerator::lower_graph, py::arg("graph"))
        .def("emit_nnapi_c_source", &edge::NNAPICodeGenerator::emit_nnapi_c_source,
             py::arg("model"), py::arg("class_name") = "OpenKLNNAPIModel")
        .def("emit_nnapi_header", &edge::NNAPICodeGenerator::emit_nnapi_header,
             py::arg("class_name") = "OpenKLNNAPIModel");

    // Standalone Minimal C++ Edge Runtime
    py::class_<edge::EdgeArenaAllocator>(m, "EdgeArenaAllocator")
        .def(py::init<size_t>(), py::arg("capacity_bytes") = 4 * 1024 * 1024)
        .def("reset", &edge::EdgeArenaAllocator::reset)
        .def_property_readonly("capacity", &edge::EdgeArenaAllocator::capacity)
        .def_property_readonly("allocated_bytes", &edge::EdgeArenaAllocator::allocated_bytes)
        .def_property_readonly("available_bytes", &edge::EdgeArenaAllocator::available_bytes);

    py::enum_<edge::CompactEdgeOpType>(m, "CompactEdgeOpType")
        .value("Identity", edge::CompactEdgeOpType::Identity)
        .value("Add", edge::CompactEdgeOpType::Add)
        .value("Sub", edge::CompactEdgeOpType::Sub)
        .value("Mul", edge::CompactEdgeOpType::Mul)
        .value("Relu", edge::CompactEdgeOpType::Relu)
        .value("Gelu", edge::CompactEdgeOpType::Gelu)
        .value("Silu", edge::CompactEdgeOpType::Silu)
        .value("Linear", edge::CompactEdgeOpType::Linear)
        .value("Conv2D", edge::CompactEdgeOpType::Conv2D)
        .value("Softmax", edge::CompactEdgeOpType::Softmax)
        .value("LayerNorm", edge::CompactEdgeOpType::LayerNorm)
        .export_values();

    py::class_<edge::CompactTensorDesc>(m, "CompactTensorDesc")
        .def_readonly("name", &edge::CompactTensorDesc::name)
        .def_readonly("shape", &edge::CompactTensorDesc::shape)
        .def_readonly("dtype", &edge::CompactTensorDesc::dtype)
        .def_readonly("byte_offset", &edge::CompactTensorDesc::byte_offset)
        .def_readonly("byte_size", &edge::CompactTensorDesc::byte_size)
        .def_readonly("arena_offset", &edge::CompactTensorDesc::arena_offset);

    py::class_<edge::CompactEdgeOp>(m, "CompactEdgeOp")
        .def(py::init<>())
        .def_readwrite("type", &edge::CompactEdgeOp::type)
        .def_readwrite("input_tensor_ids", &edge::CompactEdgeOp::input_tensor_ids)
        .def_readwrite("output_tensor_id", &edge::CompactEdgeOp::output_tensor_id)
        .def_readwrite("float_params", &edge::CompactEdgeOp::float_params);

    py::class_<edge::CompactEdgeModel>(m, "CompactEdgeModel")
        .def(py::init<>())
        .def("add_tensor", [](edge::CompactEdgeModel& self, const std::string& name,
                              const std::vector<int64_t>& shape, DataType dtype,
                              py::object weight_arr) -> uint32_t {
            if (weight_arr.is_none()) {
                return self.add_tensor(name, shape, dtype, nullptr, 0);
            }
            py::buffer b = weight_arr.cast<py::buffer>();
            py::buffer_info info = b.request();
            return self.add_tensor(name, shape, dtype, info.ptr, info.size * info.itemsize);
        }, py::arg("name"), py::arg("shape"), py::arg("dtype"), py::arg("weights") = py::none())
        .def("add_input", &edge::CompactEdgeModel::add_input, py::arg("tensor_id"))
        .def("add_output", &edge::CompactEdgeModel::add_output, py::arg("tensor_id"))
        .def("add_operation", &edge::CompactEdgeModel::add_operation, py::arg("op"))
        .def_property_readonly("tensors", &edge::CompactEdgeModel::tensors)
        .def_property_readonly("operations", &edge::CompactEdgeModel::operations)
        .def_property_readonly("inputs", &edge::CompactEdgeModel::inputs)
        .def_property_readonly("outputs", &edge::CompactEdgeModel::outputs)
        .def("serialize", [](const edge::CompactEdgeModel& self) {
            auto b = self.serialize();
            return py::bytes(reinterpret_cast<const char*>(b.data()), b.size());
        })
        .def_static("deserialize", [](py::bytes b) {
            std::string s = b;
            return edge::CompactEdgeModel::deserialize(reinterpret_cast<const uint8_t*>(s.data()), s.size());
        })
        .def("save_to_file", &edge::CompactEdgeModel::save_to_file, py::arg("filepath"))
        .def_static("load_from_file", &edge::CompactEdgeModel::load_from_file, py::arg("filepath"));

    py::class_<edge::EdgeInferenceEngine>(m, "EdgeInferenceEngine")
        .def(py::init<size_t>(), py::arg("arena_capacity") = 4 * 1024 * 1024)
        .def("load_model", &edge::EdgeInferenceEngine::load_model, py::arg("model"))
        .def("set_input", [](edge::EdgeInferenceEngine& self, size_t input_idx, py::buffer b) {
            py::buffer_info info = b.request();
            if (info.format != py::format_descriptor<float>::format() && info.format != "f") {
                throw std::runtime_error("set_input requires float32 buffer");
            }
            self.set_input(input_idx, reinterpret_cast<const float*>(info.ptr), info.size);
        }, py::arg("input_idx"), py::arg("data"))
        .def("run", &edge::EdgeInferenceEngine::run)
        .def("get_output", [](const edge::EdgeInferenceEngine& self, size_t output_idx) {
            size_t count = 0;
            const float* ptr = self.get_output(output_idx, &count);
            if (!ptr || count == 0) {
                return py::array_t<float>();
            }
            return py::array_t<float>({count}, {sizeof(float)}, ptr);
        }, py::arg("output_idx") = 0)
        .def_property_readonly("cold_start_time_ms", &edge::EdgeInferenceEngine::cold_start_time_ms)
        .def_property_readonly("last_inference_time_us", &edge::EdgeInferenceEngine::last_inference_time_us)
        .def_property_readonly("memory_footprint_bytes", &edge::EdgeInferenceEngine::memory_footprint_bytes);

    // Tabular-Tensor Bridge
    py::class_<bridge::TensorViewResult>(m, "TensorViewResult")
        .def_property_readonly("tensor", [](const bridge::TensorViewResult& r) { return r.tensor; })
        .def_property_readonly("is_zero_copy", [](const bridge::TensorViewResult& r) { return r.is_zero_copy; })
        .def_property_readonly("layout", [](const bridge::TensorViewResult& r) { return r.layout; })
        .def_property_readonly("rows", [](const bridge::TensorViewResult& r) { return r.rows; })
        .def_property_readonly("cols", [](const bridge::TensorViewResult& r) { return r.cols; })
        .def("__repr__", [](const bridge::TensorViewResult& r) {
            return "<TensorViewResult shape=(" + std::to_string(r.rows) + ", " + std::to_string(r.cols) +
                   ") is_zero_copy=" + (r.is_zero_copy ? "True" : "False") + " layout='" + r.layout + "'>";
        });

    m.def("table_to_tensor_view", &bridge::table_to_tensor_view,
          py::arg("table"), py::arg("column_names") = std::vector<std::string>{}, py::arg("copy") = false, py::arg("device") = DeviceType::Auto);
    m.def("can_zero_copy_tensor_view", &bridge::can_zero_copy_tensor_view,
          py::arg("table"), py::arg("column_names") = std::vector<std::string>{});
    m.def("column_to_tensor_view", &bridge::column_to_tensor_view, py::arg("column"));
    m.def("tensor_to_table_view", &bridge::tensor_to_table_view,
          py::arg("tensor"), py::arg("column_names") = std::vector<std::string>{}, py::arg("copy") = false);
    m.def("create_contiguous_table", &bridge::create_contiguous_table,
          py::arg("num_rows"), py::arg("column_names"), py::arg("dtype") = DataType::Float64, py::arg("device") = DeviceType::CPU);

    // Embedded Tensor SQL Engine
    py::class_<sql::TensorVirtualTable, std::shared_ptr<sql::TensorVirtualTable>>(m, "TensorVirtualTable")
        .def(py::init<std::shared_ptr<NDArray>, std::string, sql::TensorTableLayout>(),
             py::arg("tensor"), py::arg("name") = "tensor", py::arg("layout") = sql::TensorTableLayout::Auto)
        .def_property_readonly("name", &sql::TensorVirtualTable::name)
        .def_property_readonly("num_rows", &sql::TensorVirtualTable::num_rows)
        .def_property_readonly("num_columns", &sql::TensorVirtualTable::num_columns)
        .def("column_names", &sql::TensorVirtualTable::column_names)
        .def("to_table", &sql::TensorVirtualTable::to_table)
        .def("slice_hyperplane", &sql::TensorVirtualTable::slice_hyperplane, py::arg("axis"), py::arg("start"), py::arg("stop"))
        .def_static("compute_vectorized_dot", &sql::TensorVirtualTable::compute_vectorized_dot, py::arg("a"), py::arg("b"))
        .def_static("compute_hyperplane_sum", &sql::TensorVirtualTable::compute_hyperplane_sum,
                    py::arg("tensor"), py::arg("col_idx") = -1, py::arg("row_start") = 0, py::arg("row_stop") = -1);

    py::class_<sql::TensorSqlScanner>(m, "TensorSqlScanner")
        .def_static("scan_slices", &sql::TensorSqlScanner::scan_slices, py::arg("query"))
        .def_static("rewrite_query", &sql::TensorSqlScanner::rewrite_query, py::arg("query"), py::arg("slices"))
        .def_static("analyze_query", [](const std::string& q) {
            auto plan = sql::TensorSqlScanner::analyze_query(q);
            py::dict d;
            d["is_fast_path"] = plan.is_fast_path;
            d["op_type"] = plan.op_type;
            d["rewritten_sql"] = plan.rewritten_sql;
            py::list sls;
            for (const auto& s : plan.slices) {
                py::dict sd;
                sd["tensor_name"] = s.tensor_name;
                sd["alias"] = s.alias;
                sd["original_expression"] = s.original_expression;
                sls.append(sd);
            }
            d["slices"] = sls;
            return d;
        }, py::arg("query"));

    // Transparent Memory Tiering & Automatic NVMe OOM Paging
    py::class_<memory::TierStats>(m, "TierStats")
        .def_readonly("ram_limit_bytes", &memory::TierStats::ram_limit_bytes)
        .def_readonly("current_ram_bytes", &memory::TierStats::current_ram_bytes)
        .def_readonly("current_nvme_bytes", &memory::TierStats::current_nvme_bytes)
        .def_readonly("total_virtual_bytes", &memory::TierStats::total_virtual_bytes)
        .def_readonly("page_faults", &memory::TierStats::page_faults)
        .def_readonly("evictions", &memory::TierStats::evictions)
        .def_readonly("watermark_ratio", &memory::TierStats::watermark_ratio)
        .def_readonly("auto_spill", &memory::TierStats::auto_spill)
        .def_readonly("spill_path", &memory::TierStats::spill_path);

    py::class_<memory::SelfHealingTierManager, std::unique_ptr<memory::SelfHealingTierManager, py::nodelete>>(m, "SelfHealingTierManager")
        .def_static("instance", &memory::SelfHealingTierManager::instance, py::return_value_policy::reference)
        .def("configure", &memory::SelfHealingTierManager::configure,
             py::arg("ram_limit_bytes"), py::arg("auto_spill") = true,
             py::arg("spill_path") = "/tmp/openkl_tier", py::arg("watermark_ratio") = 0.90f)
        .def("reset", &memory::SelfHealingTierManager::reset)
        .def("allocate_tiered", &memory::SelfHealingTierManager::allocate_tiered,
             py::arg("size_bytes"), py::arg("page_size") = 2 * 1024 * 1024, py::arg("name_hint") = "")
        .def("get_stats", &memory::SelfHealingTierManager::get_stats)
        .def_static("parse_memory_string", &memory::SelfHealingTierManager::parse_memory_string, py::arg("mem_str"))
        .def("check_watermark_and_evict", &memory::SelfHealingTierManager::check_watermark_and_evict)
        .def("evict_lru_page", &memory::SelfHealingTierManager::evict_lru_page);

    py::class_<memory::TieredBuffer, std::shared_ptr<memory::TieredBuffer>>(m, "TieredBuffer")
        .def_property_readonly("size", &memory::TieredBuffer::size)
        .def_property_readonly("page_size", &memory::TieredBuffer::page_size)
        .def_property_readonly("num_pages", &memory::TieredBuffer::num_pages)
        .def("write", [](memory::TieredBuffer& buf, size_t offset, py::buffer b) {
            py::buffer_info info = b.request();
            buf.write(offset, info.ptr, info.size * info.itemsize);
        }, py::arg("offset"), py::arg("buffer"))
        .def("read", [](memory::TieredBuffer& buf, size_t offset, size_t num_bytes) {
            std::string out(num_bytes, '\0');
            buf.read(offset, &out[0], num_bytes);
            return py::bytes(out);
        }, py::arg("offset"), py::arg("num_bytes"))
        .def("get_float32", &memory::TieredBuffer::get<float>, py::arg("element_idx"))
        .def("set_float32", &memory::TieredBuffer::set<float>, py::arg("element_idx"), py::arg("val"))
        .def("get_float64", &memory::TieredBuffer::get<double>, py::arg("element_idx"))
        .def("set_float64", &memory::TieredBuffer::set<double>, py::arg("element_idx"), py::arg("val"))
        .def("fill_float32", [](memory::TieredBuffer& buf, float val, size_t count) {
            for (size_t p = 0; p < buf.num_pages(); ++p) {
                size_t psize = buf.page_size();
                size_t p_start = p * psize / sizeof(float);
                if (p_start >= count) break;
                size_t p_elems = std::min(psize / sizeof(float), count - p_start);
                float* ptr = static_cast<float*>(buf.access_page(p));
                std::fill(ptr, ptr + p_elems, val);
                buf.page_table()->mark_dirty(p);
            }
        }, py::arg("val"), py::arg("count"))
        .def("to_numpy_float32", [](memory::TieredBuffer& buf, size_t count) {
            py::array_t<float> arr(count);
            py::buffer_info info = arr.request();
            buf.read(0, info.ptr, count * sizeof(float));
            return arr;
        }, py::arg("count"));

    m.def("tiered_reduce_sum", &memory::tiered_reduce_sum,
          py::arg("buf"), py::arg("dtype"), py::arg("num_elements"));
    m.def("tiered_elementwise_add", &memory::tiered_elementwise_add,
          py::arg("a"), py::arg("b"), py::arg("out"), py::arg("dtype"), py::arg("num_elements"));
    m.def("tiered_tiled_matmul", &memory::tiered_tiled_matmul,
          py::arg("a"), py::arg("b"), py::arg("c"), py::arg("m"), py::arg("k"), py::arg("n"));

    // ==============================================================================
    // Simultaneous Heterogeneous CPU + GPU Split-Execution Grid
    // ==============================================================================
    m.def("set_split_ratio", [](double alpha) {
        engine::HeterogeneousSplitter::instance().set_split_ratio(alpha);
    }, py::arg("alpha"));

    m.def("get_split_ratio", []() {
        return engine::HeterogeneousSplitter::instance().get_split_ratio();
    });

    m.def("set_auto_calibrate", [](bool enable) {
        engine::HeterogeneousSplitter::instance().set_auto_calibrate(enable);
    }, py::arg("enable"));

    m.def("is_auto_calibrate", []() {
        return engine::HeterogeneousSplitter::instance().is_auto_calibrate();
    });

    m.def("calibrate_split_ratio", [](size_t m, size_t k, size_t n) {
        return engine::HeterogeneousSplitter::instance().calibrate(m, k, n);
    }, py::arg("m") = 1024, py::arg("k") = 1024, py::arg("n") = 1024);

    m.def("get_split_stats", []() {
        auto s = engine::HeterogeneousSplitter::instance().get_stats();
        py::dict d;
        d["total_split_ops"] = s.total_split_ops;
        d["gemm_split_ops"] = s.gemm_split_ops;
        d["binary_split_ops"] = s.binary_split_ops;
        d["reduction_split_ops"] = s.reduction_split_ops;
        d["total_elements_gpu"] = s.total_elements_gpu;
        d["total_elements_cpu"] = s.total_elements_cpu;
        d["last_alpha"] = s.last_alpha;
        d["last_cpu_duration_ms"] = s.last_cpu_duration_ms;
        d["last_gpu_duration_ms"] = s.last_gpu_duration_ms;
        d["speedup_ratio"] = s.speedup_ratio;
        return d;
    });

    m.def("reset_split_stats", []() {
        engine::HeterogeneousSplitter::instance().reset_stats();
    });

    m.def("heterogeneous_split_1d", [](int64_t total, std::optional<double> custom_alpha) {
        double a = custom_alpha.value_or(-1.0);
        auto split = engine::HeterogeneousSplitter::instance().split_1d(total, a);
        py::dict d;
        d["total"] = split.total;
        d["gpu_start"] = split.gpu_start;
        d["gpu_count"] = split.gpu_count;
        d["cpu_start"] = split.cpu_start;
        d["cpu_count"] = split.cpu_count;
        d["effective_alpha"] = split.effective_alpha;
        return d;
    }, py::arg("total"), py::arg("custom_alpha") = py::none());

    m.def("heterogeneous_split_2d", [](int64_t rows, int64_t cols, std::optional<double> custom_alpha) {
        double a = custom_alpha.value_or(-1.0);
        auto split = engine::HeterogeneousSplitter::instance().split_2d(rows, cols, a);
        py::dict d;
        d["total_rows"] = split.total_rows;
        d["cols"] = split.cols;
        d["gpu_row_start"] = split.gpu_row_start;
        d["gpu_row_count"] = split.gpu_row_count;
        d["cpu_row_start"] = split.cpu_row_start;
        d["cpu_row_count"] = split.cpu_row_count;
        d["effective_alpha"] = split.effective_alpha;
        return d;
    }, py::arg("rows"), py::arg("cols"), py::arg("custom_alpha") = py::none());

    m.def("heterogeneous_split_3d", [](int64_t batches, int64_t rows, int64_t cols, std::optional<double> custom_alpha) {
        double a = custom_alpha.value_or(-1.0);
        auto split = engine::HeterogeneousSplitter::instance().split_3d(batches, rows, cols, a);
        py::dict d;
        d["total_batches"] = split.total_batches;
        d["rows"] = split.rows;
        d["cols"] = split.cols;
        d["gpu_batch_start"] = split.gpu_batch_start;
        d["gpu_batch_count"] = split.gpu_batch_count;
        d["cpu_batch_start"] = split.cpu_batch_start;
        d["cpu_batch_count"] = split.cpu_batch_count;
        d["effective_alpha"] = split.effective_alpha;
        return d;
    }, py::arg("batches"), py::arg("rows"), py::arg("cols"), py::arg("custom_alpha") = py::none());

    m.def("heterogeneous_split_matmul", [](const NDArray& a, const NDArray& b, std::optional<double> custom_alpha) {
        double alpha = custom_alpha.value_or(-1.0);
        return engine::HeterogeneousSplitter::instance().matmul_split(a, b, alpha);
    }, py::arg("a"), py::arg("b"), py::arg("custom_alpha") = py::none());

    m.def("heterogeneous_split_binary", [](const NDArray& a, const NDArray& b, const std::string& op, std::optional<double> custom_alpha) {
        double alpha = custom_alpha.value_or(-1.0);
        return engine::HeterogeneousSplitter::instance().elementwise_binary_split(a, b, op, alpha);
    }, py::arg("a"), py::arg("b"), py::arg("op") = "add", py::arg("custom_alpha") = py::none());

    m.def("heterogeneous_split_unary", [](const NDArray& a, const std::string& op, std::optional<double> custom_alpha) {
        double alpha = custom_alpha.value_or(-1.0);
        return engine::HeterogeneousSplitter::instance().elementwise_unary_split(a, op, alpha);
    }, py::arg("a"), py::arg("op") = "abs", py::arg("custom_alpha") = py::none());

    m.def("heterogeneous_split_reduction", [](const NDArray& a, const std::string& op, std::optional<double> custom_alpha) {
        double alpha = custom_alpha.value_or(-1.0);
        (void)op;
        return engine::HeterogeneousSplitter::instance().reduction_sum_split(a, alpha);
    }, py::arg("a"), py::arg("op") = "sum", py::arg("custom_alpha") = py::none());

    // ==============================================================================
    // Zero-Copy POSIX Shared Memory Ring-Buffer Tensor IPC
    // ==============================================================================
    py::class_<ipc::SharedTensorRingBuffer, std::shared_ptr<ipc::SharedTensorRingBuffer>>(m, "IPCTensorRingBuffer")
        .def_static("create", &ipc::SharedTensorRingBuffer::create,
                    py::arg("name"), py::arg("shape"), py::arg("dtype") = DataType::Float32,
                    py::arg("capacity") = 16, py::arg("unlink_existing") = true)
        .def_static("attach", &ipc::SharedTensorRingBuffer::attach,
                    py::arg("name"), py::arg("timeout_ms") = 5000)
        .def("push", &ipc::SharedTensorRingBuffer::push,
             py::arg("tensor"), py::arg("block") = true, py::arg("timeout_us") = 1000000)
        .def("pop", &ipc::SharedTensorRingBuffer::pop,
             py::arg("block") = true, py::arg("timeout_us") = 1000000)
        .def("pop_zero_copy", &ipc::SharedTensorRingBuffer::pop_zero_copy,
             py::arg("block") = true, py::arg("timeout_us") = 1000000)
        .def("acquire_write_slot", &ipc::SharedTensorRingBuffer::acquire_write_slot,
             py::arg("block") = true, py::arg("timeout_us") = 1000000)
        .def("commit_write_slot", &ipc::SharedTensorRingBuffer::commit_write_slot,
             py::arg("slot_index"))
        .def("close", &ipc::SharedTensorRingBuffer::close)
        .def("unlink", &ipc::SharedTensorRingBuffer::unlink)
        .def("is_empty", &ipc::SharedTensorRingBuffer::is_empty)
        .def("is_full", &ipc::SharedTensorRingBuffer::is_full)
        .def("size", &ipc::SharedTensorRingBuffer::size)
        .def("capacity", &ipc::SharedTensorRingBuffer::capacity)
        .def("shape", &ipc::SharedTensorRingBuffer::shape)
        .def("dtype", &ipc::SharedTensorRingBuffer::dtype)
        .def_property_readonly("name", &ipc::SharedTensorRingBuffer::name)
        .def_property_readonly("is_creator", &ipc::SharedTensorRingBuffer::is_creator)
        .def("get_stats", [](const ipc::SharedTensorRingBuffer& b) {
            auto s = b.get_stats();
            py::dict d;
            d["total_writes"] = s.total_writes;
            d["total_reads"] = s.total_reads;
            d["dropped_writes"] = s.dropped_writes;
            d["timeouts"] = s.timeouts;
            d["avg_latency_us"] = s.avg_latency_us;
            d["current_occupancy"] = s.current_occupancy;
            d["capacity"] = s.capacity;
            return d;
        });

    // ==============================================================================
    // Direct NVMe Asynchronous Bypass-I/O Streaming Tensors
    // ==============================================================================
    py::class_<io::DirectIOOptions>(m, "DirectIOOptions")
        .def(py::init<>())
        .def_readwrite("bypass_cache", &io::DirectIOOptions::bypass_cache)
        .def_readwrite("alignment", &io::DirectIOOptions::alignment)
        .def_readwrite("queue_depth", &io::DirectIOOptions::queue_depth)
        .def_readwrite("chunk_bytes", &io::DirectIOOptions::chunk_bytes)
        .def_readwrite("async_prefetch", &io::DirectIOOptions::async_prefetch);

    py::class_<io::DirectAsyncTensorReader, std::shared_ptr<io::DirectAsyncTensorReader>>(m, "DirectAsyncTensorReader")
        .def(py::init<const std::string&, const io::DirectIOOptions&>(),
             py::arg("filepath"), py::arg("options") = io::DirectIOOptions{})
        .def("read_tensor", &io::DirectAsyncTensorReader::read_tensor,
             py::arg("shape"), py::arg("dtype"), py::arg("offset_bytes") = 0)
        .def("start_stream", &io::DirectAsyncTensorReader::start_stream,
             py::arg("chunk_shape"), py::arg("dtype"), py::arg("start_offset") = 0, py::arg("total_chunks") = -1)
        .def("next_chunk", &io::DirectAsyncTensorReader::next_chunk)
        .def("has_next_chunk", &io::DirectAsyncTensorReader::has_next_chunk)
        .def("stop_stream", &io::DirectAsyncTensorReader::stop_stream)
        .def_property_readonly("file_size", &io::DirectAsyncTensorReader::file_size)
        .def_property_readonly("is_direct_active", &io::DirectAsyncTensorReader::is_direct_active)
        .def("get_stats", [](const io::DirectAsyncTensorReader& r) {
            auto s = r.get_stats();
            py::dict d;
            d["total_bytes_read"] = s.total_bytes_read;
            d["read_ops"] = s.read_ops;
            d["prefetch_hits"] = s.prefetch_hits;
            d["total_read_time_ms"] = s.total_read_time_ms;
            d["read_bandwidth_gbps"] = s.read_bandwidth_gbps;
            d["direct_io_active"] = s.direct_io_active;
            return d;
        });

    py::class_<io::DirectAsyncTensorWriter, std::shared_ptr<io::DirectAsyncTensorWriter>>(m, "DirectAsyncTensorWriter")
        .def(py::init<const std::string&, const io::DirectIOOptions&>(),
             py::arg("filepath"), py::arg("options") = io::DirectIOOptions{})
        .def("write_tensor", &io::DirectAsyncTensorWriter::write_tensor,
             py::arg("tensor"), py::arg("offset_bytes") = 0)
        .def_property_readonly("is_direct_active", &io::DirectAsyncTensorWriter::is_direct_active)
        .def("get_stats", [](const io::DirectAsyncTensorWriter& w) {
            auto s = w.get_stats();
            py::dict d;
            d["total_bytes_written"] = s.total_bytes_written;
            d["write_ops"] = s.write_ops;
            d["total_write_time_ms"] = s.total_write_time_ms;
            d["write_bandwidth_gbps"] = s.write_bandwidth_gbps;
            d["direct_io_active"] = s.direct_io_active;
            return d;
        });

    m.def("read_tensor_direct", &io::read_tensor_direct,
          py::arg("filepath"), py::arg("shape"), py::arg("dtype"),
          py::arg("offset_bytes") = 0, py::arg("bypass_cache") = true);
    m.def("write_tensor_direct", &io::write_tensor_direct,
          py::arg("filepath"), py::arg("tensor"),
          py::arg("offset_bytes") = 0, py::arg("bypass_cache") = true);

    // ==============================================================================
    // 1.58-bit Ternary BitNet GEMM Kernels ({-1, 0, +1} Precision)
    // ==============================================================================
    py::class_<kernels::TernaryBitNet>(m, "TernaryBitNet")
        .def_static("pack_weights", &kernels::TernaryBitNet::pack_weights, py::arg("unpacked_weights"))
        .def_static("unpack_weights", &kernels::TernaryBitNet::unpack_weights,
                    py::arg("packed_weights"), py::arg("original_shape"))
        .def_static("gemm", &kernels::TernaryBitNet::gemm,
                    py::arg("X"), py::arg("W_packed"), py::arg("K"), py::arg("N"),
                    py::arg("scale") = 1.0f, py::arg("bias") = nullptr)
        .def_static("quantize_and_pack", &kernels::TernaryBitNet::quantize_and_pack, py::arg("float_weights"))
        .def_static("get_stats", []() {
            auto s = kernels::TernaryBitNet::get_stats();
            py::dict d;
            d["total_gemm_calls"] = s.total_gemm_calls;
            d["total_flops_eliminated"] = s.total_flops_eliminated;
            d["total_time_ms"] = s.total_time_ms;
            d["avg_latency_us"] = s.avg_latency_us;
            d["speedup_vs_fp16"] = s.speedup_vs_fp16;
            return d;
        })
        .def_static("reset_stats", &kernels::TernaryBitNet::reset_stats);

    m.def("bitnet_gemm", &kernels::TernaryBitNet::gemm,
          py::arg("X"), py::arg("W_packed"), py::arg("K"), py::arg("N"),
          py::arg("scale") = 1.0f, py::arg("bias") = nullptr);
    m.def("pack_ternary", &kernels::TernaryBitNet::pack_weights, py::arg("unpacked_weights"));
    m.def("unpack_ternary", &kernels::TernaryBitNet::unpack_weights, py::arg("packed_weights"), py::arg("original_shape"));
    m.def("quantize_bitnet", &kernels::TernaryBitNet::quantize_and_pack, py::arg("float_weights"));

    // ==============================================================================
    // Zero-Copy Paged Key-Value Cache with Native Prefix Tree De-duplication
    // ==============================================================================
    py::class_<llm::RadixCacheConfig>(m, "RadixCacheConfig")
        .def(py::init<>())
        .def_readwrite("num_blocks", &llm::RadixCacheConfig::num_blocks)
        .def_readwrite("block_size", &llm::RadixCacheConfig::block_size)
        .def_readwrite("num_heads", &llm::RadixCacheConfig::num_heads)
        .def_readwrite("head_dim", &llm::RadixCacheConfig::head_dim)
        .def_readwrite("dtype", &llm::RadixCacheConfig::dtype);

    py::class_<llm::PrefixMatchResult>(m, "PrefixMatchResult")
        .def_readonly("matched_tokens", &llm::PrefixMatchResult::matched_tokens)
        .def_readonly("physical_block_ids", &llm::PrefixMatchResult::physical_block_ids);

    py::class_<llm::PagedRadixKVCache, std::shared_ptr<llm::PagedRadixKVCache>>(m, "PagedRadixKVCache")
        .def(py::init<const llm::RadixCacheConfig&>(), py::arg("config") = llm::RadixCacheConfig{})
        .def("register_prompt", &llm::PagedRadixKVCache::register_prompt, py::arg("prompt_tokens"))
        .def("match_prefix", &llm::PagedRadixKVCache::match_prefix, py::arg("tokens"))
        .def("append_token", &llm::PagedRadixKVCache::append_token,
             py::arg("request_id"), py::arg("token"), py::arg("k_token"), py::arg("v_token"))
        .def("append_kv_block", &llm::PagedRadixKVCache::append_kv_block,
             py::arg("request_id"), py::arg("tokens"), py::arg("k_block"), py::arg("v_block"))
        .def("free_request", &llm::PagedRadixKVCache::free_request, py::arg("request_id"))
        .def("get_block_table", &llm::PagedRadixKVCache::get_block_table, py::arg("request_id"))
        .def("get_seq_length", &llm::PagedRadixKVCache::get_seq_length, py::arg("request_id"))
        .def_property_readonly("total_blocks", &llm::PagedRadixKVCache::total_blocks)
        .def_property_readonly("free_blocks", &llm::PagedRadixKVCache::free_blocks)
        .def_property_readonly("block_size", &llm::PagedRadixKVCache::block_size)
        .def_property_readonly("num_heads", &llm::PagedRadixKVCache::num_heads)
        .def_property_readonly("head_dim", &llm::PagedRadixKVCache::head_dim)
        .def("get_stats", [](const llm::PagedRadixKVCache& c) {
            auto s = c.get_stats();
            py::dict d;
            d["total_requests"] = s.total_requests;
            d["prefix_hits"] = s.prefix_hits;
            d["prefix_misses"] = s.prefix_misses;
            d["total_tokens_saved"] = s.total_tokens_saved;
            d["evictions"] = s.evictions;
            d["allocated_blocks"] = s.allocated_blocks;
            d["free_blocks"] = s.free_blocks;
            d["memory_saved_ratio"] = s.memory_saved_ratio;
            d["avg_match_latency_ns"] = s.avg_match_latency_ns;
            return d;
        })
        .def("reset_stats", &llm::PagedRadixKVCache::reset_stats);

    // Pure C++ Zero-Copy GGUF & Safetensors Fast Direct Loader
    py::class_<io::TensorMeta>(m, "TensorMeta")
        .def_readonly("name", &io::TensorMeta::name)
        .def_readonly("shape", &io::TensorMeta::shape)
        .def_readonly("dtype", &io::TensorMeta::dtype)
        .def_readonly("byte_offset", &io::TensorMeta::byte_offset)
        .def_readonly("size_in_bytes", &io::TensorMeta::size_in_bytes);

    py::class_<io::FastModelLoader, std::shared_ptr<io::FastModelLoader>>(m, "FastModelLoader")
        .def(py::init<>())
        .def("open", &io::FastModelLoader::open, py::arg("filepath"))
        .def("close", &io::FastModelLoader::close)
        .def_property_readonly("is_open", &io::FastModelLoader::is_open)
        .def_property_readonly("format", &io::FastModelLoader::format_string)
        .def_property_readonly("filepath", &io::FastModelLoader::filepath)
        .def_property_readonly("file_size", &io::FastModelLoader::file_size)
        .def_property_readonly("tensor_count", &io::FastModelLoader::tensor_count)
        .def_property_readonly("tensor_names", &io::FastModelLoader::tensor_names)
        .def("has_tensor", &io::FastModelLoader::has_tensor, py::arg("name"))
        .def("get_tensor_meta", &io::FastModelLoader::get_tensor_meta, py::arg("name"))
        .def("get_tensor", &io::FastModelLoader::get_tensor, py::arg("name"), py::arg("device") = DeviceType::CPU)
        .def("has_metadata", &io::FastModelLoader::has_metadata, py::arg("key"))
        .def("get_metadata", [](const io::FastModelLoader& self, const std::string& key) -> py::object {
            auto val = self.get_metadata(key);
            return std::visit([](auto&& arg) -> py::object {
                return py::cast(arg);
            }, val);
        }, py::arg("key"))
        .def("metadata", [](const io::FastModelLoader& self) -> py::dict {
            py::dict d;
            for (const auto& [k, v] : self.metadata()) {
                py::object obj = std::visit([](auto&& arg) -> py::object {
                    return py::cast(arg);
                }, v);
                d[py::cast(k)] = obj;
            }
            return d;
        })
        .def_static("load", &io::FastModelLoader::load, py::arg("filepath"))
        .def_static("load_gguf", &io::FastModelLoader::load_gguf, py::arg("filepath"))
        .def_static("load_safetensors", &io::FastModelLoader::load_safetensors, py::arg("filepath"))
        .def_static("save_dummy_gguf", &io::FastModelLoader::save_dummy_gguf,
                    py::arg("filepath"), py::arg("version"), py::arg("tensors"), py::arg("metadata") = std::unordered_map<std::string, std::string>{})
        .def_static("save_dummy_safetensors", &io::FastModelLoader::save_dummy_safetensors,
                    py::arg("filepath"), py::arg("tensors"), py::arg("metadata") = std::unordered_map<std::string, std::string>{});

    m.def("load_gguf", &io::FastModelLoader::load_gguf, py::arg("filepath"));
    m.def("load_safetensors", &io::FastModelLoader::load_safetensors, py::arg("filepath"));

    // Bare-Metal Multi-Threaded C++ BPE & WordPiece Tokenizer
    py::enum_<text::TokenizerType>(m, "TokenizerType")
        .value("BPE", text::TokenizerType::BPE)
        .value("WordPiece", text::TokenizerType::WordPiece);

    py::class_<text::TokenizerConfig>(m, "TokenizerConfig")
        .def(py::init<>())
        .def_readwrite("type", &text::TokenizerConfig::type)
        .def_readwrite("unk_token_id", &text::TokenizerConfig::unk_token_id)
        .def_readwrite("bos_token_id", &text::TokenizerConfig::bos_token_id)
        .def_readwrite("eos_token_id", &text::TokenizerConfig::eos_token_id)
        .def_readwrite("pad_token_id", &text::TokenizerConfig::pad_token_id)
        .def_readwrite("byte_fallback", &text::TokenizerConfig::byte_fallback)
        .def_readwrite("unk_token", &text::TokenizerConfig::unk_token)
        .def_readwrite("bos_token", &text::TokenizerConfig::bos_token)
        .def_readwrite("eos_token", &text::TokenizerConfig::eos_token)
        .def_readwrite("pad_token", &text::TokenizerConfig::pad_token);

    py::class_<text::FastTokenizer, std::shared_ptr<text::FastTokenizer>>(m, "FastTokenizer")
        .def(py::init<const text::TokenizerConfig&>(), py::arg("config") = text::TokenizerConfig{})
        .def("add_token", &text::FastTokenizer::add_token, py::arg("token"), py::arg("id"))
        .def("add_merge", &text::FastTokenizer::add_merge, py::arg("first"), py::arg("second"), py::arg("rank"))
        .def("add_special_token", &text::FastTokenizer::add_special_token, py::arg("token"), py::arg("id"))
        .def("load_vocab", &text::FastTokenizer::load_vocab, py::arg("vocab_path"))
        .def("load_merges", &text::FastTokenizer::load_merges, py::arg("merges_path"))
        .def("load_json", &text::FastTokenizer::load_json, py::arg("json_path"))
        .def_property_readonly("vocab_size", &text::FastTokenizer::vocab_size)
        .def("has_token", &text::FastTokenizer::has_token, py::arg("token"))
        .def("token_to_id", &text::FastTokenizer::token_to_id, py::arg("token"))
        .def("id_to_token", &text::FastTokenizer::id_to_token, py::arg("id"))
        .def("encode", &text::FastTokenizer::encode, py::arg("text"), py::arg("add_special_tokens") = false)
        .def("decode", &text::FastTokenizer::decode, py::arg("token_ids"), py::arg("skip_special_tokens") = true)
        .def("encode_to_tensor", &text::FastTokenizer::encode_to_tensor,
             py::arg("text"), py::arg("add_special_tokens") = false, py::arg("device") = DeviceType::CPU)
        .def("encode_batch", &text::FastTokenizer::encode_batch,
             py::arg("texts"), py::arg("add_special_tokens") = false, py::arg("num_threads") = 0)
        .def("decode_batch", &text::FastTokenizer::decode_batch,
             py::arg("batch_tokens"), py::arg("skip_special_tokens") = true, py::arg("num_threads") = 0)
        .def("encode_batch_to_tensor", &text::FastTokenizer::encode_batch_to_tensor,
             py::arg("texts"), py::arg("pad_id") = -1, py::arg("max_seq_len") = -1,
             py::arg("add_special_tokens") = false, py::arg("device") = DeviceType::CPU, py::arg("num_threads") = 0)
        .def_property_readonly("last_throughput_tokens_per_sec", &text::FastTokenizer::get_last_throughput_tokens_per_sec);

    // In-Engine Hardware-Accelerated Audio/Video Decoders Direct to Tensors
    py::class_<media::VideoInfo>(m, "VideoInfo")
        .def_readonly("num_frames", &media::VideoInfo::num_frames)
        .def_readonly("width", &media::VideoInfo::width)
        .def_readonly("height", &media::VideoInfo::height)
        .def_readonly("channels", &media::VideoInfo::channels)
        .def_readonly("fps", &media::VideoInfo::fps)
        .def_readonly("duration_sec", &media::VideoInfo::duration_sec)
        .def_readonly("codec", &media::VideoInfo::codec);

    py::class_<media::AudioInfo>(m, "AudioInfo")
        .def_readonly("num_samples", &media::AudioInfo::num_samples)
        .def_readonly("sample_rate", &media::AudioInfo::sample_rate)
        .def_readonly("channels", &media::AudioInfo::channels)
        .def_readonly("duration_sec", &media::AudioInfo::duration_sec)
        .def_readonly("bits_per_sample", &media::AudioInfo::bits_per_sample)
        .def_readonly("format", &media::AudioInfo::format);

    py::class_<media::HardwareMediaDecoder>(m, "HardwareMediaDecoder")
        .def_static("decode_video", &media::HardwareMediaDecoder::decode_video,
                    py::arg("filepath"), py::arg("max_frames") = -1, py::arg("target_width") = -1,
                    py::arg("target_height") = -1, py::arg("dtype") = DataType::Float32, py::arg("device") = DeviceType::CPU)
        .def_static("get_video_info", &media::HardwareMediaDecoder::get_video_info, py::arg("filepath"))
        .def_static("decode_audio", &media::HardwareMediaDecoder::decode_audio,
                    py::arg("filepath"), py::arg("target_sample_rate") = -1, py::arg("target_channels") = -1,
                    py::arg("dtype") = DataType::Float32, py::arg("device") = DeviceType::CPU)
        .def_static("get_audio_info", &media::HardwareMediaDecoder::get_audio_info, py::arg("filepath"))
        .def_static("is_hardware_video_acceleration_available", &media::HardwareMediaDecoder::is_hardware_video_acceleration_available)
        .def_static("is_hardware_audio_acceleration_available", &media::HardwareMediaDecoder::is_hardware_audio_acceleration_available)
        .def_static("get_hardware_backend_name", &media::HardwareMediaDecoder::get_hardware_backend_name)
        .def_static("save_synthetic_wav", &media::HardwareMediaDecoder::save_synthetic_wav,
                    py::arg("filepath"), py::arg("sample_rate") = 44100, py::arg("duration_sec") = 1.0, py::arg("frequency_hz") = 440.0f)
        .def_static("save_synthetic_video", &media::HardwareMediaDecoder::save_synthetic_video,
                    py::arg("filepath"), py::arg("width") = 128, py::arg("height") = 128, py::arg("num_frames") = 30, py::arg("fps") = 30.0);

    // Sub-2MB Self-Contained Deployment Packager (openkl-pack)
    py::enum_<pack::ActivationType>(m, "PackActivationType")
        .value("None", pack::ActivationType::None)
        .value("ReLU", pack::ActivationType::ReLU)
        .value("GELU", pack::ActivationType::GELU)
        .value("Sigmoid", pack::ActivationType::Sigmoid)
        .value("Tanh", pack::ActivationType::Tanh);

    py::class_<pack::LayerSpec>(m, "PackLayerSpec")
        .def(py::init<>())
        .def_readwrite("name", &pack::LayerSpec::name)
        .def_readwrite("in_features", &pack::LayerSpec::in_features)
        .def_readwrite("out_features", &pack::LayerSpec::out_features)
        .def_readwrite("activation", &pack::LayerSpec::activation)
        .def_readwrite("has_bias", &pack::LayerSpec::has_bias)
        .def_readwrite("weights", &pack::LayerSpec::weights)
        .def_readwrite("bias", &pack::LayerSpec::bias);

    py::class_<pack::ModelSpec>(m, "PackModelSpec")
        .def(py::init<>())
        .def_readwrite("model_name", &pack::ModelSpec::model_name)
        .def_readwrite("input_dim", &pack::ModelSpec::input_dim)
        .def_readwrite("output_dim", &pack::ModelSpec::output_dim)
        .def_readwrite("layers", &pack::ModelSpec::layers)
        .def("add_layer", &pack::ModelSpec::add_layer, py::arg("layer"));

    py::class_<pack::Packager>(m, "Packager")
        .def_static("generate_minimal_runtime_cpp", &pack::Packager::generate_minimal_runtime_cpp, py::arg("spec"))
        .def_static("compile_standalone", &pack::Packager::compile_standalone, py::arg("cpp_source"), py::arg("output_binary_path"))
        .def_static("export_standalone", &pack::Packager::export_standalone, py::arg("spec"), py::arg("output_binary_path"))
        .def_static("get_binary_size_bytes", &pack::Packager::get_binary_size_bytes, py::arg("binary_path"));

    // In-Engine Microsecond Asynchronous HTTP / WebSocket Serving Engine
    py::class_<serve::ServerConfig>(m, "ServerConfig")
        .def(py::init<>())
        .def_readwrite("host", &serve::ServerConfig::host)
        .def_readwrite("port", &serve::ServerConfig::port)
        .def_readwrite("max_connections", &serve::ServerConfig::max_connections)
        .def_readwrite("worker_threads", &serve::ServerConfig::worker_threads)
        .def_readwrite("batch_timeout_us", &serve::ServerConfig::batch_timeout_us)
        .def_readwrite("max_batch_size", &serve::ServerConfig::max_batch_size);

    py::class_<serve::ServerStats>(m, "ServerStats")
        .def_readonly("total_requests_served", &serve::ServerStats::total_requests_served)
        .def_readonly("total_batches_processed", &serve::ServerStats::total_batches_processed)
        .def_readonly("total_bytes_received", &serve::ServerStats::total_bytes_received)
        .def_readonly("total_bytes_sent", &serve::ServerStats::total_bytes_sent)
        .def_readonly("avg_latency_us", &serve::ServerStats::avg_latency_us)
        .def_readonly("requests_per_sec", &serve::ServerStats::requests_per_sec)
        .def_readonly("active_connections", &serve::ServerStats::active_connections);

    py::class_<serve::HttpRequest>(m, "HttpRequest")
        .def(py::init<>())
        .def_readwrite("method", &serve::HttpRequest::method)
        .def_readwrite("path", &serve::HttpRequest::path)
        .def_readwrite("content_type", &serve::HttpRequest::content_type)
        .def_readwrite("body", &serve::HttpRequest::body)
        .def_readwrite("tensor_payload", &serve::HttpRequest::tensor_payload);

    py::class_<serve::HttpResponse>(m, "HttpResponse")
        .def(py::init<>())
        .def_readonly("status_code", &serve::HttpResponse::status_code)
        .def_readonly("content_type", &serve::HttpResponse::content_type)
        .def_readonly("body", &serve::HttpResponse::body)
        .def_readonly("tensor_payload", &serve::HttpResponse::tensor_payload);

    py::class_<serve::MicroServer, std::shared_ptr<serve::MicroServer>>(m, "MicroServer")
        .def(py::init<const serve::ServerConfig&>(), py::arg("config") = serve::ServerConfig{})
        .def("start", &serve::MicroServer::start)
        .def("stop", &serve::MicroServer::stop)
        .def_property_readonly("is_running", &serve::MicroServer::is_running)
        .def_property_readonly("port", &serve::MicroServer::port)
        .def_property_readonly("host", &serve::MicroServer::host)
        .def("set_handler", [](serve::MicroServer& server, py::object py_fn) {
            server.set_handler([py_fn](const std::vector<float>& in) {
                py::gil_scoped_acquire gil;
                try {
                    py::list pyl;
                    for (float f : in) pyl.append(f);
                    py::object res = py_fn(pyl);
                    std::vector<float> out;
                    for (auto item : res) {
                        out.push_back(item.cast<float>());
                    }
                    return out;
                } catch (...) {
                    return in;
                }
            });
        }, py::arg("handler"))
        .def("process_request", &serve::MicroServer::process_request, py::arg("req"))
        .def("get_stats", [](const serve::MicroServer& s) {
            auto st = s.get_stats();
            py::dict d;
            d["total_requests_served"] = st.total_requests_served;
            d["total_batches_processed"] = st.total_batches_processed;
            d["total_bytes_received"] = st.total_bytes_received;
            d["total_bytes_sent"] = st.total_bytes_sent;
            d["avg_latency_us"] = st.avg_latency_us;
            d["requests_per_sec"] = st.requests_per_sec;
            d["active_connections"] = st.active_connections;
            return d;
        })
        .def("reset_stats", &serve::MicroServer::reset_stats);

    // Deterministic Time-Travel & Nanosecond Copy-on-Write Checkpointing
    py::class_<snapshot::CheckpointSnapshot, std::shared_ptr<snapshot::CheckpointSnapshot>>(m, "CheckpointSnapshot")
        .def_property_readonly("id", &snapshot::CheckpointSnapshot::id)
        .def_property_readonly("tag", &snapshot::CheckpointSnapshot::tag)
        .def_property_readonly("timestamp_ns", &snapshot::CheckpointSnapshot::timestamp_ns)
        .def_property_readonly("num_tensors", &snapshot::CheckpointSnapshot::num_tensors)
        .def_property_readonly("total_bytes_tracked", &snapshot::CheckpointSnapshot::total_bytes_tracked)
        .def("restore", &snapshot::CheckpointSnapshot::restore)
        .def("release", &snapshot::CheckpointSnapshot::release);

    py::class_<snapshot::CoWCheckpointManager, std::shared_ptr<snapshot::CoWCheckpointManager>>(m, "CoWCheckpointManager")
        .def(py::init<>())
        .def("register_numpy", [](snapshot::CoWCheckpointManager& mgr, const std::string& name, py::array arr) {
            py::buffer_info info = arr.request();
            size_t size_bytes = static_cast<size_t>(info.size * info.itemsize);
            std::vector<size_t> shape;
            for (auto s : info.shape) shape.push_back(static_cast<size_t>(s));
            mgr.register_tensor(name, info.ptr, size_bytes, shape, DataType::Float32);
        }, py::arg("name"), py::arg("array"))
        .def("create_checkpoint", &snapshot::CoWCheckpointManager::create_checkpoint, py::arg("tag") = "")
        .def("restore", &snapshot::CoWCheckpointManager::restore, py::arg("snapshot"))
        .def("num_registered_tensors", &snapshot::CoWCheckpointManager::num_registered_tensors)
        .def("total_managed_bytes", &snapshot::CoWCheckpointManager::total_managed_bytes)
        .def("snapshot_history_count", &snapshot::CoWCheckpointManager::snapshot_history_count)
        .def("get_snapshot_by_id", &snapshot::CoWCheckpointManager::get_snapshot_by_id, py::arg("id"))
        .def("clear_registered_tensors", &snapshot::CoWCheckpointManager::clear_registered_tensors);

    // Symbolic Dynamic Shapes & Lossless Polyhedral Kernel Fusion
    py::enum_<polyhedral::FusedOpType>(m, "FusedOpType")
        .value("Add", polyhedral::FusedOpType::Add)
        .value("Sub", polyhedral::FusedOpType::Sub)
        .value("Mul", polyhedral::FusedOpType::Mul)
        .value("Div", polyhedral::FusedOpType::Div)
        .value("ReLU", polyhedral::FusedOpType::ReLU)
        .value("GELU", polyhedral::FusedOpType::GELU)
        .value("SiLU", polyhedral::FusedOpType::SiLU)
        .value("Linear", polyhedral::FusedOpType::Linear)
        .value("BiasAdd", polyhedral::FusedOpType::BiasAdd)
        .value("LayerNorm", polyhedral::FusedOpType::LayerNorm)
        .export_values();

    py::class_<polyhedral::SymbolicGraph, std::shared_ptr<polyhedral::SymbolicGraph>>(m, "SymbolicGraph")
        .def(py::init<>())
        .def("add_placeholder", [](polyhedral::SymbolicGraph& g, const std::string& name, py::sequence dims) {
            std::vector<polyhedral::SymDim> sym_dims;
            for (auto item : dims) {
                if (py::isinstance<py::str>(item)) {
                    sym_dims.emplace_back(item.cast<std::string>());
                } else {
                    sym_dims.emplace_back(item.cast<int64_t>());
                }
            }
            return g.add_placeholder(name, sym_dims);
        }, py::arg("name"), py::arg("dims"))
        .def("add_op", [](polyhedral::SymbolicGraph& g,
                          polyhedral::FusedOpType type,
                          const std::vector<std::string>& inputs,
                          py::sequence out_dims,
                          const std::vector<float>& weights,
                          const std::vector<float>& bias) {
            std::vector<polyhedral::SymDim> sym_dims;
            for (auto item : out_dims) {
                if (py::isinstance<py::str>(item)) {
                    sym_dims.emplace_back(item.cast<std::string>());
                } else {
                    sym_dims.emplace_back(item.cast<int64_t>());
                }
            }
            return g.add_op(type, inputs, sym_dims, weights, bias);
        }, py::arg("type"), py::arg("inputs"), py::arg("out_dims"),
           py::arg("weights") = std::vector<float>{}, py::arg("bias") = std::vector<float>{});

    py::class_<polyhedral::ParameterizedFusedKernel, std::shared_ptr<polyhedral::ParameterizedFusedKernel>>(m, "ParameterizedFusedKernel")
        .def("execute", [](polyhedral::ParameterizedFusedKernel& kernel,
                           py::dict inputs_dict,
                           py::dict bindings_dict) {
            std::unordered_map<std::string, const float*> in_ptrs;
            std::vector<py::array_t<float, py::array::c_style>> retained_arrays;
            for (auto item : inputs_dict) {
                std::string k = item.first.cast<std::string>();
                py::array_t<float, py::array::c_style> arr = item.second.cast<py::array_t<float, py::array::c_style>>();
                retained_arrays.push_back(arr);
                in_ptrs[k] = arr.data();
            }
            std::unordered_map<std::string, int64_t> bindings;
            for (auto item : bindings_dict) {
                bindings[item.first.cast<std::string>()] = item.second.cast<int64_t>();
            }
            return kernel.execute(in_ptrs, bindings);
        }, py::arg("inputs"), py::arg("bindings"))
        .def_property_readonly("compilation_count", &polyhedral::ParameterizedFusedKernel::compilation_count)
        .def_property_readonly("execution_count", &polyhedral::ParameterizedFusedKernel::execution_count);

    py::class_<polyhedral::SymbolicFusionEngine, std::shared_ptr<polyhedral::SymbolicFusionEngine>>(m, "SymbolicFusionEngine")
        .def(py::init<>())
        .def("compile", &polyhedral::SymbolicFusionEngine::compile, py::arg("graph"))
        .def_property_readonly("total_compilations", &polyhedral::SymbolicFusionEngine::total_compilations)
        .def_property_readonly("total_recompilations", &polyhedral::SymbolicFusionEngine::total_recompilations);

    // =========================================================================
    // Mathematical Determinism, Hardware Traps & Native Telemetry
    // =========================================================================

    // Cross-Platform Bit-Exact Mathematical Reproducibility Engine
    py::class_<reproducibility::BitExactEngine>(m, "BitExactEngine")
        .def_static("instance", &reproducibility::BitExactEngine::instance, py::return_value_policy::reference)
        .def("set_enabled", &reproducibility::BitExactEngine::set_enabled, py::arg("enabled"))
        .def("is_enabled", &reproducibility::BitExactEngine::is_enabled)
        .def_static("deterministic_sum", [](py::array_t<float, py::array::c_style> arr) {
            return reproducibility::BitExactEngine::deterministic_sum(arr.data(), arr.size());
        }, py::arg("arr"))
        .def_static("deterministic_dot", [](py::array_t<float, py::array::c_style> a,
                                           py::array_t<float, py::array::c_style> b) {
            if (a.size() != b.size()) throw std::invalid_argument("Size mismatch for deterministic_dot");
            return reproducibility::BitExactEngine::deterministic_dot(a.data(), b.data(), a.size());
        }, py::arg("a"), py::arg("b"))
        .def_static("deterministic_gemm", [](py::array_t<float, py::array::c_style> a,
                                            py::array_t<float, py::array::c_style> b) {
            if (a.ndim() != 2 || b.ndim() != 2) throw std::invalid_argument("Matrices must be 2D");
            size_t M = a.shape(0), K = a.shape(1);
            size_t K2 = b.shape(0), N = b.shape(1);
            if (K != K2) throw std::invalid_argument("Inner matrix dimension mismatch");
            py::array_t<float, py::array::c_style> c({static_cast<ssize_t>(M), static_cast<ssize_t>(N)});
            reproducibility::BitExactEngine::deterministic_gemm(a.data(), b.data(), c.mutable_data(), M, K, N);
            return c;
        }, py::arg("a"), py::arg("b"))
        .def_static("sha256_digest", [](py::buffer b) {
            py::buffer_info info = b.request();
            size_t bytes = info.itemsize;
            for (auto d : info.shape) bytes *= d;
            return reproducibility::BitExactEngine::sha256_digest(info.ptr, bytes);
        }, py::arg("buffer"))
        .def_static("fill_uniform_random", [](size_t count, uint64_t seed, uint64_t offset) {
            py::array_t<float, py::array::c_style> arr(count);
            reproducibility::BitExactEngine::fill_uniform_random(arr.mutable_data(), count, seed, offset);
            return arr;
        }, py::arg("count"), py::arg("seed"), py::arg("offset") = 0);

    // Hardware Floating-Point NaN / Inf Trap Watchpoints
    py::enum_<debug::TrapFlags>(m, "TrapFlags")
        .value("TRAP_NONE", debug::TrapFlags::TRAP_NONE)
        .value("TRAP_NAN", debug::TrapFlags::TRAP_NAN)
        .value("TRAP_INF", debug::TrapFlags::TRAP_INF)
        .value("TRAP_OVERFLOW", debug::TrapFlags::TRAP_OVERFLOW)
        .value("TRAP_UNDERFLOW", debug::TrapFlags::TRAP_UNDERFLOW)
        .value("TRAP_ALL", debug::TrapFlags::TRAP_ALL)
        .export_values();

    py::class_<debug::HardwareTrapWatchpoint>(m, "HardwareTrapWatchpoint")
        .def_static("instance", &debug::HardwareTrapWatchpoint::instance, py::return_value_policy::reference)
        .def("enable", &debug::HardwareTrapWatchpoint::enable, py::arg("flags") = static_cast<uint32_t>(debug::TRAP_ALL), py::arg("abort_on_violation") = true)
        .def("disable", &debug::HardwareTrapWatchpoint::disable)
        .def("is_enabled", &debug::HardwareTrapWatchpoint::is_enabled)
        .def("get_flags", &debug::HardwareTrapWatchpoint::get_flags)
        .def("inspect_buffer", [](debug::HardwareTrapWatchpoint& hw, py::array_t<float, py::array::c_style> arr, const std::string& op_name) {
            auto report = hw.inspect_buffer(arr.data(), arr.size(), op_name.c_str());
            py::dict d;
            d["has_violation"] = report.has_violation;
            d["violation_type"] = report.violation_type;
            d["op_name"] = report.op_name;
            d["offending_index"] = report.offending_index;
            d["raw_bits"] = report.raw_bits;
            d["value"] = report.value;
            d["message"] = report.message;
            d["surrounding_context"] = report.surrounding_context;
            return d;
        }, py::arg("arr"), py::arg("op_name") = "tensor_op")
        .def("get_last_report", [](debug::HardwareTrapWatchpoint& hw) {
            auto report = hw.get_last_report();
            py::dict d;
            d["has_violation"] = report.has_violation;
            d["violation_type"] = report.violation_type;
            d["op_name"] = report.op_name;
            d["offending_index"] = report.offending_index;
            d["raw_bits"] = report.raw_bits;
            d["value"] = report.value;
            d["message"] = report.message;
            d["surrounding_context"] = report.surrounding_context;
            return d;
        });

    // Native Terminal ANSI & WebGPU Interactive Tensor Visualizer
    py::class_<viz::TensorVisualizer>(m, "TensorVisualizer")
        .def_static("compute_stats", [](py::array_t<float, py::array::c_style> arr) {
            auto st = viz::TensorVisualizer::compute_stats(arr.data(), arr.size());
            py::dict d;
            d["min_val"] = st.min_val;
            d["max_val"] = st.max_val;
            d["mean_val"] = st.mean_val;
            d["std_val"] = st.std_val;
            d["zero_count"] = st.zero_count;
            d["nan_count"] = st.nan_count;
            d["inf_count"] = st.inf_count;
            d["total_count"] = st.total_count;
            return d;
        }, py::arg("arr"))
        .def_static("render_sparkline", [](py::array_t<float, py::array::c_style> arr, size_t width) {
            return viz::TensorVisualizer::render_sparkline(arr.data(), arr.size(), width);
        }, py::arg("arr"), py::arg("width") = 40)
        .def_static("render_heatmap_2d", [](py::array_t<float, py::array::c_style> arr, size_t max_rows, size_t max_cols, bool use_color) {
            if (arr.ndim() != 2) throw std::invalid_argument("Array must be 2D for render_heatmap_2d");
            viz::VizConfig cfg;
            cfg.max_rows = max_rows;
            cfg.max_cols = max_cols;
            cfg.use_color = use_color;
            return viz::TensorVisualizer::render_heatmap_2d(arr.data(), arr.shape(0), arr.shape(1), cfg);
        }, py::arg("arr"), py::arg("max_rows") = 24, py::arg("max_cols") = 80, py::arg("use_color") = true)
        .def_static("render_histogram", [](py::array_t<float, py::array::c_style> arr, size_t bins, size_t bar_width) {
            return viz::TensorVisualizer::render_histogram(arr.data(), arr.size(), bins, bar_width);
        }, py::arg("arr"), py::arg("bins") = 15, py::arg("bar_width") = 30)
        .def_static("render_sparsity", [](py::array_t<float, py::array::c_style> arr, size_t max_rows, size_t max_cols) {
            if (arr.ndim() != 2) throw std::invalid_argument("Array must be 2D for render_sparsity");
            return viz::TensorVisualizer::render_sparsity(arr.data(), arr.shape(0), arr.shape(1), max_rows, max_cols);
        }, py::arg("arr"), py::arg("max_rows") = 20, py::arg("max_cols") = 40)
        .def_static("generate_webgpu_html", [](py::array_t<float, py::array::c_style> arr, const std::string& title) {
            size_t rows = arr.ndim() >= 2 ? arr.shape(0) : 1;
            size_t cols = arr.ndim() >= 2 ? arr.shape(1) : arr.size();
            return viz::TensorVisualizer::generate_webgpu_html(arr.data(), rows, cols, title);
        }, py::arg("arr"), py::arg("title") = "OpenKL WebGPU Tensor Visualizer");
}








