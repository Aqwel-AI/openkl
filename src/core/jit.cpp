#include "openkl/compute/jit.hpp"
#include "openkl/core/buffer.hpp"
#include "openkl/core/column.hpp"
#include "openkl/core/table.hpp"

#ifdef OPENKL_ENABLE_METAL
#include "../metal/metal_engine.h"
#endif

#include <stdexcept>
#include <vector>
#include <iostream>

namespace openkl {
namespace jit {

static double get_col_double(const Column& col, size_t idx) {
    if (!col.buffer() || !col.buffer()->data()) return 0.0;
    const uint8_t* raw = reinterpret_cast<const uint8_t*>(col.buffer()->data());
    switch (col.type()) {
        case DataType::Float32: return static_cast<double>(reinterpret_cast<const float*>(raw)[idx]);
        case DataType::Float64: return reinterpret_cast<const double*>(raw)[idx];
        case DataType::Int32:   return static_cast<double>(reinterpret_cast<const int32_t*>(raw)[idx]);
        case DataType::Int64:   return static_cast<double>(reinterpret_cast<const int64_t*>(raw)[idx]);
        case DataType::UInt8:   return static_cast<double>(reinterpret_cast<const uint8_t*>(raw)[idx]);
        case DataType::Bool:    return static_cast<double>(reinterpret_cast<const uint8_t*>(raw)[idx] ? 1.0 : 0.0);
        case DataType::Timestamp: return static_cast<double>(reinterpret_cast<const int64_t*>(raw)[idx]);
        default:
            throw std::runtime_error("Unsupported column data type for UDF conversion");
    }
}

static void set_col_double(void* out_raw, DataType out_type, size_t idx, double val) {
    switch (out_type) {
        case DataType::Float32:
            reinterpret_cast<float*>(out_raw)[idx] = static_cast<float>(val);
            break;
        case DataType::Float64:
            reinterpret_cast<double*>(out_raw)[idx] = val;
            break;
        case DataType::Int32:
            reinterpret_cast<int32_t*>(out_raw)[idx] = static_cast<int32_t>(val);
            break;
        case DataType::Int64:
            reinterpret_cast<int64_t*>(out_raw)[idx] = static_cast<int64_t>(val);
            break;
        case DataType::UInt8:
            reinterpret_cast<uint8_t*>(out_raw)[idx] = static_cast<uint8_t>(val);
            break;
        case DataType::Bool:
            reinterpret_cast<uint8_t*>(out_raw)[idx] = (val != 0.0) ? 1 : 0;
            break;
        default:
            throw std::runtime_error("Unsupported output data type for UDF result");
    }
}

Column apply_udf(const Column& input,
                 const std::function<double(double)>& func,
                 DataType out_type) {
    size_t n = input.size();
    size_t out_elem_size = data_type_size(out_type);
    auto out_buf = Buffer::create(n * out_elem_size, DeviceType::CPU);
    void* out_raw = out_buf->data();

    for (size_t i = 0; i < n; ++i) {
        double val = get_col_double(input, i);
        double res = func(val);
        set_col_double(out_raw, out_type, i, res);
    }

    return Column(out_type, n, std::move(out_buf), nullptr, input.name() + "_applied");
}

Column apply_udf_binary(const Column& a,
                        const Column& b,
                        const std::function<double(double, double)>& func,
                        DataType out_type) {
    if (a.size() != b.size()) {
        throw std::runtime_error("apply_udf_binary: Column size mismatch (" +
                                 std::to_string(a.size()) + " vs " + std::to_string(b.size()) + ")");
    }

    size_t n = a.size();
    size_t out_elem_size = data_type_size(out_type);
    auto out_buf = Buffer::create(n * out_elem_size, DeviceType::CPU);
    void* out_raw = out_buf->data();

    for (size_t i = 0; i < n; ++i) {
        double val_a = get_col_double(a, i);
        double val_b = get_col_double(b, i);
        double res = func(val_a, val_b);
        set_col_double(out_raw, out_type, i, res);
    }

    return Column(out_type, n, std::move(out_buf), nullptr, "binary_applied");
}

Column apply_row_udf(const Table& table,
                     const std::vector<std::string>& col_names,
                     const std::function<double(const std::vector<double>&)>& row_func,
                     DataType out_type) {
    size_t num_rows = table.num_rows();
    std::vector<std::shared_ptr<Column>> cols;
    cols.reserve(col_names.size());
    for (const auto& name : col_names) {
        cols.push_back(table.get_column(name));
    }

    size_t out_elem_size = data_type_size(out_type);
    auto out_buf = Buffer::create(num_rows * out_elem_size, DeviceType::CPU);
    void* out_raw = out_buf->data();

    std::vector<double> row_buf(cols.size());
    for (size_t r = 0; r < num_rows; ++r) {
        for (size_t c = 0; c < cols.size(); ++c) {
            row_buf[c] = get_col_double(*cols[c], r);
        }
        double res = row_func(row_buf);
        set_col_double(out_raw, out_type, r, res);
    }

    return Column(out_type, num_rows, std::move(out_buf), nullptr, "row_applied");
}

static std::shared_ptr<Buffer> ensure_float32_buffer(const Column& col, size_t count) {
    if (col.type() == DataType::Float32 && col.buffer()) {
        return col.buffer();
    }
    auto f32_buf = Buffer::create(count * sizeof(float), DeviceType::Metal);
    float* f32_raw = reinterpret_cast<float*>(f32_buf->data());
    for (size_t i = 0; i < count; ++i) {
        f32_raw[i] = static_cast<float>(get_col_double(col, i));
    }
    return f32_buf;
}

Column compile_and_eval_metal_unary(const Column& input,
                                    const std::string& msl_expr,
                                    DataType out_type) {
#ifdef OPENKL_ENABLE_METAL
    size_t n = input.size();
    if (n == 0) {
        return Column(out_type, 0, Buffer::create(0, DeviceType::Metal), nullptr, "jit_out");
    }

    auto in_f32 = ensure_float32_buffer(input, n);
    auto out_buf = Buffer::create(n * sizeof(float), DeviceType::Metal);

    bool ok = metal::compile_and_run_unary_msl(
        in_f32->data(),
        out_buf->data(),
        n,
        msl_expr,
        in_f32->native_handle(),
        out_buf->native_handle()
    );

    if (!ok) {
        throw std::runtime_error("Metal JIT compilation or execution failed for expression: " + msl_expr);
    }

    if (out_type == DataType::Float32) {
        return Column(out_type, n, std::move(out_buf), nullptr, "jit_out");
    } else {
        auto final_buf = Buffer::create(n * data_type_size(out_type), DeviceType::CPU);
        const float* raw_f32 = reinterpret_cast<const float*>(out_buf->data());
        for (size_t i = 0; i < n; ++i) {
            set_col_double(final_buf->data(), out_type, i, static_cast<double>(raw_f32[i]));
        }
        return Column(out_type, n, std::move(final_buf), nullptr, "jit_out");
    }
#else
    (void)input; (void)msl_expr; (void)out_type;
    throw std::runtime_error("OpenKL was compiled without Apple Metal GPU acceleration.");
#endif
}

Column compile_and_eval_metal_binary(const Column& a,
                                     const Column& b,
                                     const std::string& msl_expr,
                                     DataType out_type) {
#ifdef OPENKL_ENABLE_METAL
    if (a.size() != b.size()) {
        throw std::runtime_error("compile_and_eval_metal_binary: size mismatch");
    }
    size_t n = a.size();
    if (n == 0) {
        return Column(out_type, 0, Buffer::create(0, DeviceType::Metal), nullptr, "jit_out");
    }

    auto a_f32 = ensure_float32_buffer(a, n);
    auto b_f32 = ensure_float32_buffer(b, n);
    auto out_buf = Buffer::create(n * sizeof(float), DeviceType::Metal);

    bool ok = metal::compile_and_run_binary_msl(
        a_f32->data(),
        b_f32->data(),
        out_buf->data(),
        n,
        msl_expr,
        a_f32->native_handle(),
        b_f32->native_handle(),
        out_buf->native_handle()
    );

    if (!ok) {
        throw std::runtime_error("Metal JIT compilation or execution failed for expression: " + msl_expr);
    }

    if (out_type == DataType::Float32) {
        return Column(out_type, n, std::move(out_buf), nullptr, "jit_out");
    } else {
        auto final_buf = Buffer::create(n * data_type_size(out_type), DeviceType::CPU);
        const float* raw_f32 = reinterpret_cast<const float*>(out_buf->data());
        for (size_t i = 0; i < n; ++i) {
            set_col_double(final_buf->data(), out_type, i, static_cast<double>(raw_f32[i]));
        }
        return Column(out_type, n, std::move(final_buf), nullptr, "jit_out");
    }
#else
    (void)a; (void)b; (void)msl_expr; (void)out_type;
    throw std::runtime_error("OpenKL was compiled without Apple Metal GPU acceleration.");
#endif
}

Column compile_and_eval_metal_multi(const Table& table,
                                    const std::vector<std::string>& col_names,
                                    const std::string& msl_expr,
                                    DataType out_type) {
#ifdef OPENKL_ENABLE_METAL
    size_t n = table.num_rows();
    if (n == 0) {
        return Column(out_type, 0, Buffer::create(0, DeviceType::Metal), nullptr, "jit_out");
    }

    std::vector<std::shared_ptr<Buffer>> f32_bufs;
    std::vector<const void*> in_ptrs;
    std::vector<void*> in_handles;
    f32_bufs.reserve(col_names.size());
    in_ptrs.reserve(col_names.size());
    in_handles.reserve(col_names.size());

    for (const auto& name : col_names) {
        auto col = table.get_column(name);
        auto f32 = ensure_float32_buffer(*col, n);
        f32_bufs.push_back(f32);
        in_ptrs.push_back(f32->data());
        in_handles.push_back(f32->native_handle());
    }

    auto out_buf = Buffer::create(n * sizeof(float), DeviceType::Metal);

    bool ok = metal::compile_and_run_multi_msl(
        in_ptrs,
        out_buf->data(),
        n,
        msl_expr,
        in_handles,
        out_buf->native_handle()
    );

    if (!ok) {
        throw std::runtime_error("Metal JIT multi-column compilation failed for expression: " + msl_expr);
    }

    if (out_type == DataType::Float32) {
        return Column(out_type, n, std::move(out_buf), nullptr, "jit_out");
    } else {
        auto final_buf = Buffer::create(n * data_type_size(out_type), DeviceType::CPU);
        const float* raw_f32 = reinterpret_cast<const float*>(out_buf->data());
        for (size_t i = 0; i < n; ++i) {
            set_col_double(final_buf->data(), out_type, i, static_cast<double>(raw_f32[i]));
        }
        return Column(out_type, n, std::move(final_buf), nullptr, "jit_out");
    }
#else
    (void)table; (void)col_names; (void)msl_expr; (void)out_type;
    throw std::runtime_error("OpenKL was compiled without Apple Metal GPU acceleration.");
#endif
}

} // namespace jit
} // namespace openkl
