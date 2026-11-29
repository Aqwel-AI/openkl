#include "openkl/dlpack.hpp"
#include <stdexcept>
#include <numeric>

namespace openkl {
namespace dlpack {

DLDataType to_dlpack_dtype(DataType dt) {
    switch (dt) {
        case DataType::Float16:  return { kDLFloat, 16, 1 };
        case DataType::BFloat16: return { kDLBfloat, 16, 1 };
        case DataType::Float32:  return { kDLFloat, 32, 1 };
        case DataType::Float64:  return { kDLFloat, 64, 1 };
        case DataType::Int8:     return { kDLInt, 8, 1 };
        case DataType::Int16:    return { kDLInt, 16, 1 };
        case DataType::Int32:    return { kDLInt, 32, 1 };
        case DataType::Int64:    return { kDLInt, 64, 1 };
        case DataType::UInt8:    return { kDLUInt, 8, 1 };
        case DataType::UInt16:   return { kDLUInt, 16, 1 };
        case DataType::UInt32:   return { kDLUInt, 32, 1 };
        case DataType::UInt64:   return { kDLUInt, 64, 1 };
        case DataType::Bool:     return { kDLBool, 8, 1 };
        default:
            throw std::runtime_error("Unsupported OpenKL DataType for DLPack: " + data_type_name(dt));
    }
}

DataType from_dlpack_dtype(DLDataType dt) {
    if (dt.lanes != 1) {
        throw std::runtime_error("Unsupported DLPack lanes != 1");
    }
    switch (dt.code) {
        case kDLFloat:
            if (dt.bits == 16) return DataType::Float16;
            if (dt.bits == 32) return DataType::Float32;
            if (dt.bits == 64) return DataType::Float64;
            break;
        case kDLBfloat:
            if (dt.bits == 16) return DataType::BFloat16;
            break;
        case kDLInt:
            if (dt.bits == 8) return DataType::Int8;
            if (dt.bits == 16) return DataType::Int16;
            if (dt.bits == 32) return DataType::Int32;
            if (dt.bits == 64) return DataType::Int64;
            break;
        case kDLUInt:
            if (dt.bits == 8) return DataType::UInt8;
            if (dt.bits == 16) return DataType::UInt16;
            if (dt.bits == 32) return DataType::UInt32;
            if (dt.bits == 64) return DataType::UInt64;
            break;
        case kDLBool:
            return DataType::Bool;
        default:
            break;
    }
    throw std::runtime_error("Unsupported DLPack DataType: code=" + std::to_string(dt.code) + ", bits=" + std::to_string(dt.bits));
}

std::pair<int, int> get_dlpack_device(const std::shared_ptr<NDArray>& arr) {
    if (arr && arr->device() == DeviceType::CUDA) {
        return { static_cast<int>(kDLCUDA), 0 };
    }
    // Apple Metal UMA memory is unified host-accessible memory, mapped to kDLCPU (1) for PyTorch/NumPy interop
    return { static_cast<int>(kDLCPU), 0 };
}

struct DLManagedContext {
    std::shared_ptr<NDArray> arr;
    std::vector<int64_t> shape;
    std::vector<int64_t> strides;
};

static void dlpack_deleter(DLManagedTensor* self) {
    if (self) {
        DLManagedContext* ctx = static_cast<DLManagedContext*>(self->manager_ctx);
        delete ctx;
        delete self;
    }
}

DLManagedTensor* export_ndarray_to_dlpack(const std::shared_ptr<NDArray>& arr) {
    if (!arr) {
        throw std::invalid_argument("Cannot export null NDArray to DLPack");
    }
    DLManagedTensor* dlmt = new DLManagedTensor();
    auto ctx = new DLManagedContext();
    ctx->arr = arr;
    ctx->shape = arr->shape();
    ctx->strides.resize(arr->ndim());

    int64_t itemsize = static_cast<int64_t>(arr->itemsize());
    for (size_t i = 0; i < arr->ndim(); ++i) {
        ctx->strides[i] = (itemsize > 0) ? (arr->strides()[i] / itemsize) : 0;
    }

    dlmt->dl_tensor.data = const_cast<void*>(arr->raw_data());
    auto dev_pair = get_dlpack_device(arr);
    dlmt->dl_tensor.device.device_type = static_cast<DLDeviceType>(dev_pair.first);
    dlmt->dl_tensor.device.device_id = dev_pair.second;
    dlmt->dl_tensor.ndim = static_cast<int32_t>(arr->ndim());
    dlmt->dl_tensor.dtype = to_dlpack_dtype(arr->dtype());
    dlmt->dl_tensor.shape = ctx->shape.data();
    dlmt->dl_tensor.strides = ctx->strides.data();
    dlmt->dl_tensor.byte_offset = 0;

    dlmt->manager_ctx = ctx;
    dlmt->deleter = dlpack_deleter;

    return dlmt;
}

std::shared_ptr<NDArray> import_ndarray_from_dlpack(DLManagedTensor* dlmt) {
    if (!dlmt) {
        throw std::invalid_argument("Null DLManagedTensor pointer");
    }
    const auto& tensor = dlmt->dl_tensor;
    DataType dt = from_dlpack_dtype(tensor.dtype);
    size_t itemsize = data_type_size(dt);

    std::vector<int64_t> shape(tensor.shape, tensor.shape + tensor.ndim);
    std::vector<int64_t> strides(tensor.ndim);
    if (tensor.strides != nullptr) {
        for (int32_t i = 0; i < tensor.ndim; ++i) {
            strides[i] = tensor.strides[i] * static_cast<int64_t>(itemsize);
        }
    } else {
        int64_t cur_stride = static_cast<int64_t>(itemsize);
        for (int32_t i = tensor.ndim - 1; i >= 0; --i) {
            strides[i] = cur_stride;
            cur_stride *= (shape[i] > 0 ? shape[i] : 1);
        }
    }

    DeviceType dev = DeviceType::CPU;
    if (tensor.device.device_type == kDLCUDA || tensor.device.device_type == kDLCUDAManaged) {
        dev = DeviceType::CUDA;
    } else if (tensor.device.device_type == kDLMetal) {
        dev = DeviceType::Metal;
    }

    size_t num_elements = 1;
    for (int64_t s : shape) {
        num_elements *= (s > 0 ? static_cast<size_t>(s) : 0);
    }
    size_t total_bytes = num_elements * itemsize;
    if (total_bytes == 0) total_bytes = 64;

    void* data_ptr = static_cast<char*>(tensor.data) + tensor.byte_offset;

    auto buf = Buffer::from_unowned(data_ptr, total_bytes, dev, [dlmt]() {
        if (dlmt && dlmt->deleter) {
            dlmt->deleter(dlmt);
        }
    });

    return NDArray::from_buffer(buf, shape, strides, 0, dt);
}

} // namespace dlpack
} // namespace openkl
