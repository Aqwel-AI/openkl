#include "openkl/compute/multi_gpu.hpp"
#include "openkl/core/buffer.hpp"
#include "openkl/compute/engine.hpp"

#ifdef OPENKL_ENABLE_METAL
#include "../metal/metal_engine.h"
#endif

#ifdef OPENKL_ENABLE_CUDA
#include "../cuda/cuda_engine.h"
#endif

#include <iostream>
#include <algorithm>
#include <stdexcept>
#include <thread>
#include <numeric>

namespace openkl {
namespace multi_device {

std::vector<DeviceInfo> enumerate_devices() {
    std::vector<DeviceInfo> devices;
    int next_id = 0;

#ifdef OPENKL_ENABLE_METAL
    if (metal::is_available()) {
        auto names = metal::get_device_names();
        for (size_t i = 0; i < names.size(); ++i) {
            DeviceInfo d;
            d.device_id = next_id++;
            d.name = names[i];
            d.type = DeviceType::Metal;
            d.total_memory_bytes = 16ULL * 1024 * 1024 * 1024; // UMA shared memory
            d.is_default = (i == 0);
            devices.push_back(d);
        }
    }
#endif

#ifdef OPENKL_ENABLE_CUDA
    if (cuda::is_available()) {
        int cuda_count = cuda::get_device_count();
        for (int i = 0; i < cuda_count; ++i) {
            DeviceInfo d;
            d.device_id = next_id++;
            d.name = cuda::get_device_name(i);
            d.type = DeviceType::CUDA;
            d.total_memory_bytes = cuda::get_device_memory(i);
            d.is_default = (next_id == 1);
            devices.push_back(d);
        }
    }
#endif

    // Always include CPU host device
    DeviceInfo cpu_dev;
    cpu_dev.device_id = next_id++;
    cpu_dev.name = "Host CPU (SIMD)";
    cpu_dev.type = DeviceType::CPU;
    cpu_dev.total_memory_bytes = 32ULL * 1024 * 1024 * 1024;
    cpu_dev.is_default = devices.empty();
    devices.push_back(cpu_dev);

    return devices;
}

int get_accelerator_count() {
    int count = 0;
#ifdef OPENKL_ENABLE_METAL
    if (metal::is_available()) {
        count += std::max(1, metal::get_device_count());
    }
#endif
#ifdef OPENKL_ENABLE_CUDA
    if (cuda::is_available()) {
        count += cuda::get_device_count();
    }
#endif
    return count;
}

double multi_device_sum(const Column& input, int num_devices) {
    size_t n = input.size();
    if (n == 0) return 0.0;
    if (num_devices <= 0) {
        num_devices = std::max(1, get_accelerator_count());
    }

#ifdef OPENKL_ENABLE_METAL
    if (metal::is_available() && input.type() == DataType::Float32) {
        return metal::multi_stream_sum_float(input.buffer()->data(), n, num_devices);
    }
#endif

    // Vectorized CPU fallback
    return Engine::sum(input);
}

Column multi_device_add(const Column& a, const Column& b, int num_devices) {
    if (a.size() != b.size()) {
        throw std::runtime_error("multi_device_add: size mismatch");
    }
    size_t n = a.size();
    if (num_devices <= 0) {
        num_devices = std::max(1, get_accelerator_count());
    }

#ifdef OPENKL_ENABLE_METAL
    if (metal::is_available() && a.type() == DataType::Float32 && b.type() == DataType::Float32) {
        auto out_buf = Buffer::create(n * sizeof(float), DeviceType::Metal);
        metal::multi_stream_add_float(a.buffer()->data(), b.buffer()->data(), out_buf->data(), n, num_devices);
        return Column(DataType::Float32, n, std::move(out_buf), nullptr, a.name() + "_add_" + b.name());
    }
#endif

    return *Engine::add(a, b);
}

std::vector<std::shared_ptr<Table>> scatter_table(const Table& table, int num_devices) {
    if (num_devices <= 0) num_devices = 1;
    size_t total_rows = table.num_rows();
    std::vector<std::shared_ptr<Table>> result;
    if (total_rows == 0) {
        for (int i = 0; i < num_devices; ++i) {
            result.push_back(Table::create({}));
        }
        return result;
    }

    size_t chunk_rows = (total_rows + num_devices - 1) / num_devices;
    for (int i = 0; i < num_devices; ++i) {
        size_t start = i * chunk_rows;
        if (start >= total_rows) {
            result.push_back(Table::create({}));
            continue;
        }
        size_t len = std::min(chunk_rows, total_rows - start);
        result.push_back(table.slice(start, len));
    }
    return result;
}

std::shared_ptr<Table> gather_tables(const std::vector<std::shared_ptr<Table>>& tables) {
    return Table::concat(tables);
}

} // namespace multi_device
} // namespace openkl
