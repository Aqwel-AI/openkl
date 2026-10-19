#include "openkl/edge/edge_runtime.hpp"
#include <fstream>
#include <cmath>
#include <numeric>
#include <cstdlib>

namespace openkl {
namespace edge {

// ============================================================================
// EdgeArenaAllocator
// ============================================================================

EdgeArenaAllocator::EdgeArenaAllocator(size_t capacity_bytes)
    : capacity_(capacity_bytes), offset_(0) {
    if (capacity_ > 0) {
        int ret = posix_memalign(reinterpret_cast<void**>(&memory_), 64, capacity_);
        if (ret != 0 || !memory_) {
            memory_ = nullptr;
            throw std::bad_alloc();
        }
        std::memset(memory_, 0, capacity_);
    }
}

EdgeArenaAllocator::~EdgeArenaAllocator() {
    if (memory_) {
        std::free(memory_);
        memory_ = nullptr;
    }
}

EdgeArenaAllocator::EdgeArenaAllocator(EdgeArenaAllocator&& other) noexcept
    : memory_(other.memory_), capacity_(other.capacity_), offset_(other.offset_) {
    other.memory_ = nullptr;
    other.capacity_ = 0;
    other.offset_ = 0;
}

EdgeArenaAllocator& EdgeArenaAllocator::operator=(EdgeArenaAllocator&& other) noexcept {
    if (this != &other) {
        if (memory_) {
            std::free(memory_);
        }
        memory_ = other.memory_;
        capacity_ = other.capacity_;
        offset_ = other.offset_;

        other.memory_ = nullptr;
        other.capacity_ = 0;
        other.offset_ = 0;
    }
    return *this;
}

void* EdgeArenaAllocator::allocate(size_t bytes, size_t alignment) {
    if (!memory_ || bytes == 0) return nullptr;
    size_t aligned_offset = (offset_ + (alignment - 1)) & ~(alignment - 1);
    if (aligned_offset + bytes > capacity_) {
        throw std::bad_alloc();
    }
    void* ptr = memory_ + aligned_offset;
    offset_ = aligned_offset + bytes;
    return ptr;
}

void EdgeArenaAllocator::reset() {
    offset_ = 0;
}

// ============================================================================
// CompactEdgeModel
// ============================================================================

uint32_t CompactEdgeModel::add_tensor(const std::string& name,
                                     const std::vector<int64_t>& shape,
                                     DataType dtype,
                                     const void* weight_data,
                                     size_t byte_size) {
    CompactTensorDesc desc;
    desc.name = name;
    desc.shape = shape;
    desc.dtype = dtype;

    if (weight_data && byte_size > 0) {
        // 64-byte align weights payload
        size_t cur_len = weights_payload_.size();
        size_t rem = cur_len % 64;
        if (rem != 0) {
            weights_payload_.insert(weights_payload_.end(), 64 - rem, 0);
        }
        desc.byte_offset = weights_payload_.size();
        desc.byte_size = byte_size;

        const uint8_t* byte_ptr = reinterpret_cast<const uint8_t*>(weight_data);
        weights_payload_.insert(weights_payload_.end(), byte_ptr, byte_ptr + byte_size);
    } else {
        desc.byte_offset = 0;
        // Compute element count
        int64_t num_el = 1;
        for (auto d : shape) {
            num_el *= (d > 0 ? d : 1);
        }
        desc.byte_size = static_cast<uint64_t>(num_el * sizeof(float));
    }

    uint32_t id = static_cast<uint32_t>(tensors_.size());
    tensors_.push_back(std::move(desc));
    return id;
}

void CompactEdgeModel::add_input(uint32_t tensor_id) {
    inputs_.push_back(tensor_id);
}

void CompactEdgeModel::add_output(uint32_t tensor_id) {
    outputs_.push_back(tensor_id);
}

void CompactEdgeModel::add_operation(CompactEdgeOp op) {
    operations_.push_back(std::move(op));
}

std::vector<uint8_t> CompactEdgeModel::serialize() const {
    std::vector<uint8_t> buf;

    auto write_u32 = [&](uint32_t v) {
        size_t pos = buf.size();
        buf.resize(pos + 4);
        std::memcpy(&buf[pos], &v, 4);
    };

    auto write_u64 = [&](uint64_t v) {
        size_t pos = buf.size();
        buf.resize(pos + 8);
        std::memcpy(&buf[pos], &v, 8);
    };

    auto write_str = [&](const std::string& str) {
        write_u32(static_cast<uint32_t>(str.size()));
        size_t pos = buf.size();
        buf.resize(pos + str.size());
        std::memcpy(&buf[pos], str.data(), str.size());
    };

    // Header
    write_u32(MAGIC);
    write_u32(VERSION);
    write_u32(static_cast<uint32_t>(tensors_.size()));
    write_u32(static_cast<uint32_t>(operations_.size()));
    write_u32(static_cast<uint32_t>(inputs_.size()));
    write_u32(static_cast<uint32_t>(outputs_.size()));
    write_u64(static_cast<uint64_t>(weights_payload_.size()));

    // Tensors
    for (const auto& t : tensors_) {
        write_str(t.name);
        write_u32(static_cast<uint32_t>(t.shape.size()));
        for (auto d : t.shape) {
            write_u64(static_cast<uint64_t>(d));
        }
        write_u32(static_cast<uint32_t>(t.dtype));
        write_u64(t.byte_offset);
        write_u64(t.byte_size);
    }

    // Operations
    for (const auto& op : operations_) {
        write_u32(static_cast<uint32_t>(op.type));
        write_u32(static_cast<uint32_t>(op.input_tensor_ids.size()));
        for (auto in_id : op.input_tensor_ids) {
            write_u32(in_id);
        }
        write_u32(op.output_tensor_id);
        write_u32(static_cast<uint32_t>(op.float_params.size()));
        for (float p : op.float_params) {
            size_t pos = buf.size();
            buf.resize(pos + 4);
            std::memcpy(&buf[pos], &p, 4);
        }
    }

    // Inputs & Outputs
    for (auto in_id : inputs_) write_u32(in_id);
    for (auto out_id : outputs_) write_u32(out_id);

    // Weights payload
    if (!weights_payload_.empty()) {
        size_t pos = buf.size();
        buf.resize(pos + weights_payload_.size());
        std::memcpy(&buf[pos], weights_payload_.data(), weights_payload_.size());
    }

    return buf;
}

CompactEdgeModel CompactEdgeModel::deserialize(const uint8_t* data, size_t size) {
    if (!data || size < 28) {
        throw std::runtime_error("Invalid or truncated CompactEdgeModel buffer");
    }

    size_t cursor = 0;
    auto read_u32 = [&]() -> uint32_t {
        if (cursor + 4 > size) throw std::runtime_error("Buffer underflow reading uint32");
        uint32_t v;
        std::memcpy(&v, &data[cursor], 4);
        cursor += 4;
        return v;
    };

    auto read_u64 = [&]() -> uint64_t {
        if (cursor + 8 > size) throw std::runtime_error("Buffer underflow reading uint64");
        uint64_t v;
        std::memcpy(&v, &data[cursor], 8);
        cursor += 8;
        return v;
    };

    auto read_str = [&]() -> std::string {
        uint32_t len = read_u32();
        if (cursor + len > size) throw std::runtime_error("Buffer underflow reading string");
        std::string s(reinterpret_cast<const char*>(&data[cursor]), len);
        cursor += len;
        return s;
    };

    uint32_t magic = read_u32();
    if (magic != MAGIC) {
        throw std::runtime_error("Invalid magic for CompactEdgeModel: expected 0x454C4B4F");
    }
    uint32_t version = read_u32();
    (void)version;

    uint32_t num_tensors = read_u32();
    uint32_t num_ops = read_u32();
    uint32_t num_inputs = read_u32();
    uint32_t num_outputs = read_u32();
    uint64_t weights_size = read_u64();

    CompactEdgeModel model;

    // Tensors
    for (uint32_t i = 0; i < num_tensors; ++i) {
        CompactTensorDesc t;
        t.name = read_str();
        uint32_t rank = read_u32();
        for (uint32_t r = 0; r < rank; ++r) {
            t.shape.push_back(static_cast<int64_t>(read_u64()));
        }
        t.dtype = static_cast<DataType>(read_u32());
        t.byte_offset = read_u64();
        t.byte_size = read_u64();
        model.tensors_.push_back(std::move(t));
    }

    // Operations
    for (uint32_t i = 0; i < num_ops; ++i) {
        CompactEdgeOp op;
        op.type = static_cast<CompactEdgeOpType>(read_u32());
        uint32_t in_count = read_u32();
        for (uint32_t j = 0; j < in_count; ++j) {
            op.input_tensor_ids.push_back(read_u32());
        }
        op.output_tensor_id = read_u32();
        uint32_t param_count = read_u32();
        for (uint32_t j = 0; j < param_count; ++j) {
            if (cursor + 4 > size) throw std::runtime_error("Buffer underflow reading float param");
            float f;
            std::memcpy(&f, &data[cursor], 4);
            cursor += 4;
            op.float_params.push_back(f);
        }
        model.operations_.push_back(std::move(op));
    }

    // Inputs & Outputs
    for (uint32_t i = 0; i < num_inputs; ++i) {
        model.inputs_.push_back(read_u32());
    }
    for (uint32_t i = 0; i < num_outputs; ++i) {
        model.outputs_.push_back(read_u32());
    }

    // Weights payload
    if (weights_size > 0) {
        if (cursor + weights_size > size) {
            throw std::runtime_error("Buffer underflow reading weights payload");
        }
        model.weights_payload_.resize(weights_size);
        std::memcpy(model.weights_payload_.data(), &data[cursor], weights_size);
        cursor += weights_size;
    }

    return model;
}

bool CompactEdgeModel::save_to_file(const std::string& filepath) const {
    auto buf = serialize();
    std::ofstream out(filepath, std::ios::binary | std::ios::trunc);
    if (!out.is_open()) return false;
    out.write(reinterpret_cast<const char*>(buf.data()), buf.size());
    return true;
}

CompactEdgeModel CompactEdgeModel::load_from_file(const std::string& filepath) {
    std::ifstream in(filepath, std::ios::binary | std::ios::ate);
    if (!in.is_open()) {
        throw std::runtime_error("Cannot open file: " + filepath);
    }
    size_t sz = static_cast<size_t>(in.tellg());
    in.seekg(0, std::ios::beg);
    std::vector<uint8_t> buf(sz);
    in.read(reinterpret_cast<char*>(buf.data()), sz);
    return deserialize(buf.data(), sz);
}

// ============================================================================
// EdgeInferenceEngine
// ============================================================================

EdgeInferenceEngine::EdgeInferenceEngine(size_t arena_capacity)
    : arena_(arena_capacity) {}

bool EdgeInferenceEngine::load_model(const CompactEdgeModel& model) {
    auto t0 = std::chrono::high_resolution_clock::now();

    model_ = model;
    arena_.reset();
    tensor_arena_offsets_.clear();
    tensor_arena_offsets_.resize(model_.tensors().size(), 0);

    for (size_t i = 0; i < model_.tensors().size(); ++i) {
        const auto& t = model_.tensors()[i];
        size_t bsize = t.byte_size > 0 ? t.byte_size : 64;
        void* ptr = arena_.allocate(bsize, 64);
        size_t off = reinterpret_cast<uint8_t*>(ptr) - reinterpret_cast<uint8_t*>(arena_.base_ptr());
        tensor_arena_offsets_[i] = off;

        // Load static weights if present
        if (t.byte_size > 0 && t.byte_offset < model_.weights_data().size()) {
            size_t copy_len = std::min(static_cast<size_t>(t.byte_size),
                                       model_.weights_data().size() - static_cast<size_t>(t.byte_offset));
            std::memcpy(ptr, model_.weights_data().data() + t.byte_offset, copy_len);
        }
    }

    auto t1 = std::chrono::high_resolution_clock::now();
    cold_start_time_ms_ = std::chrono::duration<double, std::milli>(t1 - t0).count();
    is_loaded_ = true;
    return true;
}

void EdgeInferenceEngine::set_input(size_t input_idx, const float* data, size_t count) {
    if (!is_loaded_ || input_idx >= model_.inputs().size() || !data) return;
    uint32_t tid = model_.inputs()[input_idx];
    size_t off = tensor_arena_offsets_[tid];
    uint8_t* base = reinterpret_cast<uint8_t*>(arena_.base_ptr());
    float* dst = reinterpret_cast<float*>(base + off);
    std::memcpy(dst, data, count * sizeof(float));
}

void EdgeInferenceEngine::run() {
    if (!is_loaded_) return;
    auto t0 = std::chrono::high_resolution_clock::now();

    uint8_t* base = reinterpret_cast<uint8_t*>(arena_.base_ptr());

    auto get_tensor_ptr = [&](uint32_t tid) -> float* {
        return reinterpret_cast<float*>(base + tensor_arena_offsets_[tid]);
    };

    auto get_tensor_elements = [&](uint32_t tid) -> size_t {
        const auto& t = model_.tensors()[tid];
        size_t n = 1;
        for (auto d : t.shape) n *= (d > 0 ? d : 1);
        return n;
    };

    for (const auto& op : model_.operations()) {
        float* out = get_tensor_ptr(op.output_tensor_id);
        size_t out_elems = get_tensor_elements(op.output_tensor_id);

        switch (op.type) {
            case CompactEdgeOpType::Identity: {
                if (!op.input_tensor_ids.empty()) {
                    const float* in0 = get_tensor_ptr(op.input_tensor_ids[0]);
                    size_t count = std::min(out_elems, get_tensor_elements(op.input_tensor_ids[0]));
                    std::memcpy(out, in0, count * sizeof(float));
                }
                break;
            }
            case CompactEdgeOpType::Add: {
                if (op.input_tensor_ids.size() >= 2) {
                    const float* in0 = get_tensor_ptr(op.input_tensor_ids[0]);
                    const float* in1 = get_tensor_ptr(op.input_tensor_ids[1]);
                    for (size_t i = 0; i < out_elems; ++i) {
                        out[i] = in0[i] + in1[i];
                    }
                }
                break;
            }
            case CompactEdgeOpType::Sub: {
                if (op.input_tensor_ids.size() >= 2) {
                    const float* in0 = get_tensor_ptr(op.input_tensor_ids[0]);
                    const float* in1 = get_tensor_ptr(op.input_tensor_ids[1]);
                    for (size_t i = 0; i < out_elems; ++i) {
                        out[i] = in0[i] - in1[i];
                    }
                }
                break;
            }
            case CompactEdgeOpType::Mul: {
                if (op.input_tensor_ids.size() >= 2) {
                    const float* in0 = get_tensor_ptr(op.input_tensor_ids[0]);
                    const float* in1 = get_tensor_ptr(op.input_tensor_ids[1]);
                    for (size_t i = 0; i < out_elems; ++i) {
                        out[i] = in0[i] * in1[i];
                    }
                }
                break;
            }
            case CompactEdgeOpType::Relu: {
                if (!op.input_tensor_ids.empty()) {
                    const float* in0 = get_tensor_ptr(op.input_tensor_ids[0]);
                    for (size_t i = 0; i < out_elems; ++i) {
                        out[i] = in0[i] > 0.0f ? in0[i] : 0.0f;
                    }
                }
                break;
            }
            case CompactEdgeOpType::Gelu: {
                if (!op.input_tensor_ids.empty()) {
                    const float* in0 = get_tensor_ptr(op.input_tensor_ids[0]);
                    const float kSqrt2OverPi = 0.7978845608f;
                    for (size_t i = 0; i < out_elems; ++i) {
                        float x = in0[i];
                        float c = kSqrt2OverPi * (x + 0.044715f * x * x * x);
                        out[i] = 0.5f * x * (1.0f + std::tanh(c));
                    }
                }
                break;
            }
            case CompactEdgeOpType::Silu: {
                if (!op.input_tensor_ids.empty()) {
                    const float* in0 = get_tensor_ptr(op.input_tensor_ids[0]);
                    for (size_t i = 0; i < out_elems; ++i) {
                        float x = in0[i];
                        out[i] = x / (1.0f + std::exp(-x));
                    }
                }
                break;
            }
            case CompactEdgeOpType::Linear: {
                // Y = X * W^T + b (or X * W)
                // in0: X [M, K], in1: W [N, K], in2: bias [N] (optional)
                if (op.input_tensor_ids.size() >= 2) {
                    const float* inX = get_tensor_ptr(op.input_tensor_ids[0]);
                    const float* inW = get_tensor_ptr(op.input_tensor_ids[1]);
                    const float* inB = op.input_tensor_ids.size() > 2 ? get_tensor_ptr(op.input_tensor_ids[2]) : nullptr;

                    const auto& shapeX = model_.tensors()[op.input_tensor_ids[0]].shape;
                    const auto& shapeW = model_.tensors()[op.input_tensor_ids[1]].shape;

                    int64_t M = shapeX.size() > 1 ? shapeX[0] : 1;
                    int64_t K = shapeX.back();
                    int64_t N = shapeW[0];

                    for (int64_t m = 0; m < M; ++m) {
                        for (int64_t n = 0; n < N; ++n) {
                            float sum = inB ? inB[n] : 0.0f;
                            for (int64_t k = 0; k < K; ++k) {
                                sum += inX[m * K + k] * inW[n * K + k];
                            }
                            out[m * N + n] = sum;
                        }
                    }
                }
                break;
            }
            case CompactEdgeOpType::Softmax: {
                if (!op.input_tensor_ids.empty()) {
                    const float* in0 = get_tensor_ptr(op.input_tensor_ids[0]);
                    const auto& shape = model_.tensors()[op.output_tensor_id].shape;
                    size_t dim = shape.empty() ? 1 : static_cast<size_t>(shape.back());
                    size_t rows = out_elems / (dim > 0 ? dim : 1);

                    for (size_t r = 0; r < rows; ++r) {
                        const float* row_in = in0 + r * dim;
                        float* row_out = out + r * dim;

                        float max_v = row_in[0];
                        for (size_t d = 1; d < dim; ++d) {
                            if (row_in[d] > max_v) max_v = row_in[d];
                        }

                        float sum_exp = 0.0f;
                        for (size_t d = 0; d < dim; ++d) {
                            row_out[d] = std::exp(row_in[d] - max_v);
                            sum_exp += row_out[d];
                        }
                        float inv_sum = 1.0f / (sum_exp > 0.0f ? sum_exp : 1.0f);
                        for (size_t d = 0; d < dim; ++d) {
                            row_out[d] *= inv_sum;
                        }
                    }
                }
                break;
            }
            case CompactEdgeOpType::LayerNorm: {
                if (!op.input_tensor_ids.empty()) {
                    const float* in0 = get_tensor_ptr(op.input_tensor_ids[0]);
                    const auto& shape = model_.tensors()[op.output_tensor_id].shape;
                    size_t dim = shape.empty() ? 1 : static_cast<size_t>(shape.back());
                    size_t rows = out_elems / (dim > 0 ? dim : 1);
                    float eps = op.float_params.empty() ? 1e-5f : op.float_params[0];

                    for (size_t r = 0; r < rows; ++r) {
                        const float* row_in = in0 + r * dim;
                        float* row_out = out + r * dim;

                        float mean = 0.0f;
                        for (size_t d = 0; d < dim; ++d) mean += row_in[d];
                        mean /= dim;

                        float var = 0.0f;
                        for (size_t d = 0; d < dim; ++d) {
                            float diff = row_in[d] - mean;
                            var += diff * diff;
                        }
                        var /= dim;
                        float inv_std = 1.0f / std::sqrt(var + eps);

                        for (size_t d = 0; d < dim; ++d) {
                            row_out[d] = (row_in[d] - mean) * inv_std;
                        }
                    }
                }
                break;
            }
            default:
                break;
        }
    }

    auto t1 = std::chrono::high_resolution_clock::now();
    last_inference_time_us_ = std::chrono::duration<double, std::micro>(t1 - t0).count();
}

const float* EdgeInferenceEngine::get_output(size_t output_idx, size_t* out_count) const {
    if (!is_loaded_ || output_idx >= model_.outputs().size()) {
        if (out_count) *out_count = 0;
        return nullptr;
    }
    uint32_t tid = model_.outputs()[output_idx];
    size_t off = tensor_arena_offsets_[tid];
    const uint8_t* base = reinterpret_cast<const uint8_t*>(arena_.base_ptr());

    if (out_count) {
        const auto& t = model_.tensors()[tid];
        size_t n = 1;
        for (auto d : t.shape) n *= (d > 0 ? d : 1);
        *out_count = n;
    }
    return reinterpret_cast<const float*>(base + off);
}

} // namespace edge
} // namespace openkl
