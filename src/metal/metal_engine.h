#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>
#include "openkl/device/memory_pool.hpp"
#include "openkl/core/buffer.hpp"

namespace openkl {
namespace metal {

bool is_available();
void* create_command_queue();
void free_command_queue(void* handle);
void begin_batch(void* queue, std::function<void(std::shared_ptr<Completion>)> track);
void flush_batch();
void end_batch();
bool enqueue_binary(const char* operation, const std::shared_ptr<Buffer>& a,
                    const std::shared_ptr<Buffer>& b, const std::shared_ptr<Buffer>& output,
                    size_t count);
MemoryPoolStats scratch_pool_stats();
size_t free_memory_bytes();
void trim_scratch_pool();
void set_scratch_pool_limit(size_t bytes);
std::string get_device_name();

void* allocate_buffer(size_t bytes, void** out_native_handle);
void free_buffer(void* native_handle);

// Multi-Device & Multi-Stream Acceleration
int get_device_count();
std::vector<std::string> get_device_names();
double multi_stream_sum_float(const void* data, size_t count, int num_streams);
void multi_stream_add_float(const void* a, const void* b, void* out, size_t count, int num_streams);

// Reductions
double sum_float(const void* data, size_t count, void* mtl_buf_handle = nullptr);
double sum_double(const void* data, size_t count, void* mtl_buf_handle = nullptr);
double sum_int32(const void* data, size_t count, void* mtl_buf_handle = nullptr);
double sum_int64(const void* data, size_t count, void* mtl_buf_handle = nullptr);

double min_float(const void* data, size_t count, void* mtl_buf_handle = nullptr);
double max_float(const void* data, size_t count, void* mtl_buf_handle = nullptr);

// Matrix Operations (GEMM)
void matmul_float(const void* a, const void* b, void* out,
                  size_t M, size_t K, size_t N,
                  void* handle_a = nullptr, void* handle_b = nullptr, void* handle_out = nullptr);

// Binary arithmetic
void add_float(const void* a, const void* b, void* out, size_t count,
               void* handle_a = nullptr, void* handle_b = nullptr, void* handle_out = nullptr);
void subtract_float(const void* a, const void* b, void* out, size_t count,
                    void* handle_a = nullptr, void* handle_b = nullptr, void* handle_out = nullptr);
void multiply_float(const void* a, const void* b, void* out, size_t count,
                    void* handle_a = nullptr, void* handle_b = nullptr, void* handle_out = nullptr);
void divide_float(const void* a, const void* b, void* out, size_t count,
                  void* handle_a = nullptr, void* handle_b = nullptr, void* handle_out = nullptr);
void modulo_float(const void* a, const void* b, void* out, size_t count,
                  void* handle_a = nullptr, void* handle_b = nullptr, void* handle_out = nullptr);
void power_float(const void* a, const void* b, void* out, size_t count,
                 void* handle_a = nullptr, void* handle_b = nullptr, void* handle_out = nullptr);

// Scalar arithmetic
void add_scalar_float(const void* a, float scalar, void* out, size_t count,
                      void* handle_a = nullptr, void* handle_out = nullptr);
void subtract_scalar_float(const void* a, float scalar, void* out, size_t count,
                           void* handle_a = nullptr, void* handle_out = nullptr);
void rsubtract_scalar_float(const void* a, float scalar, void* out, size_t count,
                            void* handle_a = nullptr, void* handle_out = nullptr);
void multiply_scalar_float(const void* a, float scalar, void* out, size_t count,
                           void* handle_a = nullptr, void* handle_out = nullptr);
void divide_scalar_float(const void* a, float scalar, void* out, size_t count,
                         void* handle_a = nullptr, void* handle_out = nullptr);
void rdivide_scalar_float(const void* a, float scalar, void* out, size_t count,
                          void* handle_a = nullptr, void* handle_out = nullptr);
void modulo_scalar_float(const void* a, float scalar, void* out, size_t count,
                         void* handle_a = nullptr, void* handle_out = nullptr);
void power_scalar_float(const void* a, float scalar, void* out, size_t count,
                        void* handle_a = nullptr, void* handle_out = nullptr);
void rpower_scalar_float(const void* a, float scalar, void* out, size_t count,
                         void* handle_a = nullptr, void* handle_out = nullptr);

// Unary math
void abs_float(const void* a, void* out, size_t count, void* handle_a = nullptr, void* handle_out = nullptr);
void sqrt_float(const void* a, void* out, size_t count, void* handle_a = nullptr, void* handle_out = nullptr);
void exp_float(const void* a, void* out, size_t count, void* handle_a = nullptr, void* handle_out = nullptr);
void log_float(const void* a, void* out, size_t count, void* handle_a = nullptr, void* handle_out = nullptr);

// Comparisons (Scalar & Binary)
void greater_than_float(const void* a, float threshold, void* out_mask, size_t count,
                        void* handle_a = nullptr, void* handle_out = nullptr);
void greater_equal_float(const void* a, float threshold, void* out_mask, size_t count,
                         void* handle_a = nullptr, void* handle_out = nullptr);
void less_than_float(const void* a, float threshold, void* out_mask, size_t count,
                     void* handle_a = nullptr, void* handle_out = nullptr);
void less_equal_float(const void* a, float threshold, void* out_mask, size_t count,
                      void* handle_a = nullptr, void* handle_out = nullptr);
void equal_float(const void* a, float threshold, void* out_mask, size_t count,
                 void* handle_a = nullptr, void* handle_out = nullptr);
void not_equal_float(const void* a, float threshold, void* out_mask, size_t count,
                     void* handle_a = nullptr, void* handle_out = nullptr);

void greater_than_binary_float(const void* a, const void* b, void* out_mask, size_t count,
                               void* handle_a = nullptr, void* handle_b = nullptr, void* handle_out = nullptr);
void greater_equal_binary_float(const void* a, const void* b, void* out_mask, size_t count,
                                void* handle_a = nullptr, void* handle_b = nullptr, void* handle_out = nullptr);
void less_than_binary_float(const void* a, const void* b, void* out_mask, size_t count,
                            void* handle_a = nullptr, void* handle_b = nullptr, void* handle_out = nullptr);
void less_equal_binary_float(const void* a, const void* b, void* out_mask, size_t count,
                             void* handle_a = nullptr, void* handle_b = nullptr, void* handle_out = nullptr);
void equal_binary_float(const void* a, const void* b, void* out_mask, size_t count,
                        void* handle_a = nullptr, void* handle_b = nullptr, void* handle_out = nullptr);
void not_equal_binary_float(const void* a, const void* b, void* out_mask, size_t count,
                            void* handle_a = nullptr, void* handle_b = nullptr, void* handle_out = nullptr);

// Boolean & Bitwise
void bitwise_and_u8(const void* a, const void* b, void* out, size_t count,
                    void* handle_a = nullptr, void* handle_b = nullptr, void* handle_out = nullptr);
void bitwise_or_u8(const void* a, const void* b, void* out, size_t count,
                   void* handle_a = nullptr, void* handle_b = nullptr, void* handle_out = nullptr);
void bitwise_xor_u8(const void* a, const void* b, void* out, size_t count,
                    void* handle_a = nullptr, void* handle_b = nullptr, void* handle_out = nullptr);
void bitwise_not_u8(const void* a, void* out, size_t count,
                    void* handle_a = nullptr, void* handle_out = nullptr);

// Runtime JIT Shader Codegen & Execution
bool compile_and_run_unary_msl(const void* in, void* out, size_t count,
                               const std::string& expression,
                               void* handle_in = nullptr, void* handle_out = nullptr);

bool compile_and_run_binary_msl(const void* in_a, const void* in_b, void* out, size_t count,
                                const std::string& expression,
                                void* handle_in_a = nullptr, void* handle_in_b = nullptr, void* handle_out = nullptr);

bool compile_and_run_multi_msl(const std::vector<const void*>& in_ptrs, void* out, size_t count,
                               const std::string& expression,
                               const std::vector<void*>& in_handles = {},
                               void* handle_out = nullptr);

bool compile_and_run_fused_msl(const std::string& shader_source,
                               const std::string& kernel_name,
                               const std::vector<const void*>& in_ptrs,
                               const std::vector<size_t>& in_bytes,
                               const std::vector<void*>& out_ptrs,
                               const std::vector<size_t>& out_bytes,
                               size_t count,
                               void* agg_reduction_ptr = nullptr,
                               size_t agg_bytes = 0);

// Direct NVMe Memory-Mapped Unified Buffer Streaming
void* map_file_to_metal_buffer(int fd, size_t offset, size_t length, void** out_native_handle);

// Vector Distance Kernels (AI / LLM Embeddings)
void vector_cosine_similarity(const void* vectors, const float* query, float query_norm,
                              uint32_t dim, uint32_t num_vectors, void* out_scores,
                              void* handle_vectors = nullptr, void* handle_out = nullptr);

void vector_dot_product(const void* vectors, const float* query,
                        uint32_t dim, uint32_t num_vectors, void* out_scores,
                        void* handle_vectors = nullptr, void* handle_out = nullptr);

void vector_l2_distance(const void* vectors, const float* query,
                        uint32_t dim, uint32_t num_vectors, void* out_scores,
                        void* handle_vectors = nullptr, void* handle_out = nullptr);

} // namespace metal
} // namespace openkl
