#include "openkl/kernels/vector_distance.hpp"
#include <cmath>
#include <algorithm>
#include <queue>
#include <thread>
#include <vector>
#include <stdexcept>

#if defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace openkl {
namespace kernels {

DistanceMetric parse_metric(const std::string& name) {
    std::string s = name;
    std::transform(s.begin(), s.end(), s.begin(), ::tolower);
    if (s == "cosine" || s == "cos") return DistanceMetric::Cosine;
    if (s == "dot" || s == "dot_product" || s == "ip" || s == "inner_product") return DistanceMetric::DotProduct;
    if (s == "euclidean" || s == "l2") return DistanceMetric::Euclidean;
    if (s == "squared_l2" || s == "sq_l2" || s == "sqeuclidean") return DistanceMetric::SquaredL2;
    if (s == "manhattan" || s == "l1" || s == "cityblock") return DistanceMetric::Manhattan;
    return DistanceMetric::Cosine;
}

std::string metric_to_string(DistanceMetric metric) {
    switch (metric) {
        case DistanceMetric::Cosine: return "cosine";
        case DistanceMetric::DotProduct: return "dot_product";
        case DistanceMetric::Euclidean: return "euclidean";
        case DistanceMetric::SquaredL2: return "squared_l2";
        case DistanceMetric::Manhattan: return "manhattan";
    }
    return "cosine";
}

bool is_higher_better(DistanceMetric metric) {
    return (metric == DistanceMetric::Cosine || metric == DistanceMetric::DotProduct);
}

float dot_product_simd(const float* a, const float* b, size_t dim) {
#if defined(__ARM_NEON) || defined(__aarch64__)
    float32x4_t sum0 = vdupq_n_f32(0.0f);
    float32x4_t sum1 = vdupq_n_f32(0.0f);
    float32x4_t sum2 = vdupq_n_f32(0.0f);
    float32x4_t sum3 = vdupq_n_f32(0.0f);
    size_t i = 0;
    for (; i + 15 < dim; i += 16) {
        float32x4_t a0 = vld1q_f32(a + i);
        float32x4_t b0 = vld1q_f32(b + i);
        sum0 = vmlaq_f32(sum0, a0, b0);

        float32x4_t a1 = vld1q_f32(a + i + 4);
        float32x4_t b1 = vld1q_f32(b + i + 4);
        sum1 = vmlaq_f32(sum1, a1, b1);

        float32x4_t a2 = vld1q_f32(a + i + 8);
        float32x4_t b2 = vld1q_f32(b + i + 8);
        sum2 = vmlaq_f32(sum2, a2, b2);

        float32x4_t a3 = vld1q_f32(a + i + 12);
        float32x4_t b3 = vld1q_f32(b + i + 12);
        sum3 = vmlaq_f32(sum3, a3, b3);
    }
    float32x4_t acc = vaddq_f32(vaddq_f32(sum0, sum1), vaddq_f32(sum2, sum3));
    for (; i + 3 < dim; i += 4) {
        float32x4_t va = vld1q_f32(a + i);
        float32x4_t vb = vld1q_f32(b + i);
        acc = vmlaq_f32(acc, va, vb);
    }
    float total = vaddvq_f32(acc);
    for (; i < dim; ++i) {
        total += a[i] * b[i];
    }
    return total;
#else
    float sum0 = 0.0f, sum1 = 0.0f, sum2 = 0.0f, sum3 = 0.0f;
    size_t i = 0;
    for (; i + 3 < dim; i += 4) {
        sum0 += a[i] * b[i];
        sum1 += a[i + 1] * b[i + 1];
        sum2 += a[i + 2] * b[i + 2];
        sum3 += a[i + 3] * b[i + 3];
    }
    float total = (sum0 + sum1) + (sum2 + sum3);
    for (; i < dim; ++i) {
        total += a[i] * b[i];
    }
    return total;
#endif
}

float l2_sq_simd(const float* a, const float* b, size_t dim) {
#if defined(__ARM_NEON) || defined(__aarch64__)
    float32x4_t sum0 = vdupq_n_f32(0.0f);
    float32x4_t sum1 = vdupq_n_f32(0.0f);
    float32x4_t sum2 = vdupq_n_f32(0.0f);
    float32x4_t sum3 = vdupq_n_f32(0.0f);
    size_t i = 0;
    for (; i + 15 < dim; i += 16) {
        float32x4_t diff0 = vsubq_f32(vld1q_f32(a + i), vld1q_f32(b + i));
        sum0 = vmlaq_f32(sum0, diff0, diff0);

        float32x4_t diff1 = vsubq_f32(vld1q_f32(a + i + 4), vld1q_f32(b + i + 4));
        sum1 = vmlaq_f32(sum1, diff1, diff1);

        float32x4_t diff2 = vsubq_f32(vld1q_f32(a + i + 8), vld1q_f32(b + i + 8));
        sum2 = vmlaq_f32(sum2, diff2, diff2);

        float32x4_t diff3 = vsubq_f32(vld1q_f32(a + i + 12), vld1q_f32(b + i + 12));
        sum3 = vmlaq_f32(sum3, diff3, diff3);
    }
    float32x4_t acc = vaddq_f32(vaddq_f32(sum0, sum1), vaddq_f32(sum2, sum3));
    for (; i + 3 < dim; i += 4) {
        float32x4_t diff = vsubq_f32(vld1q_f32(a + i), vld1q_f32(b + i));
        acc = vmlaq_f32(acc, diff, diff);
    }
    float total = vaddvq_f32(acc);
    for (; i < dim; ++i) {
        float d = a[i] - b[i];
        total += d * d;
    }
    return total;
#else
    float sum0 = 0.0f, sum1 = 0.0f, sum2 = 0.0f, sum3 = 0.0f;
    size_t i = 0;
    for (; i + 3 < dim; i += 4) {
        float d0 = a[i] - b[i];
        float d1 = a[i + 1] - b[i + 1];
        float d2 = a[i + 2] - b[i + 2];
        float d3 = a[i + 3] - b[i + 3];
        sum0 += d0 * d0;
        sum1 += d1 * d1;
        sum2 += d2 * d2;
        sum3 += d3 * d3;
    }
    float total = (sum0 + sum1) + (sum2 + sum3);
    for (; i < dim; ++i) {
        float d = a[i] - b[i];
        total += d * d;
    }
    return total;
#endif
}

float l1_dist_simd(const float* a, const float* b, size_t dim) {
#if defined(__ARM_NEON) || defined(__aarch64__)
    float32x4_t sum0 = vdupq_n_f32(0.0f);
    float32x4_t sum1 = vdupq_n_f32(0.0f);
    size_t i = 0;
    for (; i + 7 < dim; i += 8) {
        float32x4_t diff0 = vabsq_f32(vsubq_f32(vld1q_f32(a + i), vld1q_f32(b + i)));
        sum0 = vaddq_f32(sum0, diff0);
        float32x4_t diff1 = vabsq_f32(vsubq_f32(vld1q_f32(a + i + 4), vld1q_f32(b + i + 4)));
        sum1 = vaddq_f32(sum1, diff1);
    }
    float32x4_t acc = vaddq_f32(sum0, sum1);
    for (; i + 3 < dim; i += 4) {
        float32x4_t diff = vabsq_f32(vsubq_f32(vld1q_f32(a + i), vld1q_f32(b + i)));
        acc = vaddq_f32(acc, diff);
    }
    float total = vaddvq_f32(acc);
    for (; i < dim; ++i) {
        total += std::abs(a[i] - b[i]);
    }
    return total;
#else
    float total = 0.0f;
    for (size_t i = 0; i < dim; ++i) {
        total += std::abs(a[i] - b[i]);
    }
    return total;
#endif
}

float norm_l2_simd(const float* a, size_t dim) {
    return std::sqrt(dot_product_simd(a, a, dim));
}

// Single-pass fused Cosine kernel: computes dot(u, v) and norm_sq(v) simultaneously
float cosine_similarity_fused(const float* u, const float* v, size_t dim, float u_norm) {
    if (u_norm <= 1e-12f) return 0.0f;

#if defined(__ARM_NEON) || defined(__aarch64__)
    float32x4_t dot_acc0 = vdupq_n_f32(0.0f);
    float32x4_t dot_acc1 = vdupq_n_f32(0.0f);
    float32x4_t norm_acc0 = vdupq_n_f32(0.0f);
    float32x4_t norm_acc1 = vdupq_n_f32(0.0f);

    size_t i = 0;
    for (; i + 7 < dim; i += 8) {
        float32x4_t u0 = vld1q_f32(u + i);
        float32x4_t v0 = vld1q_f32(v + i);
        dot_acc0 = vmlaq_f32(dot_acc0, u0, v0);
        norm_acc0 = vmlaq_f32(norm_acc0, v0, v0);

        float32x4_t u1 = vld1q_f32(u + i + 4);
        float32x4_t v1 = vld1q_f32(v + i + 4);
        dot_acc1 = vmlaq_f32(dot_acc1, u1, v1);
        norm_acc1 = vmlaq_f32(norm_acc1, v1, v1);
    }
    float32x4_t dot_sum = vaddq_f32(dot_acc0, dot_acc1);
    float32x4_t norm_sum = vaddq_f32(norm_acc0, norm_acc1);

    for (; i + 3 < dim; i += 4) {
        float32x4_t u_part = vld1q_f32(u + i);
        float32x4_t v_part = vld1q_f32(v + i);
        dot_sum = vmlaq_f32(dot_sum, u_part, v_part);
        norm_sum = vmlaq_f32(norm_sum, v_part, v_part);
    }

    float dot = vaddvq_f32(dot_sum);
    float v_norm_sq = vaddvq_f32(norm_sum);

    for (; i < dim; ++i) {
        float u_val = u[i];
        float v_val = v[i];
        dot += u_val * v_val;
        v_norm_sq += v_val * v_val;
    }
#else
    float dot = 0.0f;
    float v_norm_sq = 0.0f;
    for (size_t i = 0; i < dim; ++i) {
        dot += u[i] * v[i];
        v_norm_sq += v[i] * v[i];
    }
#endif

    float v_norm = std::sqrt(v_norm_sq);
    float denom = u_norm * v_norm;
    if (denom <= 1e-12f) return 0.0f;
    float sim = dot / denom;
    return std::clamp(sim, -1.0f, 1.0f);
}

float compute_distance_simd(const float* query, const float* vec, size_t dim, DistanceMetric metric, float query_norm) {
    switch (metric) {
        case DistanceMetric::Cosine:
            if (query_norm <= 0.0f) query_norm = norm_l2_simd(query, dim);
            return cosine_similarity_fused(query, vec, dim, query_norm);
        case DistanceMetric::DotProduct:
            return dot_product_simd(query, vec, dim);
        case DistanceMetric::Euclidean:
            return std::sqrt(l2_sq_simd(query, vec, dim));
        case DistanceMetric::SquaredL2:
            return l2_sq_simd(query, vec, dim);
        case DistanceMetric::Manhattan:
            return l1_dist_simd(query, vec, dim);
    }
    return 0.0f;
}

void compute_batch_distances(
    const float* query,
    const float* vectors,
    size_t num_vectors,
    size_t dim,
    DistanceMetric metric,
    float* out_scores,
    const uint8_t* filter_mask
) {
    float q_norm = (metric == DistanceMetric::Cosine) ? norm_l2_simd(query, dim) : 0.0f;

    size_t num_threads = std::min<size_t>(std::thread::hardware_concurrency(), 8);
    if (num_threads < 1) num_threads = 1;
    if (num_vectors < 4096) num_threads = 1;

    auto worker = [&](size_t start, size_t end) {
        for (size_t i = start; i < end; ++i) {
            if (filter_mask && filter_mask[i] == 0) {
                out_scores[i] = is_higher_better(metric) ? -1e9f : 1e9f;
                continue;
            }
            const float* v = vectors + i * dim;
            out_scores[i] = compute_distance_simd(query, v, dim, metric, q_norm);
        }
    };

    if (num_threads == 1) {
        worker(0, num_vectors);
    } else {
        std::vector<std::thread> threads;
        threads.reserve(num_threads);
        size_t chunk = (num_vectors + num_threads - 1) / num_threads;
        for (size_t t = 0; t < num_threads; ++t) {
            size_t start = t * chunk;
            size_t end = std::min(start + chunk, num_vectors);
            if (start < end) {
                threads.emplace_back(worker, start, end);
            }
        }
        for (auto& th : threads) {
            th.join();
        }
    }
}

std::vector<TopKEntry> select_top_k(
    const float* query,
    const float* vectors,
    size_t num_vectors,
    size_t dim,
    size_t k,
    DistanceMetric metric,
    const uint8_t* filter_mask
) {
    if (num_vectors == 0 || k == 0) return {};
    size_t target_k = std::min(k, num_vectors);

    float q_norm = (metric == DistanceMetric::Cosine) ? norm_l2_simd(query, dim) : 0.0f;
    bool higher_better = is_higher_better(metric);

    size_t num_threads = std::min<size_t>(std::thread::hardware_concurrency(), 8);
    if (num_threads < 1) num_threads = 1;
    if (num_vectors < 4096) num_threads = 1;

    // Per-thread top-K candidate extraction
    auto worker_task = [&](size_t start, size_t end) -> std::vector<TopKEntry> {
        if (higher_better) {
            // Min-heap of size K: smallest score at the top
            auto comp = [](const TopKEntry& a, const TopKEntry& b) { return a.score > b.score; };
            std::priority_queue<TopKEntry, std::vector<TopKEntry>, decltype(comp)> heap(comp);

            for (size_t i = start; i < end; ++i) {
                if (filter_mask && filter_mask[i] == 0) continue;
                const float* v = vectors + i * dim;
                float score = compute_distance_simd(query, v, dim, metric, q_norm);

                if (heap.size() < target_k) {
                    heap.push({static_cast<int64_t>(i), score});
                } else if (score > heap.top().score) {
                    heap.pop();
                    heap.push({static_cast<int64_t>(i), score});
                }
            }

            std::vector<TopKEntry> res;
            res.reserve(heap.size());
            while (!heap.empty()) {
                res.push_back(heap.top());
                heap.pop();
            }
            return res;
        } else {
            // Max-heap of size K: largest score at the top
            auto comp = [](const TopKEntry& a, const TopKEntry& b) { return a.score < b.score; };
            std::priority_queue<TopKEntry, std::vector<TopKEntry>, decltype(comp)> heap(comp);

            for (size_t i = start; i < end; ++i) {
                if (filter_mask && filter_mask[i] == 0) continue;
                const float* v = vectors + i * dim;
                float score = compute_distance_simd(query, v, dim, metric, q_norm);

                if (heap.size() < target_k) {
                    heap.push({static_cast<int64_t>(i), score});
                } else if (score < heap.top().score) {
                    heap.pop();
                    heap.push({static_cast<int64_t>(i), score});
                }
            }

            std::vector<TopKEntry> res;
            res.reserve(heap.size());
            while (!heap.empty()) {
                res.push_back(heap.top());
                heap.pop();
            }
            return res;
        }
    };

    std::vector<TopKEntry> candidates;
    if (num_threads == 1) {
        candidates = worker_task(0, num_vectors);
    } else {
        std::vector<std::thread> threads;
        std::vector<std::vector<TopKEntry>> thread_results(num_threads);
        size_t chunk = (num_vectors + num_threads - 1) / num_threads;

        for (size_t t = 0; t < num_threads; ++t) {
            size_t start = t * chunk;
            size_t end = std::min(start + chunk, num_vectors);
            if (start < end) {
                threads.emplace_back([&, t, start, end]() {
                    thread_results[t] = worker_task(start, end);
                });
            }
        }
        for (auto& th : threads) {
            th.join();
        }
        for (auto& r : thread_results) {
            candidates.insert(candidates.end(), r.begin(), r.end());
        }
    }

    if (higher_better) {
        std::sort(candidates.begin(), candidates.end(), [](const TopKEntry& a, const TopKEntry& b) {
            return a.score > b.score;
        });
    } else {
        std::sort(candidates.begin(), candidates.end(), [](const TopKEntry& a, const TopKEntry& b) {
            return a.score < b.score;
        });
    }

    if (candidates.size() > target_k) {
        candidates.resize(target_k);
    }
    return candidates;
}

} // namespace kernels
} // namespace openkl
