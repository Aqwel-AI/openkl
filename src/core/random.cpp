#include "openkl/random.hpp"
#include <random>
#include <chrono>
#include <algorithm>
#include <numeric>
#include <cmath>

namespace openkl {
namespace random {

namespace {

// Global generator state
static std::atomic<uint64_t> global_seed_counter{133742};

// Fast thread-local Xoroshiro128+ PRNG engine
struct Xoroshiro128Plus {
    uint64_t s[2];

    Xoroshiro128Plus(uint64_t seed) {
        // SplitMix64 to initialize state
        uint64_t z = seed + 0x9e3779b97f4a7c15ULL;
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        s[0] = z ^ (z >> 31);

        z = s[0] + 0x9e3779b97f4a7c15ULL;
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        s[1] = z ^ (z >> 31);
    }

    static inline uint64_t rotl(const uint64_t x, int k) {
        return (x << k) | (x >> (64 - k));
    }

    inline uint64_t next() {
        const uint64_t s0 = s[0];
        uint64_t s1 = s[1];
        const uint64_t result = s0 + s1;

        s1 ^= s0;
        s[0] = rotl(s0, 55) ^ s1 ^ (s1 << 14);
        s[1] = rotl(s1, 36);

        return result;
    }

    // Uniform double in [0, 1)
    inline double next_double() {
        return (next() >> 11) * (1.0 / 9007199254740992.0);
    }

    // Standard normal distribution via Box-Muller transform
    inline double next_normal() {
        double u1 = next_double();
        while (u1 <= 1e-15) u1 = next_double();
        double u2 = next_double();
        return std::sqrt(-2.0 * std::log(u1)) * std::cos(2.0 * M_PI * u2);
    }
};

thread_local Xoroshiro128Plus tl_rng(global_seed_counter.fetch_add(987654321ULL));

std::vector<int64_t> normalize_size(const std::vector<int64_t>& size) {
    if (size.empty()) return {1};
    return size;
}

} // namespace

void seed(uint64_t s) {
    global_seed_counter.store(s);
    tl_rng = Xoroshiro128Plus(s);
}

std::shared_ptr<NDArray> uniform(double low, double high, const std::vector<int64_t>& size, DataType dtype) {
    auto shape = normalize_size(size);
    auto arr = NDArray::create(shape, dtype, DeviceType::CPU, false);
    size_t count = arr->size();
    double range = high - low;

    if (dtype == DataType::Float64) {
        double* p = arr->data<double>();
        for (size_t i = 0; i < count; ++i) {
            p[i] = low + tl_rng.next_double() * range;
        }
    } else if (dtype == DataType::Float32) {
        float* p = arr->data<float>();
        for (size_t i = 0; i < count; ++i) {
            p[i] = static_cast<float>(low + tl_rng.next_double() * range);
        }
    }
    return arr;
}

std::shared_ptr<NDArray> random(const std::vector<int64_t>& size) {
    return uniform(0.0, 1.0, size, DataType::Float64);
}

std::shared_ptr<NDArray> randn(const std::vector<int64_t>& size) {
    auto shape = normalize_size(size);
    auto arr = NDArray::create(shape, DataType::Float64, DeviceType::CPU, false);
    size_t count = arr->size();
    double* p = arr->data<double>();

    for (size_t i = 0; i < count; ++i) {
        p[i] = tl_rng.next_normal();
    }
    return arr;
}

std::shared_ptr<NDArray> normal(double loc, double scale, const std::vector<int64_t>& size) {
    auto base = randn(size);
    double* p = base->data<double>();
    size_t count = base->size();
    #pragma clang loop vectorize(enable)
    for (size_t i = 0; i < count; ++i) {
        p[i] = loc + p[i] * scale;
    }
    return base;
}

std::shared_ptr<NDArray> randint(int64_t low, int64_t high, const std::vector<int64_t>& size, DataType dtype) {
    if (high <= low) throw std::invalid_argument("randint: low >= high");
    auto shape = normalize_size(size);
    auto arr = NDArray::create(shape, dtype, DeviceType::CPU, false);
    size_t count = arr->size();
    uint64_t range = static_cast<uint64_t>(high - low);

    if (dtype == DataType::Int64) {
        int64_t* p = arr->data<int64_t>();
        for (size_t i = 0; i < count; ++i) {
            p[i] = low + static_cast<int64_t>(tl_rng.next() % range);
        }
    } else if (dtype == DataType::Int32) {
        int32_t* p = arr->data<int32_t>();
        for (size_t i = 0; i < count; ++i) {
            p[i] = static_cast<int32_t>(low + static_cast<int64_t>(tl_rng.next() % range));
        }
    }
    return arr;
}

std::shared_ptr<NDArray> poisson(double lam, const std::vector<int64_t>& size) {
    auto shape = normalize_size(size);
    auto arr = NDArray::create(shape, DataType::Int64, DeviceType::CPU, false);
    size_t count = arr->size();
    int64_t* p = arr->data<int64_t>();

    // Knuth Poisson generator
    double L = std::exp(-lam);
    for (size_t i = 0; i < count; ++i) {
        double k = 0;
        double prod = 1.0;
        do {
            k++;
            prod *= tl_rng.next_double();
        } while (prod > L);
        p[i] = static_cast<int64_t>(k - 1);
    }
    return arr;
}

std::shared_ptr<NDArray> binomial(int64_t n, double prob, const std::vector<int64_t>& size) {
    auto shape = normalize_size(size);
    auto arr = NDArray::create(shape, DataType::Int64, DeviceType::CPU, false);
    size_t count = arr->size();
    int64_t* ptr = arr->data<int64_t>();

    for (size_t i = 0; i < count; ++i) {
        int64_t successes = 0;
        for (int64_t trial = 0; trial < n; ++trial) {
            if (tl_rng.next_double() < prob) successes++;
        }
        ptr[i] = successes;
    }
    return arr;
}

std::shared_ptr<NDArray> exponential(double scale, const std::vector<int64_t>& size) {
    auto shape = normalize_size(size);
    auto arr = NDArray::create(shape, DataType::Float64, DeviceType::CPU, false);
    size_t count = arr->size();
    double* p = arr->data<double>();

    for (size_t i = 0; i < count; ++i) {
        double u = tl_rng.next_double();
        while (u <= 1e-15) u = tl_rng.next_double();
        p[i] = -scale * std::log(u);
    }
    return arr;
}

std::shared_ptr<NDArray> gamma(double shape_k, double scale_theta, const std::vector<int64_t>& size) {
    auto shape = normalize_size(size);
    auto arr = NDArray::create(shape, DataType::Float64, DeviceType::CPU, false);
    size_t count = arr->size();
    double* p = arr->data<double>();

    // Marsaglia and Tsang method for k >= 1
    double d = shape_k - 1.0 / 3.0;
    double c = 1.0 / std::sqrt(9.0 * d);
    for (size_t i = 0; i < count; ++i) {
        double v, x;
        while (true) {
            do {
                x = tl_rng.next_normal();
                v = 1.0 + c * x;
            } while (v <= 0.0);
            v = v * v * v;
            double u = tl_rng.next_double();
            if (u < 1.0 - 0.0331 * x * x * x * x) break;
            if (std::log(u) < 0.5 * x * x + d * (1.0 - v + std::log(v))) break;
        }
        p[i] = d * v * scale_theta;
    }
    return arr;
}

std::shared_ptr<NDArray> geometric(double prob, const std::vector<int64_t>& size) {
    auto shape = normalize_size(size);
    auto arr = NDArray::create(shape, DataType::Int64, DeviceType::CPU, false);
    size_t count = arr->size();
    int64_t* p = arr->data<int64_t>();

    for (size_t i = 0; i < count; ++i) {
        double u = tl_rng.next_double();
        while (u <= 1e-15) u = tl_rng.next_double();
        p[i] = static_cast<int64_t>(std::ceil(std::log(u) / std::log(1.0 - prob)));
    }
    return arr;
}

std::shared_ptr<NDArray> permutation(int64_t n) {
    auto arr = NDArray::create({n}, DataType::Int64, DeviceType::CPU, false);
    int64_t* p = arr->data<int64_t>();
    std::iota(p, p + n, 0);

    // Fisher-Yates shuffle
    for (int64_t i = n - 1; i > 0; --i) {
        int64_t j = static_cast<int64_t>(tl_rng.next() % (i + 1));
        std::swap(p[i], p[j]);
    }
    return arr;
}

std::shared_ptr<NDArray> permutation(const NDArray& x) {
    auto contig = x.ascontiguousarray();
    auto perm = permutation(static_cast<int64_t>(contig->shape()[0]));
    return contig->take(*perm, 0);
}

void shuffle(NDArray& x) {
    int64_t n = x.shape()[0];
    auto perm = permutation(n);
    auto res = x.take(*perm, 0);
    std::memcpy(x.raw_data(), res->raw_data(), x.nbytes());
}

std::shared_ptr<NDArray> choice(const NDArray& a, int64_t size, bool replace, const std::shared_ptr<NDArray>& p) {
    (void)p;
    auto a_c = a.ascontiguousarray();
    int64_t n = static_cast<int64_t>(a_c->shape()[0]);

    if (!replace && size > n) {
        throw std::invalid_argument("choice: cannot take a larger sample than population when replace=False");
    }

    auto idx_arr = NDArray::create({size}, DataType::Int64, DeviceType::CPU, false);
    int64_t* idx_ptr = idx_arr->data<int64_t>();

    if (replace) {
        for (int64_t i = 0; i < size; ++i) {
            idx_ptr[i] = static_cast<int64_t>(tl_rng.next() % n);
        }
    } else {
        auto perm = permutation(n);
        const int64_t* p_ptr = perm->data<int64_t>();
        std::memcpy(idx_ptr, p_ptr, size * sizeof(int64_t));
    }
    return a_c->take(*idx_arr, 0);
}

} // namespace random
} // namespace openkl
