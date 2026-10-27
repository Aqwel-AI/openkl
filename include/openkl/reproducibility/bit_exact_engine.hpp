#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace openkl {
namespace reproducibility {

/**
 * @brief Cross-Platform Bit-Exact Mathematical Reproducibility Engine.
 *
 * Enforces strict IEEE-754 bit-identical results across diverse hardware,
 * compilers, and thread counts by eliminating FMA ordering drift, non-deterministic
 * atomic reductions, and thread-scheduling races.
 */
class BitExactEngine {
public:
    static BitExactEngine& instance();

    /// Enable or disable global bit-exact mode
    void set_enabled(bool enabled);
    bool is_enabled() const;

    /// Pairwise binary reduction tree: mathematically deterministic O(N) sum
    static float deterministic_sum(const float* data, size_t count);
    static double deterministic_sum(const double* data, size_t count);

    /// Deterministic pairwise dot product
    static float deterministic_dot(const float* a, const float* b, size_t count);
    static double deterministic_dot(const double* a, const double* b, size_t count);

    /// Deterministic matrix multiplication C = A x B
    static void deterministic_gemm(
        const float* A, const float* B, float* C,
        size_t M, size_t K, size_t N
    );

    /// Compute SHA-256 hex digest of raw memory buffer for bit-exact verification
    static std::string sha256_digest(const void* data, size_t bytes);

    /// Philox-4x32 counter-based deterministic pseudo-random number generator
    struct Philox4x32 {
        uint32_t counter[4]{0, 0, 0, 0};
        uint32_t key[2]{0, 0};

        void set_seed(uint64_t seed);
        void advance(uint64_t steps);

        /// Generates 4 uniform random floats in [0.0f, 1.0f)
        void generate_floats(float out[4]);
    };

    /// Generate array of deterministic uniform floats
    static void fill_uniform_random(float* data, size_t count, uint64_t seed, uint64_t offset = 0);

private:
    BitExactEngine() = default;
    bool enabled_{false};
};

/**
 * @brief Scoped RAII guard for bit-exact reproducibility.
 */
class ScopedBitExact {
public:
    explicit ScopedBitExact(bool enable = true)
        : prev_state_(BitExactEngine::instance().is_enabled()) {
        BitExactEngine::instance().set_enabled(enable);
    }

    ~ScopedBitExact() {
        BitExactEngine::instance().set_enabled(prev_state_);
    }

private:
    bool prev_state_;
};

} // namespace reproducibility
} // namespace openkl
