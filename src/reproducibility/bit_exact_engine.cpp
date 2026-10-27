#include "openkl/reproducibility/bit_exact_engine.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <iomanip>
#include <mutex>
#include <sstream>
#include <vector>

namespace openkl {
namespace reproducibility {

BitExactEngine& BitExactEngine::instance() {
    static BitExactEngine inst;
    return inst;
}

void BitExactEngine::set_enabled(bool enabled) {
    enabled_ = enabled;
}

bool BitExactEngine::is_enabled() const {
    return enabled_;
}

namespace {

// Deterministic binary reduction tree
float pairwise_sum_f32(const float* data, size_t n) {
    if (n == 0) return 0.0f;
    if (n == 1) return data[0];
    if (n == 2) return data[0] + data[1];
    if (n == 3) return (data[0] + data[1]) + data[2];
    if (n == 4) return (data[0] + data[1]) + (data[2] + data[3]);

    size_t mid = n / 2;
    return pairwise_sum_f32(data, mid) + pairwise_sum_f32(data + mid, n - mid);
}

double pairwise_sum_f64(const double* data, size_t n) {
    if (n == 0) return 0.0;
    if (n == 1) return data[0];
    if (n == 2) return data[0] + data[1];
    if (n == 3) return (data[0] + data[1]) + data[2];
    if (n == 4) return (data[0] + data[1]) + (data[2] + data[3]);

    size_t mid = n / 2;
    return pairwise_sum_f64(data, mid) + pairwise_sum_f64(data + mid, n - mid);
}

} // namespace

float BitExactEngine::deterministic_sum(const float* data, size_t count) {
    return pairwise_sum_f32(data, count);
}

double BitExactEngine::deterministic_sum(const double* data, size_t count) {
    return pairwise_sum_f64(data, count);
}

float BitExactEngine::deterministic_dot(const float* a, const float* b, size_t count) {
    if (count == 0) return 0.0f;
    std::vector<float> prods(count);
    for (size_t i = 0; i < count; ++i) {
        prods[i] = a[i] * b[i];
    }
    return pairwise_sum_f32(prods.data(), count);
}

double BitExactEngine::deterministic_dot(const double* a, const double* b, size_t count) {
    if (count == 0) return 0.0;
    std::vector<double> prods(count);
    for (size_t i = 0; i < count; ++i) {
        prods[i] = a[i] * b[i];
    }
    return pairwise_sum_f64(prods.data(), count);
}

void BitExactEngine::deterministic_gemm(
    const float* A, const float* B, float* C,
    size_t M, size_t K, size_t N
) {
    std::vector<float> b_col(K);
    for (size_t j = 0; j < N; ++j) {
        for (size_t k = 0; k < K; ++k) {
            b_col[k] = B[k * N + j];
        }
        for (size_t i = 0; i < M; ++i) {
            const float* a_row = A + i * K;
            C[i * N + j] = deterministic_dot(a_row, b_col.data(), K);
        }
    }
}

// -----------------------------------------------------------------------------
// Philox-4x32 Pseudo-Random Number Generator
// -----------------------------------------------------------------------------
static constexpr uint32_t PHILOX_W0 = 0x9E3779B9u;
static constexpr uint32_t PHILOX_W1 = 0xBB67AE85u;
static constexpr uint32_t PHILOX_M0 = 0xD2511F53u;
static constexpr uint32_t PHILOX_M1 = 0xCD9E8D57u;

void BitExactEngine::Philox4x32::set_seed(uint64_t seed) {
    key[0] = static_cast<uint32_t>(seed & 0xFFFFFFFFu);
    key[1] = static_cast<uint32_t>((seed >> 32) & 0xFFFFFFFFu);
    counter[0] = 0;
    counter[1] = 0;
    counter[2] = 0;
    counter[3] = 0;
}

void BitExactEngine::Philox4x32::advance(uint64_t steps) {
    uint64_t c0 = static_cast<uint64_t>(counter[0]) + steps;
    counter[0] = static_cast<uint32_t>(c0 & 0xFFFFFFFFu);
    uint64_t carry = c0 >> 32;
    if (carry) {
        uint64_t c1 = static_cast<uint64_t>(counter[1]) + carry;
        counter[1] = static_cast<uint32_t>(c1 & 0xFFFFFFFFu);
        carry = c1 >> 32;
        if (carry) {
            uint64_t c2 = static_cast<uint64_t>(counter[2]) + carry;
            counter[2] = static_cast<uint32_t>(c2 & 0xFFFFFFFFu);
            carry = c2 >> 32;
            if (carry) {
                counter[3] += static_cast<uint32_t>(carry);
            }
        }
    }
}

void BitExactEngine::Philox4x32::generate_floats(float out[4]) {
    uint32_t c[4] = {counter[0], counter[1], counter[2], counter[3]};
    uint32_t k[2] = {key[0], key[1]};

    // 10 rounds of Philox-4x32
    for (int round = 0; round < 10; ++round) {
        uint64_t prod0 = static_cast<uint64_t>(PHILOX_M0) * static_cast<uint64_t>(c[0]);
        uint64_t prod1 = static_cast<uint64_t>(PHILOX_M1) * static_cast<uint64_t>(c[2]);

        uint32_t hi0 = static_cast<uint32_t>(prod0 >> 32);
        uint32_t lo0 = static_cast<uint32_t>(prod0 & 0xFFFFFFFFu);
        uint32_t hi1 = static_cast<uint32_t>(prod1 >> 32);
        uint32_t lo1 = static_cast<uint32_t>(prod1 & 0xFFFFFFFFu);

        c[0] = hi1 ^ c[1] ^ k[0];
        c[1] = lo1;
        c[2] = hi0 ^ c[3] ^ k[1];
        c[3] = lo0;

        k[0] += PHILOX_W0;
        k[1] += PHILOX_W1;
    }

    // Advance counter for next draw
    advance(1);

    // Normalize uint32 to [0.0f, 1.0f)
    constexpr float norm = 1.0f / 4294967296.0f;
    out[0] = static_cast<float>(c[0]) * norm;
    out[1] = static_cast<float>(c[1]) * norm;
    out[2] = static_cast<float>(c[2]) * norm;
    out[3] = static_cast<float>(c[3]) * norm;
}

void BitExactEngine::fill_uniform_random(float* data, size_t count, uint64_t seed, uint64_t offset) {
    Philox4x32 rng;
    rng.set_seed(seed);
    if (offset > 0) {
        rng.advance(offset / 4);
    }

    size_t i = 0;
    float block[4];
    while (i + 4 <= count) {
        rng.generate_floats(block);
        data[i] = block[0];
        data[i + 1] = block[1];
        data[i + 2] = block[2];
        data[i + 3] = block[3];
        i += 4;
    }
    if (i < count) {
        rng.generate_floats(block);
        for (size_t b = 0; i < count; ++b, ++i) {
            data[i] = block[b];
        }
    }
}

// -----------------------------------------------------------------------------
// Standalone Standard SHA-256 Implementation
// -----------------------------------------------------------------------------
namespace {

inline uint32_t rotr(uint32_t x, uint32_t n) {
    return (x >> n) | (x << (32 - n));
}

inline uint32_t ch(uint32_t x, uint32_t y, uint32_t z) {
    return (x & y) ^ (~x & z);
}

inline uint32_t maj(uint32_t x, uint32_t y, uint32_t z) {
    return (x & y) ^ (x & z) ^ (y & z);
}

inline uint32_t sig0(uint32_t x) {
    return rotr(x, 2) ^ rotr(x, 13) ^ rotr(x, 22);
}

inline uint32_t sig1(uint32_t x) {
    return rotr(x, 6) ^ rotr(x, 11) ^ rotr(x, 25);
}

inline uint32_t gam0(uint32_t x) {
    return rotr(x, 7) ^ rotr(x, 18) ^ (x >> 3);
}

inline uint32_t gam1(uint32_t x) {
    return rotr(x, 17) ^ rotr(x, 19) ^ (x >> 10);
}

static const uint32_t K[64] = {
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2
};

} // namespace

std::string BitExactEngine::sha256_digest(const void* data, size_t bytes) {
    const uint8_t* msg = reinterpret_cast<const uint8_t*>(data);
    uint32_t H[8] = {
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
        0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19
    };

    uint64_t total_bits = static_cast<uint64_t>(bytes) * 8u;
    size_t padded_len = bytes + 1;
    while (padded_len % 64 != 56) {
        padded_len++;
    }
    padded_len += 8;

    std::vector<uint8_t> buffer(padded_len, 0);
    if (bytes > 0 && msg != nullptr) {
        std::memcpy(buffer.data(), msg, bytes);
    }
    buffer[bytes] = 0x80;

    for (int i = 0; i < 8; ++i) {
        buffer[padded_len - 1 - i] = static_cast<uint8_t>((total_bits >> (i * 8)) & 0xFFu);
    }

    for (size_t chunk = 0; chunk < padded_len; chunk += 64) {
        uint32_t W[64];
        for (int t = 0; t < 16; ++t) {
            W[t] = (static_cast<uint32_t>(buffer[chunk + t * 4]) << 24) |
                   (static_cast<uint32_t>(buffer[chunk + t * 4 + 1]) << 16) |
                   (static_cast<uint32_t>(buffer[chunk + t * 4 + 2]) << 8) |
                   (static_cast<uint32_t>(buffer[chunk + t * 4 + 3]));
        }
        for (int t = 16; t < 64; ++t) {
            W[t] = gam1(W[t - 2]) + W[t - 7] + gam0(W[t - 15]) + W[t - 16];
        }

        uint32_t a = H[0], b = H[1], c = H[2], d = H[3];
        uint32_t e = H[4], f = H[5], g = H[6], h = H[7];

        for (int t = 0; t < 64; ++t) {
            uint32_t T1 = h + sig1(e) + ch(e, f, g) + K[t] + W[t];
            uint32_t T2 = sig0(a) + maj(a, b, c);
            h = g;
            g = f;
            f = e;
            e = d + T1;
            d = c;
            c = b;
            b = a;
            a = T1 + T2;
        }

        H[0] += a;
        H[1] += b;
        H[2] += c;
        H[3] += d;
        H[4] += e;
        H[5] += f;
        H[6] += g;
        H[7] += h;
    }

    std::ostringstream oss;
    oss << std::hex << std::setfill('0');
    for (int i = 0; i < 8; ++i) {
        oss << std::setw(8) << H[i];
    }
    return oss.str();
}

} // namespace reproducibility
} // namespace openkl
