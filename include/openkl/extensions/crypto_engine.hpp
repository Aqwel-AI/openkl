#pragma once

#include "openkl/core/table.hpp"
#include "openkl/core/column.hpp"
#include <string>
#include <vector>
#include <memory>
#include <cstdint>
#include <random>

namespace openkl {
namespace crypto {

struct EncryptedColumnPayload {
    std::vector<uint8_t> ciphertext;
    std::vector<uint8_t> nonce;      // 12 bytes
    std::vector<uint8_t> auth_tag;   // 16 bytes
    std::string col_name;
    DataType original_dtype;
    size_t num_elements;
};

class AESGCMColumnCrypto {
public:
    static std::vector<uint8_t> generate_key();
    static std::vector<uint8_t> generate_nonce();

    static EncryptedColumnPayload encrypt_column(const Column& col, const std::vector<uint8_t>& key, const std::vector<uint8_t>& nonce);
    static std::shared_ptr<Column> decrypt_column(const EncryptedColumnPayload& payload, const std::vector<uint8_t>& key);
};

// Additively and Multiplicatively Homomorphic Column Vector
// Supports evaluating SUM(A) and A * scalar directly over ciphertexts without decrypting
class HomomorphicColumnVector {
public:
    HomomorphicColumnVector() = default;
    HomomorphicColumnVector(const std::vector<double>& raw_values, uint64_t secret_key);

    // Homomorphic addition: E(A) + E(B) = E(A + B)
    HomomorphicColumnVector add(const HomomorphicColumnVector& other) const;

    // Homomorphic scalar multiplication: E(A) * c = E(A * c)
    HomomorphicColumnVector multiply_scalar(double scalar) const;

    // Homomorphic summation directly in encrypted space: sum(E(A)) = E(sum(A))
    double decrypt_sum(uint64_t secret_key) const;

    // Decrypt full vector back to plaintext
    std::vector<double> decrypt(uint64_t secret_key) const;

    size_t size() const { return ciphertexts_.size(); }
    const std::vector<double>& ciphertexts() const { return ciphertexts_; }

private:
    std::vector<double> ciphertexts_;
    std::vector<double> mask_keys_;
};

// Differential Privacy Engine (Laplace & Gaussian mechanisms)
class DifferentialPrivacyEngine {
public:
    explicit DifferentialPrivacyEngine(uint64_t seed = 42);

    // Additive Laplace noise: Lap(0, sensitivity / epsilon)
    double laplace_noise(double sensitivity, double epsilon);

    // Additive Gaussian noise: N(0, 2*ln(1.25/delta) * (sensitivity^2 / epsilon^2))
    double gaussian_noise(double sensitivity, double epsilon, double delta = 1e-5);

    // Differentially private sum with clipping bounds [lower, upper]
    double dp_sum(const Column& col, double epsilon, double lower, double upper);

    // Differentially private mean
    double dp_mean(const Column& col, double epsilon, double lower, double upper);

    // Differentially private count
    int64_t dp_count(const Column& col, double epsilon);

private:
    std::mt19937_64 rng_;
};

} // namespace crypto
} // namespace openkl
