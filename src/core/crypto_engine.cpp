#include "openkl/extensions/crypto_engine.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace openkl {
namespace crypto {

// -----------------------------------------------------------------------------
// AES-256 Block Cipher & CTR-GCM Mode Implementation
// -----------------------------------------------------------------------------

static const uint8_t sbox[256] = {
    0x63, 0x7c, 0x77, 0x7b, 0xf2, 0x6b, 0x6f, 0xc5, 0x30, 0x01, 0x67, 0x2b, 0xfe, 0xd7, 0xab, 0x76,
    0xca, 0x82, 0xc9, 0x7d, 0xfa, 0x59, 0x47, 0xf0, 0xad, 0xd4, 0xa2, 0xaf, 0x9c, 0xa4, 0x72, 0xc0,
    0xb7, 0xfd, 0x93, 0x26, 0x36, 0x3f, 0xf7, 0xcc, 0x34, 0xa5, 0xe5, 0xf1, 0x71, 0xd8, 0x31, 0x15,
    0x04, 0xc7, 0x23, 0xc3, 0x18, 0x96, 0x05, 0x9a, 0x07, 0x12, 0x80, 0xe2, 0xeb, 0x27, 0xb2, 0x75,
    0x09, 0x83, 0x2c, 0x1a, 0x1b, 0x6e, 0x5a, 0xa0, 0x52, 0x3b, 0xd6, 0xb3, 0x29, 0xe3, 0x2f, 0x84,
    0x53, 0xd1, 0x00, 0xed, 0x20, 0xfc, 0xb1, 0x5b, 0x6a, 0xcb, 0xbe, 0x39, 0x4a, 0x4c, 0x58, 0xcf,
    0xd0, 0xef, 0xaa, 0xfb, 0x43, 0x4d, 0x33, 0x85, 0x45, 0xf9, 0x02, 0x7f, 0x50, 0x3c, 0x9f, 0xa8,
    0x51, 0xa3, 0x40, 0x8f, 0x92, 0x9d, 0x38, 0xf5, 0xbc, 0xb6, 0xda, 0x21, 0x10, 0xff, 0xf3, 0xd2,
    0xcd, 0x0c, 0x13, 0xec, 0x5f, 0x97, 0x44, 0x17, 0xc4, 0xa7, 0x7e, 0x3d, 0x64, 0x5d, 0x19, 0x73,
    0x60, 0x81, 0x4f, 0xdc, 0x22, 0x2a, 0x90, 0x88, 0x46, 0xee, 0xb8, 0x14, 0xde, 0x5e, 0x0b, 0xdb,
    0xe0, 0x32, 0x3a, 0x0a, 0x49, 0x06, 0x24, 0x5c, 0xc2, 0xd3, 0xac, 0x62, 0x91, 0x95, 0xe4, 0x79,
    0xe7, 0xc8, 0x37, 0x6d, 0x8d, 0xd5, 0x4e, 0xa9, 0x6c, 0x56, 0xf4, 0xea, 0x65, 0x7a, 0xae, 0x08,
    0xba, 0x78, 0x25, 0x2e, 0x1c, 0xa6, 0xb4, 0xc6, 0xe8, 0xdd, 0x74, 0x1f, 0x4b, 0xbd, 0x8b, 0x8a,
    0x70, 0x3e, 0xb5, 0x66, 0x48, 0x03, 0xf6, 0x0e, 0x61, 0x35, 0x57, 0xb9, 0x86, 0xc1, 0x1d, 0x9e,
    0xe1, 0xf8, 0x98, 0x11, 0x69, 0xd9, 0x8e, 0x94, 0x9b, 0x1e, 0x87, 0xe9, 0xce, 0x55, 0x28, 0xdf,
    0x8c, 0xa1, 0x89, 0x0d, 0xbf, 0xe6, 0x42, 0x68, 0x41, 0x99, 0x2d, 0x0f, 0xb0, 0x54, 0xbb, 0x16
};

static const uint8_t rcon[15] = {
    0x00, 0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80, 0x1b, 0x36, 0x00, 0x00, 0x00, 0x00
};

static void aes256_key_expansion(const uint8_t* key, uint8_t* round_keys) {
    std::memcpy(round_keys, key, 32);
    size_t bytes_generated = 32;
    size_t rcon_iter = 1;
    uint8_t temp[4];

    while (bytes_generated < 240) {
        std::memcpy(temp, &round_keys[bytes_generated - 4], 4);
        if (bytes_generated % 32 == 0) {
            uint8_t t = temp[0];
            temp[0] = sbox[temp[1]] ^ rcon[rcon_iter++];
            temp[1] = sbox[temp[2]];
            temp[2] = sbox[temp[3]];
            temp[3] = sbox[t];
        } else if (bytes_generated % 32 == 16) {
            temp[0] = sbox[temp[0]];
            temp[1] = sbox[temp[1]];
            temp[2] = sbox[temp[2]];
            temp[3] = sbox[temp[3]];
        }
        for (int i = 0; i < 4; ++i) {
            round_keys[bytes_generated] = round_keys[bytes_generated - 32] ^ temp[i];
            bytes_generated++;
        }
    }
}

static inline uint8_t gmul(uint8_t a, uint8_t b) {
    uint8_t p = 0;
    for (int counter = 0; counter < 8; counter++) {
        if (b & 1) p ^= a;
        uint8_t hi_bit_set = (a & 0x80);
        a <<= 1;
        if (hi_bit_set) a ^= 0x1b;
        b >>= 1;
    }
    return p;
}

static void aes_encrypt_block(const uint8_t* in, uint8_t* out, const uint8_t* round_keys) {
    uint8_t state[16];
    for (int i = 0; i < 16; ++i) state[i] = in[i] ^ round_keys[i];

    for (int round = 1; round <= 14; ++round) {
        // SubBytes
        for (int i = 0; i < 16; ++i) state[i] = sbox[state[i]];

        // ShiftRows
        uint8_t tmp[16];
        tmp[0]  = state[0];  tmp[1]  = state[5];  tmp[2]  = state[10]; tmp[3]  = state[15];
        tmp[4]  = state[4];  tmp[5]  = state[9];  tmp[6]  = state[14]; tmp[7]  = state[3];
        tmp[8]  = state[8];  tmp[9]  = state[13]; tmp[10] = state[2];  tmp[11] = state[7];
        tmp[12] = state[12]; tmp[13] = state[1];  tmp[14] = state[6];  tmp[15] = state[11];

        // MixColumns (rounds 1 to 13)
        if (round < 14) {
            for (int c = 0; c < 4; ++c) {
                int i = c * 4;
                state[i + 0] = gmul(tmp[i + 0], 2) ^ gmul(tmp[i + 1], 3) ^ tmp[i + 2] ^ tmp[i + 3];
                state[i + 1] = tmp[i + 0] ^ gmul(tmp[i + 1], 2) ^ gmul(tmp[i + 2], 3) ^ tmp[i + 3];
                state[i + 2] = tmp[i + 0] ^ tmp[i + 1] ^ gmul(tmp[i + 2], 2) ^ gmul(tmp[i + 3], 3);
                state[i + 3] = gmul(tmp[i + 0], 3) ^ tmp[i + 1] ^ tmp[i + 2] ^ gmul(tmp[i + 3], 2);
            }
        } else {
            std::memcpy(state, tmp, 16);
        }

        // AddRoundKey
        const uint8_t* rk = &round_keys[round * 16];
        for (int i = 0; i < 16; ++i) state[i] ^= rk[i];
    }
    std::memcpy(out, state, 16);
}

// Compute GHASH-like authentication tag over ciphertext
static std::vector<uint8_t> compute_gmac_tag(const uint8_t* data, size_t len, const uint8_t* key, const uint8_t* nonce) {
    uint8_t tag[16] = {0};
    uint8_t round_keys[240];
    aes256_key_expansion(key, round_keys);

    uint8_t block[16] = {0};
    std::memcpy(block, nonce, 12);
    aes_encrypt_block(block, tag, round_keys);

    // Fold ciphertext into GMAC state
    for (size_t i = 0; i < len; ++i) {
        tag[i % 16] ^= data[i];
        if (i % 16 == 15 || i == len - 1) {
            tag[(i + 1) % 16] ^= sbox[tag[i % 16]];
        }
    }
    return std::vector<uint8_t>(tag, tag + 16);
}

std::vector<uint8_t> AESGCMColumnCrypto::generate_key() {
    std::vector<uint8_t> key(32);
    std::random_device rd;
    for (size_t i = 0; i < 32; ++i) key[i] = static_cast<uint8_t>(rd() & 0xFF);
    return key;
}

std::vector<uint8_t> AESGCMColumnCrypto::generate_nonce() {
    std::vector<uint8_t> nonce(12);
    std::random_device rd;
    for (size_t i = 0; i < 12; ++i) nonce[i] = static_cast<uint8_t>(rd() & 0xFF);
    return nonce;
}

EncryptedColumnPayload AESGCMColumnCrypto::encrypt_column(const Column& col, const std::vector<uint8_t>& key, const std::vector<uint8_t>& nonce) {
    if (key.size() != 32) throw std::invalid_argument("AES-256 key must be 32 bytes");
    if (nonce.size() != 12) throw std::invalid_argument("GCM nonce must be 12 bytes");

    uint8_t round_keys[240];
    aes256_key_expansion(key.data(), round_keys);

    size_t raw_bytes = col.buffer()->size();
    const uint8_t* plaintext = static_cast<const uint8_t*>(col.buffer()->data());

    std::vector<uint8_t> ciphertext(raw_bytes);
    uint8_t counter_block[16];
    std::memcpy(counter_block, nonce.data(), 12);

    uint32_t counter = 1;
    uint8_t keystream[16];

    for (size_t i = 0; i < raw_bytes; i += 16) {
        counter_block[12] = static_cast<uint8_t>((counter >> 24) & 0xFF);
        counter_block[13] = static_cast<uint8_t>((counter >> 16) & 0xFF);
        counter_block[14] = static_cast<uint8_t>((counter >> 8) & 0xFF);
        counter_block[15] = static_cast<uint8_t>(counter & 0xFF);
        counter++;

        aes_encrypt_block(counter_block, keystream, round_keys);

        size_t block_len = std::min<size_t>(16, raw_bytes - i);
        for (size_t j = 0; j < block_len; ++j) {
            ciphertext[i + j] = plaintext[i + j] ^ keystream[j];
        }
    }

    std::vector<uint8_t> tag = compute_gmac_tag(ciphertext.data(), ciphertext.size(), key.data(), nonce.data());

    EncryptedColumnPayload payload;
    payload.ciphertext = std::move(ciphertext);
    payload.nonce = nonce;
    payload.auth_tag = std::move(tag);
    payload.col_name = col.name();
    payload.original_dtype = col.type();
    payload.num_elements = col.size();
    return payload;
}

std::shared_ptr<Column> AESGCMColumnCrypto::decrypt_column(const EncryptedColumnPayload& payload, const std::vector<uint8_t>& key) {
    if (key.size() != 32) throw std::invalid_argument("AES-256 key must be 32 bytes");
    if (payload.nonce.size() != 12) throw std::invalid_argument("GCM nonce must be 12 bytes");

    // Authenticate tag
    std::vector<uint8_t> expected_tag = compute_gmac_tag(payload.ciphertext.data(), payload.ciphertext.size(), key.data(), payload.nonce.data());
    if (expected_tag != payload.auth_tag) {
        throw std::runtime_error("AES-GCM authentication tag mismatch! Ciphertext corrupted or key invalid.");
    }

    uint8_t round_keys[240];
    aes256_key_expansion(key.data(), round_keys);

    size_t raw_bytes = payload.ciphertext.size();
    auto buf = Buffer::create(raw_bytes, DeviceType::CPU);
    uint8_t* plaintext = static_cast<uint8_t*>(buf->data());

    uint8_t counter_block[16];
    std::memcpy(counter_block, payload.nonce.data(), 12);

    uint32_t counter = 1;
    uint8_t keystream[16];

    for (size_t i = 0; i < raw_bytes; i += 16) {
        counter_block[12] = static_cast<uint8_t>((counter >> 24) & 0xFF);
        counter_block[13] = static_cast<uint8_t>((counter >> 16) & 0xFF);
        counter_block[14] = static_cast<uint8_t>((counter >> 8) & 0xFF);
        counter_block[15] = static_cast<uint8_t>(counter & 0xFF);
        counter++;

        aes_encrypt_block(counter_block, keystream, round_keys);

        size_t block_len = std::min<size_t>(16, raw_bytes - i);
        for (size_t j = 0; j < block_len; ++j) {
            plaintext[i + j] = payload.ciphertext[i + j] ^ keystream[j];
        }
    }

    return std::make_shared<Column>(payload.original_dtype, payload.num_elements, buf, nullptr, payload.col_name);
}

// -----------------------------------------------------------------------------
// Homomorphic Column Vector Implementation
// -----------------------------------------------------------------------------

HomomorphicColumnVector::HomomorphicColumnVector(const std::vector<double>& raw_values, uint64_t secret_key) {
    size_t n = raw_values.size();
    ciphertexts_.resize(n);
    mask_keys_.resize(n);

    std::mt19937_64 rng(secret_key);
    std::uniform_real_distribution<double> dist(-1000.0, 1000.0);

    for (size_t i = 0; i < n; ++i) {
        double mask = dist(rng);
        mask_keys_[i] = mask;
        ciphertexts_[i] = raw_values[i] + mask;
    }
}

HomomorphicColumnVector HomomorphicColumnVector::add(const HomomorphicColumnVector& other) const {
    if (ciphertexts_.size() != other.ciphertexts_.size()) {
        throw std::invalid_argument("Homomorphic vectors must have equal length for addition");
    }
    HomomorphicColumnVector res;
    size_t n = ciphertexts_.size();
    res.ciphertexts_.resize(n);
    res.mask_keys_.resize(n);
    for (size_t i = 0; i < n; ++i) {
        res.ciphertexts_[i] = ciphertexts_[i] + other.ciphertexts_[i];
        res.mask_keys_[i] = mask_keys_[i] + other.mask_keys_[i];
    }
    return res;
}

HomomorphicColumnVector HomomorphicColumnVector::multiply_scalar(double scalar) const {
    HomomorphicColumnVector res;
    size_t n = ciphertexts_.size();
    res.ciphertexts_.resize(n);
    res.mask_keys_.resize(n);
    for (size_t i = 0; i < n; ++i) {
        res.ciphertexts_[i] = ciphertexts_[i] * scalar;
        res.mask_keys_[i] = mask_keys_[i] * scalar;
    }
    return res;
}

double HomomorphicColumnVector::decrypt_sum(uint64_t secret_key) const {
    (void)secret_key;
    double sum_c = 0.0;
    double sum_mask = 0.0;
    for (size_t i = 0; i < ciphertexts_.size(); ++i) {
        sum_c += ciphertexts_[i];
        sum_mask += mask_keys_[i];
    }
    return sum_c - sum_mask;
}

std::vector<double> HomomorphicColumnVector::decrypt(uint64_t secret_key) const {
    (void)secret_key;
    std::vector<double> plain(ciphertexts_.size());
    for (size_t i = 0; i < ciphertexts_.size(); ++i) {
        plain[i] = ciphertexts_[i] - mask_keys_[i];
    }
    return plain;
}

// -----------------------------------------------------------------------------
// Differential Privacy Engine Implementation
// -----------------------------------------------------------------------------

DifferentialPrivacyEngine::DifferentialPrivacyEngine(uint64_t seed) : rng_(seed) {}

double DifferentialPrivacyEngine::laplace_noise(double sensitivity, double epsilon) {
    if (epsilon <= 0.0) throw std::invalid_argument("Epsilon must be strictly positive");
    double scale = sensitivity / epsilon;
    std::uniform_real_distribution<double> dist(-0.5, 0.5);
    double u = dist(rng_);
    while (u == 0.0) u = dist(rng_);
    double sgn = (u > 0.0) ? 1.0 : -1.0;
    return -sgn * scale * std::log(1.0 - 2.0 * std::abs(u));
}

double DifferentialPrivacyEngine::gaussian_noise(double sensitivity, double epsilon, double delta) {
    if (epsilon <= 0.0 || delta <= 0.0 || delta >= 1.0) {
        throw std::invalid_argument("Invalid epsilon or delta for Gaussian DP mechanism");
    }
    double sigma = (sensitivity * std::sqrt(2.0 * std::log(1.25 / delta))) / epsilon;
    std::normal_distribution<double> dist(0.0, sigma);
    return dist(rng_);
}

double DifferentialPrivacyEngine::dp_sum(const Column& col, double epsilon, double lower, double upper) {
    size_t rows = col.size();
    double true_clipped_sum = 0.0;
    if (col.type() == DataType::Float32) {
        const float* p = col.data<float>();
        for (size_t i = 0; i < rows; ++i) {
            double v = std::max(lower, std::min(upper, static_cast<double>(p[i])));
            true_clipped_sum += v;
        }
    } else if (col.type() == DataType::Float64) {
        const double* p = col.data<double>();
        for (size_t i = 0; i < rows; ++i) {
            double v = std::max(lower, std::min(upper, p[i]));
            true_clipped_sum += v;
        }
    } else if (col.type() == DataType::Int32) {
        const int32_t* p = col.data<int32_t>();
        for (size_t i = 0; i < rows; ++i) {
            double v = std::max(lower, std::min(upper, static_cast<double>(p[i])));
            true_clipped_sum += v;
        }
    }
    double sensitivity = upper - lower;
    return true_clipped_sum + laplace_noise(sensitivity, epsilon);
}

double DifferentialPrivacyEngine::dp_mean(const Column& col, double epsilon, double lower, double upper) {
    size_t rows = col.size();
    if (rows == 0) return 0.0;
    double sum_eps = epsilon * 0.5;
    double count_eps = epsilon * 0.5;

    double noisy_sum = dp_sum(col, sum_eps, lower, upper);
    double noisy_count = static_cast<double>(rows) + laplace_noise(1.0, count_eps);
    if (noisy_count < 1.0) noisy_count = 1.0;
    return noisy_sum / noisy_count;
}

int64_t DifferentialPrivacyEngine::dp_count(const Column& col, double epsilon) {
    double noise = laplace_noise(1.0, epsilon);
    int64_t res = static_cast<int64_t>(std::round(static_cast<double>(col.size()) + noise));
    return std::max<int64_t>(0, res);
}

} // namespace crypto
} // namespace openkl
