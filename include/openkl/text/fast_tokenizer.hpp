#pragma once

#include "openkl/core/types.hpp"
#include "openkl/compute/ndarray.hpp"
#include <string>
#include <vector>
#include <unordered_map>
#include <memory>
#include <cstdint>

namespace openkl {
namespace text {

enum class TokenizerType {
    BPE,
    WordPiece
};

struct TokenizerConfig {
    TokenizerType type = TokenizerType::BPE;
    int32_t unk_token_id = 0;
    int32_t bos_token_id = -1;
    int32_t eos_token_id = -1;
    int32_t pad_token_id = -1;
    bool byte_fallback = true;
    std::string unk_token = "<unk>";
    std::string bos_token = "<s>";
    std::string eos_token = "</s>";
    std::string pad_token = "<pad>";
};

class FastTokenizer {
public:
    explicit FastTokenizer(const TokenizerConfig& config = {});
    ~FastTokenizer();

    // Vocabulary management
    void add_token(const std::string& token, int32_t id);
    void add_merge(const std::string& first, const std::string& second, int32_t rank);
    void add_special_token(const std::string& token, int32_t id);
    bool load_vocab(const std::string& vocab_path);
    bool load_merges(const std::string& merges_path);
    bool load_json(const std::string& json_path);

    // Queries
    size_t vocab_size() const;
    bool has_token(const std::string& token) const;
    int32_t token_to_id(const std::string& token) const;
    std::string id_to_token(int32_t id) const;

    // Single text encoding / decoding
    std::vector<int32_t> encode(const std::string& text, bool add_special_tokens = false) const;
    std::string decode(const std::vector<int32_t>& token_ids, bool skip_special_tokens = true) const;

    // Direct Tensor conversion
    std::shared_ptr<NDArray> encode_to_tensor(const std::string& text,
                                              bool add_special_tokens = false,
                                              DeviceType device = DeviceType::CPU) const;

    // High-throughput multi-threaded batch tokenization
    std::vector<std::vector<int32_t>> encode_batch(const std::vector<std::string>& texts,
                                                   bool add_special_tokens = false,
                                                   size_t num_threads = 0) const;

    std::vector<std::string> decode_batch(const std::vector<std::vector<int32_t>>& batch_tokens,
                                          bool skip_special_tokens = true,
                                          size_t num_threads = 0) const;

    // 2D Batch Tensor with padding [batch_size, max_seq_len]
    std::shared_ptr<NDArray> encode_batch_to_tensor(const std::vector<std::string>& texts,
                                                    int32_t pad_id = -1,
                                                    int64_t max_seq_len = -1,
                                                    bool add_special_tokens = false,
                                                    DeviceType device = DeviceType::CPU,
                                                    size_t num_threads = 0) const;

    // Telemetry & metrics
    double get_last_throughput_tokens_per_sec() const { return last_throughput_tokens_per_sec_; }
    const TokenizerConfig& config() const { return config_; }

private:
    std::vector<int32_t> bpe_encode_word(const std::string& word) const;
    std::vector<int32_t> wordpiece_encode_word(const std::string& word) const;

    TokenizerConfig config_;
    std::unordered_map<std::string, int32_t> vocab_;
    std::unordered_map<int32_t, std::string> id_to_vocab_;
    std::unordered_map<std::string, int32_t> special_tokens_;
    std::unordered_map<std::string, int32_t> bpe_ranks_; // "first second" -> rank

    mutable double last_throughput_tokens_per_sec_ = 0.0;
};

} // namespace text
} // namespace openkl
