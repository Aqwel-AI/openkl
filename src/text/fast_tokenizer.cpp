#include "openkl/text/fast_tokenizer.hpp"
#include <fstream>
#include <sstream>
#include <algorithm>
#include <chrono>
#include <thread>
#include <future>
#include <iostream>
#include <iomanip>

namespace openkl {
namespace text {

FastTokenizer::FastTokenizer(const TokenizerConfig& config)
    : config_(config) {
    if (!config_.unk_token.empty() && config_.unk_token_id >= 0) {
        add_special_token(config_.unk_token, config_.unk_token_id);
    }
    if (!config_.bos_token.empty() && config_.bos_token_id >= 0) {
        add_special_token(config_.bos_token, config_.bos_token_id);
    }
    if (!config_.eos_token.empty() && config_.eos_token_id >= 0) {
        add_special_token(config_.eos_token, config_.eos_token_id);
    }
    if (!config_.pad_token.empty() && config_.pad_token_id >= 0) {
        add_special_token(config_.pad_token, config_.pad_token_id);
    }
}

FastTokenizer::~FastTokenizer() = default;

void FastTokenizer::add_token(const std::string& token, int32_t id) {
    vocab_[token] = id;
    id_to_vocab_[id] = token;
}

void FastTokenizer::add_merge(const std::string& first, const std::string& second, int32_t rank) {
    std::string key = first + " " + second;
    bpe_ranks_[key] = rank;
}

void FastTokenizer::add_special_token(const std::string& token, int32_t id) {
    special_tokens_[token] = id;
    add_token(token, id);
}

bool FastTokenizer::load_vocab(const std::string& vocab_path) {
    std::ifstream file(vocab_path);
    if (!file.is_open()) return false;

    std::string line;
    int32_t current_id = 0;
    while (std::getline(file, line)) {
        if (line.empty()) continue;
        size_t tab = line.find('\t');
        size_t space = line.find(' ');
        if (tab != std::string::npos) {
            std::string tok = line.substr(0, tab);
            int32_t id = std::stoi(line.substr(tab + 1));
            add_token(tok, id);
        } else if (space != std::string::npos) {
            std::string tok = line.substr(0, space);
            int32_t id = std::stoi(line.substr(space + 1));
            add_token(tok, id);
        } else {
            add_token(line, current_id++);
        }
    }
    return true;
}

bool FastTokenizer::load_merges(const std::string& merges_path) {
    std::ifstream file(merges_path);
    if (!file.is_open()) return false;

    std::string line;
    int32_t rank = 0;
    while (std::getline(file, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::istringstream iss(line);
        std::string first, second;
        if (iss >> first >> second) {
            add_merge(first, second, rank++);
        }
    }
    return true;
}

bool FastTokenizer::load_json(const std::string& json_path) {
    std::ifstream file(json_path);
    if (!file.is_open()) return false;

    std::stringstream buffer;
    buffer << file.rdbuf();
    std::string json_str = buffer.str();

    // Fast JSON dictionary parser: { "token": id, ... }
    size_t pos = 0;
    auto skip_ws = [&]() {
        while (pos < json_str.size() && (json_str[pos] == ' ' || json_str[pos] == '\t' ||
                                         json_str[pos] == '\n' || json_str[pos] == '\r')) {
            pos++;
        }
    };

    skip_ws();
    if (pos >= json_str.size() || json_str[pos] != '{') return false;
    pos++;

    while (pos < json_str.size()) {
        skip_ws();
        if (pos < json_str.size() && json_str[pos] == '}') break;

        if (json_str[pos] != '"') break;
        pos++;
        size_t key_start = pos;
        while (pos < json_str.size() && json_str[pos] != '"') {
            if (json_str[pos] == '\\') pos += 2;
            else pos++;
        }
        if (pos >= json_str.size()) break;
        std::string token = json_str.substr(key_start, pos - key_start);
        pos++; // skip '"'

        skip_ws();
        if (pos >= json_str.size() || json_str[pos] != ':') break;
        pos++; // skip ':'
        skip_ws();

        char* endptr = nullptr;
        int32_t id = static_cast<int32_t>(std::strtol(&json_str[pos], &endptr, 10));
        if (endptr == &json_str[pos]) break;
        pos = endptr - &json_str[0];

        add_token(token, id);

        skip_ws();
        if (pos < json_str.size() && json_str[pos] == ',') pos++;
    }
    return true;
}

size_t FastTokenizer::vocab_size() const {
    return vocab_.size();
}

bool FastTokenizer::has_token(const std::string& token) const {
    return vocab_.find(token) != vocab_.end();
}

int32_t FastTokenizer::token_to_id(const std::string& token) const {
    auto it = vocab_.find(token);
    if (it != vocab_.end()) return it->second;
    return config_.unk_token_id;
}

std::string FastTokenizer::id_to_token(int32_t id) const {
    auto it = id_to_vocab_.find(id);
    if (it != id_to_vocab_.end()) return it->second;
    return config_.unk_token;
}

std::vector<int32_t> FastTokenizer::bpe_encode_word(const std::string& word) const {
    if (word.empty()) return {};

    // 1. Direct vocabulary lookup
    auto vit = vocab_.find(word);
    if (vit != vocab_.end()) {
        return {vit->second};
    }

    // 2. Initial pieces: split into individual UTF-8 characters / symbols
    std::vector<std::string> pieces;
    size_t i = 0;
    while (i < word.size()) {
        unsigned char c = static_cast<unsigned char>(word[i]);
        size_t char_len = 1;
        if ((c & 0x80) == 0) char_len = 1;
        else if ((c & 0xE0) == 0xC0) char_len = 2;
        else if ((c & 0xF0) == 0xE0) char_len = 3;
        else if ((c & 0xF8) == 0xF0) char_len = 4;

        if (i + char_len > word.size()) char_len = 1;
        pieces.push_back(word.substr(i, char_len));
        i += char_len;
    }

    if (pieces.size() <= 1) {
        if (!pieces.empty() && vocab_.count(pieces[0])) {
            return {vocab_.at(pieces[0])};
        }
        if (!pieces.empty() && config_.byte_fallback) {
            std::vector<int32_t> byte_ids;
            for (unsigned char byte_val : pieces[0]) {
                std::ostringstream oss;
                oss << "<0x" << std::uppercase << std::setfill('0') << std::setw(2) << std::hex << static_cast<int>(byte_val) << ">";
                auto bit = vocab_.find(oss.str());
                if (bit != vocab_.end()) {
                    byte_ids.push_back(bit->second);
                } else {
                    byte_ids.push_back(config_.unk_token_id);
                }
            }
            return byte_ids;
        }
        return {config_.unk_token_id};
    }

    // 3. Iterative BPE merging by rank
    while (pieces.size() >= 2) {
        int32_t min_rank = std::numeric_limits<int32_t>::max();
        size_t best_idx = 0;
        bool found = false;

        for (size_t p = 0; p + 1 < pieces.size(); ++p) {
            std::string pair = pieces[p] + " " + pieces[p + 1];
            auto rit = bpe_ranks_.find(pair);
            if (rit != bpe_ranks_.end() && rit->second < min_rank) {
                min_rank = rit->second;
                best_idx = p;
                found = true;
            }
        }

        if (!found) break;

        // Merge pieces[best_idx] and pieces[best_idx + 1]
        pieces[best_idx] += pieces[best_idx + 1];
        pieces.erase(pieces.begin() + best_idx + 1);
    }

    // 4. Map final pieces to IDs
    std::vector<int32_t> ids;
    ids.reserve(pieces.size());
    for (const auto& p : pieces) {
        auto it = vocab_.find(p);
        if (it != vocab_.end()) {
            ids.push_back(it->second);
        } else if (config_.byte_fallback) {
            // Encode individual bytes
            for (unsigned char byte_val : p) {
                std::ostringstream oss;
                oss << "<0x" << std::uppercase << std::setfill('0') << std::setw(2) << std::hex << static_cast<int>(byte_val) << ">";
                auto bit = vocab_.find(oss.str());
                if (bit != vocab_.end()) {
                    ids.push_back(bit->second);
                } else {
                    ids.push_back(config_.unk_token_id);
                }
            }
        } else {
            ids.push_back(config_.unk_token_id);
        }
    }
    return ids;
}

std::vector<int32_t> FastTokenizer::wordpiece_encode_word(const std::string& word) const {
    if (word.empty()) return {};
    auto it = vocab_.find(word);
    if (it != vocab_.end()) return {it->second};

    std::vector<int32_t> ids;
    size_t start = 0;
    while (start < word.size()) {
        size_t end = word.size();
        int32_t match_id = -1;
        size_t match_len = 0;

        while (end > start) {
            std::string sub = word.substr(start, end - start);
            if (start > 0) sub = "##" + sub;
            auto vit = vocab_.find(sub);
            if (vit != vocab_.end()) {
                match_id = vit->second;
                match_len = end - start;
                break;
            }
            end--;
        }

        if (match_id == -1) {
            return {config_.unk_token_id};
        }
        ids.push_back(match_id);
        start += match_len;
    }
    return ids;
}

std::vector<int32_t> FastTokenizer::encode(const std::string& text, bool add_special_tokens) const {
    std::vector<int32_t> result;
    if (add_special_tokens && config_.bos_token_id >= 0) {
        result.push_back(config_.bos_token_id);
    }

    if (text.empty()) {
        if (add_special_tokens && config_.eos_token_id >= 0) {
            result.push_back(config_.eos_token_id);
        }
        return result;
    }

    // Pre-tokenize: extract special tokens first, then words
    size_t cursor = 0;
    while (cursor < text.size()) {
        // Check for special tokens at current position
        bool found_special = false;
        for (const auto& [stok, sid] : special_tokens_) {
            if (text.compare(cursor, stok.size(), stok) == 0) {
                result.push_back(sid);
                cursor += stok.size();
                found_special = true;
                break;
            }
        }
        if (found_special) continue;

        // Skip leading whitespace between regular words
        while (cursor < text.size() && (text[cursor] == ' ' || text[cursor] == '\t' || text[cursor] == '\n' || text[cursor] == '\r')) {
            // In GPT-2/3 style, leading space can be part of token 'Ġ' or ' '
            if (vocab_.count(" ")) {
                result.push_back(vocab_.at(" "));
            } else if (vocab_.count("Ġ")) {
                result.push_back(vocab_.at("Ġ"));
            }
            cursor++;
        }
        if (cursor >= text.size()) break;

        // Find word boundary
        size_t word_start = cursor;
        while (cursor < text.size() && text[cursor] != ' ' && text[cursor] != '\t' &&
               text[cursor] != '\n' && text[cursor] != '\r') {
            // Check if special token appears inside
            bool hit_special = false;
            for (const auto& [stok, _] : special_tokens_) {
                if (text.compare(cursor, stok.size(), stok) == 0) {
                    hit_special = true;
                    break;
                }
            }
            if (hit_special) break;
            cursor++;
        }

        std::string word = text.substr(word_start, cursor - word_start);
        std::vector<int32_t> word_ids;
        if (config_.type == TokenizerType::WordPiece) {
            word_ids = wordpiece_encode_word(word);
        } else {
            word_ids = bpe_encode_word(word);
        }
        result.insert(result.end(), word_ids.begin(), word_ids.end());
    }

    if (add_special_tokens && config_.eos_token_id >= 0) {
        result.push_back(config_.eos_token_id);
    }
    return result;
}

std::string FastTokenizer::decode(const std::vector<int32_t>& token_ids, bool skip_special_tokens) const {
    std::string text;
    for (size_t i = 0; i < token_ids.size(); ++i) {
        int32_t id = token_ids[i];
        if (skip_special_tokens) {
            bool is_special = false;
            for (const auto& [_, sid] : special_tokens_) {
                if (sid == id) { is_special = true; break; }
            }
            if (is_special) continue;
        }

        auto it = id_to_vocab_.find(id);
        if (it != id_to_vocab_.end()) {
            std::string tok = it->second;
            // Clean up WordPiece '##'
            if (tok.size() > 2 && tok[0] == '#' && tok[1] == '#') {
                text += tok.substr(2);
            } else if (tok == "Ġ") {
                text += " ";
            } else if (tok.rfind("Ġ", 0) == 0) {
                text += " " + tok.substr(strlen("Ġ"));
            } else {
                if (!text.empty() && config_.type == TokenizerType::WordPiece &&
                    (text.back() != ' ' && text.back() != '\n')) {
                    text += " ";
                }
                text += tok;
            }
        }
    }
    return text;
}

std::shared_ptr<NDArray> FastTokenizer::encode_to_tensor(const std::string& text,
                                                         bool add_special_tokens,
                                                         DeviceType device) const {
    auto ids = encode(text, add_special_tokens);
    int64_t len = static_cast<int64_t>(ids.size());
    auto tensor = NDArray::create({len}, DataType::Int32, device);
    if (len > 0) {
        std::memcpy(tensor->data<int32_t>(), ids.data(), len * sizeof(int32_t));
    }
    return tensor;
}

std::vector<std::vector<int32_t>> FastTokenizer::encode_batch(const std::vector<std::string>& texts,
                                                              bool add_special_tokens,
                                                              size_t num_threads) const {
    if (texts.empty()) return {};
    if (num_threads == 0) {
        num_threads = std::max(1u, std::thread::hardware_concurrency());
    }
    num_threads = std::min(num_threads, texts.size());

    std::vector<std::vector<int32_t>> batch_results(texts.size());
    auto start_time = std::chrono::high_resolution_clock::now();

    if (num_threads <= 1) {
        for (size_t i = 0; i < texts.size(); ++i) {
            batch_results[i] = encode(texts[i], add_special_tokens);
        }
    } else {
        std::vector<std::future<void>> futures;
        size_t chunk_size = (texts.size() + num_threads - 1) / num_threads;

        for (size_t t = 0; t < num_threads; ++t) {
            size_t start_idx = t * chunk_size;
            size_t end_idx = std::min(start_idx + chunk_size, texts.size());
            if (start_idx >= end_idx) break;

            futures.push_back(std::async(std::launch::async, [&, start_idx, end_idx]() {
                for (size_t i = start_idx; i < end_idx; ++i) {
                    batch_results[i] = encode(texts[i], add_special_tokens);
                }
            }));
        }

        for (auto& f : futures) {
            f.get();
        }
    }

    auto end_time = std::chrono::high_resolution_clock::now();
    double elapsed_sec = std::chrono::duration<double>(end_time - start_time).count();

    size_t total_tokens = 0;
    for (const auto& r : batch_results) total_tokens += r.size();
    if (elapsed_sec > 0.0) {
        last_throughput_tokens_per_sec_ = static_cast<double>(total_tokens) / elapsed_sec;
    }

    return batch_results;
}

std::vector<std::string> FastTokenizer::decode_batch(const std::vector<std::vector<int32_t>>& batch_tokens,
                                                     bool skip_special_tokens,
                                                     size_t num_threads) const {
    if (batch_tokens.empty()) return {};
    if (num_threads == 0) {
        num_threads = std::max(1u, std::thread::hardware_concurrency());
    }
    num_threads = std::min(num_threads, batch_tokens.size());

    std::vector<std::string> results(batch_tokens.size());
    if (num_threads <= 1) {
        for (size_t i = 0; i < batch_tokens.size(); ++i) {
            results[i] = decode(batch_tokens[i], skip_special_tokens);
        }
    } else {
        std::vector<std::future<void>> futures;
        size_t chunk_size = (batch_tokens.size() + num_threads - 1) / num_threads;

        for (size_t t = 0; t < num_threads; ++t) {
            size_t start_idx = t * chunk_size;
            size_t end_idx = std::min(start_idx + chunk_size, batch_tokens.size());
            if (start_idx >= end_idx) break;

            futures.push_back(std::async(std::launch::async, [&, start_idx, end_idx]() {
                for (size_t i = start_idx; i < end_idx; ++i) {
                    results[i] = decode(batch_tokens[i], skip_special_tokens);
                }
            }));
        }

        for (auto& f : futures) {
            f.get();
        }
    }
    return results;
}

std::shared_ptr<NDArray> FastTokenizer::encode_batch_to_tensor(const std::vector<std::string>& texts,
                                                               int32_t pad_id,
                                                               int64_t max_seq_len,
                                                               bool add_special_tokens,
                                                               DeviceType device,
                                                               size_t num_threads) const {
    auto batch = encode_batch(texts, add_special_tokens, num_threads);
    int64_t batch_size = static_cast<int64_t>(batch.size());
    if (batch_size == 0) {
        return NDArray::create({0, 0}, DataType::Int32, device);
    }

    if (max_seq_len <= 0) {
        size_t max_len = 0;
        for (const auto& seq : batch) {
            max_len = std::max(max_len, seq.size());
        }
        max_seq_len = static_cast<int64_t>(max_len);
    }

    int32_t fill_pad = (pad_id >= 0) ? pad_id : ((config_.pad_token_id >= 0) ? config_.pad_token_id : 0);
    auto tensor = NDArray::create({batch_size, max_seq_len}, DataType::Int32, device);
    int32_t* ptr = tensor->data<int32_t>();

    for (int64_t b = 0; b < batch_size; ++b) {
        const auto& seq = batch[b];
        int64_t seq_len = static_cast<int64_t>(seq.size());
        int64_t copy_len = std::min(seq_len, max_seq_len);

        if (copy_len > 0) {
            std::memcpy(ptr + b * max_seq_len, seq.data(), copy_len * sizeof(int32_t));
        }
        for (int64_t j = copy_len; j < max_seq_len; ++j) {
            ptr[b * max_seq_len + j] = fill_pad;
        }
    }

    return tensor;
}

} // namespace text
} // namespace openkl
