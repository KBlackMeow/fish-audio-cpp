// src/tokenizer/tokenizer.cc
// Native tokenizer implementations for C++ inference.
#include "tokenizer/tokenizer.h"
#include "tokenizer/unicode.h"
#include <spdlog/spdlog.h>
#include <nlohmann/json.hpp>
#include <sentencepiece_processor.h>
#include <algorithm>
#include <array>
#include <limits>
#include <cstdint>
#include <fstream>
#include <stdexcept>
#include <unordered_map>
#include <filesystem>
#include <vector>
#include <string>
#include <string_view>

namespace fish {

// PIMPL definition: wraps sentencepiece::SentencePieceProcessor
struct Tokenizer::Impl {
    sentencepiece::SentencePieceProcessor sp;
    std::unordered_map<std::string, int> vocab;
    std::unordered_map<std::string, int> special_vocab;
    std::vector<std::size_t> special_lengths;  // distinct, longest first
    std::array<bool, 256> special_first_byte{};
    std::unordered_map<std::string, int> merge_ranks;
    std::array<std::string, 256> byte_encoder;
    std::unordered_map<std::string, std::vector<int>> bpe_cache;
};

namespace {

constexpr std::size_t kMaxBpeCacheEntries = 100000;

std::array<std::string, 256> build_byte_encoder() {
    std::vector<int> bs;
    for (int b = '!'; b <= '~'; ++b) bs.push_back(b);
    for (int b = 0xA1; b <= 0xAC; ++b) bs.push_back(b);
    for (int b = 0xAE; b <= 0xFF; ++b) bs.push_back(b);

    std::vector<int> cs = bs;
    int n = 0;
    for (int b = 0; b < 256; ++b) {
        if (std::find(bs.begin(), bs.end(), b) == bs.end()) {
            bs.push_back(b);
            cs.push_back(256 + n);
            ++n;
        }
    }

    std::array<std::string, 256> out{};
    for (size_t i = 0; i < bs.size(); ++i)
        out[static_cast<uint8_t>(bs[i])] =
            unicode::encode_utf8(std::u32string(1, static_cast<char32_t>(cs[i])));
    return out;
}

bool is_newline(char32_t c) { return c == U'\n' || c == U'\r'; }

// [^\s\p{L}\p{N}]
bool is_symbol(char32_t c) {
    return !unicode::is_white_space(c) && !unicode::is_letter(c) && !unicode::is_number(c);
}

// Length of 's 't 're 've 'm 'll or 'd (any case) at text[i], or 0.
std::size_t contraction_at(std::u32string_view text, std::size_t i) {
    if (text[i] != U'\'' || i + 1 >= text.size()) return 0;
    auto fold = [&](std::size_t at) -> char32_t {
        if (at >= text.size()) return 0;
        const char32_t c = text[at];
        if (c >= U'A' && c <= U'Z') return c + 32;
        return c == 0x17F ? U's' : c;  // long s folds to s
    };
    const char32_t a = fold(i + 1), b = fold(i + 2);
    if (a == U's' || a == U't' || a == U'm' || a == U'd') return 2;
    if ((a == U'r' && b == U'e') || (a == U'v' && b == U'e') || (a == U'l' && b == U'l'))
        return 3;
    return 0;
}

// The split of the pre-tokenizer in tokenizer.json; alternatives in order:
//   (?i:'s|'t|'re|'ve|'m|'ll|'d) | [^\r\n\p{L}\p{N}]?\p{L}+ | \p{N} |
//    ?[^\s\p{L}\p{N}]+[\r\n]* | \s*[\r\n]+ | \s+(?!\S) | \s+
std::vector<std::u32string_view> split_bytelevel_pretokens(std::u32string_view text) {
    std::vector<std::u32string_view> out;
    const std::size_t n = text.size();
    for (std::size_t i = 0; i < n;) {
        const char32_t c = text[i];
        std::size_t end = i;
        if (const std::size_t length = contraction_at(text, i)) {
            end = i + length;
        } else if (unicode::is_letter(c) ||
                   (i + 1 < n && unicode::is_letter(text[i + 1]) && !is_newline(c) &&
                    !unicode::is_number(c))) {
            end = i + 1;
            while (end < n && unicode::is_letter(text[end])) ++end;
        } else if (unicode::is_number(c)) {
            end = i + 1;
        } else if (is_symbol(c) || (c == U' ' && i + 1 < n && is_symbol(text[i + 1]))) {
            end = i + 1;
            while (end < n && is_symbol(text[end])) ++end;
            while (end < n && is_newline(text[end])) ++end;
        } else {  // white space
            std::size_t after_newline = 0;
            while (end < n && unicode::is_white_space(text[end])) {
                if (is_newline(text[end])) after_newline = end + 1;
                ++end;
            }
            if (after_newline) end = after_newline;
            else if (end < n && end - i > 1) --end;  // leave one for the next token
        }
        out.push_back(text.substr(i, end - i));
        i = end;
    }
    return out;
}

std::string pair_key(const std::string& a, const std::string& b) {
    std::string key;
    key.reserve(a.size() + b.size() + 1);
    key.append(a);
    key.push_back('\t');
    key.append(b);
    return key;
}

}  // namespace

// ── Tokenizer ────────────────────────────────────────────────────────────────

Tokenizer::Tokenizer() = default;
Tokenizer::~Tokenizer() = default;

std::string Tokenizer::build_prompt(const std::string& text) const {
    // Matches fish_speech inference.py generate_long:
    //   System prompt: "convert the provided text to speech" (TTS instruction)
    //   <|voice|> only at the start of the assistant message.
    return "<|im_start|>system\n"
           "convert the provided text to speech<|im_end|>\n"
           "<|im_start|>user\n" + text +
           "<|im_end|>\n<|im_start|>assistant\n<|voice|>";
}

bool Tokenizer::load(const std::string& model_path) {
    model_dir_ = model_path;

    std::string json_path = model_path + "/tokenizer.json";
    if (std::filesystem::exists(json_path)) {
        try {
            std::ifstream f(json_path);
            nlohmann::json j;
            f >> j;

            if (j.value("model", nlohmann::json{}).value("type", "") != "BPE")
                throw std::runtime_error("tokenizer.json model is not BPE");

            sp_impl_ = std::make_unique<Impl>();
            sp_impl_->byte_encoder = build_byte_encoder();

            const auto& vocab = j["model"]["vocab"];
            for (auto it = vocab.begin(); it != vocab.end(); ++it)
                sp_impl_->vocab[it.key()] = it.value().get<int>();

            if (j.contains("added_tokens")) {
                for (const auto& tok : j["added_tokens"]) {
                    std::string content = tok.value("content", "");
                    int id = tok.value("id", -1);
                    if (!content.empty() && id >= 0) {
                        sp_impl_->special_vocab[content] = id;
                        sp_impl_->special_lengths.push_back(content.size());
                        sp_impl_->special_first_byte[static_cast<uint8_t>(content[0])] = true;
                    }
                }
            }

            auto& lengths = sp_impl_->special_lengths;
            std::sort(lengths.rbegin(), lengths.rend());
            lengths.erase(std::unique(lengths.begin(), lengths.end()), lengths.end());

            const auto& merges = j["model"]["merges"];
            int rank = 0;
            for (const auto& m : merges) {
                std::string a;
                std::string b;
                if (m.is_array() && m.size() == 2) {
                    a = m[0].get<std::string>();
                    b = m[1].get<std::string>();
                } else if (m.is_string()) {
                    std::string line = m.get<std::string>();
                    size_t sep = line.find(' ');
                    if (sep == std::string::npos) continue;
                    a = line.substr(0, sep);
                    b = line.substr(sep + 1);
                } else {
                    continue;
                }
                sp_impl_->merge_ranks[pair_key(a, b)] = rank++;
            }

            use_byte_bpe_ = true;
            use_native_ = true;
            spdlog::info("Tokenizer: native ByteLevel BPE → {} (vocab={}, merges={}, specials={})",
                         json_path, sp_impl_->vocab.size(), sp_impl_->merge_ranks.size(),
                         sp_impl_->special_vocab.size());
            return true;
        } catch (const std::exception& e) {
            spdlog::warn("Tokenizer: failed to load tokenizer.json: {}", e.what());
            sp_impl_.reset();
            use_byte_bpe_ = false;
            use_native_ = false;
        }
    }

    std::string sp_path = model_path + "/tokenizer.model";
    if (std::filesystem::exists(sp_path)) {
        try {
            sp_impl_ = std::make_unique<Impl>();
            auto status = sp_impl_->sp.Load(sp_path);
            if (status.ok()) {
                use_byte_bpe_ = false;
                use_native_ = true;
                spdlog::info("Tokenizer: native sentencepiece → {}", sp_path);
                return true;
            }
            spdlog::warn("Tokenizer: failed to load sentencepiece model: {}",
                         status.ToString());
            sp_impl_.reset();
        } catch (const std::exception& e) {
            spdlog::warn("Tokenizer: sentencepiece exception: {}", e.what());
            sp_impl_.reset();
        }
    }

    spdlog::error("Tokenizer: neither tokenizer.json ByteLevel BPE nor tokenizer.model could be loaded in {}",
                  model_path);
    return false;
}

std::vector<int> Tokenizer::encode(const std::string& text) const {
    return encode_native(build_prompt(text));
}

std::vector<int> Tokenizer::encode_raw(const std::string& text) const {
    return encode_native(text);
}

std::vector<int> Tokenizer::encode_native(const std::string& text) const {
    if (!use_native_ || !sp_impl_)
        throw std::runtime_error("Tokenizer is not loaded");

    if (use_byte_bpe_) {
        std::vector<int> ids;
        // Text between added tokens: NFC, pre-tokenize, then BPE on the bytes.
        auto encode_segment = [&](std::size_t begin, std::size_t end) {
            if (begin == end) return;
            const std::u32string normalized = unicode::nfc(
                unicode::decode_utf8(std::string_view(text).substr(begin, end - begin)));
            for (const auto piece : split_bytelevel_pretokens(normalized)) {
                const std::string pretoken = unicode::encode_utf8(piece);
                std::string byte_token;
                for (unsigned char b : pretoken)
                    byte_token += sp_impl_->byte_encoder[b];

                auto cache_it = sp_impl_->bpe_cache.find(byte_token);
                if (cache_it != sp_impl_->bpe_cache.end()) {
                    ids.insert(ids.end(), cache_it->second.begin(), cache_it->second.end());
                    continue;
                }

                std::vector<std::string> parts;
                for (unsigned char b : pretoken)
                    parts.push_back(sp_impl_->byte_encoder[b]);

                while (parts.size() > 1) {
                    int best_rank = std::numeric_limits<int>::max();
                    size_t best_idx = parts.size();
                    for (size_t p = 0; p + 1 < parts.size(); ++p) {
                        auto it = sp_impl_->merge_ranks.find(pair_key(parts[p], parts[p + 1]));
                        if (it != sp_impl_->merge_ranks.end() && it->second < best_rank) {
                            best_rank = it->second;
                            best_idx = p;
                        }
                    }
                    if (best_idx == parts.size()) break;
                    parts[best_idx] += parts[best_idx + 1];
                    parts.erase(parts.begin() + static_cast<std::ptrdiff_t>(best_idx + 1));
                }

                std::vector<int> cached_ids;
                cached_ids.reserve(parts.size());
                for (const auto& part : parts) {
                    auto vit = sp_impl_->vocab.find(part);
                    if (vit == sp_impl_->vocab.end())
                        throw std::runtime_error("Tokenizer BPE piece not in vocab: " + part);
                    cached_ids.push_back(vit->second);
                }
                // Bound memory under arbitrary server input.
                if (sp_impl_->bpe_cache.size() >= kMaxBpeCacheEntries)
                    sp_impl_->bpe_cache.clear();
                sp_impl_->bpe_cache.emplace(byte_token, cached_ids);
                ids.insert(ids.end(), cached_ids.begin(), cached_ids.end());
            }
        };

        // Added tokens are matched in the raw text, longest first.
        std::size_t segment = 0;
        for (std::size_t i = 0; i < text.size();) {
            std::size_t matched = 0;
            if (sp_impl_->special_first_byte[static_cast<uint8_t>(text[i])]) {
                for (const std::size_t length : sp_impl_->special_lengths) {
                    if (i + length > text.size()) continue;
                    const auto it = sp_impl_->special_vocab.find(text.substr(i, length));
                    if (it == sp_impl_->special_vocab.end()) continue;
                    encode_segment(segment, i);
                    ids.push_back(it->second);
                    matched = length;
                    break;
                }
            }
            i += matched ? matched : 1;
            if (matched) segment = i;
        }
        encode_segment(segment, text.size());

        spdlog::info("  Tokenized {} chars → {} tokens (native BPE)",
                     text.size(), ids.size());
        return ids;
    }

    std::vector<int> ids;
    sp_impl_->sp.Encode(text, &ids);
    spdlog::info("  Tokenized {} chars → {} tokens (native)",
                 text.size(), ids.size());
    return ids;
}

std::string Tokenizer::decode(const std::vector<int>& ids) const {
    if (use_native_ && sp_impl_) {
        std::string text;
        sp_impl_->sp.Decode(ids, &text);
        return text;
    }
    return "";
}

}  // namespace fish
