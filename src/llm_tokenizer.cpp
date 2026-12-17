// The byte-level BPE merge priority and Llama-3 pre-tokenization ordering
// were independently implemented with llama.cpp src/llama-vocab.cpp at
// 78ec4c378031811671d1c76a067acbee4f4c56ce as a reference.  No llama.cpp
// source is copied here.
#include "llm_tokenizer.hpp"
#include "unicode_categories.hpp"

#include <gguf.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace kimodo::detail {
namespace {
constexpr char separator = '\x1f';

std::string utf8(std::uint32_t codepoint) {
    std::string result;
    if (codepoint < 0x80) result.push_back(static_cast<char>(codepoint));
    else if (codepoint < 0x800) { result.push_back(static_cast<char>(0xc0 | (codepoint >> 6))); result.push_back(static_cast<char>(0x80 | (codepoint & 0x3f))); }
    else { result.push_back(static_cast<char>(0xe0 | (codepoint >> 12))); result.push_back(static_cast<char>(0x80 | ((codepoint >> 6) & 0x3f))); result.push_back(static_cast<char>(0x80 | (codepoint & 0x3f))); }
    return result;
}
struct decoded_codepoint {
    std::uint32_t codepoint = 0;
    std::size_t length = 0;
};

decoded_codepoint decode_codepoint(std::string_view text, std::size_t position) noexcept {
    const unsigned char first = static_cast<unsigned char>(text[position]);
    if (first < 0x80) return {first, 1};
    if (first < 0xe0) {
        return {static_cast<std::uint32_t>((first & 0x1f) << 6) |
                    (static_cast<unsigned char>(text[position + 1]) & 0x3f),
                2};
    }
    if (first < 0xf0) {
        return {static_cast<std::uint32_t>((first & 0x0f) << 12) |
                    (static_cast<std::uint32_t>(static_cast<unsigned char>(text[position + 1]) & 0x3f) << 6) |
                    (static_cast<unsigned char>(text[position + 2]) & 0x3f),
                3};
    }
    return {static_cast<std::uint32_t>((first & 0x07) << 18) |
                (static_cast<std::uint32_t>(static_cast<unsigned char>(text[position + 1]) & 0x3f) << 12) |
                (static_cast<std::uint32_t>(static_cast<unsigned char>(text[position + 2]) & 0x3f) << 6) |
                (static_cast<unsigned char>(text[position + 3]) & 0x3f),
            4};
}

char ascii_lower(char value) noexcept {
    return value >= 'A' && value <= 'Z' ? static_cast<char>(value - 'A' + 'a') : value;
}

// Case-insensitive ASCII contraction prefix (regex (?i:'s|'t|'re|'ve|'m|'ll|'d)).
std::size_t contraction_length(std::string_view text, std::size_t position) noexcept {
    if (position >= text.size() || text[position] != '\'') return 0;
    static constexpr std::string_view options[] = {"'s", "'t", "'re", "'ve", "'m", "'ll", "'d"};
    for (const std::string_view option : options) {
        if (position + option.size() > text.size()) continue;
        bool matches = true;
        for (std::size_t offset = 0; offset < option.size(); ++offset) {
            if (ascii_lower(text[position + offset]) != option[offset]) {
                matches = false;
                break;
            }
        }
        if (matches) return option.size();
    }
    return 0;
}

// Official Llama-3 pre-tokenization regex (tokenizer.json pre_tokenizer
// Split behavior=Isolated), seven alternatives in order:
//   (?i:'s|'t|'re|'ve|'m|'ll|'d)
//   [^\r\n\p{L}\p{N}]?\p{L}+
//   \p{N}{1,3}
//    ?[^\s\p{L}\p{N}]+[\r\n]*
//   \s*[\r\n]+
//   \s+(?!\S)
//   \s+
// The last three implement the regex greedy/backtracking order: newline runs
// include any leading whitespace through the rightmost CR/LF, \s+(?!\S) keeps
// the final whitespace character when followed by non-whitespace, and the
// final branch is the pure-whitespace fallback.
std::vector<std::string_view> pretokenize(std::string_view text) {
    std::vector<std::string_view> pieces;
    std::size_t position = 0;
    while (position < text.size()) {
        const std::size_t contraction = contraction_length(text, position);
        if (contraction != 0) {
            pieces.push_back(text.substr(position, contraction));
            position += contraction;
            continue;
        }
        const decoded_codepoint first = decode_codepoint(text, position);

        // Branch 2: optional non-CR/LF single code point before a letter run.
        if (unicode::is_letter(first.codepoint)) {
            std::size_t end = position + first.length;
            while (end < text.size()) {
                const decoded_codepoint next = decode_codepoint(text, end);
                if (!unicode::is_letter(next.codepoint)) break;
                end += next.length;
            }
            pieces.push_back(text.substr(position, end - position));
            position = end;
            continue;
        }
        if (first.codepoint != '\r' && first.codepoint != '\n' &&
            !unicode::is_letter(first.codepoint) && !unicode::is_number(first.codepoint)) {
            const std::size_t next_position = position + first.length;
            if (next_position < text.size()) {
                const decoded_codepoint next = decode_codepoint(text, next_position);
                if (unicode::is_letter(next.codepoint)) {
                    std::size_t end = next_position + next.length;
                    while (end < text.size()) {
                        const decoded_codepoint after = decode_codepoint(text, end);
                        if (!unicode::is_letter(after.codepoint)) break;
                        end += after.length;
                    }
                    pieces.push_back(text.substr(position, end - position));
                    position = end;
                    continue;
                }
            }
        }

        // Branch 3: numbers in runs of 1..3 code points.
        if (unicode::is_number(first.codepoint)) {
            std::size_t end = position + first.length;
            unsigned count = 1;
            while (count < 3 && end < text.size()) {
                const decoded_codepoint next = decode_codepoint(text, end);
                if (!unicode::is_number(next.codepoint)) break;
                end += next.length;
                ++count;
            }
            pieces.push_back(text.substr(position, end - position));
            position = end;
            continue;
        }

        // Branch 4: optional ASCII space + non-whitespace/non-letter/non-number
        // run, followed by trailing CR/LF characters.
        {
            std::size_t cursor = position;
            if (text[cursor] == ' ') ++cursor;
            std::size_t end = cursor;
            std::size_t punctuation_count = 0;
            while (end < text.size()) {
                const decoded_codepoint next = decode_codepoint(text, end);
                if (unicode::is_whitespace(next.codepoint) || unicode::is_letter(next.codepoint) ||
                    unicode::is_number(next.codepoint))
                    break;
                end += next.length;
                ++punctuation_count;
            }
            if (punctuation_count != 0) {
                while (end < text.size()) {
                    const decoded_codepoint next = decode_codepoint(text, end);
                    if (next.codepoint != '\r' && next.codepoint != '\n') break;
                    end += next.length;
                }
                pieces.push_back(text.substr(position, end - position));
                position = end;
                continue;
            }
        }

        // Branches 5-7 require a whitespace start.  Every code point at this
        // point is whitespace because letters and numbers were handled above.
        if (unicode::is_whitespace(first.codepoint)) {
            std::size_t run_end = position;
            std::size_t last_codepoint_start = position;
            std::size_t last_newline_end = 0;
            bool has_newline = false;
            while (run_end < text.size()) {
                const decoded_codepoint next = decode_codepoint(text, run_end);
                if (!unicode::is_whitespace(next.codepoint)) break;
                last_codepoint_start = run_end;
                run_end += next.length;
                if (next.codepoint == '\r' || next.codepoint == '\n') {
                    has_newline = true;
                    last_newline_end = run_end;
                }
            }
            // Branch 5: \s*[\r\n]+ (greedy through the last CR/LF).
            if (has_newline) {
                pieces.push_back(text.substr(position, last_newline_end - position));
                position = last_newline_end;
                continue;
            }
            // Branch 6: \s+(?!\S) matches the whole run at end of input, or
            // all but the final whitespace code point before non-whitespace.
            if (run_end == text.size()) {
                pieces.push_back(text.substr(position, run_end - position));
                position = run_end;
                continue;
            }
            if (last_codepoint_start > position) {
                pieces.push_back(text.substr(position, last_codepoint_start - position));
                position = last_codepoint_start;
                continue;
            }
            // Branch 7: \s+ fallback (single whitespace before non-whitespace).
            pieces.push_back(text.substr(position, run_end - position));
            position = run_end;
            continue;
        }

        // Defensive fallback: should be unreachable for valid UTF-8 input.
        pieces.push_back(text.substr(position, first.length));
        position += first.length;
    }
    return pieces;
}

bool valid_utf8(std::string_view text) {
    for (size_t i = 0; i < text.size();) {
        const unsigned char first = static_cast<unsigned char>(text[i]);
        if (first < 0x80) { ++i; continue; }
        unsigned continuation = 0;
        if (first >= 0xc2 && first <= 0xdf) continuation = 1;
        else if (first >= 0xe0 && first <= 0xef) continuation = 2;
        else if (first >= 0xf0 && first <= 0xf4) continuation = 3;
        else return false;
        if (i + continuation >= text.size()) return false;
        for (unsigned offset = 1; offset <= continuation; ++offset)
            if ((static_cast<unsigned char>(text[i + offset]) & 0xc0) != 0x80) return false;
        // Reject overlong encodings, surrogate scalars, and code points above
        // U+10FFFF.  Byte-BPE itself operates on bytes, but the public API's
        // contract is UTF-8 and must reject malformed caller input.
        if ((first == 0xe0 && static_cast<unsigned char>(text[i + 1]) < 0xa0) ||
            (first == 0xed && static_cast<unsigned char>(text[i + 1]) >= 0xa0) ||
            (first == 0xf0 && static_cast<unsigned char>(text[i + 1]) < 0x90) ||
            (first == 0xf4 && static_cast<unsigned char>(text[i + 1]) >= 0x90)) return false;
        i += continuation + 1;
    }
    return true;
}
}

struct llm_tokenizer::impl {
    std::unordered_map<std::string, int> token_ids;
    std::unordered_map<std::string, int> merge_ranks;
    std::array<std::string, 256> byte_encode;
    int bos = 128000;
};

llm_tokenizer::~llm_tokenizer() = default;

std::expected<std::unique_ptr<llm_tokenizer>, std::string> llm_tokenizer::load(std::string_view path) {
    gguf_init_params params{false, nullptr};
    gguf_context *file = gguf_init_from_file(std::string(path).c_str(), params);
    if (!file) return std::unexpected("cannot load tokenizer GGUF");
    const auto release = std::unique_ptr<gguf_context, decltype(&gguf_free)>(file, gguf_free);
    auto key = [&](const char *name) { const auto value = gguf_find_key(file, name); if (value < 0) throw std::runtime_error(std::string("missing tokenizer key: ") + name); return value; };
    try {
        const auto architecture = key("general.architecture");
        if (std::string_view(gguf_get_val_str(file, architecture)) != "kimodo-llm2vec-tokenizer") return std::unexpected("not a Kimodo LLM2Vec tokenizer GGUF");
        const auto tokens_key = key("kimodo.tokenizer.tokens"), merges_key = key("kimodo.tokenizer.merges");
        if (gguf_get_arr_type(file, tokens_key) != GGUF_TYPE_STRING || gguf_get_arr_type(file, merges_key) != GGUF_TYPE_STRING || gguf_get_arr_n(file, tokens_key) != 128000 || gguf_get_arr_n(file, merges_key) != 280147) return std::unexpected("invalid Llama-3 tokenizer GGUF arrays");
        auto result = std::unique_ptr<llm_tokenizer>(new llm_tokenizer);
        result->impl_ = std::make_unique<impl>();
        result->impl_->token_ids.reserve(128000);
        result->impl_->merge_ranks.reserve(280147);
        for (size_t i = 0; i < 128000; ++i) {
            const char *value = gguf_get_arr_str(file, tokens_key, i);
            if (!value || !result->impl_->token_ids.emplace(value, static_cast<int>(i)).second) return std::unexpected("invalid duplicate tokenizer token");
        }
        for (size_t i = 0; i < 280147; ++i) {
            std::string merge = gguf_get_arr_str(file, merges_key, i);
            const auto split = merge.find(' ');
            if (split == std::string::npos || split == 0 || split + 1 == merge.size()) return std::unexpected("invalid BPE merge");
            merge[split] = separator;
            if (!result->impl_->merge_ranks.emplace(std::move(merge), static_cast<int>(i)).second) return std::unexpected("duplicate BPE merge");
        }
        std::array<bool, 256> direct{};
        for (unsigned i = 33; i <= 126; ++i) direct[i] = true;
        for (unsigned i = 161; i <= 172; ++i) direct[i] = true;
        for (unsigned i = 174; i <= 255; ++i) direct[i] = true;
        std::uint32_t extra = 256;
        for (unsigned i = 0; i < 256; ++i) result->impl_->byte_encode[i] = utf8(direct[i] ? i : extra++);
        return result;
    } catch (const std::exception &error) { return std::unexpected(error.what()); }
}

std::expected<std::vector<int>, std::string> llm_tokenizer::encode(std::string_view text) const {
    if (!impl_) return std::unexpected("invalid tokenizer");
    if (!valid_utf8(text)) return std::unexpected("prompt is not valid UTF-8");
    const std::vector<std::string_view> words = pretokenize(text);
    std::vector<int> result{impl_->bos};
    for (const std::string_view word : words) {
        std::vector<std::string> symbols;
        symbols.reserve(word.size());
        for (const unsigned char byte : word) symbols.push_back(impl_->byte_encode[byte]);
        while (symbols.size() > 1) {
            int best_rank = std::numeric_limits<int>::max(); size_t best = symbols.size();
            for (size_t i = 0; i + 1 < symbols.size(); ++i) {
                const auto found = impl_->merge_ranks.find(symbols[i] + separator + symbols[i + 1]);
                if (found != impl_->merge_ranks.end() && found->second < best_rank) { best_rank = found->second; best = i; }
            }
            if (best == symbols.size()) break;
            symbols[best] += symbols[best + 1]; symbols.erase(symbols.begin() + static_cast<std::ptrdiff_t>(best + 1));
        }
        for (const auto &symbol : symbols) {
            const auto found = impl_->token_ids.find(symbol);
            if (found == impl_->token_ids.end()) return std::unexpected("BPE symbol is absent from vocabulary");
            result.push_back(found->second);
        }
    }
    return result;
}

} // namespace kimodo::detail
