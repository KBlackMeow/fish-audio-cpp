// src/engine/text_split.cc
#include "engine/text_split.h"
#include <algorithm>
#include <cctype>
#include <string_view>

namespace fish {
namespace {

std::string trim_ascii(std::string_view text) {
    std::size_t start = 0;
    std::size_t end = text.size();
    while (start < end && std::isspace(static_cast<unsigned char>(text[start]))) ++start;
    while (end > start && std::isspace(static_cast<unsigned char>(text[end - 1]))) --end;
    return std::string(text.substr(start, end - start));
}

bool starts_with_speaker_tag(std::string_view text, std::size_t pos) {
    return pos + 10 <= text.size() && text.substr(pos, 10) == "<|speaker:";
}

bool is_utf8_punctuation_at(std::string_view text, std::size_t pos, std::size_t* punct_len) {
    // Byte escapes avoid source-codepage damage on Windows builds.
    static const char* kPuncts[] = {
        "\xE3\x80\x82", "\xEF\xBC\x81", "\xEF\xBC\x9F"
    };
    for (const char* punct : kPuncts) {
        const std::size_t len = std::char_traits<char>::length(punct);
        if (pos + len <= text.size() && text.substr(pos, len) == punct) {
            *punct_len = len;
            return true;
        }
    }
    return false;
}

// Bytes to take from a sentence that has to be cut within `limit` bytes: up to
// the last space or full-width clause mark, else exactly `limit`.
std::size_t cut_point(std::string_view text, std::size_t limit) {
    if (limit >= text.size() || text[limit] == ' ') return limit;
    // Ideographic space, ideographic comma, full-width , ; :
    static const char* kBreaks[] = {
        " ", "\t", "\xE3\x80\x80", "\xE3\x80\x81",
        "\xEF\xBC\x8C", "\xEF\xBC\x9B", "\xEF\xBC\x9A"
    };
    std::size_t best = 0;
    for (const char* mark : kBreaks) {
        const std::size_t at = text.substr(0, limit).rfind(mark);
        if (at != std::string_view::npos)
            best = std::max(best, at + std::char_traits<char>::length(mark));
    }
    return best ? best : limit;
}

std::vector<std::string> split_text_units(const std::string& text) {
    std::vector<std::string> units;
    const std::string_view view(text);
    bool has_speaker = text.find("<|speaker:") != std::string::npos;

    if (has_speaker) {
        std::size_t pos = 0;
        while (pos < view.size()) {
            std::size_t next = view.size();
            for (std::size_t i = pos + 1; i < view.size(); ++i) {
                if (starts_with_speaker_tag(view, i)) {
                    next = i;
                    break;
                }
            }
            std::string piece = trim_ascii(view.substr(pos, next - pos));
            if (!piece.empty()) units.push_back(std::move(piece));
            pos = next;
        }
        return units;
    }

    std::size_t start = 0;
    for (std::size_t i = 0; i < text.size();) {
        const unsigned char c = static_cast<unsigned char>(text[i]);
        std::size_t punct_len = 0;
        const bool sentence_break =
            c == '\n' || c == '.' || c == '!' || c == '?' ||
            is_utf8_punctuation_at(view, i, &punct_len);
        if (!sentence_break) {
            ++i;
            continue;
        }

        const std::size_t end = i + (punct_len > 0 ? punct_len : 1);
        units.emplace_back(view.substr(start, end - start));
        start = end;
        i = end;
    }
    if (start < text.size()) {
        units.emplace_back(view.substr(start));
    }
    if (units.empty()) {
        units.push_back(text);
    }
    return units;
}

}  // namespace

std::vector<std::string> split_text_chunks(const std::string& text, int chunk_length) {
    // chunk_length is measured in Unicode code points. Prefer sentence
    // boundaries and hard-split only sentences longer than the target.
    if (chunk_length <= 0) {
        return {text};
    }

    if (text.find("<|speaker:") != std::string::npos) {
        return split_text_units(text);
    }

    auto codepoint_count = [](std::string_view value) {
        std::size_t count = 0;
        for (unsigned char c : value) {
            if ((c & 0xC0) != 0x80) ++count;
        }
        return count;
    };
    auto prefix_bytes_for_codepoints = [](std::string_view value, std::size_t wanted) {
        std::size_t pos = 0;
        std::size_t count = 0;
        while (pos < value.size() && count < wanted) {
            ++pos;
            while (pos < value.size() &&
                   (static_cast<unsigned char>(value[pos]) & 0xC0) == 0x80) {
                ++pos;
            }
            ++count;
        }
        return pos;
    };

    const std::size_t target = static_cast<std::size_t>(chunk_length);
    if (codepoint_count(text) <= target) {
        return {text};
    }

    const std::vector<std::string> units = split_text_units(text);
    std::vector<std::string> chunks;
    std::string current;
    std::size_t current_chars = 0;
    for (const std::string& unit : units) {
        std::string_view remaining(unit);
        // Counted once per unit: recounting per piece is quadratic.
        std::size_t remaining_chars = codepoint_count(remaining);
        while (!remaining.empty()) {
            const std::size_t capacity = target - current_chars;
            if (remaining_chars <= capacity) {
                current.append(remaining.data(), remaining.size());
                current_chars += remaining_chars;
                remaining = {};
                continue;
            }
            if (!current.empty()) {
                chunks.push_back(std::move(current));
                current.clear();
                current_chars = 0;
                continue;
            }
            const std::size_t limit = prefix_bytes_for_codepoints(remaining, target);
            std::size_t bytes = cut_point(remaining, limit);
            std::size_t taken = codepoint_count(remaining.substr(0, bytes));
            if (taken < target / 2) {  // not worth such a short segment
                bytes = limit;
                taken = target;  // more than target characters were left
            }
            chunks.emplace_back(remaining.substr(0, bytes));
            remaining.remove_prefix(bytes);
            remaining_chars -= taken;
        }
    }
    if (!current.empty()) chunks.push_back(std::move(current));

    std::vector<std::string> trimmed;
    for (const std::string& chunk : chunks) {
        std::string piece = trim_ascii(chunk);
        if (!piece.empty()) trimmed.push_back(std::move(piece));
    }
    return trimmed.empty() ? std::vector<std::string>{text} : trimmed;
}

}  // namespace fish
