// src/tokenizer/unicode.cc
#include "tokenizer/unicode.h"
#include <algorithm>
#include <cstdint>
#include <iterator>
#include <utility>
#include <vector>

namespace fish::unicode {
namespace {

struct CodeRange { char32_t first, last; };
struct CombiningRange { char32_t first, last; std::uint8_t value; };
struct Decomposition { char32_t cp; std::uint16_t offset, length; };
struct Composition { char32_t first, second, composite; };

#include "tokenizer/unicode_tables.inc"

// Hangul syllables are composed arithmetically (Unicode chapter 3.12).
constexpr char32_t kSBase = 0xAC00, kLBase = 0x1100, kVBase = 0x1161, kTBase = 0x11A7;
constexpr char32_t kLCount = 19, kVCount = 21, kTCount = 28;
constexpr char32_t kNCount = kVCount * kTCount, kSCount = kLCount * kNCount;

// The range holding cp, or null.
template <typename Range, std::size_t N>
const Range* find_range(const Range (&table)[N], char32_t cp) {
    const Range* it = std::upper_bound(
        std::begin(table), std::end(table), cp,
        [](char32_t value, const Range& range) { return value < range.first; });
    if (it == std::begin(table)) return nullptr;
    --it;
    return cp <= it->last ? it : nullptr;
}

int combining_class(char32_t cp) {
    const CombiningRange* range = find_range(kCombiningRanges, cp);
    return range ? range->value : 0;
}

void decompose(char32_t cp, std::u32string& out) {
    if (cp >= kSBase && cp < kSBase + kSCount) {
        const char32_t s = cp - kSBase;
        out.push_back(kLBase + s / kNCount);
        out.push_back(kVBase + s % kNCount / kTCount);
        if (s % kTCount) out.push_back(kTBase + s % kTCount);
        return;
    }
    const Decomposition* it = std::lower_bound(
        std::begin(kDecompositions), std::end(kDecompositions), cp,
        [](const Decomposition& d, char32_t value) { return d.cp < value; });
    if (it != std::end(kDecompositions) && it->cp == cp)
        out.append(kDecompositionData + it->offset, it->length);
    else
        out.push_back(cp);
}

// The primary composite of the pair, or 0.
char32_t compose(char32_t first, char32_t second) {
    if (first >= kLBase && first < kLBase + kLCount &&
        second >= kVBase && second < kVBase + kVCount)
        return kSBase + ((first - kLBase) * kVCount + (second - kVBase)) * kTCount;
    if (first >= kSBase && first < kSBase + kSCount && (first - kSBase) % kTCount == 0 &&
        second > kTBase && second < kTBase + kTCount)
        return first + (second - kTBase);
    const Composition key{first, second, 0};
    const auto less = [](const Composition& a, const Composition& b) {
        return a.first != b.first ? a.first < b.first : a.second < b.second;
    };
    const Composition* it = std::lower_bound(
        std::begin(kCompositions), std::end(kCompositions), key, less);
    return it != std::end(kCompositions) && it->first == first && it->second == second
        ? it->composite : 0;
}

}  // namespace

std::u32string decode_utf8(std::string_view text) {
    std::u32string out;
    out.reserve(text.size());
    for (std::size_t i = 0; i < text.size();) {
        const auto lead = static_cast<unsigned char>(text[i]);
        const int length = lead < 0x80 ? 1 : (lead >> 5) == 0x6 ? 2
                           : (lead >> 4) == 0xE ? 3 : (lead >> 3) == 0x1E ? 4 : 0;
        char32_t cp = length > 1 ? lead & (0xFF >> (length + 1)) : lead;
        bool valid = length > 0 && i + length <= text.size();
        for (int k = 1; valid && k < length; ++k) {
            const auto c = static_cast<unsigned char>(text[i + k]);
            valid = (c & 0xC0) == 0x80;
            cp = (cp << 6) | (c & 0x3F);
        }
        // Overlong forms, surrogates and values past Unicode are invalid too.
        constexpr char32_t kSmallest[] = {0, 0, 0x80, 0x800, 0x10000};
        valid = valid && cp >= kSmallest[length] && cp <= 0x10FFFF &&
                !(cp >= 0xD800 && cp <= 0xDFFF);
        out.push_back(valid ? cp : 0xFFFD);
        i += valid ? length : 1;
    }
    return out;
}

std::string encode_utf8(std::u32string_view text) {
    std::string out;
    out.reserve(text.size());
    for (const char32_t cp : text) {
        if (cp <= 0x7F) {
            out.push_back(static_cast<char>(cp));
            continue;
        }
        const int length = cp <= 0x7FF ? 2 : cp <= 0xFFFF ? 3 : 4;
        out.push_back(static_cast<char>((0xF00 >> length) | (cp >> (6 * (length - 1)))));
        for (int k = length - 2; k >= 0; --k)
            out.push_back(static_cast<char>(0x80 | ((cp >> (6 * k)) & 0x3F)));
    }
    return out;
}

bool is_letter(char32_t cp) { return find_range(kLetterRanges, cp) != nullptr; }

bool is_number(char32_t cp) { return find_range(kNumberRanges, cp) != nullptr; }

bool is_white_space(char32_t cp) {
    return (cp >= 0x09 && cp <= 0x0D) || cp == 0x20 || cp == 0x85 || cp == 0xA0 ||
           cp == 0x1680 || (cp >= 0x2000 && cp <= 0x200A) || cp == 0x2028 ||
           cp == 0x2029 || cp == 0x202F || cp == 0x205F || cp == 0x3000;
}

std::u32string nfc(std::u32string_view text) {
    // Everything below the combining diacritics is already in NFC.
    if (std::all_of(text.begin(), text.end(), [](char32_t cp) { return cp < 0x300; }))
        return std::u32string(text);

    std::u32string decomposed;
    decomposed.reserve(text.size());
    for (const char32_t cp : text) decompose(cp, decomposed);

    // Canonical ordering: sort each run of combining marks by class.
    std::vector<std::pair<int, char32_t>> marks;
    std::u32string ordered;
    ordered.reserve(decomposed.size());
    auto flush = [&] {
        std::stable_sort(marks.begin(), marks.end(),
                         [](const auto& a, const auto& b) { return a.first < b.first; });
        for (const auto& mark : marks) ordered.push_back(mark.second);
        marks.clear();
    };
    for (const char32_t cp : decomposed) {
        const int cc = combining_class(cp);
        if (cc) {
            marks.emplace_back(cc, cp);
        } else {
            flush();
            ordered.push_back(cp);
        }
    }
    flush();

    // Canonical composition with the latest starter.
    std::u32string out;
    out.reserve(ordered.size());
    std::size_t starter = std::u32string::npos;
    int last_class = 0;
    for (const char32_t cp : ordered) {
        const int cc = combining_class(cp);
        if (starter != std::u32string::npos) {
            // Blocked by a character in between of class 0 or at least cc.
            const bool adjacent = out.size() == starter + 1;
            if (adjacent || (last_class != 0 && last_class < cc)) {
                if (const char32_t composite = compose(out[starter], cp)) {
                    out[starter] = composite;
                    continue;
                }
            }
        }
        if (cc == 0) starter = out.size();
        last_class = cc;
        out.push_back(cp);
    }
    return out;
}

}  // namespace fish::unicode
