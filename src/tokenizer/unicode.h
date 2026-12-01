// src/tokenizer/unicode.h — the Unicode rules the tokenizer depends on
#pragma once
#include <string>
#include <string_view>

namespace fish::unicode {

// Bytes that are not valid UTF-8 become U+FFFD.
std::u32string decode_utf8(std::string_view text);
std::string encode_utf8(std::u32string_view text);

bool is_letter(char32_t cp);      // general category L
bool is_number(char32_t cp);      // general category N
bool is_white_space(char32_t cp); // White_Space property

// Normalization Form C.
std::u32string nfc(std::u32string_view text);

}  // namespace fish::unicode
