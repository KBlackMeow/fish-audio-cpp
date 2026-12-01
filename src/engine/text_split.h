// src/engine/text_split.h — split long input text into generation chunks
#pragma once
#include <string>
#include <vector>

namespace fish {

// chunk_length is measured in Unicode code points; <= 0 disables splitting.
// Sentence boundaries are preferred and only sentences longer than the target
// are cut, between words or clauses where possible. Text with <|speaker:N|>
// tags is split at every tag instead.
std::vector<std::string> split_text_chunks(const std::string& text, int chunk_length);

}  // namespace fish
