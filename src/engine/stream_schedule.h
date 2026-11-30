// src/engine/stream_schedule.h — chunk schedule of the streaming audio decoder
#pragma once
#include <algorithm>
#include <optional>

namespace fish {

constexpr int kStreamEmitFrames = 24;
// Smaller first chunks, so that playback can start sooner. Sizes grow slowly
// enough that each chunk is ready before the audio sent so far has played out.
constexpr int kStreamFastStartEmitFrames[] = {8, 10, 16};

// Frames to decode and send next, or nothing while more frames are needed. The
// decoder is causal and keeps its own history, so a chunk holds only new frames.
// `chunks_emitted` counts earlier chunks of this sequence; `flush` means that no
// further frames will arrive.
inline std::optional<int> next_stream_chunk(
    int emitted_frames, int total_frames, int chunks_emitted, bool fast_start, bool flush) {
    const int remaining = total_frames - emitted_frames;
    if (remaining <= 0) return std::nullopt;

    constexpr int kFastChunks =
        static_cast<int>(sizeof(kStreamFastStartEmitFrames) / sizeof(int));
    const int chunk = fast_start && chunks_emitted < kFastChunks
        ? kStreamFastStartEmitFrames[chunks_emitted]
        : kStreamEmitFrames;
    if (!flush && remaining < chunk) return std::nullopt;
    return std::min(chunk, remaining);
}

}  // namespace fish
