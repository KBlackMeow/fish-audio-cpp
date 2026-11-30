// src/engine/stream_schedule.h — chunk schedule of the streaming audio decoder
#pragma once
#include <algorithm>
#include <optional>

namespace fish {

// One DAC decode: frames [window_start, window_end) are decoded, and the last
// `emit_frames` of them, the ones not sent yet, go to the client. The decoder is
// causal, so no frames after them are needed.
struct StreamWindow {
    int emit_frames;
    int window_start;
    int window_end;
};

constexpr int kStreamEmitFrames = 24;
// History decoded again in front of each chunk. The DAC's transformer looks far
// back, so a short history renders chunk joints differently from a one-shot
// decode: audible as pops with 8 frames, much better with 128.
constexpr int kStreamLeftContextFrames = 128;
// Smaller first chunks, so that playback can start sooner. Sizes grow slowly
// enough that each chunk is ready before the audio sent so far has played out.
constexpr int kStreamFastStartEmitFrames[] = {8, 10, 16};

// Next window to decode, or nothing while more frames are needed.
// `chunks_emitted` counts earlier windows of this sequence; `flush` means that
// no further frames will arrive.
inline std::optional<StreamWindow> next_stream_window(
    int emitted_frames, int total_frames, int chunks_emitted, bool fast_start, bool flush,
    int left_context_frames = kStreamLeftContextFrames) {
    const int remaining = total_frames - emitted_frames;
    if (remaining <= 0) return std::nullopt;

    constexpr int kFastChunks =
        static_cast<int>(sizeof(kStreamFastStartEmitFrames) / sizeof(int));
    const int chunk = fast_start && chunks_emitted < kFastChunks
        ? kStreamFastStartEmitFrames[chunks_emitted]
        : kStreamEmitFrames;
    if (!flush && remaining < chunk) return std::nullopt;

    const int emit = std::min(chunk, remaining);
    return StreamWindow{
        emit,
        std::max(0, emitted_frames - left_context_frames),
        emitted_frames + emit};
}

}  // namespace fish
