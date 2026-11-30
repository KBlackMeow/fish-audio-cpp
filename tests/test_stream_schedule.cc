// Chunk schedule of the streaming audio decoder.
#include "engine/stream_schedule.h"
#include <gtest/gtest.h>
#include <algorithm>
#include <vector>

namespace fish {
namespace {

// Frames arrive one at a time; returns every window emitted, flush included.
std::vector<StreamWindow> run_schedule(int total, bool fast_start) {
    std::vector<StreamWindow> windows;
    int emitted = 0;
    auto drain = [&](int available, bool flush) {
        while (emitted < available) {
            const auto window = next_stream_window(
                emitted, available, static_cast<int>(windows.size()), fast_start, flush);
            if (!window) return;
            windows.push_back(*window);
            emitted += window->emit_frames;
        }
    };
    for (int available = 1; available <= total; ++available) drain(available, false);
    drain(total, true);
    return windows;
}

TEST(StreamScheduleTest, FastStartSendsFirstAudioAfter8Frames) {
    EXPECT_FALSE(next_stream_window(0, 7, 0, true, false).has_value());
    const auto first = next_stream_window(0, 8, 0, true, false);
    ASSERT_TRUE(first.has_value());
    EXPECT_EQ(first->emit_frames, 8);
    EXPECT_EQ(first->window_start, 0);
    EXPECT_EQ(first->window_end, 8);
}

TEST(StreamScheduleTest, FastStartGrowsToTheNormalChunkSize) {
    const auto windows = run_schedule(200, true);
    ASSERT_GE(windows.size(), 5u);
    EXPECT_EQ(windows[0].emit_frames, 8);
    EXPECT_EQ(windows[1].emit_frames, 10);
    EXPECT_EQ(windows[2].emit_frames, 16);
    EXPECT_EQ(windows[3].emit_frames, 24);
    EXPECT_EQ(windows[4].emit_frames, 24);
}

TEST(StreamScheduleTest, NormalStartWaitsFor24Frames) {
    EXPECT_FALSE(next_stream_window(0, 23, 0, false, false).has_value());
    const auto first = next_stream_window(0, 24, 0, false, false);
    ASSERT_TRUE(first.has_value());
    EXPECT_EQ(first->emit_frames, 24);
    EXPECT_EQ(first->window_end, 24);
}

TEST(StreamScheduleTest, LeftContextCanBeOverridden) {
    const auto window = next_stream_window(200, 224, 5, false, false, 32);
    ASSERT_TRUE(window.has_value());
    EXPECT_EQ(window->window_start, 168);
    EXPECT_EQ(window->window_end, 224);
}

// With only 8 frames of history the decoder rendered chunk joints differently
// from a one-shot decode, which listeners heard as pops.
TEST(StreamScheduleTest, DecoderGetsLongHistoryBeforeEachChunk) {
    const auto windows = run_schedule(600, true);
    int emitted = 0;
    for (const auto& w : windows) {
        const int history = emitted - w.window_start;
        EXPECT_EQ(history, std::min(emitted, 128)) << "emitted=" << emitted;
        emitted += w.emit_frames;
    }
    EXPECT_GT(emitted, 400);  // long enough to exercise the full history
}

TEST(StreamScheduleTest, EveryFrameIsSentOnceWithDecoderContext) {
    for (bool fast_start : {false, true}) {
        for (int total = 1; total <= 150; ++total) {
            int emitted = 0;
            for (const auto& w : run_schedule(total, fast_start)) {
                EXPECT_GT(w.emit_frames, 0);
                EXPECT_LE(w.window_start, emitted) << "total=" << total;
                EXPECT_LE(w.window_end, total);
                // The causal decoder needs nothing after the emitted frames.
                EXPECT_EQ(w.window_end, emitted + w.emit_frames) << "total=" << total;
                emitted += w.emit_frames;
            }
            EXPECT_EQ(emitted, total) << "fast_start=" << fast_start;
        }
    }
}

// A player starts with the first chunk. Generating a frame costs `frame_ms`, and
// decoding a window blocks generation (measured on an RTX 4090 for 16 to 160
// frames: at most about 25 ms + 0.67 ms per frame). Returns how long playback
// stalls in total.
double playback_stall_ms(bool fast_start, double frame_ms) {
    constexpr double kAudioMsPerFrame = 2048.0 / 44.1;
    constexpr double kHeldBackMs = 10.0;  // cross-fade tail of the latest chunk
    double now = 0.0, buffered_until = 0.0, stall = 0.0;
    int emitted = 0, chunks = 0;
    for (int available = 1; available <= 600; ++available) {
        now += frame_ms;
        while (const auto w = next_stream_window(emitted, available, chunks, fast_start, false)) {
            now += 25.0 + 0.67 * (w->window_end - w->window_start);
            const double duration = w->emit_frames * kAudioMsPerFrame;
            if (chunks == 0) {
                buffered_until = now + duration - kHeldBackMs;
            } else {
                if (now > buffered_until) {
                    stall += now - buffered_until;
                    buffered_until = now;
                }
                buffered_until += duration;
            }
            emitted += w->emit_frames;
            ++chunks;
        }
    }
    return stall;
}

TEST(StreamScheduleTest, FastStartDoesNotStallPlayback) {
    // FP16, the slowest model, needs about 23 ms per frame; 27 leaves headroom.
    for (double frame_ms : {16.0, 23.0, 27.0}) {
        EXPECT_EQ(playback_stall_ms(true, frame_ms), 0.0) << "frame_ms=" << frame_ms;
    }
}

}  // namespace
}  // namespace fish
