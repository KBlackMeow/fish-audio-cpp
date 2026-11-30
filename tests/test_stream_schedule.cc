// Chunk schedule of the streaming audio decoder.
#include "engine/stream_schedule.h"
#include <gtest/gtest.h>
#include <vector>

namespace fish {
namespace {

// Frames arrive one at a time; returns the size of every chunk, flush included.
std::vector<int> run_schedule(int total, bool fast_start) {
    std::vector<int> chunks;
    int emitted = 0;
    auto drain = [&](int available, bool flush) {
        while (emitted < available) {
            const auto frames = next_stream_chunk(
                emitted, available, static_cast<int>(chunks.size()), fast_start, flush);
            if (!frames) return;
            chunks.push_back(*frames);
            emitted += *frames;
        }
    };
    for (int available = 1; available <= total; ++available) drain(available, false);
    drain(total, true);
    return chunks;
}

TEST(StreamScheduleTest, FastStartSendsFirstAudioAfter8Frames) {
    EXPECT_FALSE(next_stream_chunk(0, 7, 0, true, false).has_value());
    EXPECT_EQ(next_stream_chunk(0, 8, 0, true, false), 8);
}

TEST(StreamScheduleTest, FastStartGrowsToTheNormalChunkSize) {
    const auto chunks = run_schedule(200, true);
    ASSERT_GE(chunks.size(), 5u);
    EXPECT_EQ(std::vector<int>(chunks.begin(), chunks.begin() + 5),
              (std::vector<int>{8, 10, 16, 24, 24}));
}

TEST(StreamScheduleTest, NormalStartWaitsFor24Frames) {
    EXPECT_FALSE(next_stream_chunk(0, 23, 0, false, false).has_value());
    EXPECT_EQ(next_stream_chunk(0, 24, 0, false, false), 24);
}

TEST(StreamScheduleTest, EveryFrameIsSentExactlyOnce) {
    for (bool fast_start : {false, true}) {
        for (int total = 1; total <= 150; ++total) {
            int emitted = 0;
            for (const int frames : run_schedule(total, fast_start)) {
                EXPECT_GT(frames, 0);
                emitted += frames;
            }
            EXPECT_EQ(emitted, total) << "fast_start=" << fast_start;
        }
    }
}

// A player starts with the first chunk. Generating a frame costs `frame_ms`, and
// decoding a chunk blocks generation (about 25 ms + 0.67 ms per decoded frame on
// an RTX 4090; the cached attention window adds up to 127 frames to the
// transformer, counted here as if the whole decoder ran on them). Returns how
// long playback stalls in total.
double playback_stall_ms(bool fast_start, double frame_ms) {
    constexpr double kAudioMsPerFrame = 2048.0 / 44.1;
    double now = 0.0, buffered_until = 0.0, stall = 0.0;
    int emitted = 0, chunks = 0;
    for (int available = 1; available <= 600; ++available) {
        now += frame_ms;
        while (const auto frames = next_stream_chunk(emitted, available, chunks, fast_start, false)) {
            now += 25.0 + 0.67 * *frames;
            const double duration = *frames * kAudioMsPerFrame;
            if (chunks == 0) {
                buffered_until = now + duration;
            } else {
                if (now > buffered_until) {
                    stall += now - buffered_until;
                    buffered_until = now;
                }
                buffered_until += duration;
            }
            emitted += *frames;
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
