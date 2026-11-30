// src/server/stream_relay.h — decouple inference from network writes
#pragma once
#include <atomic>
#include <condition_variable>
#include <deque>
#include <exception>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
#include <utility>

namespace fish {

// Runs `produce` on its own thread and `write` on the calling thread, so a slow
// client never stalls the producer. The queue is bounded in practice by the
// maximum audio length of one request.
//
// produce(emit, cancelled): push messages with emit(); stop early once
// cancelled() returns true (set after the first failed write).
//
// Returns false if the client stopped accepting data. Rethrows any exception
// from produce, after all earlier messages have been written.
inline bool relay_stream(
    const std::function<void(const std::function<void(std::string)>& emit,
                             const std::function<bool()>& cancelled)>& produce,
    const std::function<bool(const std::string&)>& write
) {
    std::mutex mutex;
    std::condition_variable cv;
    std::deque<std::string> queue;
    bool finished = false;
    std::atomic<bool> cancelled{false};
    std::exception_ptr error;

    std::thread producer([&] {
        try {
            produce(
                [&](std::string message) {
                    if (cancelled) return;
                    {
                        std::lock_guard<std::mutex> lock(mutex);
                        queue.push_back(std::move(message));
                    }
                    cv.notify_one();
                },
                [&] { return cancelled.load(); });
        } catch (...) {
            error = std::current_exception();
        }
        {
            std::lock_guard<std::mutex> lock(mutex);
            finished = true;
        }
        cv.notify_one();
    });

    // Join even if write() throws.
    struct Joiner {
        std::thread& thread;
        std::atomic<bool>& cancelled;
        ~Joiner() {
            if (thread.joinable()) {
                cancelled = true;
                thread.join();
            }
        }
    } joiner{producer, cancelled};

    while (true) {
        std::string message;
        {
            std::unique_lock<std::mutex> lock(mutex);
            cv.wait(lock, [&] { return finished || !queue.empty(); });
            if (queue.empty()) break;
            message = std::move(queue.front());
            queue.pop_front();
        }
        if (!cancelled && !write(message)) cancelled = true;
    }
    producer.join();
    if (error) std::rethrow_exception(error);
    return !cancelled;
}

}  // namespace fish
