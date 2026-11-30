// src/server/inference_gate.h — bounded admission to the single inference engine
#pragma once
#include <chrono>
#include <condition_variable>
#include <memory>
#include <mutex>

namespace fish {

// One request runs on the GPU at a time. At most max_pending requests may be
// admitted (running, queued, or still sending their response); anything beyond
// that is rejected immediately so HTTP worker threads stay available for health
// checks and error responses.
class InferenceGate {
public:
    class Ticket {
    public:
        ~Ticket() {
            release_engine();
            std::lock_guard<std::mutex> lock(gate_->mutex_);
            --gate_->pending_;
        }
        Ticket(const Ticket&) = delete;
        Ticket& operator=(const Ticket&) = delete;

        // Hand the GPU to the next request while this one finishes sending.
        // Safe to call from any thread, and more than once.
        void release_engine() {
            {
                std::lock_guard<std::mutex> lock(gate_->mutex_);
                if (!owns_engine_) return;
                owns_engine_ = false;
                gate_->busy_ = false;
            }
            gate_->cv_.notify_one();
        }

    private:
        friend class InferenceGate;
        explicit Ticket(InferenceGate* gate) : gate_(gate) {}
        InferenceGate* gate_;
        bool owns_engine_ = false;
    };

    InferenceGate(int max_pending, std::chrono::milliseconds wait_timeout)
        : max_pending_(max_pending), wait_timeout_(wait_timeout) {}

    // Returns a ticket that owns the engine, or nullptr when the queue is full
    // or the wait timed out. The gate must outlive all tickets.
    std::shared_ptr<Ticket> acquire() {
        std::unique_lock<std::mutex> lock(mutex_);
        if (pending_ >= max_pending_) return nullptr;
        std::shared_ptr<Ticket> ticket(new Ticket(this));
        ++pending_;
        if (!cv_.wait_for(lock, wait_timeout_, [this] { return !busy_; })) {
            lock.unlock();  // the ticket destructor locks again
            return nullptr;
        }
        busy_ = true;
        ticket->owns_engine_ = true;
        return ticket;
    }

    int pending() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return pending_;
    }

private:
    const int max_pending_;
    const std::chrono::milliseconds wait_timeout_;
    mutable std::mutex mutex_;
    std::condition_variable cv_;
    int pending_ = 0;
    bool busy_ = false;
};

}  // namespace fish
