// src/utils/device_memory.h — give cached GPU memory back when it runs short
#pragma once
#include <cuda_runtime.h>
#include <functional>
#include <map>
#include <mutex>
#include <utility>

namespace fish {

namespace detail {
struct MemoryReclaimers {
    std::mutex mutex;
    std::map<const void*, std::function<bool()>> by_owner;
};
inline MemoryReclaimers& memory_reclaimers() {
    static MemoryReclaimers instance;
    return instance;
}
}  // namespace detail

// A cache registers how to release its device memory; the function returns
// whether it freed anything. It runs on the thread whose allocation failed and
// must not allocate. Registering again under the same owner replaces it.
inline void add_memory_reclaimer(const void* owner, std::function<bool()> reclaim) {
    auto& all = detail::memory_reclaimers();
    std::lock_guard<std::mutex> lock(all.mutex);
    all.by_owner[owner] = std::move(reclaim);
}

inline void remove_memory_reclaimer(const void* owner) {
    auto& all = detail::memory_reclaimers();
    std::lock_guard<std::mutex> lock(all.mutex);
    all.by_owner.erase(owner);
}

// Asks every cache to release its memory. True if any of them freed something.
inline bool reclaim_device_memory() {
    auto& all = detail::memory_reclaimers();
    std::lock_guard<std::mutex> lock(all.mutex);
    bool freed = false;
    for (const auto& entry : all.by_owner) freed = entry.second() || freed;
    return freed;
}

// Runs `allocate`, which returns a cudaError_t. After an out-of-memory error it
// releases cached memory and runs it once more.
template <typename Allocate>
cudaError_t allocate_reclaiming(Allocate&& allocate) {
    const cudaError_t err = allocate();
    if (err != cudaErrorMemoryAllocation || !reclaim_device_memory()) return err;
    cudaGetLastError();  // the failure has been dealt with
    return allocate();
}

// cudaMalloc that makes room by emptying caches if it has to.
template <typename T>
cudaError_t device_malloc(T** ptr, size_t bytes) {
    return allocate_reclaiming(
        [&] { return cudaMalloc(reinterpret_cast<void**>(ptr), bytes); });
}

}  // namespace fish
