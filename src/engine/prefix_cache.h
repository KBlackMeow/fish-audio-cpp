// src/engine/prefix_cache.h — KV cache entries of reference prompt prefixes
#pragma once
#include "utils/device_buffer.h"
#include "utils/lru_cache.h"
#include <cuda_fp16.h>
#include <spdlog/spdlog.h>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <string>
#include <utility>
#include <vector>

namespace fish {

// Keeps the paged K/V blocks of prompt prefixes so that later requests with the
// same prefix skip computing them. Attention is causal, so a prefix's K/V do not
// depend on what follows it. The key must identify every token of the prefix.
class PrefixKvCache {
public:
    // block_elems: halves per physical block in each of the K and V caches.
    PrefixKvCache(std::size_t budget_bytes, std::size_t block_elems)
        : block_elems_(block_elems), entries_(budget_bytes) {}

    bool enabled() const { return entries_.budget() > 0; }

    // Frees every cached prefix; false if there was none. Safe while copies
    // from an entry are still queued, as cudaFree waits for them.
    bool clear() { return entries_.clear(); }

    // Copies a cached prefix into the request's physical blocks
    // block_ids[0 .. n_blocks). False when the prefix is not cached.
    bool restore(const std::string& key, __half* k_cache, __half* v_cache,
                 const std::vector<int32_t>& block_ids, int n_blocks, cudaStream_t stream) {
        const Entry* entry = entries_.get(key);
        if (!entry) return false;
        const std::size_t bytes = block_elems_ * sizeof(__half);
        for (int i = 0; i < n_blocks; ++i) {
            const std::size_t at = static_cast<std::size_t>(block_ids[i]) * block_elems_;
            const std::size_t from = static_cast<std::size_t>(i) * block_elems_;
            CUDA_CHECK(cudaMemcpyAsync(k_cache + at, entry->k.get() + from, bytes,
                                       cudaMemcpyDeviceToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(v_cache + at, entry->v.get() + from, bytes,
                                       cudaMemcpyDeviceToDevice, stream));
        }
        return true;
    }

    // Saves the request's first n_blocks blocks. Running out of memory only
    // means the prefix is computed again next time.
    void store(const std::string& key, const __half* k_cache, const __half* v_cache,
               const std::vector<int32_t>& block_ids, int n_blocks, cudaStream_t stream) {
        const std::size_t elems = static_cast<std::size_t>(n_blocks) * block_elems_;
        const std::size_t cost = 2 * elems * sizeof(__half);
        if (cost > entries_.budget()) return;
        try {
            Entry entry{DeviceBuffer<__half>(elems), DeviceBuffer<__half>(elems)};
            const std::size_t bytes = block_elems_ * sizeof(__half);
            for (int i = 0; i < n_blocks; ++i) {
                const std::size_t at = static_cast<std::size_t>(block_ids[i]) * block_elems_;
                const std::size_t to = static_cast<std::size_t>(i) * block_elems_;
                CUDA_CHECK(cudaMemcpyAsync(entry.k.get() + to, k_cache + at, bytes,
                                           cudaMemcpyDeviceToDevice, stream));
                CUDA_CHECK(cudaMemcpyAsync(entry.v.get() + to, v_cache + at, bytes,
                                           cudaMemcpyDeviceToDevice, stream));
            }
            entries_.put(key, std::move(entry), cost);
        } catch (const std::exception& e) {
            cudaGetLastError();  // clear the recoverable allocation error
            spdlog::warn("Reference prefix not cached: {}", e.what());
        }
    }

private:
    struct Entry {
        DeviceBuffer<__half> k;
        DeviceBuffer<__half> v;
    };

    std::size_t block_elems_;
    LruCache<std::string, Entry> entries_;
};

}  // namespace fish
