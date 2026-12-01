// src/utils/lru_cache.h — size-bounded least-recently-used cache
#pragma once
#include <cstddef>
#include <list>
#include <unordered_map>
#include <utility>

namespace fish {

// Entries carry a cost (1 for a count limit, bytes for a memory limit); the
// least recently used ones are evicted to keep the total within the budget.
// Not thread safe.
template <typename Key, typename Value>
class LruCache {
public:
    explicit LruCache(std::size_t budget) : budget_(budget) {}

    // nullptr on a miss. The pointer is valid until the next put().
    Value* get(const Key& key) {
        const auto it = index_.find(key);
        if (it == index_.end()) return nullptr;
        entries_.splice(entries_.begin(), entries_, it->second);
        return &it->second->value;
    }

    // Inserts or replaces. An entry costing more than the budget is not stored.
    void put(const Key& key, Value value, std::size_t cost = 1) {
        erase(key);
        if (cost > budget_) return;
        while (total_ + cost > budget_) erase(entries_.back().key);
        entries_.push_front(Entry{key, std::move(value), cost});
        index_[key] = entries_.begin();
        total_ += cost;
    }

    // Drops every entry; false if there was none.
    bool clear() {
        const bool had_entries = !entries_.empty();
        index_.clear();
        entries_.clear();
        total_ = 0;
        return had_entries;
    }

    std::size_t size() const { return entries_.size(); }
    std::size_t total_cost() const { return total_; }
    std::size_t budget() const { return budget_; }

private:
    struct Entry {
        Key key;
        Value value;
        std::size_t cost;
    };

    void erase(const Key& key) {
        const auto it = index_.find(key);
        if (it == index_.end()) return;
        const auto entry = it->second;
        index_.erase(it);  // before the entry: `key` may live inside it
        total_ -= entry->cost;
        entries_.erase(entry);
    }

    std::size_t budget_;
    std::size_t total_ = 0;
    std::list<Entry> entries_;  // most recently used first
    std::unordered_map<Key, typename std::list<Entry>::iterator> index_;
};

}  // namespace fish
