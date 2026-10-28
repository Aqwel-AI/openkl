#pragma once

#include <algorithm>
#include <functional>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <vector>

namespace openkl {

struct MemoryPoolStats {
    size_t allocations = 0, hits = 0, cached_bytes = 0, active_bytes = 0;
    size_t peak_active_bytes = 0;
};

// Leases keep the pool state alive. Return a lease only after native work has
// completed; keeping a raw pointer alone does not extend its lifetime.
class MemoryPool {
    struct Entry { void* pointer; size_t bytes; };
    struct State {
        std::function<void*(size_t)> allocate;
        std::function<void(void*)> release;
        std::mutex mutex;
        std::vector<Entry> cache;
        size_t limit;
        MemoryPoolStats stats;
        State(std::function<void*(size_t)> a, std::function<void(void*)> r, size_t l)
            : allocate(std::move(a)), release(std::move(r)), limit(l) {}
        ~State() { for (const auto& e : cache) release(e.pointer); }
        void put(void* pointer, size_t bytes) noexcept {
            bool retained = false;
            {
                std::lock_guard<std::mutex> lock(mutex);
                stats.active_bytes -= bytes;
                if (bytes <= limit && stats.cached_bytes <= limit - bytes) {
                    try {
                        cache.push_back({pointer, bytes});
                        stats.cached_bytes += bytes;
                        retained = true;
                    } catch (...) { /* Free rather than throw from a deleter. */ }
                }
            }
            if (!retained) release(pointer);
        }
    };
    std::shared_ptr<State> state_;
public:
    MemoryPool(std::function<void*(size_t)> allocate,
               std::function<void(void*)> release, size_t limit = 64 * 1024 * 1024)
        : state_(std::make_shared<State>(std::move(allocate), std::move(release), limit)) {}
    std::shared_ptr<void> acquire(size_t bytes) {
        if (!bytes) return {};
        auto state = state_;
        void* pointer = nullptr;
        {
            std::lock_guard<std::mutex> lock(state->mutex);
            // Exact sizes avoid exposing a capacity as a different native buffer length.
            for (auto i = state->cache.begin(); i != state->cache.end(); ++i) {
                if (i->bytes == bytes) {
                    pointer = i->pointer;
                    state->cache.erase(i);
                    state->stats.cached_bytes -= bytes;
                    ++state->stats.hits;
                    break;
                }
            }
        }
        if (!pointer) {
            pointer = state->allocate(bytes);
            if (!pointer) throw std::bad_alloc();
            std::lock_guard<std::mutex> lock(state->mutex);
            ++state->stats.allocations;
        }
        {
            std::lock_guard<std::mutex> lock(state->mutex);
            state->stats.active_bytes += bytes;
            state->stats.peak_active_bytes = std::max(state->stats.peak_active_bytes, state->stats.active_bytes);
        }
        return std::shared_ptr<void>(pointer, [state, bytes](void* p) { state->put(p, bytes); });
    }
    MemoryPoolStats stats() const {
        std::lock_guard<std::mutex> lock(state_->mutex);
        return state_->stats;
    }
    void trim() { set_limit_impl(0, false); }
    void set_limit(size_t bytes) { set_limit_impl(bytes, true); }
private:
    void set_limit_impl(size_t bytes, bool update) {
        std::vector<Entry> discarded;
        {
            std::lock_guard<std::mutex> lock(state_->mutex);
            discarded.reserve(state_->cache.size());
            if (update) state_->limit = bytes;
            while (state_->stats.cached_bytes > bytes && !state_->cache.empty()) {
                discarded.push_back(state_->cache.back());
                state_->stats.cached_bytes -= state_->cache.back().bytes;
                state_->cache.pop_back();
            }
        }
        for (const auto& e : discarded) state_->release(e.pointer);
    }
};
} // namespace openkl
