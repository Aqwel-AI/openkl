#pragma once

#include <algorithm>
#include <atomic>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

namespace openkl {

struct BudgetExceeded : std::runtime_error {
    using std::runtime_error::runtime_error;
};

// A scope follows the calling thread. Reservations follow buffer ownership,
// including when the final reference is dropped on another thread.
class AllocationBudget : public std::enable_shared_from_this<AllocationBudget> {
    using Stack = std::vector<std::shared_ptr<AllocationBudget>>;
    static Stack& stack() {
        static thread_local Stack budgets;
        return budgets;
    }
    std::atomic<bool> entered_{false};

public:
    const size_t limit;
    std::atomic<size_t> live{0}, peak{0}, rejected{0};

    explicit AllocationBudget(size_t bytes) : limit(bytes) {
        if (!limit) throw std::invalid_argument("Budget must be positive");
    }

    static bool active() { return !stack().empty(); }

    void enter() {
        if (entered_.exchange(true)) throw std::logic_error("Budget already active");
        try { stack().push_back(shared_from_this()); }
        catch (...) { entered_ = false; throw; }
    }

    void leave() {
        if (!active() || stack().back().get() != this)
            throw std::logic_error("Exit budgets in reverse order on the entering thread");
        stack().pop_back();
        entered_ = false;
    }

    class Reservation {
        Stack budgets_;
        size_t bytes_;
    public:
        explicit Reservation(size_t bytes) : budgets_(stack()), bytes_(bytes) {
            // Only this thread can increase live while the scope is entered.
            // Validate every enclosing limit before charging any of them.
            for (const auto& budget : budgets_) {
                const size_t used = budget->live.load();
                if (bytes > budget->limit - used) {
                    ++budget->rejected;
                    throw BudgetExceeded("OpenKL allocation budget exceeded: requested " +
                        std::to_string(bytes) + " bytes, live " + std::to_string(used) +
                        " bytes, limit " + std::to_string(budget->limit) + " bytes");
                }
            }
            for (const auto& budget : budgets_) {
                const size_t used = budget->live.fetch_add(bytes) + bytes;
                budget->peak = std::max(budget->peak.load(), used);
            }
        }
        Reservation(const Reservation&) = delete;
        Reservation& operator=(const Reservation&) = delete;
        ~Reservation() {
            for (const auto& budget : budgets_) budget->live.fetch_sub(bytes_);
        }
    };
};

} // namespace openkl
