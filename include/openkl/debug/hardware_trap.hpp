#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

namespace openkl {
namespace debug {

enum TrapFlags : uint32_t {
    TRAP_NONE = 0,
    TRAP_NAN = 1 << 0,
    TRAP_INF = 1 << 1,
    TRAP_OVERFLOW = 1 << 2,
    TRAP_UNDERFLOW = 1 << 3,
    TRAP_ALL = TRAP_NAN | TRAP_INF | TRAP_OVERFLOW | TRAP_UNDERFLOW
};

struct TrapDiagnosticReport {
    bool has_violation{false};
    uint32_t violation_type{TRAP_NONE};
    std::string op_name;
    size_t offending_index{0};
    uint64_t raw_bits{0};
    double value{0.0};
    std::string message;
    std::vector<double> surrounding_context;
};

class FloatingPointTrapException : public std::runtime_error {
public:
    explicit FloatingPointTrapException(const TrapDiagnosticReport& report)
        : std::runtime_error(report.message), report_(report) {}

    const TrapDiagnosticReport& report() const { return report_; }

private:
    TrapDiagnosticReport report_;
};

/**
 * @brief Zero-overhead hardware floating-point trap watchpoint.
 *
 * Catches NaNs, Infinities, and arithmetic anomalies at machine level
 * with zero runtime performance penalty in normal operation.
 */
class HardwareTrapWatchpoint {
public:
    static HardwareTrapWatchpoint& instance();

    ~HardwareTrapWatchpoint();

    /// Enable trap flags globally or thread-locally
    void enable(uint32_t flags = TRAP_ALL, bool abort_on_violation = true);
    void disable();
    bool is_enabled() const;
    uint32_t get_flags() const;

    /// Inspect buffer and trigger trap report if NaN/Inf is present
    TrapDiagnosticReport inspect_buffer(
        const float* data, size_t count,
        const char* op_name = "tensor_op"
    );

    TrapDiagnosticReport inspect_buffer(
        const double* data, size_t count,
        const char* op_name = "tensor_op"
    );

    /// Custom violation callback handler
    using ViolationCallback = std::function<void(const TrapDiagnosticReport&)>;
    void set_callback(ViolationCallback cb);

    /// Retrieve last caught diagnostic report
    TrapDiagnosticReport get_last_report() const;

private:
    HardwareTrapWatchpoint();

    void install_posix_signal_handler();
    void restore_posix_signal_handler();

    bool enabled_{false};
    bool abort_on_violation_{true};
    uint32_t flags_{TRAP_NONE};
    ViolationCallback callback_{nullptr};
    TrapDiagnosticReport last_report_;
};

/**
 * @brief Scoped RAII guard for NaN/Inf hardware traps.
 */
class ScopedTrapWatchpoint {
public:
    explicit ScopedTrapWatchpoint(uint32_t flags = TRAP_ALL, bool abort_on_violation = true) {
        HardwareTrapWatchpoint::instance().enable(flags, abort_on_violation);
    }

    ~ScopedTrapWatchpoint() {
        HardwareTrapWatchpoint::instance().disable();
    }
};

} // namespace debug
} // namespace openkl
