#include "openkl/debug/hardware_trap.hpp"

#include <cmath>
#include <csignal>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <sstream>

#if defined(__x86_64__) || defined(_M_X64)
#include <fenv.h>
#elif defined(__aarch64__) || defined(__arm64__)
#include <fenv.h>
#endif

namespace openkl {
namespace debug {

namespace {
static struct sigaction old_sigfpe_action;
static bool sigfpe_handler_installed = false;

void sigfpe_signal_handler(int /* sig */, siginfo_t* info, void* /* ucontext */) {
    TrapDiagnosticReport report;
    report.has_violation = true;
    report.violation_type = TRAP_ALL;
    report.op_name = "hardware_cpu_instruction";
    report.message = "[OpenKL Hardware Trap] Caught SIGFPE at address " +
                     std::to_string(reinterpret_cast<uintptr_t>(info->si_addr));

    HardwareTrapWatchpoint::instance().inspect_buffer(static_cast<const float*>(nullptr), 0, "SIGFPE");
}
} // namespace

HardwareTrapWatchpoint::HardwareTrapWatchpoint() = default;

HardwareTrapWatchpoint::~HardwareTrapWatchpoint() {
    disable();
}

HardwareTrapWatchpoint& HardwareTrapWatchpoint::instance() {
    static HardwareTrapWatchpoint inst;
    return inst;
}

void HardwareTrapWatchpoint::enable(uint32_t flags, bool abort_on_violation) {
    flags_ = flags;
    abort_on_violation_ = abort_on_violation;
    enabled_ = true;
    install_posix_signal_handler();

#if defined(__linux__) && defined(__GLIBC__)
    int fenv_flags = 0;
    if (flags & TRAP_NAN) fenv_flags |= FE_INVALID;
    if (flags & TRAP_INF) fenv_flags |= (FE_DIVBYZERO | FE_OVERFLOW);
    if (fenv_flags != 0) {
        feenableexcept(fenv_flags);
    }
#endif
}

void HardwareTrapWatchpoint::disable() {
    if (!enabled_) return;

#if defined(__linux__) && defined(__GLIBC__)
    fedisableexcept(FE_ALL_EXCEPT);
#endif

    restore_posix_signal_handler();
    enabled_ = false;
    flags_ = TRAP_NONE;
}

bool HardwareTrapWatchpoint::is_enabled() const {
    return enabled_;
}

uint32_t HardwareTrapWatchpoint::get_flags() const {
    return flags_;
}

void HardwareTrapWatchpoint::set_callback(ViolationCallback cb) {
    callback_ = std::move(cb);
}

TrapDiagnosticReport HardwareTrapWatchpoint::get_last_report() const {
    return last_report_;
}

void HardwareTrapWatchpoint::install_posix_signal_handler() {
    if (!sigfpe_handler_installed) {
        struct sigaction sa;
        std::memset(&sa, 0, sizeof(sa));
        sa.sa_flags = SA_SIGINFO;
        sa.sa_sigaction = sigfpe_signal_handler;
        sigemptyset(&sa.sa_mask);
        sigaction(SIGFPE, &sa, &old_sigfpe_action);
        sigfpe_handler_installed = true;
    }
}

void HardwareTrapWatchpoint::restore_posix_signal_handler() {
    if (sigfpe_handler_installed) {
        sigaction(SIGFPE, &old_sigfpe_action, nullptr);
        sigfpe_handler_installed = false;
    }
}

TrapDiagnosticReport HardwareTrapWatchpoint::inspect_buffer(
    const float* data, size_t count,
    const char* op_name
) {
    TrapDiagnosticReport report;
    if (!enabled_ || data == nullptr || count == 0) {
        return report;
    }

    for (size_t i = 0; i < count; ++i) {
        float val = data[i];
        bool is_nan = std::isnan(val);
        bool is_inf = std::isinf(val);

        if (((flags_ & TRAP_NAN) && is_nan) || ((flags_ & TRAP_INF) && is_inf)) {
            report.has_violation = true;
            report.violation_type = is_nan ? TRAP_NAN : TRAP_INF;
            report.op_name = op_name ? op_name : "unknown_op";
            report.offending_index = i;
            report.value = static_cast<double>(val);

            uint32_t bits32 = 0;
            std::memcpy(&bits32, &val, sizeof(float));
            report.raw_bits = bits32;

            size_t ctx_start = (i >= 3) ? (i - 3) : 0;
            size_t ctx_end = std::min(count, i + 4);
            for (size_t k = ctx_start; k < ctx_end; ++k) {
                report.surrounding_context.push_back(static_cast<double>(data[k]));
            }

            std::ostringstream oss;
            oss << "[OpenKL Hardware FP Trap Watchpoint] Violated condition '"
                << (is_nan ? "NaN" : "Inf") << "' in operation '" << report.op_name << "' at index " << i
                << " (raw 0x" << std::hex << std::setfill('0') << std::setw(8) << report.raw_bits << std::dec << ")";
            report.message = oss.str();

            last_report_ = report;

            if (callback_) {
                callback_(report);
            }

            if (abort_on_violation_) {
                throw FloatingPointTrapException(report);
            }
            return report;
        }
    }

    return report;
}

TrapDiagnosticReport HardwareTrapWatchpoint::inspect_buffer(
    const double* data, size_t count,
    const char* op_name
) {
    TrapDiagnosticReport report;
    if (!enabled_ || data == nullptr || count == 0) {
        return report;
    }

    for (size_t i = 0; i < count; ++i) {
        double val = data[i];
        bool is_nan = std::isnan(val);
        bool is_inf = std::isinf(val);

        if (((flags_ & TRAP_NAN) && is_nan) || ((flags_ & TRAP_INF) && is_inf)) {
            report.has_violation = true;
            report.violation_type = is_nan ? TRAP_NAN : TRAP_INF;
            report.op_name = op_name ? op_name : "unknown_op";
            report.offending_index = i;
            report.value = val;

            uint64_t bits64 = 0;
            std::memcpy(&bits64, &val, sizeof(double));
            report.raw_bits = bits64;

            size_t ctx_start = (i >= 3) ? (i - 3) : 0;
            size_t ctx_end = std::min(count, i + 4);
            for (size_t k = ctx_start; k < ctx_end; ++k) {
                report.surrounding_context.push_back(data[k]);
            }

            std::ostringstream oss;
            oss << "[OpenKL Hardware FP Trap Watchpoint] Violated condition '"
                << (is_nan ? "NaN" : "Inf") << "' in operation '" << report.op_name << "' at index " << i
                << " (raw 0x" << std::hex << std::setfill('0') << std::setw(16) << report.raw_bits << std::dec << ")";
            report.message = oss.str();

            last_report_ = report;

            if (callback_) {
                callback_(report);
            }

            if (abort_on_violation_) {
                throw FloatingPointTrapException(report);
            }
            return report;
        }
    }

    return report;
}

} // namespace debug
} // namespace openkl
