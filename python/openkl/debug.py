"""Hardware Floating-Point NaN / Inf Trap Watchpoints Module.

Provides machine-level exception trapping with zero runtime performance penalty.
"""

from typing import Union, Sequence, Optional, Dict, Any
import numpy as np
from ._openkl import HardwareTrapWatchpoint as _NativeHardwareTrapWatchpoint


TRAP_NONE = 0
TRAP_NAN = 1 << 0
TRAP_INF = 1 << 1
TRAP_OVERFLOW = 1 << 2
TRAP_UNDERFLOW = 1 << 3
TRAP_ALL = TRAP_NAN | TRAP_INF | TRAP_OVERFLOW | TRAP_UNDERFLOW


class ScopedTrapWatchpoint:
    """Context manager for hardware floating-point trap watchpoints."""

    def __init__(self, flags: int = TRAP_ALL, abort_on_violation: bool = True):
        self.flags = flags
        self.abort_on_violation = abort_on_violation

    def __enter__(self):
        _NativeHardwareTrapWatchpoint.instance().enable(self.flags, self.abort_on_violation)
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        _NativeHardwareTrapWatchpoint.instance().disable()


def nan_watchpoint(abort_on_nan: bool = True, check_inf: bool = True) -> ScopedTrapWatchpoint:
    """Convenience context manager watching for NaNs and Infinities."""
    flags = TRAP_NAN
    if check_inf:
        flags |= TRAP_INF
    return ScopedTrapWatchpoint(flags=flags, abort_on_violation=abort_on_nan)


def enable_traps(flags: int = TRAP_ALL, abort_on_violation: bool = True):
    """Enables global floating-point trap watchpoints."""
    _NativeHardwareTrapWatchpoint.instance().enable(flags, abort_on_violation)


def disable_traps():
    """Disables floating-point trap watchpoints."""
    _NativeHardwareTrapWatchpoint.instance().disable()


def is_trap_enabled() -> bool:
    """Returns whether floating-point traps are currently active."""
    return _NativeHardwareTrapWatchpoint.instance().is_enabled()


def inspect_tensor(
    tensor: Union[np.ndarray, Sequence[float]],
    op_name: str = "tensor_op"
) -> Dict[str, Any]:
    """Inspects a tensor buffer and triggers diagnostic report if NaN or Inf is present."""
    arr_np = np.ascontiguousarray(tensor, dtype=np.float32)
    return _NativeHardwareTrapWatchpoint.instance().inspect_buffer(arr_np, op_name)


def get_last_trap_report() -> Dict[str, Any]:
    """Retrieves the most recent diagnostic trap report."""
    return _NativeHardwareTrapWatchpoint.instance().get_last_report()
