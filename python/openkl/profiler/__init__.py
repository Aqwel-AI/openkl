"""
OpenKL Hardware Telemetry, Execution Tracer & Auto-Placement Micro-Profiler.
"""

from __future__ import annotations
import functools
import time
from contextlib import contextmanager
from typing import Callable, Any, Optional, List, Dict

class ProfileSession:
    """Context manager for hardware execution telemetry and Roofline model profiling."""

    def __init__(self, clear_on_start: bool = True):
        self.clear_on_start = clear_on_start

    def __enter__(self) -> ProfileSession:
        from .. import _openkl
        if _openkl.profiler_is_active():
            raise RuntimeError("Profile sessions cannot be nested: the native recorder is process-wide")
        self._events_snapshot = None
        if self.clear_on_start:
            _openkl.profiler_clear()
        _openkl.profiler_start()
        self._stages = []
        self._stage_active = False
        self._started_ns = time.perf_counter_ns()
        self._dropped_at_start = _openkl.profiler_dropped_events()
        self._elapsed_ns = None
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        from .. import _openkl
        _openkl.profiler_stop()
        self._elapsed_ns = time.perf_counter_ns() - self._started_ns
        self._dropped = _openkl.profiler_dropped_events() - self._dropped_at_start
        self._events_snapshot = _openkl.profiler_events()

    @contextmanager
    def stage(self, name: str):
        """Time a named stage. Synchronize async work inside its block for wall time."""
        if not hasattr(self, "_elapsed_ns") or self._elapsed_ns is not None:
            raise RuntimeError("Use stage inside an active profile session")
        if self._stage_active:
            raise RuntimeError("Profile stages cannot be nested")
        if not isinstance(name, str):
            raise TypeError("Stage name must be a string")
        first = len(self.events())
        start = time.perf_counter_ns()
        self._stage_active = True
        try:
            yield
        finally:
            elapsed = time.perf_counter_ns() - start
            self._stage_active = False
            self._stages.append({"name": name, "wall_ns": elapsed,
                                 "events": self.events()[first:]})

    def workflow_report(self):
        """Return wall times and per-operation device/transfer telemetry.

        Unknown transfer timings are None. Per-operation intervals can overlap
        and should not be added together to infer stage wall time.
        """
        from ..analytics.custom.execution_view import ExecutionReport

        if getattr(self, "_elapsed_ns", None) is None:
            raise RuntimeError("Finish the profile session before reporting")
        return ExecutionReport({"wall_ns": self._elapsed_ns, "stages": self._stages,
                               "dropped_events": self._dropped},
                              name="workflow_profile")

    def summary(self) -> str:
        """Return formatted ASCII tabular summary of all traced operations."""
        from .. import _openkl
        return _openkl.profiler_summary()

    def roofline(self) -> str:
        """Return ASCII Roofline model graph depicting operational intensity and machine knee."""
        from .. import _openkl
        return _openkl.profiler_roofline()

    def events(self) -> List[Dict[str, Any]]:
        """Return raw list of profile event records."""
        from .. import _openkl
        if getattr(self, "_events_snapshot", None) is not None:
            import copy
            return copy.deepcopy(self._events_snapshot)
        return _openkl.profiler_events()

    def execution_report(self):
        """Return a detached, exportable report including events outside named stages.

        Native events do not measure allocated memory or row counts; those fields
        remain unknown. LazyFrame.analyze adds operator-level output buffer sizes.
        """
        from ..analytics.custom.execution_view import ExecutionReport
        if getattr(self, "_elapsed_ns", None) is None:
            raise RuntimeError("Finish the profile session before reporting")
        operations = []
        for event in self.events():
            operations.append({**event, "rows_processed": None, "memory_bytes": None})
        return ExecutionReport({"wall_ns": self._elapsed_ns, "operations": operations,
                               "stages": self._stages, "dropped_events": self._dropped,
                               "timing_note": "Host intervals can overlap. Unknown measurements are null."},
                              name="execution_profile")

    def export_json(self, path=None) -> str:
        """Export a snapshot; synchronize outstanding streams before final export.

        Host timings are inclusive. Device intervals are comparable only within
        their named clock domain; overlapping durations must not be summed as wall time.
        """
        import json
        from pathlib import Path
        from .. import _openkl
        payload = json.dumps({"schema": 1, "events": self.events(),
                              "dropped_events": getattr(self, "_dropped", _openkl.profiler_dropped_events())}, indent=2)
        if path is not None:
            Path(path).write_text(payload + "\n")
        return payload

    def print_summary(self) -> None:
        """Print execution summary to stdout."""
        print(self.summary())

    def print_roofline(self) -> None:
        """Print ASCII Roofline plot to stdout."""
        print(self.roofline())

def profile(clear_on_start: bool = True) -> ProfileSession:
    """Context manager for hardware execution telemetry and Roofline profiling.
    
    Example:
        with okl.profile() as p:
            c = a @ b
        p.print_summary()
    """
    return ProfileSession(clear_on_start=clear_on_start)

def record_profile_event(
    op_name: str,
    shape: List[int],
    dtype: str = "float32",
    device: str = "cpu",
    duration_ns: int = 0,
    flops: int = 0,
    bytes_transferred: int = 0
) -> None:
    """Record an operational telemetry event into the active profiler session."""
    try:
        from .. import _openkl
        if _openkl.profiler_is_active():
            _openkl.profiler_record_event(
                op_name, shape, dtype, device, duration_ns, flops, bytes_transferred
            )
    except (ImportError, AttributeError):
        pass

def autotune(fn: Optional[Callable] = None, *, warmup: int = 2, reps: int = 5) -> Callable:
    """Function decorator that profiles execution on both CPU and GPU accelerators,
    automatically locking in the fastest device placement for subsequent invocations.
    
    Example:
        @okl.autotune
        def my_pipeline(x, w):
            return x @ w + 1.0
    """
    def decorator(func: Callable) -> Callable:
        best_device: Optional[str] = None
        timings: Dict[str, float] = {}

        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            nonlocal best_device
            from ..device_context import device as device_ctx

            def _map_arg(arg, target_dev):
                if hasattr(arg, "to_device"):
                    try:
                        return arg.to_device(target_dev)
                    except Exception:
                        return arg
                return arg

            if best_device is not None:
                mapped_args = [_map_arg(a, best_device) for a in args]
                mapped_kwargs = {k: _map_arg(v, best_device) for k, v in kwargs.items()}
                with device_ctx(best_device):
                    return func(*mapped_args, **mapped_kwargs)

            # Benchmark candidate devices
            candidates = ["cpu"]
            try:
                from .. import _openkl
                if _openkl.is_metal_available():
                    candidates.append("metal")
                elif _openkl.is_cuda_available():
                    candidates.append("cuda")
            except (ImportError, AttributeError):
                pass

            for dev in candidates:
                dev_args = [_map_arg(a, dev) for a in args]
                dev_kwargs = {k: _map_arg(v, dev) for k, v in kwargs.items()}

                # Warmup
                for _ in range(warmup):
                    try:
                        with device_ctx(dev):
                            func(*dev_args, **dev_kwargs)
                    except Exception:
                        pass

                # Timed runs
                t0 = time.perf_counter()
                res = None
                for _ in range(reps):
                    with device_ctx(dev):
                        res = func(*dev_args, **dev_kwargs)
                timings[dev] = (time.perf_counter() - t0) / reps

            # Select lowest average duration
            best_device = min(timings, key=timings.get)
            wrapper.best_device = best_device
            wrapper.timings = timings
            return res

        wrapper.best_device = None
        wrapper.timings = timings
        return wrapper

    if fn is None:
        return decorator
    return decorator(fn)

__all__ = [
    "ProfileSession",
    "profile",
    "record_profile_event",
    "autotune",
]
