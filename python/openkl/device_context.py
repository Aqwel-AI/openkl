"""
OpenKL Thread-Isolated & Asyncio-Safe Device Context Manager.

Provides dual-layer execution context isolation:
1. Python Layer: contextvars.ContextVar for asynchronous coroutines and concurrent tasks.
2. C++ Layer: thread_local storage (TLS) for thread isolation without GIL locks.
"""

from __future__ import annotations
import contextvars
from typing import Optional, Any

_CURRENT_DEVICE_VAR: contextvars.ContextVar[str] = contextvars.ContextVar("openkl_device", default="cpu")
_STRICT_DEVICE_VAR = contextvars.ContextVar("openkl_strict_device", default=False)


def _sync_policy():
    from . import _openkl
    strict = _STRICT_DEVICE_VAR.get()
    if hasattr(_openkl, "set_strict_device"):
        _openkl.set_strict_device(strict)
    elif strict:
        raise RuntimeError("Strict device execution requires rebuilding the native extension")
    if strict:
        _openkl.set_thread_device(_CURRENT_DEVICE_VAR.get())
    return strict


def require_cpu(operation):
    """Reject a known CPU operation before executing it under a strict GPU policy."""
    if _sync_policy() and _CURRENT_DEVICE_VAR.get() != "cpu":
        raise RuntimeError(f"Strict device execution: {operation} has no qualified native "
                           f"{_CURRENT_DEVICE_VAR.get()} kernel")


def _guard_methods(cls, *, native=(), allow=()):
    """Conservatively guard public compute methods, including arithmetic operators."""
    import functools
    import inspect
    safe = set(allow) | {"__init__", "__repr__", "__str__", "__len__", "__getattr__",
                        "__getstate__", "__setstate__", "__array__", "__dlpack__",
                        "__dlpack_device__"}
    def wrap(fn, name):
        @functools.wraps(fn)
        def guarded(*args, **kwargs):
            if _sync_policy() and name not in native and name not in safe:
                require_cpu(f"{cls.__name__}.{name}")
            return fn(*args, **kwargs)
        return guarded
    for name, method in list(vars(cls).items()):
        if name.startswith("_") and not (name.startswith("__") and name.endswith("__")):
            continue
        if inspect.isfunction(method):
            setattr(cls, name, wrap(method, name))
        elif isinstance(method, (classmethod, staticmethod)):
            # Constructors and explicit interchange are host-side operations.
            setattr(cls, name, type(method)(wrap(method.__func__, name)))
    return cls


def _guard_array_module(module):
    """Guard core NumPy-style helpers that call native bindings directly."""
    import functools
    import inspect
    safe = {"array", "asarray", "zeros", "ones", "empty", "full", "full_like",
            "arange", "linspace", "from_dlpack", "from_torch", "from_jax",
            "ascontiguousarray", "asfortranarray", "reshape", "transpose",
            "save", "load", "promote_types", "can_cast", "shares_memory", "may_share_memory"}
    native = {"add", "subtract", "multiply", "divide", "true_divide", "matmul"}
    def wrap(fn, name):
        @functools.wraps(fn)
        def guarded(*args, **kwargs):
            if _sync_policy() and name not in safe and name not in native:
                require_cpu(f"numpy.{name}")
            return fn(*args, **kwargs)
        return guarded
    for name, fn in list(vars(module).items()):
        if not name.startswith("_") and inspect.isfunction(fn) and fn.__module__ == module.__name__:
            setattr(module, name, wrap(fn, name))

def _normalize_device_name(device: str) -> str:
    dev = str(device).lower().strip()
    if dev in ("gpu", "metal", "cuda", "hip", "rocm", "cpu", "auto"):
        return dev
    if dev in ("heterogeneous_split", "hetero_split", "split", "heterogeneous"):
        return "heterogeneous_split"
    raise ValueError(f"Unknown device: {device}. Supported: 'cpu', 'gpu', 'metal', 'cuda', 'auto', 'heterogeneous_split'")

def set_device(device: str) -> None:
    """Set the current thread and task execution device ('cpu', 'gpu', 'metal', 'cuda', 'auto', 'heterogeneous_split')."""
    dev = _normalize_device_name(device)
    _CURRENT_DEVICE_VAR.set(dev)
    try:
        from . import _openkl
        _openkl.set_thread_device(dev)
    except (ImportError, AttributeError):
        pass

def get_device() -> str:
    """Get the current thread-isolated and task-isolated execution device."""
    dev = _CURRENT_DEVICE_VAR.get()
    try:
        from . import _openkl
        _openkl.set_thread_device(dev)
    except (ImportError, AttributeError):
        pass
    return dev

def set_global_default_device(device: str) -> None:
    """Set global fallback default device across newly spawned worker threads."""
    dev = _normalize_device_name(device)
    try:
        from . import _openkl
        _openkl.set_global_default_device(dev)
    except (ImportError, AttributeError):
        pass

def get_global_default_device() -> str:
    """Get global fallback default device across newly spawned worker threads."""
    try:
        from . import _openkl
        return _openkl.get_global_default_device()
    except (ImportError, AttributeError):
        return "cpu"

class DeviceContext:
    """Dual-mode context manager supporting both synchronous `with` and asynchronous `async with`."""

    def __init__(self, device: str, *, strict: bool = False):
        self.device = _normalize_device_name(device)
        if not isinstance(strict, bool):
            raise TypeError("strict must be a bool")
        if strict and self.device not in {"cpu", "metal", "cuda", "hip", "rocm"}:
            raise ValueError("Strict execution requires an explicit cpu, metal, cuda or hip device")
        if self.device == "rocm":
            self.device = "hip"
        self.strict = strict
        self._strict_token = None
        self._token: Optional[contextvars.Token] = None
        self._c_pushed: bool = False

    def __enter__(self) -> DeviceContext:
        from . import _openkl
        if self._token is not None:
            raise RuntimeError("A DeviceContext instance cannot be entered twice")
        if self.strict and not hasattr(_openkl, "set_strict_device"):
            raise RuntimeError("Strict device execution requires rebuilding the native extension")
        if self.strict and self.device != "cpu":
            available = getattr(_openkl, f"is_{self.device}_available")()
            if not available:
                raise RuntimeError(f"Strict device execution: {self.device} is unavailable")
        self._token = _CURRENT_DEVICE_VAR.set(self.device)
        self._strict_token = _STRICT_DEVICE_VAR.set(self.strict)
        try:
            from . import _openkl
            _openkl.push_thread_device(self.device)
            self._c_pushed = True
        except (ImportError, AttributeError):
            pass
        _sync_policy()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        if self._c_pushed:
            try:
                from . import _openkl
                _openkl.pop_thread_device()
            except (ImportError, AttributeError):
                pass
            self._c_pushed = False
        if self._token is not None:
            _CURRENT_DEVICE_VAR.reset(self._token)
            self._token = None
        if self._strict_token is not None:
            _STRICT_DEVICE_VAR.reset(self._strict_token)
            self._strict_token = None
        _sync_policy()

    async def __aenter__(self) -> DeviceContext:
        return self.__enter__()

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        return self.__exit__(exc_type, exc_val, exc_tb)

def device(dev: str, *, strict: bool = False) -> DeviceContext:
    """Thread-isolated and asyncio-safe scoped context manager for device placement:
    `with okl.device('gpu'):` or `async with okl.device('gpu'):`
    Pass ``strict=True`` with an explicit backend to reject unqualified compute
    and CPU fallback. See docs/execution.rst for the supported method scope.
    """
    return DeviceContext(dev, strict=strict)

__all__ = [
    "set_device",
    "get_device",
    "set_global_default_device",
    "get_global_default_device",
    "DeviceContext",
    "device",
]
