"""
OpenKL Phase 293: Thread-Isolated & Asyncio-Safe Device Context Manager.

Provides dual-layer execution context isolation:
1. Python Layer: contextvars.ContextVar for asynchronous coroutines and concurrent tasks.
2. C++ Layer: thread_local storage (TLS) for thread isolation without GIL locks.
"""

from __future__ import annotations
import contextvars
from typing import Optional, Any

_CURRENT_DEVICE_VAR: contextvars.ContextVar[str] = contextvars.ContextVar("openkl_device", default="cpu")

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

    def __init__(self, device: str):
        self.device = _normalize_device_name(device)
        self._token: Optional[contextvars.Token] = None
        self._c_pushed: bool = False

    def __enter__(self) -> DeviceContext:
        self._token = _CURRENT_DEVICE_VAR.set(self.device)
        try:
            from . import _openkl
            _openkl.push_thread_device(self.device)
            self._c_pushed = True
        except (ImportError, AttributeError):
            pass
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

    async def __aenter__(self) -> DeviceContext:
        self._token = _CURRENT_DEVICE_VAR.set(self.device)
        try:
            from . import _openkl
            _openkl.push_thread_device(self.device)
            self._c_pushed = True
        except (ImportError, AttributeError):
            pass
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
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

def device(dev: str) -> DeviceContext:
    """Thread-isolated and asyncio-safe scoped context manager for device placement:
    `with okl.device('gpu'):` or `async with okl.device('gpu'):`
    """
    return DeviceContext(dev)

__all__ = [
    "set_device",
    "get_device",
    "set_global_default_device",
    "get_global_default_device",
    "DeviceContext",
    "device",
]
