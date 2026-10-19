"""
OpenKL Phase 295: Non-Blocking Asynchronous Command Queues & Stream Pipelining.
"""

from __future__ import annotations
from typing import Optional, Union, Any

def get_stream_class():
    from . import _openkl
    return _openkl.Stream

def get_event_class():
    from . import _openkl
    return _openkl.Event

class StreamHelper:
    """Convenience wrapper and stream factory."""

    @staticmethod
    def current() -> Any:
        from . import _openkl
        return _openkl.current_stream()

    @staticmethod
    def default() -> Any:
        from . import _openkl
        return _openkl.default_stream()

def Stream(device: str = "cpu") -> Any:
    """Create a new asynchronous hardware command stream."""
    from . import _openkl
    return _openkl.Stream(device)

def Event(device: str = "cpu") -> Any:
    """Create a new synchronization event barrier."""
    from . import _openkl
    return _openkl.Event(device)

def current_stream() -> Any:
    """Return the current thread-active hardware execution stream."""
    from . import _openkl
    return _openkl.current_stream()

def default_stream() -> Any:
    """Return the global fallback hardware execution stream."""
    from . import _openkl
    return _openkl.default_stream()

def stream(s: Any):
    """Scoped context manager for stream assignment: `with okl.stream(s):`"""
    return s

__all__ = [
    "Stream",
    "Event",
    "StreamHelper",
    "stream",
    "current_stream",
    "default_stream",
]
