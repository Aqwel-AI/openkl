"""Deterministic Time-Travel & Nanosecond Copy-on-Write (CoW) Checkpointing.
Uses OS virtual memory page table cloning (Mach VM vm_copy / mprotect) for O(1) snapshots.
"""

from typing import Any, Dict, List, Optional, Union
import numpy as np
from ._openkl import CheckpointSnapshot, CoWCheckpointManager as _NativeCoWCheckpointManager


class CoWCheckpoint:
    """Manages instant O(1) copy-on-write snapshots of models and tensor parameters."""

    def __init__(self, target: Optional[Any] = None):
        self._mgr = _NativeCoWCheckpointManager()
        self._target = target
        self._arrays: Dict[str, np.ndarray] = {}

        if target is not None:
            self._register_target(target)

    def _register_target(self, target: Any):
        if isinstance(target, dict):
            for k, v in target.items():
                if isinstance(v, np.ndarray):
                    self.register(k, v)
                elif hasattr(v, "numpy"):
                    self.register(k, v.numpy())
        elif hasattr(target, "named_parameters") and callable(target.named_parameters):
            for name, param in target.named_parameters():
                arr = param.numpy() if hasattr(param, "numpy") else np.asarray(param)
                self.register(name, arr)
        elif hasattr(target, "parameters") and callable(target.parameters):
            for idx, param in enumerate(target.parameters()):
                arr = param.numpy() if hasattr(param, "numpy") else np.asarray(param)
                self.register(f"param_{idx}", arr)
        elif hasattr(target, "__dict__"):
            for k, v in target.__dict__.items():
                if isinstance(v, np.ndarray):
                    self.register(k, v)

    def register(self, name: str, array: np.ndarray):
        """Registers a numpy array or tensor buffer to be tracked by checkpoints."""
        if not array.flags.c_contiguous:
            array = np.ascontiguousarray(array)
        self._arrays[name] = array
        self._mgr.register_numpy(name, array)

    def create_checkpoint(self, tag: str = "") -> CheckpointSnapshot:
        """Takes an instantaneous O(1) virtual memory page table snapshot."""
        return self._mgr.create_checkpoint(tag)

    def restore(self, snapshot: CheckpointSnapshot) -> bool:
        """Rolls back all registered parameters to the exact bitwise snapshot state."""
        return self._mgr.restore(snapshot)

    @property
    def num_tensors(self) -> int:
        return self._mgr.num_registered_tensors()

    @property
    def total_bytes(self) -> int:
        return self._mgr.total_managed_bytes()

    @property
    def history_count(self) -> int:
        return self._mgr.snapshot_history_count()

    def get_snapshot(self, id: int) -> Optional[CheckpointSnapshot]:
        return self._mgr.get_snapshot_by_id(id)


def create_checkpoint(target: Any, tag: str = "") -> CheckpointSnapshot:
    """Convenience helper to create an instant CoW checkpoint of a model or tensor dict."""
    chk = CoWCheckpoint(target)
    return chk.create_checkpoint(tag)
