"""
OpenKL Runtime Configuration & Environment Options (Phase 80).
Allows dynamic programmatic tuning of:
- thread pool worker count (OPENKL_NUM_THREADS)
- memory limit threshold (OPENKL_MEMORY_LIMIT_MB)
- temporary spill directory (OPENKL_SPILL_DIR)
- default compute backend (OPENKL_DEFAULT_BACKEND)
"""
import os
from typing import Optional, Dict, Any

class _OpenKLConfig:
    def __init__(self):
        self._threads: int = int(os.environ.get("OPENKL_NUM_THREADS", os.cpu_count() or 4))
        self._memory_limit_mb: int = int(os.environ.get("OPENKL_MEMORY_LIMIT_MB", 4096))
        self._spill_dir: str = os.environ.get("OPENKL_SPILL_DIR", "/tmp/openkl_spill")
        self._default_backend: str = os.environ.get("OPENKL_DEFAULT_BACKEND", "auto")

    @property
    def threads(self) -> int:
        return self._threads

    @threads.setter
    def threads(self, val: int):
        if val < 1:
            raise ValueError("threads must be at least 1")
        self._threads = int(val)
        os.environ["OPENKL_NUM_THREADS"] = str(self._threads)

    @property
    def memory_limit_mb(self) -> int:
        return self._memory_limit_mb

    @memory_limit_mb.setter
    def memory_limit_mb(self, val: int):
        if val < 64:
            raise ValueError("memory_limit_mb must be at least 64 MB")
        self._memory_limit_mb = int(val)
        os.environ["OPENKL_MEMORY_LIMIT_MB"] = str(self._memory_limit_mb)

    @property
    def spill_dir(self) -> str:
        return self._spill_dir

    @spill_dir.setter
    def spill_dir(self, val: str):
        self._spill_dir = str(val)
        os.environ["OPENKL_SPILL_DIR"] = self._spill_dir

    @property
    def default_backend(self) -> str:
        return self._default_backend

    @default_backend.setter
    def default_backend(self, val: str):
        v = str(val).lower()
        if v not in ("auto", "metal", "cuda", "cpu"):
            raise ValueError(f"Unknown backend '{val}'. Must be 'auto', 'metal', 'cuda', or 'cpu'")
        self._default_backend = v
        os.environ["OPENKL_DEFAULT_BACKEND"] = self._default_backend

    def to_dict(self) -> Dict[str, Any]:
        return {
            "threads": self._threads,
            "memory_limit_mb": self._memory_limit_mb,
            "spill_dir": self._spill_dir,
            "default_backend": self._default_backend
        }

    def __repr__(self) -> str:
        return f"<OpenKLConfig {self.to_dict()}>"

config = _OpenKLConfig()
