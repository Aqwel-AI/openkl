"""
OpenKL Multi-Modal Dataset & DataLoader (Phase 260).
Provides Zero-Copy TensorDataset, multi-modal collation,
and asynchronous multi-threaded background prefetching DataLoader.
"""

from typing import Dict, Any, Iterator, Optional, Union
from ..ndarray import NDArray
try:
    from .. import _openkl
except ImportError:
    import _openkl


def _to_handle(x: Any, dtype: Optional[str] = None):
    if x is None:
        return None
    from ..numpy import asarray
    if isinstance(x, NDArray):
        arr = x
        if dtype and arr.dtype != dtype:
            arr = arr.astype(dtype)
    else:
        arr = asarray(x, dtype=dtype)
    return arr._handle


class MultiModalBatch:
    """Wrapper around MultiModalSample providing dict-like access to tensors and attributes."""

    def __init__(self, sample: _openkl.MultiModalSample):
        self._sample = sample
        self.tensors: Dict[str, NDArray] = {
            k: NDArray(v) for k, v in sample.tensors.items()
        }
        self.scalar_ints: Dict[str, int] = dict(sample.scalar_ints)
        self.scalar_floats: Dict[str, float] = dict(sample.scalar_floats)
        self.strings: Dict[str, str] = dict(sample.strings)

    def __getitem__(self, key: str) -> Any:
        if key in self.tensors:
            return self.tensors[key]
        if key in self.scalar_ints:
            return self.scalar_ints[key]
        if key in self.scalar_floats:
            return self.scalar_floats[key]
        if key in self.strings:
            return self.strings[key]
        raise KeyError(f"Key not found in MultiModalBatch: {key}")

    def __contains__(self, key: str) -> bool:
        return (key in self.tensors or
                key in self.scalar_ints or
                key in self.scalar_floats or
                key in self.strings)

    def keys(self):
        return set(self.tensors.keys()) | set(self.scalar_ints.keys()) | set(self.scalar_floats.keys()) | set(self.strings.keys())

    def __repr__(self) -> str:
        tensor_shapes = {k: v.shape for k, v in self.tensors.items()}
        return f"MultiModalBatch(tensors={tensor_shapes})"


class Dataset:
    """Abstract base class for all OpenKL datasets."""

    def __len__(self) -> int:
        raise NotImplementedError

    def __getitem__(self, index: int) -> Any:
        raise NotImplementedError


class TensorDataset(Dataset):
    """
    Dataset wrapping tensors.
    Each sample will be retrieved by indexing tensors along dimension 0.
    """

    def __init__(self, tensors: Dict[str, Any]):
        handles = {}
        for k, v in tensors.items():
            handles[k] = _to_handle(v)
        self._c_dataset = _openkl.TensorDataset(handles)

    def __len__(self) -> int:
        return len(self._c_dataset)

    def __getitem__(self, index: int) -> MultiModalBatch:
        return MultiModalBatch(self._c_dataset[index])


class DataLoader:
    """
    Multi-threaded background prefetching DataLoader.
    Iterates over batches of MultiModalBatch with automatic collation.
    """

    def __init__(
        self,
        dataset: Dataset,
        batch_size: int = 32,
        shuffle: bool = False,
        drop_last: bool = False,
        prefetch_batches: int = 2,
        seed: int = 42
    ):
        if not isinstance(dataset, TensorDataset):
            raise TypeError("DataLoader currently requires TensorDataset")

        cfg = _openkl.DataLoaderConfig()
        cfg.batch_size = int(batch_size)
        cfg.shuffle = bool(shuffle)
        cfg.drop_last = bool(drop_last)
        cfg.prefetch_batches = int(prefetch_batches)
        cfg.seed = int(seed)

        self._c_loader = _openkl.DataLoader(dataset._c_dataset, cfg)
        self._len = len(self._c_loader)

    def __len__(self) -> int:
        return self._len

    def __iter__(self) -> Iterator[MultiModalBatch]:
        self._c_loader.reset()
        return self

    def __next__(self) -> MultiModalBatch:
        if not self._c_loader.has_next():
            raise StopIteration
        return MultiModalBatch(self._c_loader.next_batch())
