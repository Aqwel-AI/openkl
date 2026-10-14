"""GPUDirect Storage (GDS) & NVMe Direct Streaming Engine for OpenKL (Phase 18).

Provides direct asynchronous NVMe sector reads, Apple Metal GPU direct
memory-mapped unified streaming, and bounded-memory execution profile (<4 GB RAM)
capable of processing 1 Terabyte+ scale datasets on a single workstation.
"""

from typing import Iterator, List, Optional, Dict, Any
try:
    from .. import _openkl
except ImportError:
    import _openkl


class NVMeStreamReader:
    """Streaming iterator over direct NVMe columnar files within a bounded RAM footprint."""

    def __init__(
        self,
        filepath: str,
        batch_size: int = 100000,
        direct_io: bool = True,
        enable_gpu_direct: bool = True,
        projection: Optional[List[str]] = None,
    ):
        proj = projection or []
        self._streamer = _openkl.NVMeDirectStreamer(
            filepath, batch_size, direct_io, enable_gpu_direct, proj
        )

    def __iter__(self):
        return self

    def __next__(self):
        from ..core.dataframe import DataFrame
        if not self._streamer.has_next():
            raise StopIteration
        tbl = self._streamer.next_batch()
        if not tbl:
            raise StopIteration
        return DataFrame(tbl)

    @property
    def total_rows(self) -> int:
        return self._streamer.total_rows()

    @property
    def column_names(self) -> List[str]:
        return self._streamer.column_names()

    @property
    def stats(self) -> Dict[str, Any]:
        s = self._streamer.stats()
        return {
            "total_rows_streamed": s.total_rows_streamed,
            "total_bytes_read": s.total_bytes_read,
            "total_time_sec": s.total_time_sec,
            "throughput_gb_sec": s.throughput_gb_sec,
            "peak_ram_bytes": s.peak_ram_bytes,
            "gpu_direct_used": s.gpu_direct_used,
            "io_uring_used": s.io_uring_used,
        }

    def reset(self):
        self._streamer.reset()


def stream_nvme(
    filepath: str,
    batch_size: int = 100000,
    direct_io: bool = True,
    enable_gpu_direct: bool = True,
    projection: Optional[List[str]] = None,
) -> Iterator[Any]:
    """Yield successive DataFrame chunk batches from an NVMe columnar dataset."""
    reader = NVMeStreamReader(filepath, batch_size, direct_io, enable_gpu_direct, projection)
    for batch in reader:
        yield batch


def write_nvme(filepath: str, df) -> None:
    """Save an OpenKL DataFrame to the NVMe direct streaming binary format."""
    from ..core.dataframe import DataFrame
    if not isinstance(df, DataFrame):
        raise TypeError("df must be an instance of openkl.DataFrame")
    _openkl.write_nvme_dataset(filepath, df._tbl)


def generate_benchmark_dataset(filepath: str, num_rows: int = 1000000) -> None:
    """Generate synthetic lineitem dataset for NVMe and TPC-H streaming benchmarks."""
    _openkl.generate_nvme_bench_dataset(filepath, num_rows)


def run_tpch_q6_nvme(
    filepath: str,
    batch_size: int = 100000,
    direct_io: bool = True,
    enable_gpu_direct: bool = True,
) -> Dict[str, Any]:
    """Execute TPC-H Q6 aggregation over streaming NVMe blocks within bounded RAM."""
    return _openkl.run_tpch_q6_nvme(filepath, batch_size, direct_io, enable_gpu_direct)
