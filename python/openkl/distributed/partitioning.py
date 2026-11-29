"""
OpenKL Core Partitioning Engine
===============================

Provides local (single-process) partitioning primitives for DataFrames.
These building blocks are used by the distributed module but work entirely
without external dependencies like Ray or Dask.

Strategies
----------
* **row-slice** – Contiguous row chunks (default for ``split``)
* **hash** – Hash-based distribution on a key column
* **round-robin** – Deterministic interleaved assignment

All helpers return plain ``Partition`` / ``PartitionSet`` objects wrapping
regular OpenKL DataFrames.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np

from ..core.dataframe import DataFrame
from ..core.series import Series

try:
    from .. import _openkl
except ImportError:
    import _openkl


# ─────────────────────────────────────────────────────────────────────
# Partition data class
# ─────────────────────────────────────────────────────────────────────

@dataclass
class Partition:
    """A single partition – a DataFrame slice with metadata."""

    df: DataFrame
    partition_id: int
    total_partitions: int
    key_column: Optional[str] = None

    @property
    def num_rows(self) -> int:
        return len(self.df)

    @property
    def num_columns(self) -> int:
        return self.df.shape[1]

    @property
    def columns(self) -> list:
        return self.df.columns

    def __repr__(self) -> str:
        return (
            f"Partition(id={self.partition_id}/{self.total_partitions}, "
            f"rows={self.num_rows}, cols={self.num_columns})"
        )


# ─────────────────────────────────────────────────────────────────────
# PartitionSet – ordered collection of partitions
# ─────────────────────────────────────────────────────────────────────

class PartitionSet:
    """An ordered collection of ``Partition`` objects.

    Provides convenience methods to iterate, collect (concatenate), and
    map operations across all partitions.
    """

    def __init__(self, partitions: List[Partition]):
        if not partitions:
            raise ValueError("PartitionSet requires at least one Partition")
        self._partitions = list(partitions)

    # ── properties ──────────────────────────────────────────────────

    @property
    def num_partitions(self) -> int:
        return len(self._partitions)

    @property
    def total_rows(self) -> int:
        return sum(p.num_rows for p in self._partitions)

    @property
    def columns(self) -> list:
        return self._partitions[0].columns

    # ── access ──────────────────────────────────────────────────────

    def __getitem__(self, idx: int) -> Partition:
        return self._partitions[idx]

    def __iter__(self):
        return iter(self._partitions)

    def __len__(self) -> int:
        return self.num_partitions

    # ── collect (concatenate) ───────────────────────────────────────

    def collect(self) -> DataFrame:
        """Concatenate all partitions into a single DataFrame."""
        from ..storage.spill import concat
        dfs = [p.df for p in self._partitions]
        return concat(dfs)

    # ── map / transform ─────────────────────────────────────────────

    def map_partitions(self, func, *args, **kwargs) -> "PartitionSet":
        """Apply ``func(df, *args, **kwargs)`` to each partition's DataFrame.

        Returns a new ``PartitionSet`` with the transformed DataFrames.
        """
        new_parts = []
        for p in self._partitions:
            new_df = func(p.df, *args, **kwargs)
            new_parts.append(
                Partition(
                    df=new_df,
                    partition_id=p.partition_id,
                    total_partitions=p.total_partitions,
                    key_column=p.key_column,
                )
            )
        return PartitionSet(new_parts)

    # ── repartition ─────────────────────────────────────────────────

    def repartition(self, num_partitions: int, by: Optional[str] = None) -> "PartitionSet":
        """Re-distribute data across ``num_partitions``.

        If ``by`` is given the data is hash-partitioned on that column,
        otherwise a simple row-slice is performed.
        """
        combined = self.collect()
        if by:
            return hash_partition(combined, by, num_partitions)
        return row_slice_partition(combined, num_partitions)

    # ── metrics ─────────────────────────────────────────────────────

    def describe(self) -> Dict[str, object]:
        """Return summary statistics about partitioning."""
        sizes = [p.num_rows for p in self._partitions]
        return {
            "num_partitions": self.num_partitions,
            "total_rows": self.total_rows,
            "partition_sizes": sizes,
            "min_partition_rows": min(sizes),
            "max_partition_rows": max(sizes),
            "avg_partition_rows": self.total_rows / self.num_partitions,
            "skew": max(sizes) / max(1, min(sizes)),
        }

    def __repr__(self) -> str:
        return (
            f"PartitionSet(n={self.num_partitions}, "
            f"total_rows={self.total_rows}, "
            f"cols={self.columns})"
        )


# ─────────────────────────────────────────────────────────────────────
# Partitioning strategies
# ─────────────────────────────────────────────────────────────────────

def row_slice_partition(df: DataFrame, num_partitions: int) -> PartitionSet:
    """Split a DataFrame into ``num_partitions`` contiguous row chunks.

    This is the cheapest strategy – no hashing or shuffling required.
    The last partition absorbs any remainder rows.
    """
    if num_partitions < 1:
        raise ValueError("num_partitions must be >= 1")

    n = len(df)
    if num_partitions > n:
        num_partitions = max(1, n)

    chunk_size = max(1, math.ceil(n / num_partitions))
    partitions = []
    for i in range(num_partitions):
        start = i * chunk_size
        end = min(start + chunk_size, n)
        if start >= n:
            break
        indices = np.arange(start, end, dtype=np.uint64)
        part_df = df.take(indices)
        partitions.append(
            Partition(df=part_df, partition_id=i, total_partitions=num_partitions)
        )

    return PartitionSet(partitions)


def hash_partition(df: DataFrame, key_column: str, num_partitions: int) -> PartitionSet:
    """Hash-partition a DataFrame on ``key_column``.

    Each row is assigned to a partition by hashing the key value modulo
    ``num_partitions``.  This guarantees that all rows with the same key
    end up in the same partition – essential for distributed joins and
    GroupBy operations.
    """
    if num_partitions < 1:
        raise ValueError("num_partitions must be >= 1")
    if key_column not in df.columns:
        raise KeyError(f"Key column '{key_column}' not found in DataFrame columns: {df.columns}")

    n = len(df)
    key_series = df[key_column]

    # Build per-partition index arrays
    buckets: Dict[int, List[int]] = {i: [] for i in range(num_partitions)}

    # Use fast numpy path for numeric types
    key_dtype = key_series.dtype
    if key_dtype in (
        _openkl.DataType.Int32,
        _openkl.DataType.Int64,
        _openkl.DataType.UInt8,
        _openkl.DataType.Float32,
        _openkl.DataType.Float64,
    ):
        key_arr = key_series.to_numpy()
        # Fast vectorised hashing: Python hash on numpy scalars
        for idx in range(n):
            h = hash(int(key_arr[idx])) % num_partitions
            buckets[h].append(idx)
    else:
        # String / categorical – hash the string representation
        key_list = key_series.to_list()
        for idx in range(n):
            h = hash(str(key_list[idx])) % num_partitions
            buckets[h].append(idx)

    partitions = []
    pid = 0
    for bucket_id in range(num_partitions):
        indices = buckets[bucket_id]
        if not indices:
            continue  # skip empty buckets
        idx_arr = np.array(indices, dtype=np.uint64)
        part_df = df.take(idx_arr)
        partitions.append(
            Partition(
                df=part_df,
                partition_id=pid,
                total_partitions=num_partitions,
                key_column=key_column,
            )
        )
        pid += 1

    if not partitions:
        # Edge case – empty DataFrame
        partitions = [Partition(df=df, partition_id=0, total_partitions=1, key_column=key_column)]

    return PartitionSet(partitions)


def round_robin_partition(df: DataFrame, num_partitions: int) -> PartitionSet:
    """Distribute rows across partitions in round-robin order.

    Produces the most balanced partition sizes but does not preserve
    key locality.
    """
    if num_partitions < 1:
        raise ValueError("num_partitions must be >= 1")

    n = len(df)
    if num_partitions > n:
        num_partitions = max(1, n)

    buckets: Dict[int, List[int]] = {i: [] for i in range(num_partitions)}
    for idx in range(n):
        buckets[idx % num_partitions].append(idx)

    partitions = []
    for pid in range(num_partitions):
        indices = buckets[pid]
        if not indices:
            continue
        idx_arr = np.array(indices, dtype=np.uint64)
        part_df = df.take(idx_arr)
        partitions.append(
            Partition(df=part_df, partition_id=pid, total_partitions=num_partitions)
        )

    return PartitionSet(partitions)


# ─────────────────────────────────────────────────────────────────────
# Exports
# ─────────────────────────────────────────────────────────────────────

__all__ = [
    "Partition",
    "PartitionSet",
    "row_slice_partition",
    "hash_partition",
    "round_robin_partition",
]
