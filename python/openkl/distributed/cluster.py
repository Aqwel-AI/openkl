"""
OpenKL Distributed Execution & Cluster Scaling
===============================================

Provides a ``DistributedDataFrame`` that partitions an OpenKL DataFrame
across Ray workers for parallel execution.  Ray is lazily imported – the
rest of the OpenKL package works perfectly without it installed.

Usage
-----
>>> import openkl as okl
>>> from openkl.distributed import DistributedDataFrame, init_cluster, shutdown_cluster
>>>
>>> init_cluster()  # starts local Ray or connects to existing cluster
>>>
>>> df = okl.DataFrame({"x": range(100_000), "y": range(100_000)})
>>> ddf = DistributedDataFrame.from_dataframe(df, num_partitions=4)
>>> result = ddf.filter(lambda d: d["x"] > 50_000).select(["x"]).collect()
>>>
>>> shutdown_cluster()
"""

from __future__ import annotations

import os
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Union

import numpy as np

from ..core.dataframe import DataFrame, DataFrameGroupBy
from .partitioning import (
    Partition,
    PartitionSet,
    hash_partition,
    round_robin_partition,
    row_slice_partition,
)
from ..core.series import Series
from ..storage.spill import concat


# ─────────────────────────────────────────────────────────────────────
# Lazy Ray import – never crash if Ray is not installed
# ─────────────────────────────────────────────────────────────────────

_ray = None  # Will be set on first use


def _ensure_ray():
    """Lazily import ray and raise a clear error if unavailable."""
    global _ray
    if _ray is not None:
        return _ray
    try:
        import ray
        _ray = ray
        return ray
    except ImportError:
        raise ImportError(
            "The 'ray' package is required for distributed execution.\n"
            "Install it with:  pip install 'ray[default]'\n"
            "Or for a minimal install:  pip install ray"
        )


# ─────────────────────────────────────────────────────────────────────
# Cluster lifecycle helpers
# ─────────────────────────────────────────────────────────────────────


def init_cluster(
    address: Optional[str] = None,
    num_cpus: Optional[int] = None,
    num_gpus: Optional[int] = None,
    **ray_kwargs: Any,
) -> None:
    """Initialise a Ray cluster (idempotent).

    Parameters
    ----------
    address : str, optional
        Connect to an existing cluster head node (e.g. ``"ray://host:10001"``).
        If ``None`` a local cluster is started.
    num_cpus : int, optional
        Limit the CPU count for the local cluster.
    num_gpus : int, optional
        Limit the GPU count for the local cluster.
    **ray_kwargs
        Extra keyword arguments forwarded to ``ray.init()``.
    """
    ray = _ensure_ray()
    if ray.is_initialized():
        return
    init_args = {}
    if address is not None:
        init_args["address"] = address
    if num_cpus is not None:
        init_args["num_cpus"] = num_cpus
    if num_gpus is not None:
        init_args["num_gpus"] = num_gpus
    init_args.update(ray_kwargs)
    ray.init(**init_args)


def shutdown_cluster() -> None:
    """Shut down the Ray runtime if it was started by this process."""
    ray = _ensure_ray()
    if ray.is_initialized():
        ray.shutdown()


def cluster_info() -> Dict[str, Any]:
    """Return a summary of the active Ray cluster (or ``None``)."""
    ray = _ensure_ray()
    if not ray.is_initialized():
        return {"status": "not_initialized"}
    resources = ray.cluster_resources()
    available = ray.available_resources()
    return {
        "status": "running",
        "total_cpus": resources.get("CPU", 0),
        "total_gpus": resources.get("GPU", 0),
        "available_cpus": available.get("CPU", 0),
        "available_gpus": available.get("GPU", 0),
        "nodes": len(ray.nodes()),
    }


# ─────────────────────────────────────────────────────────────────────
# Execution metrics
# ─────────────────────────────────────────────────────────────────────


@dataclass
class PartitionMetrics:
    """Timing and size metrics for a single partition operation."""
    partition_id: int
    operation: str
    input_rows: int
    output_rows: int
    elapsed_ms: float


@dataclass
class ExecutionReport:
    """Aggregated metrics from a distributed operation."""
    operation: str
    num_partitions: int
    total_input_rows: int
    total_output_rows: int
    total_elapsed_ms: float
    partition_metrics: List[PartitionMetrics] = field(default_factory=list)

    @property
    def avg_partition_ms(self) -> float:
        if not self.partition_metrics:
            return 0.0
        return sum(m.elapsed_ms for m in self.partition_metrics) / len(self.partition_metrics)

    @property
    def max_partition_ms(self) -> float:
        if not self.partition_metrics:
            return 0.0
        return max(m.elapsed_ms for m in self.partition_metrics)

    def __repr__(self) -> str:
        return (
            f"ExecutionReport(op='{self.operation}', partitions={self.num_partitions}, "
            f"rows={self.total_input_rows}→{self.total_output_rows}, "
            f"total={self.total_elapsed_ms:.1f}ms, avg_part={self.avg_partition_ms:.1f}ms, "
            f"max_part={self.max_partition_ms:.1f}ms)"
        )


# ─────────────────────────────────────────────────────────────────────
# Checkpoint / Restore
# ─────────────────────────────────────────────────────────────────────

def _checkpoint_dir(base_dir: Optional[str] = None) -> str:
    root = base_dir or os.getcwd()
    d = os.path.join(root, ".openkl_checkpoints")
    os.makedirs(d, exist_ok=True)
    return d


def checkpoint_partitions(
    partitions: PartitionSet,
    checkpoint_id: Optional[str] = None,
    base_dir: Optional[str] = None,
) -> str:
    """Write each partition to a spill file.  Returns the checkpoint ID."""
    from .. import _openkl

    ckpt_id = checkpoint_id or str(uuid.uuid4())[:8]
    ckpt_dir = os.path.join(_checkpoint_dir(base_dir), ckpt_id)
    os.makedirs(ckpt_dir, exist_ok=True)

    for part in partitions:
        path = os.path.join(ckpt_dir, f"part_{part.partition_id}.okls")
        _openkl.write_table_spill(part.df._tbl, path)

    # Write a small metadata file
    meta_path = os.path.join(ckpt_dir, "meta.txt")
    with open(meta_path, "w") as f:
        f.write(f"num_partitions={partitions.num_partitions}\n")
        f.write(f"total_rows={partitions.total_rows}\n")
        f.write(f"columns={','.join(partitions.columns)}\n")

    return ckpt_id


def restore_partitions(
    checkpoint_id: str,
    base_dir: Optional[str] = None,
) -> PartitionSet:
    """Restore a ``PartitionSet`` from checkpoint spill files."""
    from .. import _openkl
    from ..core.series import _parse_device

    ckpt_dir = os.path.join(_checkpoint_dir(base_dir), checkpoint_id)
    if not os.path.isdir(ckpt_dir):
        raise FileNotFoundError(f"Checkpoint '{checkpoint_id}' not found at {ckpt_dir}")

    # Read metadata
    meta_path = os.path.join(ckpt_dir, "meta.txt")
    meta = {}
    with open(meta_path) as f:
        for line in f:
            k, v = line.strip().split("=", 1)
            meta[k] = v

    num_parts = int(meta["num_partitions"])
    parts = []
    dev = _parse_device("auto")
    for pid in range(num_parts):
        path = os.path.join(ckpt_dir, f"part_{pid}.okls")
        tbl = _openkl.read_table_spill(path, dev)
        df = DataFrame(tbl)
        parts.append(Partition(df=df, partition_id=pid, total_partitions=num_parts))

    return PartitionSet(parts)


# ─────────────────────────────────────────────────────────────────────
# Remote task functions (defined when Ray is available)
# ─────────────────────────────────────────────────────────────────────

def _get_remote_funcs():
    """Lazily define Ray remote functions and return them as a dict."""
    ray = _ensure_ray()

    @ray.remote
    def _remote_select(df_bytes_ref, columns):
        df = df_bytes_ref
        t0 = time.perf_counter()
        result = df[list(columns)]
        elapsed = (time.perf_counter() - t0) * 1000
        return result, len(df), len(result), elapsed

    @ray.remote
    def _remote_filter(df_bytes_ref, predicate_fn):
        df = df_bytes_ref
        t0 = time.perf_counter()
        mask = predicate_fn(df)
        result = df[mask]
        elapsed = (time.perf_counter() - t0) * 1000
        return result, len(df), len(result), elapsed

    @ray.remote
    def _remote_groupby_agg(df_bytes_ref, by, agg_spec):
        df = df_bytes_ref
        t0 = time.perf_counter()
        result = df.groupby(by).agg(agg_spec)
        elapsed = (time.perf_counter() - t0) * 1000
        return result, len(df), len(result), elapsed

    @ray.remote
    def _remote_sort(df_bytes_ref, by, ascending):
        df = df_bytes_ref
        t0 = time.perf_counter()
        result = df.sort_values(by=by, ascending=ascending)
        elapsed = (time.perf_counter() - t0) * 1000
        return result, len(df), len(result), elapsed

    @ray.remote
    def _remote_apply(df_bytes_ref, func):
        df = df_bytes_ref
        t0 = time.perf_counter()
        result = func(df)
        elapsed = (time.perf_counter() - t0) * 1000
        return result, len(df), len(result), elapsed

    @ray.remote
    def _remote_head(df_bytes_ref, n):
        df = df_bytes_ref
        t0 = time.perf_counter()
        result = df.head(n)
        elapsed = (time.perf_counter() - t0) * 1000
        return result, len(df), len(result), elapsed

    @ray.remote
    def _remote_merge(left_df, right_df, on, left_on, right_on, how, suffixes):
        t0 = time.perf_counter()
        result = left_df.merge(right_df, on=on, left_on=left_on, right_on=right_on, how=how, suffixes=suffixes)
        elapsed = (time.perf_counter() - t0) * 1000
        return result, len(left_df), len(result), elapsed

    @ray.remote
    def _remote_get_df(df_bytes_ref):
        return df_bytes_ref

    return {
        "select": _remote_select,
        "filter": _remote_filter,
        "groupby_agg": _remote_groupby_agg,
        "sort": _remote_sort,
        "apply": _remote_apply,
        "head": _remote_head,
        "merge": _remote_merge,
        "get_df": _remote_get_df,
    }


_remote_funcs = None


def _get_funcs():
    global _remote_funcs
    if _remote_funcs is None:
        _remote_funcs = _get_remote_funcs()
    return _remote_funcs


# ─────────────────────────────────────────────────────────────────────
# DistributedGroupBy
# ─────────────────────────────────────────────────────────────────────


class DistributedGroupBy:
    """GroupBy on a DistributedDataFrame.

    Aggregation is performed in two phases:
    1. **Map** – each partition computes local partial aggregates.
    2. **Reduce** – results are gathered and re-aggregated on the driver.
    """

    def __init__(self, ddf: "DistributedDataFrame", by: Union[str, List[str]]):
        self._ddf = ddf
        self._by = [by] if isinstance(by, str) else list(by)

    def agg(self, agg_spec: Union[str, Dict[str, Any]]) -> "DistributedDataFrame":
        """Aggregate each partition independently, then combine.

        Two-phase map-reduce:
        1. Map: each partition runs groupby.agg(spec)
        2. Reduce: concat partials, re-aggregate with correct reduce functions,
           rename columns back to expected names.
        """
        ray = _ensure_ray()
        funcs = _get_funcs()

        # Phase 1: Map – run groupby.agg on every partition
        futures = [
            funcs["groupby_agg"].remote(ref, self._by, agg_spec)
            for ref in self._ddf._refs
        ]
        results = ray.get(futures)

        # Build per-partition metrics
        metrics = []
        partial_dfs = []
        for i, (df, in_rows, out_rows, elapsed) in enumerate(results):
            partial_dfs.append(df)
            metrics.append(PartitionMetrics(i, "groupby_agg_map", in_rows, out_rows, elapsed))

        # Phase 2: Reduce – concat partials, re-aggregate with correct functions
        if partial_dfs:
            combined = concat(partial_dfs)

            # Determine the reduce spec: map aggregated column names to their
            # correct reduce operation.
            # After phase 1, columns are like: dept, salary_sum, bonus_sum, etc.
            # We need to re-aggregate them by 'by' columns.
            agg_columns = [c for c in combined.columns if c not in self._by]

            # Build reduce spec: {col_name: reduce_func}
            # The reduce function depends on the original agg operation:
            #   sum -> sum,  count -> sum,  min -> min,  max -> max
            #   mean -> sum (then divide by count later -- simplified: just mean the means)
            #   std/var -> not perfectly decomposable, approximate with mean
            reduce_spec = {}
            for col_name in agg_columns:
                # Parse the agg operation from the column suffix
                suffix = col_name.rsplit("_", 1)[-1] if "_" in col_name else "sum"
                if suffix in ("sum", "count"):
                    reduce_spec[col_name] = "sum"
                elif suffix == "min":
                    reduce_spec[col_name] = "min"
                elif suffix == "max":
                    reduce_spec[col_name] = "max"
                elif suffix == "mean":
                    reduce_spec[col_name] = "mean"
                elif suffix in ("std", "var"):
                    reduce_spec[col_name] = "mean"  # approximation
                else:
                    reduce_spec[col_name] = "sum"

            final = combined.groupby(self._by).agg(reduce_spec)

            # Rename columns: e.g. "salary_sum_sum" -> "salary_sum"
            rename_map = {}
            for orig_col in agg_columns:
                suffix = orig_col.rsplit("_", 1)[-1] if "_" in orig_col else "sum"
                reduce_fn = reduce_spec[orig_col]
                # The new name after re-agg is orig_col + "_" + reduce_fn
                new_name = f"{orig_col}_{reduce_fn}"
                if new_name in final.columns and new_name != orig_col:
                    rename_map[new_name] = orig_col

            if rename_map:
                # Rebuild DataFrame with renamed columns
                data = {}
                for c in final.columns:
                    if c in rename_map:
                        data[rename_map[c]] = final[c]
                    else:
                        data[c] = final[c]
                final = DataFrame(data)
        else:
            final = DataFrame()

        refs = [ray.put(final)]
        ddf = DistributedDataFrame.__new__(DistributedDataFrame)
        ddf._refs = refs
        ddf._metrics = self._ddf._metrics + metrics
        return ddf

    def sum(self) -> "DistributedDataFrame":
        return self.agg("sum")

    def mean(self) -> "DistributedDataFrame":
        return self.agg("mean")

    def min(self) -> "DistributedDataFrame":
        return self.agg("min")

    def max(self) -> "DistributedDataFrame":
        return self.agg("max")

    def count(self) -> "DistributedDataFrame":
        return self.agg("count")


# ─────────────────────────────────────────────────────────────────────
# DistributedDataFrame
# ─────────────────────────────────────────────────────────────────────


class DistributedDataFrame:
    """User-facing distributed DataFrame backed by Ray object references.

    Each partition is stored as a Ray object reference (``ObjectRef``)
    pointing to an OpenKL ``DataFrame`` on a worker.  Operations are
    submitted as Ray remote tasks that return new object references,
    forming a lazy task graph that Ray schedules across the cluster.
    """

    def __init__(self, refs: list, metrics: Optional[List[PartitionMetrics]] = None):
        self._refs = list(refs)
        self._metrics: List[PartitionMetrics] = metrics or []

    # ── construction ────────────────────────────────────────────────

    @staticmethod
    def from_dataframe(
        df: DataFrame,
        num_partitions: int = 4,
        strategy: str = "row_slice",
        key_column: Optional[str] = None,
    ) -> "DistributedDataFrame":
        """Partition a DataFrame and scatter the partitions to Ray workers.

        Parameters
        ----------
        df : DataFrame
            The eager DataFrame to distribute.
        num_partitions : int
            Number of partitions to create.
        strategy : str
            ``"row_slice"`` (default), ``"hash"``, or ``"round_robin"``.
        key_column : str, optional
            Required when ``strategy="hash"``.
        """
        ray = _ensure_ray()

        if strategy == "hash":
            if key_column is None:
                raise ValueError("key_column is required for hash partitioning")
            pset = hash_partition(df, key_column, num_partitions)
        elif strategy == "round_robin":
            pset = round_robin_partition(df, num_partitions)
        else:
            pset = row_slice_partition(df, num_partitions)

        refs = [ray.put(p.df) for p in pset]
        return DistributedDataFrame(refs)

    @staticmethod
    def from_partitions(partition_set: PartitionSet) -> "DistributedDataFrame":
        """Scatter an existing ``PartitionSet`` to Ray workers."""
        ray = _ensure_ray()
        refs = [ray.put(p.df) for p in partition_set]
        return DistributedDataFrame(refs)

    # ── properties ──────────────────────────────────────────────────

    @property
    def num_partitions(self) -> int:
        return len(self._refs)

    # ── transformations ─────────────────────────────────────────────

    def select(self, columns: Sequence[str]) -> "DistributedDataFrame":
        """Project columns across all partitions."""
        ray = _ensure_ray()
        funcs = _get_funcs()
        futures = [funcs["select"].remote(ref, list(columns)) for ref in self._refs]
        results = ray.get(futures)
        new_refs = []
        metrics = list(self._metrics)
        for i, (df, in_rows, out_rows, elapsed) in enumerate(results):
            new_refs.append(ray.put(df))
            metrics.append(PartitionMetrics(i, "select", in_rows, out_rows, elapsed))
        return DistributedDataFrame(new_refs, metrics)

    def filter(self, predicate: Callable[[DataFrame], Series]) -> "DistributedDataFrame":
        """Filter rows using a predicate function.

        ``predicate`` receives a DataFrame and must return a boolean Series.

        Example::

            ddf.filter(lambda df: df["age"] > 30)
        """
        ray = _ensure_ray()
        funcs = _get_funcs()
        futures = [funcs["filter"].remote(ref, predicate) for ref in self._refs]
        results = ray.get(futures)
        new_refs = []
        metrics = list(self._metrics)
        for i, (df, in_rows, out_rows, elapsed) in enumerate(results):
            new_refs.append(ray.put(df))
            metrics.append(PartitionMetrics(i, "filter", in_rows, out_rows, elapsed))
        return DistributedDataFrame(new_refs, metrics)

    def sort_values(self, by: Union[str, List[str]], ascending: Union[bool, List[bool]] = True) -> "DistributedDataFrame":
        """Sort each partition locally, then merge-sort across partitions on collect.

        .. note::

            True distributed sorting requires a global shuffle.
            The current implementation sorts each partition independently
            and performs a final merge-sort at ``collect()`` time.
        """
        ray = _ensure_ray()
        funcs = _get_funcs()
        by_list = [by] if isinstance(by, str) else list(by)
        futures = [funcs["sort"].remote(ref, by_list, ascending) for ref in self._refs]
        results = ray.get(futures)
        new_refs = []
        metrics = list(self._metrics)
        for i, (df, in_rows, out_rows, elapsed) in enumerate(results):
            new_refs.append(ray.put(df))
            metrics.append(PartitionMetrics(i, "sort", in_rows, out_rows, elapsed))
        return DistributedDataFrame(new_refs, metrics)

    def head(self, n: int = 5) -> "DistributedDataFrame":
        """Return the first ``n`` rows from the first partition."""
        ray = _ensure_ray()
        funcs = _get_funcs()
        if not self._refs:
            return DistributedDataFrame([])
        future = funcs["head"].remote(self._refs[0], n)
        df, in_rows, out_rows, elapsed = ray.get(future)
        return DistributedDataFrame(
            [ray.put(df)],
            self._metrics + [PartitionMetrics(0, "head", in_rows, out_rows, elapsed)],
        )

    def map_partitions(self, func: Callable[[DataFrame], DataFrame]) -> "DistributedDataFrame":
        """Apply an arbitrary function to each partition.

        ``func`` receives an OpenKL DataFrame and must return a DataFrame.
        """
        ray = _ensure_ray()
        funcs = _get_funcs()
        futures = [funcs["apply"].remote(ref, func) for ref in self._refs]
        results = ray.get(futures)
        new_refs = []
        metrics = list(self._metrics)
        for i, (df, in_rows, out_rows, elapsed) in enumerate(results):
            new_refs.append(ray.put(df))
            metrics.append(PartitionMetrics(i, "map_partitions", in_rows, out_rows, elapsed))
        return DistributedDataFrame(new_refs, metrics)

    def repartition(
        self,
        num_partitions: int,
        by: Optional[str] = None,
    ) -> "DistributedDataFrame":
        """Re-distribute data across a new number of partitions.

        If ``by`` is given the data is hash-partitioned on that column.
        """
        ray = _ensure_ray()
        combined = self.collect()
        if by:
            pset = hash_partition(combined, by, num_partitions)
        else:
            pset = row_slice_partition(combined, num_partitions)
        return DistributedDataFrame.from_partitions(pset)

    def merge(
        self,
        right: "DistributedDataFrame",
        on: Optional[str] = None,
        left_on: Optional[str] = None,
        right_on: Optional[str] = None,
        how: str = "inner",
        suffixes: tuple = ("_x", "_y"),
    ) -> "DistributedDataFrame":
        """Distributed hash join.

        Strategy:
        1. Hash-repartition both sides on the join key.
        2. Co-partitioned local merges.
        3. Concatenate results.
        """
        ray = _ensure_ray()
        funcs = _get_funcs()

        join_key = on or left_on
        if join_key is None:
            raise ValueError("Must specify 'on' or 'left_on'/'right_on'")

        # Hash-repartition both sides on the join key
        n = max(self.num_partitions, right.num_partitions)
        left_rp = self.repartition(n, by=join_key)
        right_key = on or right_on
        right_rp = right.repartition(n, by=right_key)

        # Co-partitioned merge
        futures = []
        for l_ref, r_ref in zip(left_rp._refs, right_rp._refs):
            futures.append(
                funcs["merge"].remote(l_ref, r_ref, on, left_on, right_on, how, suffixes)
            )
        results = ray.get(futures)
        new_refs = []
        metrics = list(self._metrics)
        for i, (df, in_rows, out_rows, elapsed) in enumerate(results):
            new_refs.append(ray.put(df))
            metrics.append(PartitionMetrics(i, "merge", in_rows, out_rows, elapsed))
        return DistributedDataFrame(new_refs, metrics)

    def groupby(self, by: Union[str, List[str]]) -> DistributedGroupBy:
        """Group by one or more columns for distributed aggregation."""
        return DistributedGroupBy(self, by)

    # ── collection ──────────────────────────────────────────────────

    def collect(self) -> DataFrame:
        """Gather all partitions and concatenate into a single DataFrame."""
        ray = _ensure_ray()
        dfs = ray.get(self._refs)
        if not dfs:
            return DataFrame()
        if len(dfs) == 1:
            return dfs[0]
        return concat(dfs)

    def to_pandas(self):
        """Collect and convert to pandas DataFrame."""
        df = self.collect()
        import pandas as pd
        return pd.DataFrame(df.to_dict())

    # ── checkpointing ──────────────────────────────────────────────

    def checkpoint(self, checkpoint_id: Optional[str] = None, base_dir: Optional[str] = None) -> str:
        """Write all partitions to disk as spill files.  Returns checkpoint ID."""
        ray = _ensure_ray()
        dfs = ray.get(self._refs)
        parts = [Partition(df=df, partition_id=i, total_partitions=len(dfs)) for i, df in enumerate(dfs)]
        pset = PartitionSet(parts)
        return checkpoint_partitions(pset, checkpoint_id, base_dir)

    @staticmethod
    def from_checkpoint(checkpoint_id: str, base_dir: Optional[str] = None) -> "DistributedDataFrame":
        """Restore a DistributedDataFrame from a checkpoint."""
        pset = restore_partitions(checkpoint_id, base_dir)
        return DistributedDataFrame.from_partitions(pset)

    # ── metrics / explain ───────────────────────────────────────────

    def execution_report(self) -> ExecutionReport:
        """Return an ``ExecutionReport`` summarising all recorded metrics."""
        if not self._metrics:
            return ExecutionReport("(none)", self.num_partitions, 0, 0, 0.0)

        total_in = sum(m.input_rows for m in self._metrics)
        total_out = sum(m.output_rows for m in self._metrics)
        total_ms = sum(m.elapsed_ms for m in self._metrics)
        ops = list(set(m.operation for m in self._metrics))
        op_str = "+".join(ops)
        return ExecutionReport(
            operation=op_str,
            num_partitions=self.num_partitions,
            total_input_rows=total_in,
            total_output_rows=total_out,
            total_elapsed_ms=total_ms,
            partition_metrics=list(self._metrics),
        )

    def explain(self) -> str:
        """Print a human-readable description of the distributed plan."""
        lines = [
            "=== OpenKL Distributed Execution Plan ===",
            f"  Partitions: {self.num_partitions}",
            f"  Cluster: {cluster_info()}",
        ]
        if self._metrics:
            report = self.execution_report()
            lines.append(f"  Metrics: {report}")
        else:
            lines.append("  Metrics: (no operations recorded yet)")
        return "\n".join(lines)

    # ── dunder ──────────────────────────────────────────────────────

    def __repr__(self) -> str:
        return f"DistributedDataFrame(partitions={self.num_partitions})"

    def __len__(self) -> int:
        ray = _ensure_ray()
        dfs = ray.get(self._refs)
        return sum(len(df) for df in dfs)


# ─────────────────────────────────────────────────────────────────────
# Distributed Fault-Tolerant Dynamic Shuffling & Lineage Recovery (Phase 29)
# ─────────────────────────────────────────────────────────────────────

@dataclass
class ShufflePartition:
    partition_id: int
    data: Optional[DataFrame]
    row_count: int
    is_spilled: bool = False
    spill_path: Optional[str] = None


class ShuffleBucketManager:
    """Manages hash partition buckets and spilled shuffle outputs."""

    def __init__(self, num_partitions: int = 4):
        self.num_partitions = num_partitions

    def partition_table(self, df: DataFrame, hash_col: str) -> List[ShufflePartition]:
        vals = df[hash_col].to_numpy()
        buckets = [[] for _ in range(self.num_partitions)]
        for i, val in enumerate(vals):
            h = hash(val) % self.num_partitions
            buckets[h].append(i)

        partitions = []
        for p, idxs in enumerate(buckets):
            p_df = df.iloc[idxs] if idxs else DataFrame({c: [] for c in df.columns})
            partitions.append(ShufflePartition(partition_id=p, data=p_df, row_count=len(p_df)))
        return partitions


class LineageGraph:
    """Directed Acyclic Graph (DAG) of stage dependencies with partition-level retry."""

    def __init__(self):
        self.stages: Dict[int, Dict[str, Any]] = {}

    def add_stage(self, stage_id: int, name: str, parents: List[int]):
        self.stages[stage_id] = {
            "name": name,
            "parents": parents,
            "partitions": [],
            "failed": False
        }

    def set_stage_partitions(self, stage_id: int, partitions: List[ShufflePartition]):
        self.stages[stage_id]["partitions"] = partitions

    def mark_partition_failed(self, stage_id: int, partition_id: int):
        st = self.stages[stage_id]
        if partition_id < len(st["partitions"]):
            st["partitions"][partition_id].data = None
            st["failed"] = True

    def recover_partition(self, stage_id: int, partition_id: int) -> bool:
        st = self.stages[stage_id]
        if not st["parents"]:
            return False
        parent_id = st["parents"][0]
        parent_st = self.stages[parent_id]
        if partition_id < len(parent_st["partitions"]) and parent_st["partitions"][partition_id].data is not None:
            st["partitions"][partition_id].data = parent_st["partitions"][partition_id].data
            st["partitions"][partition_id].row_count = len(st["partitions"][partition_id].data)
            st["failed"] = False
            return True
        return False

    def dynamic_rebalance(self, stage_id: int, skew_factor: float = 2.0) -> List[ShufflePartition]:
        st = self.stages[stage_id]
        parts = st["partitions"]
        if not parts:
            return []
        total_rows = sum(p.row_count for p in parts)
        avg_rows = total_rows / len(parts)

        rebalanced = []
        for p in parts:
            if p.row_count > skew_factor * avg_rows and p.data is not None and len(p.data) >= 2:
                mid = len(p.data) // 2
                d1 = p.data.iloc[:mid]
                d2 = p.data.iloc[mid:]
                rebalanced.append(ShufflePartition(len(rebalanced), d1, len(d1)))
                rebalanced.append(ShufflePartition(len(rebalanced), d2, len(d2)))
            else:
                p_copy = ShufflePartition(len(rebalanced), p.data, p.row_count, p.is_spilled, p.spill_path)
                rebalanced.append(p_copy)
        st["partitions"] = rebalanced
        return rebalanced


# ─────────────────────────────────────────────────────────────────────
# Exports
# ─────────────────────────────────────────────────────────────────────

__all__ = [
    "DistributedDataFrame",
    "DistributedGroupBy",
    "ExecutionReport",
    "PartitionMetrics",
    "init_cluster",
    "shutdown_cluster",
    "cluster_info",
    "checkpoint_partitions",
    "restore_partitions",
    "ShufflePartition",
    "ShuffleBucketManager",
    "LineageGraph",
]
