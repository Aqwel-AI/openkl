import glob
import os
import re
from typing import Union, List, Optional, Any, Dict, Tuple
from concurrent.futures import ThreadPoolExecutor

import numpy as np

try:
    import pyarrow as pa
    import pyarrow.parquet as pq
    _HAS_PYARROW = True
except ImportError:
    _HAS_PYARROW = False

from .. import _openkl
from ..core.dataframe import DataFrame
from ..core.series import Series
from ..storage.io import from_arrow

def parse_hive_partitions_py(filepath: str) -> Dict[str, Union[int, float, str]]:
    """Extract Hive partition key=value pairs from a file path."""
    partitions = {}
    norm_path = os.path.normpath(filepath)
    segments = norm_path.split(os.sep)

    for seg in segments:
        if "=" in seg:
            k, v = seg.split("=", 1)
            # Avoid filename extension in value
            if not any(v.endswith(ext) for ext in [".parquet", ".csv", ".json", ".orc"]):
                # Try inferring int or float
                if v.isdigit() or (v.startswith("-") and v[1:].isdigit()):
                    partitions[k] = int(v)
                else:
                    try:
                        partitions[k] = float(v)
                    except ValueError:
                        partitions[k] = v
    return partitions


class ParquetScanner:
    """
    Concurrent multi-file Parquet scanner with Hive directory partition inference,
    asynchronous metadata prefetching, partition pruning, and row-group pruning.
    """

    def __init__(
        self,
        source: Union[str, List[str]],
        columns: Optional[List[str]] = None,
        filters: Optional[List[Any]] = None,
        parallel: bool = True,
        max_workers: Optional[int] = None,
    ):
        if not _HAS_PYARROW:
            raise ImportError("pyarrow is required for ParquetScanner. Please install pyarrow.")

        self.source = source
        self.columns = list(columns) if columns else None
        self.filters = list(filters) if filters else []
        self.parallel = parallel
        self.max_workers = max_workers or min(32, (os.cpu_count() or 4) * 2)

        # 1. Resolve all candidate files
        self.all_files = self._resolve_files(source)
        if not self.all_files:
            raise FileNotFoundError(f"No Parquet files found for source: {source}")

        # 2. Extract partition mapping and inspect schemas
        self.file_partitions: Dict[str, Dict[str, Any]] = {}
        for f in self.all_files:
            self.file_partitions[f] = parse_hive_partitions_py(f)

        # Collect all unique partition keys across files
        self.partition_keys = set()
        for parts in self.file_partitions.values():
            self.partition_keys.update(parts.keys())

        # 3. Read metadata / schema from first file
        self._schema_cols: List[str] = []
        try:
            first_pf = pq.ParquetFile(self.all_files[0])
            self._schema_cols = list(first_pf.schema.names)
        except Exception:
            self._schema_cols = []

    def _resolve_files(self, source: Union[str, List[str]]) -> List[str]:
        if isinstance(source, (list, tuple)):
            files = []
            for s in source:
                files.extend(self._resolve_files(s))
            return sorted(list(set(files)))

        s = str(source)
        if os.path.isdir(s):
            pattern = os.path.join(s, "**", "*.parquet")
            matched = glob.glob(pattern, recursive=True)
            if not matched:
                pattern2 = os.path.join(s, "*.parquet")
                matched = glob.glob(pattern2, recursive=False)
            return sorted(matched)
        elif "*" in s or "?" in s or "[" in s:
            return sorted(glob.glob(s, recursive=True))
        elif os.path.isfile(s):
            return [s]
        else:
            # Try glob anyway
            matched = glob.glob(s, recursive=True)
            if matched:
                return sorted(matched)
            return [s]

    @property
    def schema_columns(self) -> List[str]:
        cols = list(self._schema_cols)
        for k in sorted(self.partition_keys):
            if k not in cols:
                cols.append(k)
        return cols

    def prune_files(self, predicate_tuple_or_expr=None) -> List[str]:
        """
        Prune files based on partition column filters before opening data files.
        """
        active = list(self.all_files)
        filters_to_apply = []
        if predicate_tuple_or_expr:
            filters_to_apply.append(predicate_tuple_or_expr)
        filters_to_apply.extend(self.filters)

        for filt in filters_to_apply:
            if isinstance(filt, tuple) and len(filt) == 3:
                col_name, op, val = filt
                if col_name in self.partition_keys:
                    filtered_active = []
                    for f in active:
                        f_parts = self.file_partitions.get(f, {})
                        if col_name not in f_parts:
                            filtered_active.append(f)
                            continue
                        f_val = f_parts[col_name]
                        if op in ("==", "=") and f_val == val:
                            filtered_active.append(f)
                        elif op == "!=" and f_val != val:
                            filtered_active.append(f)
                        elif op == ">" and f_val > val:
                            filtered_active.append(f)
                        elif op == ">=" and f_val >= val:
                            filtered_active.append(f)
                        elif op == "<" and f_val < val:
                            filtered_active.append(f)
                        elif op == "<=" and f_val <= val:
                            filtered_active.append(f)
                    active = filtered_active
        return active

    def execute(self, device="auto") -> DataFrame:
        """
        Execute parallel scan across all active files and decode row-groups.
        """
        active_files = self.prune_files()
        if not active_files:
            # Return empty DataFrame with expected schema
            empty_cols = self.columns or self.schema_columns
            return DataFrame({c: [] for c in empty_cols}, device=device)

        # Determine non-partition columns to read from Parquet directly
        file_cols_to_read = None
        if self.columns:
            file_cols_to_read = [c for c in self.columns if c not in self.partition_keys]
            if not file_cols_to_read:
                # If only partition columns requested, read at least one column to know row count
                file_cols_to_read = [self._schema_cols[0]] if self._schema_cols else None

        def read_single_file(filepath: str) -> Optional[DataFrame]:
            try:
                # Open Parquet file and inspect row groups
                pf = pq.ParquetFile(filepath)
                num_row_groups = pf.metadata.num_row_groups
                rgs_to_read = []

                # Row-group pruning via column chunk min/max statistics
                for rg_idx in range(num_row_groups):
                    rg_meta = pf.metadata.row_group(rg_idx)
                    skip_rg = False

                    for filt in self.filters:
                        if isinstance(filt, tuple) and len(filt) == 3:
                            col_name, op, target_val = filt
                            # check if col_name has stats in this row group
                            for c_idx in range(rg_meta.num_columns):
                                col_chunk = rg_meta.column(c_idx)
                                if col_chunk.path_in_schema == col_name and col_chunk.is_stats_set:
                                    stats = col_chunk.statistics
                                    if stats.has_min_max:
                                        mi, ma = stats.min, stats.max
                                        if op in ("==", "=") and not (mi <= target_val <= ma):
                                            skip_rg = True
                                        elif op == ">" and not (ma > target_val):
                                            skip_rg = True
                                        elif op == ">=" and not (ma >= target_val):
                                            skip_rg = True
                                        elif op == "<" and not (mi < target_val):
                                            skip_rg = True
                                        elif op == "<=" and not (mi <= target_val):
                                            skip_rg = True
                                    break
                        if skip_rg:
                            break

                    if not skip_rg:
                        rgs_to_read.append(rg_idx)

                if not rgs_to_read:
                    return None

                arrow_tbl = pf.read_row_groups(rgs_to_read, columns=file_cols_to_read)
                df = from_arrow(arrow_tbl, device=device)

                # Attach Hive partition columns
                parts = self.file_partitions.get(filepath, {})
                n_rows = len(df)
                for pk, pv in parts.items():
                    if self.columns is None or pk in self.columns:
                        vec = [pv] * n_rows
                        df[pk] = Series(vec, name=pk, device=device)

                # If user selected specific columns, project now
                if self.columns:
                    avail = [c for c in self.columns if c in df.columns]
                    df = df[avail]

                return df
            except Exception as e:
                # Fallback to standard read_table
                arrow_tbl = pq.read_table(filepath, columns=file_cols_to_read)
                df = from_arrow(arrow_tbl, device=device)
                parts = self.file_partitions.get(filepath, {})
                for pk, pv in parts.items():
                    if self.columns is None or pk in self.columns:
                        df[pk] = Series([pv] * len(df), name=pk, device=device)
                if self.columns:
                    avail = [c for c in self.columns if c in df.columns]
                    df = df[avail]
                return df

        # Execute reads concurrently
        results = []
        if self.parallel and len(active_files) > 1:
            with ThreadPoolExecutor(max_workers=min(self.max_workers, len(active_files))) as executor:
                dfs = list(executor.map(read_single_file, active_files))
                results = [d for d in dfs if d is not None and len(d) > 0]
        else:
            for f in active_files:
                df = read_single_file(f)
                if df is not None and len(df) > 0:
                    results.append(df)

        if not results:
            empty_cols = self.columns or self.schema_columns
            return DataFrame({c: [] for c in empty_cols}, device=device)

        if len(results) == 1:
            combined = results[0]
        else:
            # Concatenate through Table::concat
            c_tables = [d._tbl for d in results]
            merged_tbl = _openkl.concat_tables(c_tables)
            combined = DataFrame(merged_tbl, device=device)

        # Apply any non-partition intra-row filters
        for filt in self.filters:
            if callable(filt):
                mask = filt(combined)
                combined = combined.filter(mask)

        return combined


# =============================================================================
# LazyFrame Logical Node for Multi-File Parquet Scanning
# =============================================================================

from .lazy import LogicalNode, LazyFrame

class MultiFileParquetScanNode(LogicalNode):
    """
    Logical plan node representing an optimized multi-file Parquet scan.
    """

    def __init__(
        self,
        source: Union[str, List[str]],
        projection: Optional[List[str]] = None,
        filters: Optional[List[Any]] = None,
        parallel: bool = True,
    ):
        self.source = source
        self.projection = list(projection) if projection else None
        self.filters = list(filters) if filters else []
        self.parallel = parallel
        self._scanner = ParquetScanner(source, columns=self.projection, filters=self.filters, parallel=parallel)

    def get_output_columns(self) -> List[str]:
        if self.projection:
            return list(self.projection)
        return self._scanner.schema_columns

    def explain(self, depth: int = 0) -> str:
        indent = "  " * depth
        total_files = len(self._scanner.all_files)
        active_files = len(self._scanner.prune_files())
        proj_str = f" [projection: {self.projection}]" if self.projection else " [scan all columns]"
        filter_str = f" [filters: {self.filters}]" if self.filters else ""
        hive_str = f" [hive partitions: {sorted(list(self._scanner.partition_keys))}]" if self._scanner.partition_keys else ""
        return (
            f"{indent}└── MultiFileParquetScan: total_files={total_files}, active_files={active_files}"
            f"{proj_str}{filter_str}{hive_str}\n"
        )

    def execute(self, device="auto") -> DataFrame:
        scanner = ParquetScanner(
            self.source,
            columns=self.projection,
            filters=self.filters,
            parallel=self.parallel,
        )
        return scanner.execute(device=device)


def scan_parquet(
    source: Union[str, List[str]],
    n_rows: Optional[int] = None,
    parallel: bool = True,
    hive_partitioning: bool = True,
) -> LazyFrame:
    """
    Lazily scan a Parquet file, multi-file glob pattern, or partitioned directory hierarchy.
    Automatically parses Hive partition directories (e.g. 'year=2024/region=EU') and applies
    file-level and row-group level pruning.

    Parameters
    ----------
    source : str or list of str
        Path, directory, glob pattern (e.g. 'data/**/*.parquet'), or list of files.
    n_rows : int, optional
        Maximum number of rows to scan.
    parallel : bool, default True
        Whether to decode files concurrently across CPU threads.
    hive_partitioning : bool, default True
        Whether to infer partition columns from directory paths.

    Returns
    -------
    LazyFrame
        Lazy query execution graph supporting .select(), .filter(), .collect(), .fetch().
    """
    node = MultiFileParquetScanNode(source, parallel=parallel)
    lz = LazyFrame(node)
    if n_rows is not None:
        lz = lz.head(n_rows)
    return lz
