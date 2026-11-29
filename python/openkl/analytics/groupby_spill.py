"""
OpenKL spillable GroupBy (radix/hash aggregator).

Bounds the memory used by the aggregation state, not by the input:
- Radix-partitions keys (default 256 partitions).
- Spills partition state to temporary files once ``max_in_memory_keys`` is exceeded.
- Re-aggregates spilled partitions in a second pass.

The input DataFrame must already be in memory. This is not an end-to-end
larger-than-RAM path; see ``docs/big_data.rst`` and
``docs/out_of_core_architecture.rst``.
"""

from typing import Union, List, Dict, Tuple, Optional, Any
from .. import _openkl


def groupby_spill(
    df: Any,
    by: Union[str, List[str]],
    agg: Dict[str, Union[str, List[str]]],
    max_in_memory_keys: int = 10000,
    num_radix_bits: int = 8,
    spill_dir: str = "",
    cleanup_temp: bool = True
) -> Any:
    """
    Perform an out-of-core spillable GroupBy aggregation on DataFrame.

    Parameters
    ----------
    df : DataFrame
        Input OpenKL DataFrame.
    by : str or List[str]
        Column name or list of column names to group by.
    agg : Dict[str, Union[str, List[str]]]
        Dictionary mapping column names to aggregation operators ('sum', 'mean', 'min', 'max', 'count').
    max_in_memory_keys : int, default 10000
        Maximum unique keys to retain in RAM before spilling partition state to disk.
    num_radix_bits : int, default 8
        Number of radix bits (8 bits = 256 buckets) for L3-cache-resident partitioning.
    spill_dir : str, default ""
        Directory to write spill files (empty = system temp directory).
    cleanup_temp : bool, default True
        Whether to delete temporary spill files after completion.
    """
    from ..core.dataframe import DataFrame

    if not isinstance(df, DataFrame):
        raise TypeError("df must be an OpenKL DataFrame")

    group_keys = [by] if isinstance(by, str) else list(by)

    # Normalize agg specs into list of (col_name, agg_op, out_name)
    specs: List[Tuple[str, str, str]] = []
    for col_name, op in agg.items():
        if isinstance(op, str):
            specs.append((str(col_name), str(op).lower(), f"{col_name}_{op}"))
        elif isinstance(op, (list, tuple)):
            for single_op in op:
                specs.append((str(col_name), str(single_op).lower(), f"{col_name}_{single_op}"))

    res_tbl = _openkl.spillable_groupby_agg(
        df._tbl,
        group_keys,
        specs,
        max_in_memory_keys=max_in_memory_keys,
        num_radix_bits=num_radix_bits,
        spill_dir=spill_dir,
        cleanup_temp=cleanup_temp
    )
    return DataFrame(res_tbl, device=df._device)
