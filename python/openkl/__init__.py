"""
OpenKL: Hardware-accelerated columnar data engine.
"""

# 1. Load native C++ binary module FIRST to prevent circular imports
try:
    from . import _openkl
except ImportError:
    import _openkl

from ._openkl import (
    DataType,
    DeviceType,
    Buffer,
    Column,
    Table,
    is_metal_available,
    is_cuda_available,
    get_device_info,
    sum,
    mean,
    min,
    max,
    var,
    std,
    abs,
    sqrt,
    exp,
    log,
    cumsum,
    add,
    subtract,
    multiply,
    divide,
    modulo,
    power,
    add_scalar,
    subtract_scalar,
    rsubtract_scalar,
    multiply_scalar,
    divide_scalar,
    rdivide_scalar,
    modulo_scalar,
    power_scalar,
    rpower_scalar,
    greater_than,
    greater_equal,
    less_than,
    less_equal,
    equal,
    not_equal,
    bitwise_and,
    bitwise_or,
    bitwise_xor,
    bitwise_not,
    filter,
    JoinType,
    AggType,
    take,
    argsort,
    sort,
    merge as _merge_raw
)

# 2. Load Python Series and DataFrame wrappers
from .series import Series, Categorical, StringAccessor
from .dataframe import DataFrame, DataFrameGroupBy, SeriesGroupBy

def merge(left, right, on=None, left_on=None, right_on=None, how="inner", suffixes=("_x", "_y")):
    """Merge DataFrame or Table objects with database-style join."""
    if isinstance(left, DataFrame):
        return left.merge(right, on=on, left_on=left_on, right_on=right_on, how=how, suffixes=suffixes)
    raise TypeError("left must be an OpenKL DataFrame")


# 3. Load High-Performance Streaming File I/O
from .io import (
    read_csv,
    to_csv,
    read_parquet,
    to_parquet,
    from_arrow,
    to_arrow
)

# 4. Load Embedded SQL Query Engine & Database Interoperability
from .sql import (
    sql,
    read_sql,
    to_sql
)

# 5. Load Lazy Evaluation & Symbolic Expression Engine
from .expr import (
    Expr,
    col,
    lit
)

from .lazy import (
    LazyFrame,
    LazyGroupBy,
    scan_csv,
    scan_parquet
)

# 6. Load Out-of-Core Spill-to-Disk & Streaming Pipeline
from .spill import (
    read_spill,
    to_spill,
    concat,
    iter_csv_batches,
    iter_parquet_batches
)

# 7. Load Temporal Engine & Time-Series Analytics
from .temporal import (
    to_datetime,
    merge_asof,
    DatetimeProperties,
    Resampler,
    parse_duration_to_nanos
)

# 8. Load Core Partitioning Engine (no external deps)
from .partitioning import (
    Partition,
    PartitionSet,
    row_slice_partition,
    hash_partition,
    round_robin_partition,
)

# 9. JIT Compilation & Custom Python UDF Execution
from .jit import (
    jit,
    transpile_to_msl,
    apply_series_udf,
    apply_dataframe_rows,
)

# 10. Distributed Execution (lazy import – requires 'ray')
#     Usage: from openkl.distributed import DistributedDataFrame, init_cluster

# 11. Modern Cloud Lakehouse Connectors (Delta Lake & Apache Iceberg)
from .lakehouse import (
    read_delta,
    scan_delta,
    to_delta,
    read_iceberg,
    scan_iceberg,
)

# 12. Multi-GPU Parallelism & Hardware Device Orchestration
from .multi_gpu import (
    get_available_devices,
    get_accelerator_count,
    multi_gpu_sum,
    multi_gpu_add,
    scatter,
    gather,
)

# 13. GPUDirect Storage & NVMe Direct Streaming (Phase 18)
from .nvme_stream import (
    NVMeStreamReader,
    stream_nvme,
    write_nvme,
    generate_benchmark_dataset,
    run_tpch_q6_nvme,
)

# 14. AI & LLM Native Vector Analytics (Phase 19)
from .vector import (
    from_vectors,
    VectorIndex,
    VectorAccessor,
)

# 15. Enterprise Drop-In Pandas API Compatibility (Phase 17)
from .pandas_compat import (
    enable_pandas_compat,
    disable_pandas_compat,
    is_pandas_compat_enabled,
    to_pandas,
    from_pandas,
    isna,
    isnull,
    notna,
    notnull,
    concat,
)

# 16. Enterprise Lakehouse Catalogs & ACID Merge (Phase 20)
from .catalog import (
    CatalogTable,
    BaseCatalog,
    UnityCatalog,
    AWSGlueCatalog,
    PolarisCatalog,
    MergeBuilder,
    merge_into,
)

# 17. Apache Arrow Flight SQL Remote Server (Phase 21)
from .flight import (
    FlightSQLServer,
    FlightSQLClient,
    MemoryGovernor,
    connect as flight_connect,
)

# 18. Real-Time Event Streaming & Kafka Micro-Batching (Phase 22)
from .streaming import (
    StreamEvent,
    StreamingTable,
    StreamWindowGroup,
    parse_time_duration_ns,
)

__version__ = "0.1.0"
__all__ = [
    "Series",
    "DataFrame",
    "DataType",
    "DeviceType",
    "Buffer",
    "Column",
    "Table",
    "is_metal_available",
    "is_cuda_available",
    "get_device_info",
    "sum",
    "mean",
    "min",
    "max",
    "var",
    "std",
    "abs",
    "sqrt",
    "exp",
    "log",
    "cumsum",
    "add",
    "subtract",
    "multiply",
    "divide",
    "modulo",
    "power",
    "add_scalar",
    "subtract_scalar",
    "rsubtract_scalar",
    "multiply_scalar",
    "divide_scalar",
    "rdivide_scalar",
    "modulo_scalar",
    "power_scalar",
    "rpower_scalar",
    "greater_than",
    "greater_equal",
    "less_than",
    "less_equal",
    "equal",
    "not_equal",
    "bitwise_and",
    "bitwise_or",
    "bitwise_xor",
    "bitwise_not",
    "filter",
    "read_csv",
    "to_csv",
    "read_parquet",
    "to_parquet",
    "from_arrow",
    "to_arrow",
    "JoinType",
    "AggType",
    "take",
    "argsort",
    "sort",
    "merge",
    "DataFrameGroupBy",
    "SeriesGroupBy",
    "Categorical",
    "StringAccessor",
    "sql",
    "read_sql",
    "to_sql",
    "LazyFrame",
    "LazyGroupBy",
    "Expr",
    "col",
    "lit",
    "scan_csv",
    "scan_parquet",
    "read_spill",
    "to_spill",
    "concat",
    "iter_csv_batches",
    "iter_parquet_batches",
    "to_datetime",
    "merge_asof",
    # Partitioning
    "Partition",
    "PartitionSet",
    "row_slice_partition",
    "hash_partition",
    "round_robin_partition",
    # JIT Compilation & Custom UDFs
    "jit",
    "transpile_to_msl",
    "apply_series_udf",
    "apply_dataframe_rows",
    # Modern Lakehouse Connectors (Delta & Iceberg)
    "read_delta",
    "scan_delta",
    "to_delta",
    "read_iceberg",
    "scan_iceberg",
    # Multi-GPU Parallelism & Hardware Device Orchestration
    "get_available_devices",
    "get_accelerator_count",
    "multi_gpu_sum",
    "multi_gpu_add",
    "scatter",
    "gather",
    # GPUDirect Storage & NVMe Direct Streaming (Phase 18)
    "NVMeStreamReader",
    "stream_nvme",
    "write_nvme",
    "generate_benchmark_dataset",
    "run_tpch_q6_nvme",
    # AI & LLM Native Vector Analytics (Phase 19)
    "from_vectors",
    "VectorIndex",
    "VectorAccessor",
    # Enterprise Drop-In Pandas API Compatibility (Phase 17)
    "enable_pandas_compat",
    "disable_pandas_compat",
    "is_pandas_compat_enabled",
    "to_pandas",
    "from_pandas",
    "isna",
    "isnull",
    "notna",
    "notnull",
    # Enterprise Lakehouse Catalogs & ACID Merge (Phase 20)
    "CatalogTable",
    "BaseCatalog",
    "UnityCatalog",
    "AWSGlueCatalog",
    "PolarisCatalog",
    "MergeBuilder",
    "merge_into",
    # Arrow Flight SQL Remote Server (Phase 21)
    "FlightSQLServer",
    "FlightSQLClient",
    "MemoryGovernor",
    "flight_connect",
    # Real-Time Event Streaming & Kafka Micro-Batching (Phase 22)
    "StreamEvent",
    "StreamingTable",
    "StreamWindowGroup",
    "parse_time_duration_ns",
]

