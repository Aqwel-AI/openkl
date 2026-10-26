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
from .core.series import Series, Categorical, StringAccessor
from .core.dataframe import DataFrame, DataFrameGroupBy, SeriesGroupBy, Vector
VectorColumn = getattr(_openkl, "VectorColumn", None)

def merge(left, right, on=None, left_on=None, right_on=None, how="inner", suffixes=("_x", "_y")):
    """Merge DataFrame or Table objects with database-style join."""
    if isinstance(left, DataFrame):
        return left.merge(right, on=on, left_on=left_on, right_on=right_on, how=how, suffixes=suffixes)
    raise TypeError("left must be an OpenKL DataFrame")


# 3. Load High-Performance Streaming File I/O
from .storage.io import (
    read_csv,
    to_csv,
    read_parquet,
    to_parquet,
    from_arrow,
    to_arrow
)

# 4. Load Embedded SQL Query Engine & Database Interoperability
from .analytics.sql import (
    sql,
    read_sql,
    to_sql
)

# 5. Load Lazy Evaluation & Symbolic Expression Engine
from .analytics.expr import (
    Expr,
    col,
    lit,
    when,
    select,
    with_columns
)

from .analytics.lazy import (
    LazyFrame,
    LazyGroupBy,
    scan_csv,
    scan_parquet
)
from .analytics.scan import (
    ParquetScanner
)

# 6. Load Out-of-Core Spill-to-Disk & Streaming Pipeline
from .storage.spill import (
    read_spill,
    to_spill,
    concat,
    iter_csv_batches,
    iter_parquet_batches
)

# 7. Load Temporal Engine & Time-Series Analytics
from .analytics.temporal import (
    to_datetime,
    merge_asof,
    DatetimeProperties,
    parse_duration_to_nanos
)
from .analytics.resample import (
    Resampler,
    TimeRolling
)

# 8. Load Core Partitioning Engine (no external deps)
from .distributed.partitioning import (
    Partition,
    PartitionSet,
    row_slice_partition,
    hash_partition,
    round_robin_partition,
)

# 9. JIT Compilation & Custom Python UDF Execution
from .compute.jit import (
    jit,
    transpile_to_msl,
    apply_series_udf,
    apply_dataframe_rows,
)

# 10. Distributed Execution (lazy import – requires 'ray')
#     Usage: from openkl.distributed import DistributedDataFrame, init_cluster

# 11. Modern Cloud Lakehouse Connectors (Delta Lake & Apache Iceberg)
from .storage.lakehouse import (
    read_delta,
    scan_delta,
    to_delta,
    read_iceberg,
    scan_iceberg,
)

# 12. Multi-GPU Parallelism & Hardware Device Orchestration
from .compute.multi_gpu import (
    get_available_devices,
    get_accelerator_count,
    multi_gpu_sum,
    multi_gpu_add,
    scatter,
    gather,
)

# 13. GPUDirect Storage & NVMe Direct Streaming (Phase 18)
from .storage.nvme_stream import (
    NVMeStreamReader,
    stream_nvme,
    write_nvme,
    generate_benchmark_dataset,
    run_tpch_q6_nvme,
)

# 14. AI & LLM Native Vector Analytics (Phase 19)
from .ai.vector import (
    from_vectors,
    VectorIndex,
    VectorAccessor,
)

# 15. Enterprise Drop-In Pandas API Compatibility (Phase 17)
from .analytics.pandas_compat import (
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
from .storage.catalog import (
    CatalogTable,
    BaseCatalog,
    UnityCatalog,
    AWSGlueCatalog,
    PolarisCatalog,
    MergeBuilder,
    merge_into,
)

# 17. Apache Arrow Flight SQL Remote Server (Phase 21)
from .storage.flight import (
    FlightSQLServer,
    FlightSQLClient,
    MemoryGovernor,
    connect as flight_connect,
)

# 18. Real-Time Event Streaming & Kafka Micro-Batching (Phase 22)
from .storage.streaming import (
    StreamEvent,
    StreamingTable,
    StreamWindowGroup,
    parse_time_duration_ns,
)

# 19. High-Performance GeoSpatial & GIS Columnar Engine (Phase 23)
from .extensions.geo import (
    GeoAccessor,
    points_from_xy,
    spatial_join,
    haversine_np,
    point_in_polygon_raycast,
    geohash_encode_single,
)

# 20. GPU-Accelerated Machine Learning & Feature Engineering (Phase 24)
from .ai.ml import (
    StandardScaler,
    MinMaxScaler,
    OneHotEncoder,
    QuantileBinner,
    target_encode,
    RidgeRegression,
    LogisticRegression,
    KMeans,
    to_torch,
    to_jax,
    to_dlpack,
    MLAccessor,
)

# 21. Columnar Graph Analytics (Phase 25)
from .extensions.graph import (
    Graph,
    GraphAccessor,
)

# 22. Federated Query Engine (Phase 26)
from .distributed.federated import (
    FederatedEngine,
    federated_sql,
)

# 23. Zero-Copy Inter-Process Shared Memory (Phase 27)
from .storage.ipc import (
    SharedMemoryTable,
    SharedMemoryRingBuffer,
)

# 24. WebAssembly (Wasm) Engine (Phase 28)
from .extensions.wasm import (
    WasmEngine,
)

# 25. Distributed Shuffle & Fault-Tolerant Lineage Recovery (Phase 29)
from .distributed.cluster import (
    ShufflePartition,
    ShuffleBucketManager,
    LineageGraph,
)

# 26. Adaptive Query Optimization & CBO (Phase 30)
from .analytics.cbo import (
    HyperLogLog,
    CountMinSketch,
    DynamicBloomFilter,
    AdaptiveQueryOptimizer,
)

# 27. Hardware-Accelerated Encrypted & Differential Privacy Analytics (Phase 31)
from .extensions.crypto import (
    AESGCMColumnCrypto,
    HomomorphicColumnVector,
    DifferentialPrivacyEngine,
    CryptoAccessor,
)

# 28. GPU Time-Series Forecasting & Anomaly Detection (Phase 32)
from .extensions.ts import (
    HoltWinters,
    ARIMA,
    rolling_zscore,
    iqr_anomaly,
    detect_seasonality,
    decompose as ts_decompose,
    TimeSeriesAccessor,
)

# 29. Multi-Modal Columnar Engine (Phase 33)
from .extensions.media import (
    MediaDecoder,
    MediaFeatureExtractor,
    MediaAccessor,
)

# 30. LLM Natural Language to GPU SQL (Phase 34)
from .extensions.nlq import (
    nlq,
    NLQTranslator,
    SchemaContext,
    NLQAccessor,
)

# 31. Continuous Real-Time Materialized Views & IVM (Phase 35)
from .extensions.ivm import (
    DeltaKind,
    AggSpec,
    MaterializedViewSpec,
    MaterializedView,
    ContinuousViewEngine,
    IVMAccessor,
    create_materialized_view,
)

# 32. Zero-Copy PyTorch / CUDA-IPC Deep Learning DataLoader (Phase 36)
from .ai.dl import (
    BatchTensor,
    DataLoader,
    DLAccessor,
)

# 33. Cloud Object Storage Acceleration (Phase 37)
from .storage.cloud import (
    ObjectStoreURI,
    ByteRange,
    coalesce_ranges,
    MultiPartRangeReader,
    CloudStorageRegistry,
    read_parquet_cloud,
)

# 34. JIT Dynamic Shader & Kernel Code Generation (Phase 38)
from .compute.codegen import (
    ShaderTarget,
    AggOp,
    ASTNode,
    KernelSpec,
    KernelExecutionResult,
    CodeGenEngine,
    CodeGenAccessor,
    col as codegen_col,
    lit as codegen_lit,
    select as codegen_select,
    sqrt as codegen_sqrt,
    exp as codegen_exp,
    log as codegen_log,
    abs_ as codegen_abs,
    sum_ as codegen_sum,
    min_ as codegen_min,
    max_ as codegen_max,
    count_ as codegen_count,
    avg_ as codegen_avg,
)

# 35. Zero-Copy WebGPU & WebAssembly Lakehouse Engine (Phase 39)
from .extensions.web import (
    WebGPUWorkgroupSize,
    WGSLShaderGenerator,
    WebQueryTelemetry,
    WebViewerOptions,
    WebLakehouseSession,
    WebAccessor,
    create_web_session,
)

# 36. Distributed Consensus & Multi-Master ACID Metadata Coordinator (Phase 40)
from .distributed.consensus import (
    RaftRole,
    TxStatus,
    LogEntry,
    TableMetadataRecord,
    CatalogStateMachine,
    TwoPhaseCommitTx,
    TwoPhaseCommitCoordinator,
    RaftNode,
    RaftCluster,
    ConsensusCoordinator,
    ConsensusAccessor,
    create_cluster,
)

# 37. Vectorized Geospatial H3 / S2 Hierarchical Hexagonal Indexing (Phase 41)
from .extensions.h3 import (
    geo_to_h3,
    h3_to_geo,
    is_valid_h3,
    get_resolution,
    get_base_cell,
    h3_to_string,
    string_to_h3,
    h3_to_parent,
    h3_to_children,
    k_ring,
    h3_distance,
    geo_to_s2,
    s2_to_geo,
    s2_parent,
    H3ColumnOps,
    H3Accessor,
)

# 38. Hardware-Accelerated Dynamic Codec & Compressed Execution (Phase 42)
from .extensions.codec import (
    CompressionType,
    compression_type_to_string,
    string_to_compression_type,
    CompressedColumn,
    CompressedTable,
    DynamicCodecEngine,
    CodecAccessor,
    compress as compress_codec,
)

# 39. Autonomous Workload Auto-Tuner & Self-Driving Secondary Indices (Phase 43)
from .analytics.tuner import (
    IndexType,
    index_type_to_string,
    string_to_index_type,
    ColumnAccessStats,
    IndexRecommendation,
    QueryTelemetryCollector,
    BaseSecondaryIndex,
    ZonemapIndex,
    BitmapIndex,
    BTreeIndex,
    WorkloadAutoTuner,
    SelfDrivingTable,
    TunerAccessor,
    global_telemetry,
)

# 40. Real-Time Vector Similarity Search & GPU Hybrid RAG Indexing (Phase 44)
from .ai.rag import (
    HybridFusionMode,
    BM25Config,
    HybridSearchConfig,
    RAGSearchResult,
    BM25Index,
    HybridRAGIndex,
    fuse_rrf,
    fuse_linear,
    bm25,
    RAGAccessor,
)

# 41. Zero-Copy Arrow Database Connectivity (ADBC) (Phase 45)
from .storage.adbc import (
    AdbcDriverType,
    AdbcIngestMode,
    AdbcTableStats,
    AdbcRecordBatchReader,
    AdbcConnection,
    connect as connect_adbc,
    read_adbc,
    to_adbc,
    ADBCAccessor,
)

# 42. High-Performance Data Reshaping, Pivoting & Unpivoting Engine (Phase 46)
from .analytics.reshape import (
    melt,
    unpivot,
    pivot,
    pivot_table,
    crosstab,
    explode,
    ReshapeAccessor,
)

# 43. Native Nested & Semi-Structured Columnar Engine (Phase 47)
from .core.nested import (
    ListColumn,
    StructColumn,
    ListAccessor,
    StructAccessor,
    parse_ndjson,
    read_json,
    read_ndjson,
    unnest,
)
from .core.categorical import (
    Categorical,
    CategoricalDtype,
    CategoricalAccessor,
)
from .analytics.join import (
    join_asof,
    cross_join,
    semi_join,
    anti_join,
    merge_sorted,
)
from .analytics import join
from .core.series import ExponentialMovingWindow
from .core.dataframe import DataFrameExponentialMovingWindow
from .core.interop import (
    to_polars,
    from_polars,
    to_pandas,
    from_pandas,
    read_ipc,
    to_ipc,
    read_feather,
    to_feather,
)
from .core import interop
from .core.nulls import (
    is_null,
    is_not_null,
    null_count,
    fill_null,
    drop_nulls,
)
from .core import nulls
from .analytics.groupby_spill import (
    groupby_spill,
)
from .analytics import groupby_spill as groupby_spill_module
from .core.multiindex import (
    MultiIndex,
    xs,
    unstack,
    stack,
)
from .core import multiindex
from .core.c_data import (
    to_c_array,
    from_c_array,
    to_c_stream,
    from_c_stream,
    from_arrow,
    to_arrow,
)
from .core import c_data
# Phase 60: Vectorized Fixed-Point Decimal & Currency Analytics Engine
from .core.decimal import (
    Decimal,
    Decimal128,
    RoundingMode,
    to_decimal,
)
from .core import decimal

__version__ = "2.1.0-rc1"

# Domain subpackages
from . import core
from . import analytics
from . import storage
from . import compute
from . import ai
from . import distributed
from . import extensions
from . import vector
from . import jit
from .jit import compile

# Backward compatibility aliases in sys.modules
import sys as _sys
_compat_map = {
    # Core
    "openkl.dataframe": "openkl.core.dataframe",
    "openkl.series": "openkl.core.series",
    "openkl.indexing": "openkl.core.indexing",
    "openkl.c_data": "openkl.core.c_data",
    "openkl.nulls": "openkl.core.nulls",
    "openkl.categorical": "openkl.core.categorical",
    "openkl.decimal": "openkl.core.decimal",
    "openkl.nested": "openkl.core.nested",
    "openkl.multiindex": "openkl.core.multiindex",
    "openkl.interop": "openkl.core.interop",
    "openkl.config": "openkl.core.config",
    # Analytics
    "openkl.sql": "openkl.analytics.sql",
    "openkl.expr": "openkl.analytics.expr",
    "openkl.lazy": "openkl.analytics.lazy",
    "openkl.scan": "openkl.analytics.scan",
    "openkl.join": "openkl.analytics.join",
    "openkl.groupby_spill": "openkl.analytics.groupby_spill",
    "openkl.temporal": "openkl.analytics.temporal",
    "openkl.resample": "openkl.analytics.resample",
    "openkl.reshape": "openkl.analytics.reshape",
    "openkl.cbo": "openkl.analytics.cbo",
    "openkl.tuner": "openkl.analytics.tuner",
    "openkl.pandas_compat": "openkl.analytics.pandas_compat",
    # Storage
    "openkl.io": "openkl.storage.io",
    "openkl.lakehouse": "openkl.storage.lakehouse",
    "openkl.cloud": "openkl.storage.cloud",
    "openkl.flight": "openkl.storage.flight",
    "openkl.ipc": "openkl.storage.ipc",
    "openkl.adbc": "openkl.storage.adbc",
    "openkl.catalog": "openkl.storage.catalog",
    "openkl.spill": "openkl.storage.spill",
    "openkl.nvme_stream": "openkl.storage.nvme_stream",
    "openkl.streaming": "openkl.storage.streaming",
    # Compute
    "openkl.codegen": "openkl.compute.codegen",
    "openkl.multi_gpu": "openkl.compute.multi_gpu",
    # AI
    "openkl.rag": "openkl.ai.rag",
    "openkl.ml": "openkl.ai.ml",
    "openkl.dl": "openkl.ai.dl",
    # Distributed
    "openkl.federated": "openkl.distributed.federated",
    "openkl.consensus": "openkl.distributed.consensus",
    "openkl.partitioning": "openkl.distributed.partitioning",
    # Extensions
    "openkl.geo": "openkl.extensions.geo",
    "openkl.h3": "openkl.extensions.h3",
    "openkl.graph": "openkl.extensions.graph",
    "openkl.ts": "openkl.extensions.ts",
    "openkl.crypto": "openkl.extensions.crypto",
    "openkl.media": "openkl.extensions.media",
    "openkl.nlq": "openkl.extensions.nlq",
    "openkl.ivm": "openkl.extensions.ivm",
    "openkl.codec": "openkl.extensions.codec",
    "openkl.web": "openkl.extensions.web",
}
for _alias, _target in _compat_map.items():
    if _target in _sys.modules:
        _sys.modules[_alias] = _sys.modules[_target]

__all__ = [
    "core",
    "analytics",
    "storage",
    "compute",
    "ai",
    "distributed",
    "extensions",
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
    "when",
    "select",
    "with_columns",
    "scan_csv",
    "scan_parquet",
    "ParquetScanner",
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
    # High-Performance GeoSpatial & GIS Columnar Engine (Phase 23)
    "GeoAccessor",
    "points_from_xy",
    "spatial_join",
    "haversine_np",
    "point_in_polygon_raycast",
    "geohash_encode_single",
    # GPU-Accelerated Machine Learning & Feature Engineering (Phase 24)
    "StandardScaler",
    "MinMaxScaler",
    "OneHotEncoder",
    "QuantileBinner",
    "target_encode",
    "RidgeRegression",
    "LogisticRegression",
    "KMeans",
    "to_torch",
    "to_jax",
    "to_dlpack",
    "MLAccessor",
    # Columnar Graph Analytics (Phase 25)
    "Graph",
    "GraphAccessor",
    # Federated Query Engine (Phase 26)
    "FederatedEngine",
    "federated_sql",
    # Zero-Copy Inter-Process Shared Memory (Phase 27)
    "SharedMemoryTable",
    "SharedMemoryRingBuffer",
    # WebAssembly (Wasm) Engine (Phase 28)
    "WasmEngine",
    # Distributed Shuffle & Fault-Tolerant Lineage Recovery (Phase 29)
    "ShufflePartition",
    "ShuffleBucketManager",
    "LineageGraph",
    # Adaptive Query Optimization & CBO (Phase 30)
    "HyperLogLog",
    "CountMinSketch",
    "DynamicBloomFilter",
    "AdaptiveQueryOptimizer",
    # Hardware-Accelerated Encrypted & Differential Privacy Analytics (Phase 31)
    "AESGCMColumnCrypto",
    "HomomorphicColumnVector",
    "DifferentialPrivacyEngine",
    "CryptoAccessor",
    # GPU Time-Series Forecasting & Anomaly Detection (Phase 32)
    "HoltWinters",
    "ARIMA",
    "rolling_zscore",
    "iqr_anomaly",
    "detect_seasonality",
    "ts_decompose",
    "TimeSeriesAccessor",
    # Multi-Modal Columnar Engine (Phase 33)
    "MediaDecoder",
    "MediaFeatureExtractor",
    "MediaAccessor",
    # LLM Natural Language to GPU SQL (Phase 34)
    "nlq",
    "NLQTranslator",
    "SchemaContext",
    "NLQAccessor",
    # Continuous Real-Time Materialized Views & IVM (Phase 35)
    "DeltaKind",
    "AggSpec",
    "MaterializedViewSpec",
    "MaterializedView",
    "ContinuousViewEngine",
    "IVMAccessor",
    "create_materialized_view",
    # Zero-Copy PyTorch / CUDA-IPC Deep Learning DataLoader (Phase 36)
    "BatchTensor",
    "DataLoader",
    "DLAccessor",
    # Cloud Object Storage Acceleration (Phase 37)
    "ObjectStoreURI",
    "ByteRange",
    "coalesce_ranges",
    "MultiPartRangeReader",
    "CloudStorageRegistry",
    "read_parquet_cloud",
    # JIT Dynamic Shader & Kernel Code Generation (Phase 38)
    "ShaderTarget",
    "AggOp",
    "ASTNode",
    "KernelSpec",
    "KernelExecutionResult",
    "CodeGenEngine",
    "CodeGenAccessor",
    "codegen_col",
    "codegen_lit",
    "codegen_select",
    "codegen_sqrt",
    "codegen_exp",
    "codegen_log",
    "codegen_abs",
    "codegen_sum",
    "codegen_min",
    "codegen_max",
    "codegen_count",
    "codegen_avg",
    # Zero-Copy WebGPU & WebAssembly Lakehouse Engine (Phase 39)
    "WebGPUWorkgroupSize",
    "WGSLShaderGenerator",
    "WebQueryTelemetry",
    "WebViewerOptions",
    "WebLakehouseSession",
    "WebAccessor",
    "create_web_session",
    # Distributed Consensus & Multi-Master ACID Metadata Coordinator (Phase 40)
    "RaftRole",
    "TxStatus",
    "LogEntry",
    "TableMetadataRecord",
    "CatalogStateMachine",
    "TwoPhaseCommitTx",
    "TwoPhaseCommitCoordinator",
    "RaftNode",
    "RaftCluster",
    "ConsensusCoordinator",
    "ConsensusAccessor",
    "create_cluster",
    # Vectorized Geospatial H3 / S2 Hierarchical Hexagonal Indexing (Phase 41)
    "geo_to_h3",
    "h3_to_geo",
    "is_valid_h3",
    "get_resolution",
    "get_base_cell",
    "h3_to_string",
    "string_to_h3",
    "h3_to_parent",
    "h3_to_children",
    "k_ring",
    "h3_distance",
    "geo_to_s2",
    "s2_to_geo",
    "s2_parent",
    "H3ColumnOps",
    "H3Accessor",
    # Hardware-Accelerated Dynamic Codec & Compressed Execution (Phase 42)
    "CompressionType",
    "compression_type_to_string",
    "string_to_compression_type",
    "CompressedColumn",
    "CompressedTable",
    "DynamicCodecEngine",
    "CodecAccessor",
    "compress_codec",
    # Autonomous Workload Auto-Tuner & Self-Driving Secondary Indices (Phase 43)
    "IndexType",
    "index_type_to_string",
    "string_to_index_type",
    "ColumnAccessStats",
    "IndexRecommendation",
    "QueryTelemetryCollector",
    "BaseSecondaryIndex",
    "ZonemapIndex",
    "BitmapIndex",
    "BTreeIndex",
    "WorkloadAutoTuner",
    "SelfDrivingTable",
    "TunerAccessor",
    "global_telemetry",
    # Real-Time Vector Similarity Search & GPU Hybrid RAG Indexing (Phase 44)
    "HybridFusionMode",
    "BM25Config",
    "HybridSearchConfig",
    "RAGSearchResult",
    "BM25Index",
    "HybridRAGIndex",
    "fuse_rrf",
    "fuse_linear",
    "bm25",
    "RAGAccessor",
    # Zero-Copy Arrow Database Connectivity (ADBC) (Phase 45)
    "AdbcDriverType",
    "AdbcIngestMode",
    "AdbcTableStats",
    "AdbcRecordBatchReader",
    "AdbcConnection",
    "connect_adbc",
    "read_adbc",
    "to_adbc",
    "ADBCAccessor",
    # High-Performance Data Reshaping, Pivoting & Unpivoting Engine (Phase 46)
    "melt",
    "unpivot",
    "pivot",
    "pivot_table",
    "crosstab",
    "explode",
    "ReshapeAccessor",
    # Native Nested & Semi-Structured Columnar Engine (Phase 47)
    "ListColumn",
    "StructColumn",
    "ListAccessor",
    "StructAccessor",
    "parse_ndjson",
    "read_json",
    "read_ndjson",
    "unnest",
    # Categorical Engine (Phase 52)
    "Categorical",
    "CategoricalDtype",
    "CategoricalAccessor",
    # Advanced Join & As-Of Engine (Phase 53)
    "join_asof",
    "cross_join",
    "semi_join",
    "anti_join",
    "merge_sorted",
    "join",
    # Cumulative, EWM & Quantile Analytics (Phase 54)
    "ExponentialMovingWindow",
    "DataFrameExponentialMovingWindow",
    # Multi-Format Serialization & Zero-Copy Interop Engine (Phase 55)
    "to_polars",
    "from_polars",
    "to_pandas",
    "from_pandas",
    "read_ipc",
    "to_ipc",
    "read_feather",
    "to_feather",
    "interop",
    # Missing Data Imputation & Null Engine (Phase 56)
    "is_null",
    "is_not_null",
    "null_count",
    "fill_null",
    "drop_nulls",
    "nulls",
    # Out-of-Core Spillable GroupBy & Radix Aggregator (Phase 57)
    "groupby_spill",
    # Hierarchical Indexing & Multi-Level Slicing Engine (Phase 58)
    "MultiIndex",
    "xs",
    "unstack",
    "stack",
    "multiindex",
    # Zero-Copy Arrow C Data Interface & PyCapsule Bridge (Phase 59)
    "to_c_array",
    "from_c_array",
    "to_c_stream",
    "from_c_stream",
    "from_arrow",
    "to_arrow",
    "c_data",
    # Vectorized Fixed-Point Decimal & Currency Analytics Engine (Phase 60)
    "Decimal",
    "Decimal128",
    "RoundingMode",
    "to_decimal",
    "decimal",
    # Backend Detection & CPU Fallback (Phase 70)
    "backend_info",
    # Error Messages & Logging (Phase 78)
    "set_log_level",
    "get_log_level",
    # Runtime Config (Phase 80)
    "config",
]

from .core.config import config

import logging
from typing import Union, Optional, Any, Dict

_logger = logging.getLogger("openkl")
_logger.addHandler(logging.NullHandler())


def set_log_level(level: Union[str, int]) -> None:
    """
    Set the logging verbosity for OpenKL internal operations and query planners.

    Parameters
    ----------
    level : str or int
        Logging level (e.g., 'DEBUG', 'INFO', 'WARNING', 'ERROR', or logging constants).

    Examples
    --------
    >>> import openkl as okl
    >>> okl.set_log_level('DEBUG')
    """
    if isinstance(level, str):
        level = getattr(logging, level.upper(), logging.INFO)
    _logger.setLevel(level)
    if not _logger.handlers or isinstance(_logger.handlers[0], logging.NullHandler):
        handler = logging.StreamHandler()
        formatter = logging.Formatter("[%(asctime)s] [OpenKL %(levelname)s] %(message)s", datefmt="%H:%M:%S")
        handler.setFormatter(formatter)
        _logger.handlers = [handler]


def get_log_level() -> int:
    """Return the current logging level integer of the OpenKL logger."""
    return _logger.level


def backend_info() -> dict:
    """
    Return active execution engine, hardware capabilities, and backend topology.
    Fulfills Phase 70: CPU-Only Fallback & Accelerator Inspection.
    """
    has_metal = bool(is_metal_available())
    has_cuda = bool(is_cuda_available())
    active = "Metal" if has_metal else ("CUDA" if has_cuda else "CPU")
    return {
        "active_backend": active,
        "metal_available": has_metal,
        "cuda_available": has_cuda,
        "cpu_simd": True,
        "device_info": get_device_info(),
        "zero_copy_support": has_metal, # Metal on Apple Silicon UMA supports true unified zero-copy
    }

# Hardware-Accelerated Array & Plot Engine
from .ndarray import NDArray
from . import numpy
from . import klarray
from . import array
from .klarray import (
    zeros, ones, empty, asarray, ascontiguousarray, from_dlpack,
    set_device, get_device, device,
    set_global_default_device, get_global_default_device,
    get_device_thresholds, set_device_thresholds, reset_device_thresholds,
    quantize_int8, dequantize_int8, quantize_int4, dequantize_int4,
    quantize_fp8, dequantize_fp8, matmul_quantized,
    bfloat16, bf16, fp8_e4m3, fp8_e5m2, int4
)
from .klarray import random
from .klarray import fft
from .klarray import linalg

from . import plot
from . import pyplot
from .pyplot import figure, subplots

from . import profiler
from .profiler import profile, autotune

from . import stream
from .stream import Stream, Event, stream as stream_ctx, current_stream, default_stream

# Unified Ecosystem Aliases
knp = numpy
np = numpy
kla = klarray
ka = array
plt = pyplot

__all__.extend([
    "NDArray",
    "klarray",
    "kla",
    "array",
    "ka",
    "set_device",
    "get_device",
    "device",
    "set_global_default_device",
    "get_global_default_device",
    "get_device_thresholds",
    "set_device_thresholds",
    "reset_device_thresholds",
    "profile",
    "autotune",
    "profiler",
    "Stream",
    "Event",
    "stream",
    "current_stream",
    "default_stream",
    "numpy",
    "knp",
    "np",
    "zeros",
    "ones",
    "empty",
    "asarray",
    "ascontiguousarray",
    "from_dlpack",
    "random",
    "fft",
    "linalg",
    "bfloat16",
    "bf16",
    "fp8_e4m3",
    "fp8_e5m2",
    "int4",
    "quantize_int8",
    "dequantize_int8",
    "quantize_int4",
    "dequantize_int4",
    "quantize_fp8",
    "dequantize_fp8",
    "matmul_quantized",
    "plot",
    "pyplot",
    "figure",
    "subplots",
    "plt",
    "autograd",
    "losses",
    "nn",
    "optim",
    "safetensors",
    "torch_interop",
    "save_safetensors",
    "load_safetensors",
    "savez",
    "savez_compressed",
    "load_npz",
    "DeviceMesh",
    "DTensor",
    "Shard",
    "Replicate",
    "Partial",
    "distribute_tensor",
    "all_reduce",
    "all_gather",
    "reduce_scatter",
    "broadcast",
    "ColumnParallelLinear",
    "RowParallelLinear",
    "TensorParallelMLP",
    "PipelineStage",
    "PipelineParallel",
    "FSDP",
    "wasm",
])

from . import wasm
from . import autograd
from . import losses
from . import nn
from . import optim
from . import safetensors
from . import torch_interop
from .safetensors import save_safetensors, load_safetensors, savez, savez_compressed, load_npz
from .distributed import (
    DeviceMesh,
    DTensor,
    Shard,
    Replicate,
    Partial,
    distribute_tensor,
    all_reduce,
    all_gather,
    reduce_scatter,
    broadcast,
    ColumnParallelLinear,
    RowParallelLinear,
    TensorParallelMLP,
    PipelineStage,
    PipelineParallel,
    FSDP,
)
from . import sparse
from .sparse import (
    csr_matrix,
    csc_matrix,
    coo_matrix,
    bsr_matrix,
)
__all__.extend([
    "sparse",
    "csr_matrix",
    "csc_matrix",
    "coo_matrix",
    "bsr_matrix",
])

from . import vector
__all__.append("vector")

from . import jit
__all__.append("jit")

from . import multimodal
__all__.append("multimodal")

from . import mamba
__all__.append("mamba")

from . import diffusion
__all__.append("diffusion")

from . import quant
__all__.append("quant")

from . import rlhf
__all__.append("rlhf")

from . import optimizer
__all__.append("optimizer")

from . import edge
__all__.append("edge")

from . import memory
from .memory import (
    set_memory_limit,
    get_memory_stats,
    reset_memory_tier,
    tiered_array,
    TieredArray,
)
__all__.extend([
    "memory",
    "set_memory_limit",
    "get_memory_stats",
    "reset_memory_tier",
    "tiered_array",
    "TieredArray",
])

# Phase 307: Simultaneous Heterogeneous CPU + GPU Split-Execution Grid
set_split_ratio = getattr(_openkl, "set_split_ratio", None)
get_split_ratio = getattr(_openkl, "get_split_ratio", None)
set_auto_calibrate = getattr(_openkl, "set_auto_calibrate", None)
is_auto_calibrate = getattr(_openkl, "is_auto_calibrate", None)
get_split_stats = getattr(_openkl, "get_split_stats", None)
reset_split_stats = getattr(_openkl, "reset_split_stats", None)
heterogeneous_split_1d = getattr(_openkl, "heterogeneous_split_1d", None)
heterogeneous_split_2d = getattr(_openkl, "heterogeneous_split_2d", None)
heterogeneous_split_3d = getattr(_openkl, "heterogeneous_split_3d", None)

def calibrate_split_ratio(warmup_m=1024, warmup_k=1024, warmup_n=1024):
    return _openkl.calibrate_split_ratio(warmup_m, warmup_k, warmup_n)

def heterogeneous_split_matmul(a, b, custom_alpha=None):
    from .ndarray import NDArray
    h_a = getattr(a, "_handle", a)
    h_b = getattr(b, "_handle", b)
    res = _openkl.heterogeneous_split_matmul(h_a, h_b, custom_alpha)
    return NDArray(res)

def heterogeneous_split_binary(a, b, op="add", custom_alpha=None):
    from .ndarray import NDArray
    h_a = getattr(a, "_handle", a)
    h_b = getattr(b, "_handle", b)
    res = _openkl.heterogeneous_split_binary(h_a, h_b, op, custom_alpha)
    return NDArray(res)

def heterogeneous_split_unary(a, op="abs", custom_alpha=None):
    from .ndarray import NDArray
    h_a = getattr(a, "_handle", a)
    res = _openkl.heterogeneous_split_unary(h_a, op, custom_alpha)
    return NDArray(res)

def heterogeneous_split_reduction(a, op="sum", custom_alpha=None):
    h_a = getattr(a, "_handle", a)
    return _openkl.heterogeneous_split_reduction(h_a, op, custom_alpha)

__all__.extend([
    "set_split_ratio",
    "get_split_ratio",
    "set_auto_calibrate",
    "is_auto_calibrate",
    "calibrate_split_ratio",
    "get_split_stats",
    "reset_split_stats",
    "heterogeneous_split_1d",
    "heterogeneous_split_2d",
    "heterogeneous_split_3d",
    "heterogeneous_split_matmul",
    "heterogeneous_split_binary",
    "heterogeneous_split_unary",
    "heterogeneous_split_reduction",
])



