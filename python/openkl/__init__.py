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
    is_hip_available,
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
    to_arrow,
    from_file_direct,
    to_file_direct,
    DirectTensorStream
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
    , register_expression_plugin, unregister_expression_plugin, plugin_expr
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
# Usage: from openkl.distributed import DistributedDataFrame, init_cluster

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

# GPUDirect Storage & NVMe Direct Streaming
from .storage.nvme_stream import (
    NVMeStreamReader,
    stream_nvme,
    write_nvme,
    generate_benchmark_dataset,
    run_tpch_q6_nvme,
)

# AI & LLM Native Vector Analytics
from .ai.vector import (
    from_vectors,
    VectorIndex,
    VectorAccessor,
)

# Enterprise Drop-In Pandas API Compatibility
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

# Enterprise Lakehouse Catalogs & ACID Merge
from .storage.catalog import (
    CatalogTable,
    BaseCatalog,
    UnityCatalog,
    AWSGlueCatalog,
    PolarisCatalog,
    MergeBuilder,
    merge_into,
)

# Apache Arrow Flight SQL Remote Server
from .storage.flight import (
    FlightSQLServer,
    FlightSQLClient,
    MemoryGovernor,
    connect as flight_connect,
)

# Real-Time Event Streaming & Kafka Micro-Batching
from .storage.streaming import (
    StreamEvent,
    StreamingTable,
    StreamWindowGroup,
    parse_time_duration_ns,
)

# High-Performance GeoSpatial & GIS Columnar Engine
from .extensions.geo import (
    GeoAccessor,
    points_from_xy,
    spatial_join,
    haversine_np,
    point_in_polygon_raycast,
    geohash_encode_single,
)

# GPU-Accelerated Machine Learning & Feature Engineering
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

# Columnar Graph Analytics
from .extensions.graph import (
    Graph,
    GraphAccessor,
)

# Federated Query Engine
from .distributed.federated import (
    FederatedEngine,
    federated_sql,
)

# Zero-Copy Inter-Process Shared Memory
from .storage.ipc import (
    SharedMemoryTable,
    SharedMemoryRingBuffer,
)

# WebAssembly (Wasm) Engine
from .extensions.wasm import (
    WasmEngine,
)

# Distributed Shuffle & Fault-Tolerant Lineage Recovery
from .distributed.cluster import (
    ShufflePartition,
    ShuffleBucketManager,
    LineageGraph,
)

# Adaptive Query Optimization & CBO
from .analytics.cbo import (
    HyperLogLog,
    CountMinSketch,
    DynamicBloomFilter,
    AdaptiveQueryOptimizer,
)

# Hardware-Accelerated Encrypted & Differential Privacy Analytics
from .extensions.crypto import (
    AESGCMColumnCrypto,
    HomomorphicColumnVector,
    DifferentialPrivacyEngine,
    CryptoAccessor,
)

# GPU Time-Series Forecasting & Anomaly Detection
from .extensions.ts import (
    HoltWinters,
    ARIMA,
    rolling_zscore,
    iqr_anomaly,
    detect_seasonality,
    decompose as ts_decompose,
    TimeSeriesAccessor,
)

# Multi-Modal Columnar Engine
from .extensions.media import (
    MediaDecoder,
    MediaFeatureExtractor,
    MediaAccessor,
)

# LLM Natural Language to GPU SQL
from .extensions.nlq import (
    nlq,
    NLQTranslator,
    SchemaContext,
    NLQAccessor,
)

# Continuous Real-Time Materialized Views & IVM
from .extensions.ivm import (
    DeltaKind,
    AggSpec,
    MaterializedViewSpec,
    MaterializedView,
    ContinuousViewEngine,
    IVMAccessor,
    create_materialized_view,
)

# Zero-Copy PyTorch / CUDA-IPC Deep Learning DataLoader
from .ai.dl import (
    BatchTensor,
    DataLoader,
    DLAccessor,
)

# Cloud Object Storage Acceleration
from .storage.cloud import (
    ObjectStoreURI,
    ByteRange,
    coalesce_ranges,
    MultiPartRangeReader,
    CloudStorageRegistry,
    read_parquet_cloud,
)

# JIT Dynamic Shader & Kernel Code Generation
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

# Zero-Copy WebGPU & WebAssembly Lakehouse Engine
from .extensions.web import (
    WebGPUWorkgroupSize,
    WGSLShaderGenerator,
    WebQueryTelemetry,
    WebViewerOptions,
    WebLakehouseSession,
    WebAccessor,
    create_web_session,
)

# Distributed Consensus & Multi-Master ACID Metadata Coordinator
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

# Vectorized Geospatial H3 / S2 Hierarchical Hexagonal Indexing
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

# Hardware-Accelerated Dynamic Codec & Compressed Execution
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

# Autonomous Workload Auto-Tuner & Self-Driving Secondary Indices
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

# Real-Time Vector Similarity Search & GPU Hybrid RAG Indexing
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

# Zero-Copy Arrow Database Connectivity (ADBC)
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

# High-Performance Data Reshaping, Pivoting & Unpivoting Engine
from .analytics.reshape import (
    melt,
    unpivot,
    pivot,
    pivot_table,
    crosstab,
    explode,
    ReshapeAccessor,
)

# Native Nested & Semi-Structured Columnar Engine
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
# Vectorized Fixed-Point Decimal & Currency Analytics Engine
from .core.decimal import (
    Decimal,
    Decimal128,
    RoundingMode,
    to_decimal,
)
from .core import decimal

__version__ = "0.1.0"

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
    "is_hip_available",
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
    "from_file_direct",
    "to_file_direct",
    "DirectTensorStream",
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
    # GPUDirect Storage & NVMe Direct Streaming
    "NVMeStreamReader",
    "stream_nvme",
    "write_nvme",
    "generate_benchmark_dataset",
    "run_tpch_q6_nvme",
    # AI & LLM Native Vector Analytics
    "from_vectors",
    "VectorIndex",
    "VectorAccessor",
    # Enterprise Drop-In Pandas API Compatibility
    "enable_pandas_compat",
    "disable_pandas_compat",
    "is_pandas_compat_enabled",
    "to_pandas",
    "from_pandas",
    "isna",
    "isnull",
    "notna",
    "notnull",
    # Enterprise Lakehouse Catalogs & ACID Merge
    "CatalogTable",
    "BaseCatalog",
    "UnityCatalog",
    "AWSGlueCatalog",
    "PolarisCatalog",
    "MergeBuilder",
    "merge_into",
    # Arrow Flight SQL Remote Server
    "FlightSQLServer",
    "FlightSQLClient",
    "MemoryGovernor",
    "flight_connect",
    # Real-Time Event Streaming & Kafka Micro-Batching
    "StreamEvent",
    "StreamingTable",
    "StreamWindowGroup",
    "parse_time_duration_ns",
    # High-Performance GeoSpatial & GIS Columnar Engine
    "GeoAccessor",
    "points_from_xy",
    "spatial_join",
    "haversine_np",
    "point_in_polygon_raycast",
    "geohash_encode_single",
    # GPU-Accelerated Machine Learning & Feature Engineering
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
    # Columnar Graph Analytics
    "Graph",
    "GraphAccessor",
    # Federated Query Engine
    "FederatedEngine",
    "federated_sql",
    # Zero-Copy Inter-Process Shared Memory
    "SharedMemoryTable",
    "SharedMemoryRingBuffer",
    # WebAssembly (Wasm) Engine
    "WasmEngine",
    # Distributed Shuffle & Fault-Tolerant Lineage Recovery
    "ShufflePartition",
    "ShuffleBucketManager",
    "LineageGraph",
    # Adaptive Query Optimization & CBO
    "HyperLogLog",
    "CountMinSketch",
    "DynamicBloomFilter",
    "AdaptiveQueryOptimizer",
    # Hardware-Accelerated Encrypted & Differential Privacy Analytics
    "AESGCMColumnCrypto",
    "HomomorphicColumnVector",
    "DifferentialPrivacyEngine",
    "CryptoAccessor",
    # GPU Time-Series Forecasting & Anomaly Detection
    "HoltWinters",
    "ARIMA",
    "rolling_zscore",
    "iqr_anomaly",
    "detect_seasonality",
    "ts_decompose",
    "TimeSeriesAccessor",
    # Multi-Modal Columnar Engine
    "MediaDecoder",
    "MediaFeatureExtractor",
    "MediaAccessor",
    # LLM Natural Language to GPU SQL
    "nlq",
    "NLQTranslator",
    "SchemaContext",
    "NLQAccessor",
    # Continuous Real-Time Materialized Views & IVM
    "DeltaKind",
    "AggSpec",
    "MaterializedViewSpec",
    "MaterializedView",
    "ContinuousViewEngine",
    "IVMAccessor",
    "create_materialized_view",
    # Zero-Copy PyTorch / CUDA-IPC Deep Learning DataLoader
    "BatchTensor",
    "DataLoader",
    "DLAccessor",
    # Cloud Object Storage Acceleration
    "ObjectStoreURI",
    "ByteRange",
    "coalesce_ranges",
    "MultiPartRangeReader",
    "CloudStorageRegistry",
    "read_parquet_cloud",
    # JIT Dynamic Shader & Kernel Code Generation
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
    # Zero-Copy WebGPU & WebAssembly Lakehouse Engine
    "WebGPUWorkgroupSize",
    "WGSLShaderGenerator",
    "WebQueryTelemetry",
    "WebViewerOptions",
    "WebLakehouseSession",
    "WebAccessor",
    "create_web_session",
    # Distributed Consensus & Multi-Master ACID Metadata Coordinator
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
    # Vectorized Geospatial H3 / S2 Hierarchical Hexagonal Indexing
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
    # Hardware-Accelerated Dynamic Codec & Compressed Execution
    "CompressionType",
    "compression_type_to_string",
    "string_to_compression_type",
    "CompressedColumn",
    "CompressedTable",
    "DynamicCodecEngine",
    "CodecAccessor",
    "compress_codec",
    # Autonomous Workload Auto-Tuner & Self-Driving Secondary Indices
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
    # Real-Time Vector Similarity Search & GPU Hybrid RAG Indexing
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
    # Zero-Copy Arrow Database Connectivity (ADBC)
    "AdbcDriverType",
    "AdbcIngestMode",
    "AdbcTableStats",
    "AdbcRecordBatchReader",
    "AdbcConnection",
    "connect_adbc",
    "read_adbc",
    "to_adbc",
    "ADBCAccessor",
    # High-Performance Data Reshaping, Pivoting & Unpivoting Engine
    "melt",
    "unpivot",
    "pivot",
    "pivot_table",
    "crosstab",
    "explode",
    "ReshapeAccessor",
    # Native Nested & Semi-Structured Columnar Engine
    "ListColumn",
    "StructColumn",
    "ListAccessor",
    "StructAccessor",
    "parse_ndjson",
    "read_json",
    "read_ndjson",
    "unnest",
    # Categorical Engine
    "Categorical",
    "CategoricalDtype",
    "CategoricalAccessor",
    # Advanced Join & As-Of Engine
    "join_asof",
    "cross_join",
    "semi_join",
    "anti_join",
    "merge_sorted",
    "join",
    # Cumulative, EWM & Quantile Analytics
    "ExponentialMovingWindow",
    "DataFrameExponentialMovingWindow",
    # Multi-Format Serialization & Zero-Copy Interop Engine
    "to_polars",
    "from_polars",
    "to_pandas",
    "from_pandas",
    "read_ipc",
    "to_ipc",
    "read_feather",
    "to_feather",
    "interop",
    # Missing Data Imputation & Null Engine
    "is_null",
    "is_not_null",
    "null_count",
    "fill_null",
    "drop_nulls",
    "nulls",
    # Out-of-Core Spillable GroupBy & Radix Aggregator
    "groupby_spill",
    # Hierarchical Indexing & Multi-Level Slicing Engine
    "MultiIndex",
    "xs",
    "unstack",
    "stack",
    "multiindex",
    # Zero-Copy Arrow C Data Interface & PyCapsule Bridge
    "to_c_array",
    "from_c_array",
    "to_c_stream",
    "from_c_stream",
    "from_arrow",
    "to_arrow",
    "c_data",
    # Vectorized Fixed-Point Decimal & Currency Analytics Engine
    "Decimal",
    "Decimal128",
    "RoundingMode",
    "to_decimal",
    "decimal",
    # Backend Detection & CPU Fallback
    "backend_info",
    # Error Messages & Logging
    "set_log_level",
    "get_log_level",
    # Runtime Config
    "config",
]

from .core.config import config

import logging
from typing import Union, Optional, Any, Dict, TypedDict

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


class BackendInfo(TypedDict):
    """Typed shape returned by :func:`backend_info`."""

    active_backend: str
    metal_available: bool
    cuda_available: bool
    hip_available: bool
    cpu_simd: bool
    device_info: str
    zero_copy_support: bool


def backend_info() -> BackendInfo:
    """
    Return active execution engine, hardware capabilities, and backend topology.
    Fulfills CPU-Only Fallback & Accelerator Inspection.
    """
    has_metal = bool(is_metal_available())
    has_cuda = bool(is_cuda_available())
    has_hip = bool(is_hip_available())
    active = "Metal" if has_metal else ("CUDA" if has_cuda else "HIP" if has_hip else "CPU")
    return {
        "active_backend": active,
        "metal_available": has_metal,
        "cuda_available": has_cuda,
        "hip_available": has_hip,
        "cpu_simd": True,
        "device_info": get_device_info(),
        "zero_copy_support": has_metal, # Metal on Apple Silicon UMA supports true unified zero-copy
    }


__all__.append("BackendInfo")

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
from .profiler import ProfileSession, profile, autotune

from . import stream
from .stream import Stream, Event, stream as stream_ctx, current_stream, default_stream

# Unified Ecosystem Aliases
knp = numpy
np = numpy
kla = klarray
ka = array
plt = pyplot
from . import pandas
pd = pandas

__all__.extend([
    "pandas",
    "pd",
    "numpy",
    "knp",
    "np",
    "plot",
    "pyplot",
    "plt",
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
    "ProfileSession",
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
    AllocationBudget,
    set_memory_limit,
    get_memory_stats,
    reset_memory_tier,
    tiered_array,
    TieredArray,
)
__all__.extend([
    "memory",
    "AllocationBudget",
    "set_memory_limit",
    "get_memory_stats",
    "reset_memory_tier",
    "tiered_array",
    "TieredArray",
])

# Simultaneous Heterogeneous CPU + GPU Split-Execution Grid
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

from . import ipc
__all__.append("ipc")

# ==============================================================================
# 1.58-bit Ternary BitNet GEMM Kernels ({-1, 0, +1} Precision)
# ==============================================================================

int1_58 = _openkl.DataType.Int1_58 if hasattr(_openkl, "DataType") and hasattr(_openkl.DataType, "Int1_58") else "int1_58"

def pack_ternary(weights):
    from .ndarray import NDArray
    from . import array as ka
    if not isinstance(weights, NDArray):
        weights = ka(weights)
    h_w = getattr(weights, "_handle", weights)
    return NDArray(_openkl.pack_ternary(h_w))

def unpack_ternary(packed_weights, original_shape):
    from .ndarray import NDArray
    h_p = getattr(packed_weights, "_handle", packed_weights)
    return NDArray(_openkl.unpack_ternary(h_p, [int(s) for s in original_shape]))

def bitnet_gemm(X, W_packed, K=None, N=None, scale=1.0, bias=None):
    from .ndarray import NDArray
    from . import array as ka
    if not isinstance(X, NDArray):
        X = ka(X)
    h_x = getattr(X, "_handle", X)
    h_w = getattr(W_packed, "_handle", W_packed)
    if bias is not None:
        if not isinstance(bias, NDArray):
            bias = ka(bias)
        h_bias = getattr(bias, "_handle", bias)
    else:
        h_bias = None

    if K is None or N is None:
        if hasattr(W_packed, "shape"):
            w_shape = W_packed.shape
            if len(w_shape) == 2:
                N = w_shape[0] if N is None else N
                K = (w_shape[1] * 4) if K is None else K
            else:
                K = X.shape[-1] if K is None else K
                N = 1 if N is None else N
        else:
            K = X.shape[-1] if K is None else K
            N = 1 if N is None else N

    res = _openkl.bitnet_gemm(h_x, h_w, int(K), int(N), float(scale), h_bias)
    return NDArray(res)

def quantize_bitnet(weights):
    from .ndarray import NDArray
    from . import array as ka
    if not isinstance(weights, NDArray):
        weights = ka(weights)
    h_w = getattr(weights, "_handle", weights)
    packed_h, gamma = _openkl.quantize_bitnet(h_w)
    return NDArray(packed_h), gamma

def get_bitnet_stats():
    return _openkl.TernaryBitNet.get_stats()

def reset_bitnet_stats():
    _openkl.TernaryBitNet.reset_stats()

class BitNetLinear:
    """
    1.58-bit Ternary BitNet Linear Layer.
    Stores weights packed in 2 bits ({-1, 0, +1}) and performs multiplication-free GEMM.
    """
    def __init__(self, in_features: int, out_features: int, bias: bool = True):
        import numpy as _np
        self.in_features = in_features
        self.out_features = out_features
        self.scale = 1.0
        init_w = _np.random.choice([-1.0, 0.0, 1.0], size=(in_features, out_features)).astype(_np.float32)
        self.weight_packed = pack_ternary(init_w)
        self.bias = array(_np.zeros(out_features, dtype=_np.float32)) if bias else None

    @classmethod
    def from_float(cls, float_weights, bias=None):
        in_features, out_features = float_weights.shape
        layer = cls.__new__(cls)
        layer.in_features = in_features
        layer.out_features = out_features
        layer.weight_packed, layer.scale = quantize_bitnet(float_weights)
        layer.bias = array(bias) if bias is not None else None
        return layer

    def __call__(self, x):
        return bitnet_gemm(x, self.weight_packed, self.in_features, self.out_features, self.scale, self.bias)

__all__.extend([
    "int1_58",
    "pack_ternary",
    "unpack_ternary",
    "bitnet_gemm",
    "quantize_bitnet",
    "get_bitnet_stats",
    "reset_bitnet_stats",
    "BitNetLinear",
])

# Zero-Copy Paged Key-Value Cache with Native Prefix Tree De-duplication
from . import llm
__all__.append("llm")

# Pure C++ Zero-Copy GGUF (v1–v3) & Safetensors Fast Direct Loader
from .storage.io import FastModelLoader, load_gguf, load_safetensors_fast
__all__.extend([
    "FastModelLoader",
    "load_gguf",
    "load_safetensors_fast"
])

# Bare-Metal Multi-Threaded C++ BPE & WordPiece Tokenizer
from . import text
from .text import Tokenizer, FastTokenizer
__all__.extend([
    "text",
    "Tokenizer",
    "FastTokenizer"
])

# In-Engine Hardware-Accelerated Audio/Video Decoders Direct to Tensors
from . import media
__all__.append("media")

# Sub-2MB Self-Contained Deployment Packager (openkl-pack)
from . import pack
from .pack import export_standalone, run_standalone, Packager
__all__.extend([
    "pack",
    "export_standalone",
    "run_standalone",
    "Packager"
])

# In-Engine Microsecond Asynchronous Serving Engine
from . import serve as serve_module
from .serve import serve, MicroServer
__all__.extend([
    "serve_module",
    "serve",
    "MicroServer"
])

# Deterministic Time-Travel & Nanosecond Copy-on-Write (CoW) Checkpointing
from . import snapshot
from .snapshot import CoWCheckpoint, create_checkpoint
__all__.extend([
    "snapshot",
    "CoWCheckpoint",
    "create_checkpoint"
])

# Symbolic Dynamic Shapes & Lossless Polyhedral Kernel Fusion
from . import polyhedral
from .polyhedral import placeholder, SymbolicTensor, SymbolicGraph, SymbolicFusionEngine
__all__.extend([
    "polyhedral",
    "placeholder",
    "SymbolicTensor",
    "SymbolicGraph",
    "SymbolicFusionEngine"
])

# Cross-Platform Bit-Exact Mathematical Reproducibility Engine
from . import reproducibility
from .reproducibility import (
    bit_exact,
    is_bit_exact_enabled,
    set_bit_exact,
    deterministic_sum,
    deterministic_dot,
    deterministic_gemm,
    sha256_digest,
    fill_uniform_random,
)
__all__.extend([
    "reproducibility",
    "bit_exact",
    "is_bit_exact_enabled",
    "set_bit_exact",
    "deterministic_sum",
    "deterministic_dot",
    "deterministic_gemm",
    "sha256_digest",
    "fill_uniform_random",
])

# Hardware Floating-Point NaN / Inf Trap Watchpoints
from . import debug
from .debug import (
    nan_watchpoint,
    enable_traps,
    disable_traps,
    is_trap_enabled,
    inspect_tensor,
    get_last_trap_report,
)
__all__.extend([
    "debug",
    "nan_watchpoint",
    "enable_traps",
    "disable_traps",
    "is_trap_enabled",
    "inspect_tensor",
    "get_last_trap_report",
])

# Native Terminal ANSI & WebGPU Interactive Tensor Visualizer
from . import viz
from .viz import (
    show,
    explore,
    sparkline,
    heatmap_2d,
    histogram,
    sparsity,
    compute_stats,
    generate_webgpu_html,
)
__all__.extend([
    "viz",
    "show",
    "explore",
    "sparkline",
    "heatmap_2d",
    "histogram",
    "sparsity",
    "compute_stats",
    "generate_webgpu_html",
])









# CPU/GPU runtime controls; native GPU APIs report unavailable backends explicitly.
from ._openkl import (
    set_reduction_threads, get_reduction_threads,
    set_reduction_threshold, get_reduction_threshold,
    gpu_memory_pool_stats, trim_gpu_memory_pool, set_gpu_memory_pool_limit,
)

__all__.extend([
    "set_reduction_threads", "get_reduction_threads",
    "set_reduction_threshold", "get_reduction_threshold",
    "gpu_memory_pool_stats", "trim_gpu_memory_pool", "set_gpu_memory_pool_limit",
])

from .calibration import calibrate_devices
from .storage.dataset import DiskDataset
__all__.append("DiskDataset")
from .analytics.custom import (ApprovedMatches, BaselineMonitor, CleaningPipeline, DatasetManifest,
                               DatasetRecipe, MatchReview, PartitionRollup, WorkflowHistory,
                               WorkflowReport, OpenKLFeatureTransformer)
__all__.extend(["CleaningPipeline", "WorkflowReport", "WorkflowHistory", "BaselineMonitor", "PartitionRollup",
                "ApprovedMatches", "MatchReview", "DatasetManifest", "DatasetRecipe", "OpenKLFeatureTransformer"])
from ._openkl import (
    get_dispatch_cost_model, set_dispatch_cost_model, reset_dispatch_cost_models,
    set_pinned_transfers_enabled, pinned_transfer_pool_stats,
)
__all__.extend([
    "calibrate_devices", "get_dispatch_cost_model", "set_dispatch_cost_model", "reset_dispatch_cost_models",
    "set_pinned_transfers_enabled", "pinned_transfer_pool_stats",
])

from .storage.batches import scan_jsonl_batches, write_partitioned_parquet
from .storage.file_profile import profile_file
from .storage.validated_scan import write_validated_parquet
from .storage.db_batches import read_sql_batches
from .storage.excel import read_excel_sheets
from .storage.typed_csv import read_csv_schema
from .storage.reconcile import read_parquet_fields, read_parquet_reconciled
from .analytics.scan import preview_parquet_pruning
__all__.extend(["profile_file", "write_validated_parquet", "scan_jsonl_batches", "write_partitioned_parquet",
                "read_csv_schema", "read_sql_batches", "read_excel_sheets",
                "read_parquet_fields", "read_parquet_reconciled", "preview_parquet_pruning"])

from .analytics.custom.business_time import BusinessCalendar
from .analytics.custom.linkage import relationship_graph
__all__.extend(["BusinessCalendar", "relationship_graph"])

# Local data-file utilities (PyArrow is imported only when needed).
from . import files as files
__all__.append('files')
