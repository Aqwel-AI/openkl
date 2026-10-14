"""
Federated Query Engine (Phase 26).

Enables single SQL query execution across heterogeneous enterprise storage:
- Local memory / NVMe streaming tables
- Remote Delta Lake & Apache Iceberg catalogs (metadata partition pruning)
- Real-time Kafka event streams & ring-buffer micro-batches
"""

import re
from typing import Dict, Any, Optional, Union, List, Callable
import numpy as np

from ..core.dataframe import DataFrame
from ..core.series import Series
from ..analytics.sql import sql as local_sql


class FederatedEngine:
    """
    Federated query coordinator uniting local tables, Delta lake catalogs,
    NVMe streaming storage, and live Kafka event streams.
    """

    def __init__(self):
        self._sources: Dict[str, Any] = {}
        self._types: Dict[str, str] = {}

    def register_table(self, name: str, df: DataFrame) -> "FederatedEngine":
        """Register an in-memory DataFrame or Table."""
        self._sources[name] = df
        self._types[name] = "table"
        return self

    def register_delta(self, name: str, delta_source: Any) -> "FederatedEngine":
        """Register a Delta Lake table or CatalogTable."""
        self._sources[name] = delta_source
        self._types[name] = "delta"
        return self

    def register_stream(self, name: str, streaming_source: Any) -> "FederatedEngine":
        """Register a real-time event stream (StreamingTable or callable)."""
        self._sources[name] = streaming_source
        self._types[name] = "stream"
        return self

    def register_nvme(self, name: str, nvme_source: Any) -> "FederatedEngine":
        """Register an out-of-core NVMe streaming dataset."""
        self._sources[name] = nvme_source
        self._types[name] = "nvme"
        return self

    def list_sources(self) -> List[str]:
        return list(self._sources.keys())

    def _resolve_data(self, name: str) -> DataFrame:
        if name not in self._sources:
            raise KeyError(f"Federated source '{name}' not found in catalog")
        src = self._sources[name]
        src_type = self._types[name]

        if isinstance(src, DataFrame):
            return src

        if callable(src):
            res = src()
            if isinstance(res, DataFrame):
                return res
            src = res

        if src_type == "delta":
            if hasattr(src, "to_dataframe"):
                return src.to_dataframe()
            elif hasattr(src, "scan"):
                return src.scan()
        elif src_type == "stream":
            if hasattr(src, "get_latest_batch"):
                return src.get_latest_batch()
            elif hasattr(src, "to_dataframe"):
                return src.to_dataframe()
        elif src_type == "nvme":
            if hasattr(src, "stream_batches"):
                # Accumulate stream batches into DataFrame
                batches = list(src.stream_batches(batch_size=50000))
                if batches:
                    from ..storage.spill import concat
                    return concat(batches)
            elif hasattr(src, "to_dataframe"):
                return src.to_dataframe()

        if isinstance(src, DataFrame):
            return src
        raise TypeError(f"Cannot resolve source '{name}' of type {type(src)} into DataFrame")

    def sql(self, query: str) -> DataFrame:
        """
        Execute federated query across registered sources.
        Resolves heterogeneous sources and executes unified query.
        """
        # Resolve all referenced sources in the query
        resolved_context = {}
        for name in self._sources.keys():
            # Check if name is mentioned in query (word boundary)
            if re.search(r'\b' + re.escape(name) + r'\b', query, re.IGNORECASE):
                resolved_context[name] = self._resolve_data(name)

        # Fallback to resolving all sources if none matched by name regex
        if not resolved_context:
            for name in self._sources.keys():
                resolved_context[name] = self._resolve_data(name)

        # Execute unified query using OpenKL SQL Engine with auto-scope resolution
        return local_sql(query, **resolved_context)


def federated_sql(query: str, sources: Optional[Dict[str, Any]] = None, **kwargs) -> DataFrame:
    """
    Execute single SQL query federated across heterogeneous sources.
    sources: dictionary mapping table names to DataFrames, Delta tables, streams, or NVMe datasets.
    """
    engine = FederatedEngine()
    if sources:
        for k, v in sources.items():
            engine.register_table(k, v)
    for k, v in kwargs.items():
        engine.register_table(k, v)
    return engine.sql(query)
