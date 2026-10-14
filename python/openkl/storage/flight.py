"""
Apache Arrow Flight SQL Remote Server & High-Throughput gRPC Query Engine (Phase 21).

Provides:
- Standalone in-memory Arrow Flight SQL server (openkl-server)
- Standard JDBC / ODBC / Flight client compatibility
- Multi-tenant memory governance, query kill switches, and concurrency queues
"""

import json
import threading
import time
from typing import Dict, List, Optional, Any, Union

try:
    import pyarrow as pa
    import pyarrow.flight as flight
    _HAS_PYARROW_FLIGHT = True
except ImportError:
    pa = None
    flight = None
    _HAS_PYARROW_FLIGHT = False

from ..core.dataframe import DataFrame
from .io import to_arrow, from_arrow


class MemoryGovernor:
    """Multi-tenant memory governor enforcing resource limits and query kill switches."""

    def __init__(self, max_memory_bytes: int = 4 * 1024 * 1024 * 1024, max_concurrent_queries: int = 64):
        self.max_memory_bytes = max_memory_bytes
        self.max_concurrent_queries = max_concurrent_queries
        self._lock = threading.Lock()
        self._active_queries: Dict[str, str] = {}  # query_id -> tenant_id
        self._query_memory: Dict[str, int] = {}    # query_id -> bytes
        self._cancelled_queries: Dict[str, bool] = {} # query_id -> bool
        self._current_memory: int = 0
        self._peak_memory: int = 0

    def acquire_query_slot(self, query_id: str, tenant_id: str = "default") -> bool:
        with self._lock:
            if len(self._active_queries) >= self.max_concurrent_queries:
                return False
            self._active_queries[query_id] = tenant_id
            self._query_memory[query_id] = 0
            self._cancelled_queries[query_id] = False
            return True

    def release_query_slot(self, query_id: str):
        with self._lock:
            allocated = self._query_memory.pop(query_id, 0)
            self._current_memory = max(0, self._current_memory - allocated)
            self._active_queries.pop(query_id, None)
            self._cancelled_queries.pop(query_id, None)

    def track_allocation(self, query_id: str, bytes_count: int) -> bool:
        with self._lock:
            if self._cancelled_queries.get(query_id, False):
                return False
            if self._current_memory + bytes_count > self.max_memory_bytes:
                self._cancelled_queries[query_id] = True
                return False
            self._current_memory += bytes_count
            self._query_memory[query_id] = self._query_memory.get(query_id, 0) + bytes_count
            if self._current_memory > self._peak_memory:
                self._peak_memory = self._current_memory
            return True

    def cancel_query(self, query_id: str):
        with self._lock:
            self._cancelled_queries[query_id] = True

    def is_cancelled(self, query_id: str) -> bool:
        with self._lock:
            return self._cancelled_queries.get(query_id, False)

    def active_query_count(self) -> int:
        with self._lock:
            return len(self._active_queries)

    def current_memory_usage(self) -> int:
        with self._lock:
            return self._current_memory

    def peak_memory_usage(self) -> int:
        with self._lock:
            return self._peak_memory

    def get_stats(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "active_queries": len(self._active_queries),
                "current_memory_bytes": self._current_memory,
                "peak_memory_bytes": self._peak_memory,
                "max_memory_bytes": self.max_memory_bytes,
                "max_concurrent_queries": self.max_concurrent_queries,
            }

    def reset(self):
        with self._lock:
            self._active_queries.clear()
            self._query_memory.clear()
            self._cancelled_queries.clear()
            self._current_memory = 0
            self._peak_memory = 0


if _HAS_PYARROW_FLIGHT:
    class _BaseFlightServer(flight.FlightServerBase):
        pass
else:
    class _BaseFlightServer:
        def __init__(self, *args, **kwargs):
            pass


class FlightSQLServer(_BaseFlightServer):
    """
    High-Throughput OpenKL Arrow Flight SQL Remote Server.
    Serves binary columnar Arrow streams directly from OpenKL in-memory tables.
    """

    def __init__(
        self,
        location: str = "grpc://127.0.0.1:8815",
        max_memory_bytes: int = 4 * 1024 * 1024 * 1024,
        max_concurrent_queries: int = 64,
        auth_token: Optional[str] = None,
        **kwargs
    ):
        self.location_uri = location
        self.auth_token = auth_token
        self.governor = MemoryGovernor(max_memory_bytes, max_concurrent_queries)
        self._catalog: Dict[str, DataFrame] = {}
        self._lock = threading.Lock()
        self._running = False

        if _HAS_PYARROW_FLIGHT:
            super().__init__(location, **kwargs)

    def register_table(self, name: str, df: Union[DataFrame, Any]):
        """Register an OpenKL DataFrame into the Flight server's catalog."""
        if not isinstance(df, DataFrame):
            if hasattr(df, "to_arrow") or (pa and isinstance(df, (pa.Table, pa.RecordBatch))):
                df = from_arrow(df)
            else:
                df = DataFrame(df)
        with self._lock:
            self._catalog[name] = df

    def drop_table(self, name: str) -> bool:
        """Drop a table from the catalog."""
        with self._lock:
            return self._catalog.pop(name, None) is not None

    def list_tables(self) -> List[str]:
        """List all registered table names."""
        with self._lock:
            return sorted(list(self._catalog.keys()))

    def get_table(self, name: str) -> Optional[DataFrame]:
        with self._lock:
            if name in self._catalog:
                return self._catalog[name]
            for k, v in self._catalog.items():
                if k.lower() == name.lower():
                    return v
            return None

    # =========================================================================
    # PyArrow Flight Handlers
    # =========================================================================
    def list_flights(self, context, criteria):
        if not _HAS_PYARROW_FLIGHT:
            return
        with self._lock:
            for name, df in self._catalog.items():
                arrow_tbl = to_arrow(df)
                descriptor = flight.FlightDescriptor.for_path(name)
                endpoint = flight.FlightEndpoint(name, [self.location_uri])
                yield flight.FlightInfo(
                    arrow_tbl.schema,
                    descriptor,
                    [endpoint],
                    df.shape[0],
                    arrow_tbl.nbytes,
                )

    def get_flight_info(self, context, descriptor):
        if not _HAS_PYARROW_FLIGHT:
            return None
        key = descriptor.command.decode("utf-8") if descriptor.command else (
            descriptor.path[0].decode("utf-8") if descriptor.path else ""
        )

        # Parse potential JSON or SQL command
        tbl_name = key
        sql_query = ""
        tenant_id = "default"
        if key.startswith("{"):
            try:
                cmd_data = json.loads(key)
                tbl_name = cmd_data.get("table", "")
                sql_query = cmd_data.get("sql", "")
                tenant_id = cmd_data.get("tenant_id", "default")
            except Exception:
                pass
        elif "FROM " in key.upper():
            sql_query = key
            parts = key.upper().split("FROM ")
            tbl_name = parts[1].strip().split()[0].rstrip(";")

        with self._lock:
            df = self._catalog.get(tbl_name)
        if df is None:
            raise KeyError(f"Table '{tbl_name}' not found in OpenKL Flight catalog")

        ticket_id = f"ticket_{int(time.time() * 1000)}"
        if not self.governor.acquire_query_slot(ticket_id, tenant_id):
            raise RuntimeError("Flight server query capacity reached (quota full)")

        arrow_tbl = to_arrow(df)
        ticket_payload = json.dumps({"ticket_id": ticket_id, "table": tbl_name, "sql": sql_query}).encode("utf-8")
        endpoint = flight.FlightEndpoint(ticket_payload, [self.location_uri])
        return flight.FlightInfo(
            arrow_tbl.schema,
            descriptor,
            [endpoint],
            df.shape[0],
            arrow_tbl.nbytes
        )

    def do_get(self, context, ticket):
        if not _HAS_PYARROW_FLIGHT:
            return None
        payload = ticket.ticket.decode("utf-8")
        tbl_name = payload
        ticket_id = None
        sql_query = ""

        if payload.startswith("{"):
            try:
                meta = json.loads(payload)
                ticket_id = meta.get("ticket_id")
                tbl_name = meta.get("table")
                sql_query = meta.get("sql", "")
            except Exception:
                pass

        if ticket_id and self.governor.is_cancelled(ticket_id):
            if ticket_id:
                self.governor.release_query_slot(ticket_id)
            raise RuntimeError("Query was cancelled by kill switch")

        with self._lock:
            df = self._catalog.get(tbl_name)
        if df is None:
            if ticket_id:
                self.governor.release_query_slot(ticket_id)
            raise KeyError(f"Table '{tbl_name}' not found")

        # SQL execution if query provided
        if sql_query and sql_query.strip().upper() != f"SELECT * FROM {tbl_name}".upper():
            from ..analytics.sql import sql as run_sql
            df = run_sql(sql_query, **{tbl_name: df})

        arrow_tbl = to_arrow(df)

        if ticket_id:
            if not self.governor.track_allocation(ticket_id, arrow_tbl.nbytes):
                self.governor.release_query_slot(ticket_id)
                raise MemoryError("Query exceeded multi-tenant memory quota")
            self.governor.release_query_slot(ticket_id)

        return flight.RecordBatchStream(arrow_tbl)

    def do_put(self, context, descriptor, reader, writer):
        if not _HAS_PYARROW_FLIGHT:
            return
        tbl_name = descriptor.path[0].decode("utf-8") if descriptor.path else "uploaded_table"
        arrow_table = reader.read_all()
        df = from_arrow(arrow_table)
        self.register_table(tbl_name, df)

    def do_action(self, context, action):
        if not _HAS_PYARROW_FLIGHT:
            return
        action_type = action.type
        body = action.body.to_pybytes().decode("utf-8") if action.body else ""

        if action_type == "cancel_query":
            self.governor.cancel_query(body)
            yield flight.Result(b"OK")
        elif action_type == "get_stats":
            stats = json.dumps(self.governor.get_stats()).encode("utf-8")
            yield flight.Result(stats)
        elif action_type == "drop_table":
            success = self.drop_table(body)
            yield flight.Result(b"OK" if success else b"NOT_FOUND")
        else:
            yield flight.Result(b"UNKNOWN_ACTION")


class FlightSQLClient:
    """High-Performance client for querying OpenKL Arrow Flight SQL Server."""

    def __init__(self, location: str = "grpc://localhost:8815", mock_server: Optional[FlightSQLServer] = None):
        self.location = location
        self._mock_server = mock_server
        self._client = None
        if _HAS_PYARROW_FLIGHT and not mock_server:
            try:
                self._client = flight.FlightClient(location)
            except Exception:
                self._client = None

    def execute(self, query_or_table: str, tenant_id: str = "default") -> DataFrame:
        """Execute a SQL query or table fetch against the remote OpenKL Flight server."""
        if self._mock_server:
            # Direct server evaluation
            tbl_name = query_or_table.strip()
            sql_query = ""
            pos = query_or_table.upper().find("FROM ")
            if pos != -1:
                sql_query = query_or_table
                rest = query_or_table[pos + 5:].strip()
                tbl_name = rest.split()[0].rstrip(";")

            df = self._mock_server.get_table(tbl_name)
            if df is None:
                raise KeyError(f"Table '{tbl_name}' not found on Flight server")

            if sql_query:
                from ..analytics.sql import sql as run_sql
                return run_sql(sql_query, **{tbl_name: df})
            return df.copy()

        if self._client:
            cmd = json.dumps({"sql": query_or_table, "tenant_id": tenant_id})
            descriptor = flight.FlightDescriptor.for_command(cmd.encode("utf-8"))
            info = self._client.get_flight_info(descriptor)
            reader = self._client.do_get(info.endpoints[0].ticket)
            arrow_tbl = reader.read_all()
            return from_arrow(arrow_tbl)

        raise RuntimeError("No active Flight connection available")

    def upload(self, name: str, df: DataFrame):
        """Upload a DataFrame to the remote Flight server."""
        if self._mock_server:
            self._mock_server.register_table(name, df)
            return
        if self._client:
            arrow_tbl = to_arrow(df)
            descriptor = flight.FlightDescriptor.for_path(name)
            writer, _ = self._client.do_put(descriptor, arrow_tbl.schema)
            writer.write_table(arrow_tbl)
            writer.close()
            return
        raise RuntimeError("No active Flight connection available")

    def list_tables(self) -> List[str]:
        """List available tables on the Flight server."""
        if self._mock_server:
            return self._mock_server.list_tables()
        if self._client:
            flights = self._client.list_flights()
            tables = []
            for f in flights:
                if f.descriptor.path:
                    tables.append(f.descriptor.path[0].decode("utf-8"))
            return sorted(tables)
        return []

    def cancel_query(self, query_id: str):
        """Send query kill switch action to the Flight server."""
        if self._mock_server:
            self._mock_server.governor.cancel_query(query_id)
            return
        if self._client:
            action = flight.Action("cancel_query", query_id.encode("utf-8"))
            list(self._client.do_action(action))

    def get_memory_stats(self) -> Dict[str, Any]:
        """Fetch server memory governance statistics."""
        if self._mock_server:
            return self._mock_server.governor.get_stats()
        if self._client:
            action = flight.Action("get_stats", b"")
            for result in self._client.do_action(action):
                return json.loads(result.body.to_pybytes().decode("utf-8"))
        return {}

    def close(self):
        if self._client:
            try:
                self._client.close()
            except Exception:
                pass
            self._client = None


def connect(location: str = "grpc://localhost:8815", mock_server: Optional[FlightSQLServer] = None) -> FlightSQLClient:
    """Create a high-performance Arrow Flight SQL client connection."""
    return FlightSQLClient(location=location, mock_server=mock_server)


flight_connect = connect
