import pytest
import numpy as np
import openkl as okl
from openkl.flight import MemoryGovernor, FlightSQLServer, _HAS_PYARROW_FLIGHT

def test_memory_governor_lifecycle():
    gov = MemoryGovernor(max_memory_bytes=1000, max_concurrent_queries=2)
    
    assert gov.acquire_query_slot("q1", "tenant_a") is True
    assert gov.acquire_query_slot("q2", "tenant_b") is True
    # Exceed max concurrent queries
    assert gov.acquire_query_slot("q3", "tenant_c") is False
    
    assert gov.active_query_count() == 2
    
    # Track allocations within budget
    assert gov.track_allocation("q1", 400) is True
    assert gov.current_memory_usage() == 400
    assert gov.peak_memory_usage() == 400
    
    # Exceed max memory limit
    assert gov.track_allocation("q2", 700) is False
    assert gov.is_cancelled("q2") is True
    # Future allocations on cancelled query fail
    assert gov.track_allocation("q2", 10) is False
    
    gov.cancel_query("q1")
    assert gov.is_cancelled("q1") is True
    
    stats = gov.get_stats()
    assert stats["max_memory_bytes"] == 1000
    assert stats["max_concurrent_queries"] == 2
    
    gov.release_query_slot("q1")
    assert gov.active_query_count() == 1
    assert gov.current_memory_usage() == 0
    
    gov.reset()
    assert gov.active_query_count() == 0
    assert gov.current_memory_usage() == 0

def test_flight_sql_server_catalog_and_mock():
    server = FlightSQLServer(location="grpc://127.0.0.1:18815", max_memory_bytes=5000)
    df = okl.DataFrame({"a": np.array([1, 2, 3]), "b": np.array([4.0, 5.0, 6.0])})
    
    server.register_table("users", df)
    assert "users" in server.list_tables()
    
    tbl = server.get_table("users")
    assert tbl is not None
    assert tbl.shape == (3, 2)
    
    assert server.drop_table("users") is True
    assert server.drop_table("non_existent") is False
    assert "users" not in server.list_tables()
