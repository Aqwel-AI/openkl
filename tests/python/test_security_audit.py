"""
Phase 92: Security Review Automated Verification Tests.
Tests IPC name sanitization, Flight SQL localhost defaults, and security disclosures.
"""

from pathlib import Path
import pytest
import openkl as okl
from openkl.flight import FlightSQLServer, _HAS_PYARROW_FLIGHT
from openkl.ipc import SharedMemoryTable

REPO_ROOT = Path(__file__).resolve().parent.parent.parent


def test_ipc_name_sanitization_rejects_traversal():
    """Verify SharedMemoryTable rejects path traversal strings."""
    df = okl.DataFrame({"val": [1, 2, 3]})
    with pytest.raises((ValueError, RuntimeError), match="directory traversal"):
        SharedMemoryTable.create("../malicious_escape", df)


def test_flight_server_defaults_to_localhost():
    """Verify FlightSQLServer binds to localhost (127.0.0.1) by default."""
    import inspect
    sig = inspect.signature(FlightSQLServer.__init__)
    default_loc = sig.parameters["location"].default
    assert "127.0.0.1" in default_loc
    assert "0.0.0.0" not in default_loc

    server = FlightSQLServer(location="grpc://127.0.0.1:8826", max_memory_bytes=1024 * 1024)
    try:
        assert "127.0.0.1" in server.location_uri
        assert "0.0.0.0" not in server.location_uri
    finally:
        server.shutdown()


def test_flight_server_accepts_auth_token():
    """Verify FlightSQLServer initializes with optional auth_token parameter."""
    server = FlightSQLServer(location="grpc://127.0.0.1:8827", auth_token="secret_token_123")
    try:
        assert server.auth_token == "secret_token_123"
    finally:
        server.shutdown()


def test_security_review_docs_exist():
    """Verify security documentation and policies exist."""
    sec_doc = REPO_ROOT / "docs" / "SECURITY_REVIEW.md"
    assert sec_doc.exists()
    content = sec_doc.read_text(encoding="utf-8")
    assert "Threat Model" in content
    assert "0600" in content
    assert "security@aqwel.ai" in content


def test_crypto_disclaimer_documented():
    """Verify crypto module documentation includes research/audit disclaimer."""
    sec_doc = REPO_ROOT / "docs" / "SECURITY_REVIEW.md"
    content = sec_doc.read_text(encoding="utf-8")
    assert "Homomorphic" in content
    assert "research-grade" in content
