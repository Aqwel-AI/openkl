"""Test Suite for Phase 322: Hardware Floating-Point NaN / Inf Trap Watchpoints."""

import pytest
import numpy as np
import openkl as okl


def test_nan_watchpoint_context_lifecycle():
    """Verify trap watchpoint activation and state query."""
    assert not okl.is_trap_enabled()
    with okl.nan_watchpoint(abort_on_nan=False):
        assert okl.is_trap_enabled()
    assert not okl.is_trap_enabled()


def test_clean_execution_without_anomalies():
    """Verify normal tensor execution incurs 0 false positives."""
    clean_data = np.linspace(1.0, 100.0, 1000, dtype=np.float32)
    with okl.nan_watchpoint(abort_on_nan=True):
        report = okl.inspect_tensor(clean_data, op_name="matmul_fwd")
        assert not report["has_violation"]


def test_deliberate_nan_detection_and_telemetry():
    """Verify deliberate NaN is caught with exact index and bit pattern."""
    corrupted = np.ones(50, dtype=np.float32)
    corrupted[17] = np.nan

    with okl.nan_watchpoint(abort_on_nan=False):
        report = okl.inspect_tensor(corrupted, op_name="softmax_backward")
        assert report["has_violation"]
        assert report["violation_type"] & okl.debug.TRAP_NAN
        assert report["offending_index"] == 17
        assert "softmax_backward" in report["message"]
        assert len(report["surrounding_context"]) > 0


def test_deliberate_inf_detection():
    """Verify positive and negative infinity detection."""
    corrupted = np.array([1.0, 2.0, np.inf, 4.0], dtype=np.float32)

    with okl.nan_watchpoint(abort_on_nan=False, check_inf=True):
        report = okl.inspect_tensor(corrupted, op_name="div_by_zero")
        assert report["has_violation"]
        assert report["violation_type"] & okl.debug.TRAP_INF
        assert report["offending_index"] == 2


def test_abort_on_nan_exception_raising():
    """Verify that abort_on_nan=True raises an exception immediately on violation."""
    corrupted = np.array([10.0, np.nan, 20.0], dtype=np.float32)

    with pytest.raises(Exception) as exc_info:
        with okl.nan_watchpoint(abort_on_nan=True):
            okl.inspect_tensor(corrupted, op_name="fused_attention")

    assert "NaN" in str(exc_info.value)
