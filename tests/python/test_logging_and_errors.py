"""
Phase 78: Logging and Error Message Unit Tests.
"""
import logging
import pytest
import numpy as np
import openkl as okl


def test_set_and_get_log_level():
    okl.set_log_level("DEBUG")
    assert okl.get_log_level() == logging.DEBUG

    okl.set_log_level("WARNING")
    assert okl.get_log_level() == logging.WARNING

    okl.set_log_level(logging.INFO)
    assert okl.get_log_level() == logging.INFO


def test_lazy_explain_formatting():
    df = okl.DataFrame({"x": np.array([1, 2, 3]), "y": np.array([10.0, 20.0, 30.0])})
    lazy = df.lazy().filter(okl.col("x") > 1).select("y")

    # Unoptimized AST explanation
    logical_plan = lazy.explain(optimized=False)
    assert "Logical Query Plan" in logical_plan
    assert "DataFrameScan" in logical_plan
    assert "Filter" in logical_plan

    # Optimized Physical DAG explanation
    opt_plan = lazy.explain(optimized=True)
    assert "Optimized Query Plan" in opt_plan
    assert "DataFrameScan" in opt_plan


def test_actionable_error_messages():
    df = okl.DataFrame({"a": np.array([1.0, 2.0, 3.0])})

    # Missing column access
    with pytest.raises(ValueError) as excinfo:
        _ = df["nonexistent_column"]
    assert "Column not found: nonexistent_column" in str(excinfo.value)

    # Invalid SQL syntax
    with pytest.raises(ValueError) as excinfo:
        _ = okl.sql("SELECT FROM FROM WHERE INVALID;")
    assert "OpenKL SQL Syntax or Execution Error" in str(excinfo.value)
