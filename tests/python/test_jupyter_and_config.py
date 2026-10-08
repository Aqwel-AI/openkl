"""
Phase 79 & Phase 80: Jupyter HTML Display and Configuration Unit Tests.
"""
import pytest
import numpy as np
import openkl as okl


def test_dataframe_and_series_repr_html():
    df = okl.DataFrame({
        "name": ["Alice", "Bob", "Charlie"],
        "score": np.array([88.5, 92.0, 79.5])
    })
    
    # DataFrame HTML representation
    df_html = df._repr_html_()
    assert "<table" in df_html
    assert "class=\"dataframe\"" in df_html or "class='dataframe'" in df_html
    assert "Alice" in df_html
    assert "score" in df_html
    assert "3 rows × 2 columns" in df_html

    # Series HTML representation
    s_html = df["score"]._repr_html_()
    assert "<table" in s_html
    assert "score" in s_html
    assert "88.5" in s_html
    assert "Length: 3" in s_html


def test_empty_dataframe_and_series_repr_html():
    empty_df = okl.DataFrame({})
    assert "Empty DataFrame" in empty_df._repr_html_()

    empty_s = okl.Series(np.array([]))
    assert "Empty Series" in empty_s._repr_html_()


def test_runtime_config_get_set():
    # Inspect defaults
    assert okl.config.threads >= 1
    assert okl.config.memory_limit_mb >= 64
    assert isinstance(okl.config.spill_dir, str)

    # Programmatic mutations
    okl.config.threads = 8
    assert okl.config.threads == 8

    okl.config.memory_limit_mb = 8192
    assert okl.config.memory_limit_mb == 8192

    okl.config.spill_dir = "/tmp/custom_openkl"
    assert okl.config.spill_dir == "/tmp/custom_openkl"

    okl.config.default_backend = "cpu"
    assert okl.config.default_backend == "cpu"

    with pytest.raises(ValueError):
        okl.config.threads = 0

    with pytest.raises(ValueError):
        okl.config.default_backend = "invalid_gpu"

    config_dict = okl.config.to_dict()
    assert "threads" in config_dict
    assert "memory_limit_mb" in config_dict
