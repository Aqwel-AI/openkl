"""Test Suite for Phase 323: Native Terminal ANSI & WebGPU Interactive Tensor Visualizer."""

import pytest
import numpy as np
import openkl as okl


def test_tensor_compute_stats():
    """Verify statistical summary computation."""
    data = np.array([0.0, 10.0, 20.0, 30.0, 40.0], dtype=np.float32)
    st = okl.viz.compute_stats(data)

    assert st["min_val"] == 0.0
    assert st["max_val"] == 40.0
    assert st["mean_val"] == 20.0
    assert st["zero_count"] == 1
    assert st["nan_count"] == 0
    assert st["total_count"] == 5


def test_sparkline_unicode_generation():
    """Verify 1D sparkline string with Unicode block characters."""
    data = np.linspace(0.0, 1.0, 20, dtype=np.float32)
    line = okl.viz.sparkline(data, width=20)

    assert len(line) > 0
    # First character should be lowest block, last should be highest block
    assert line[0] == " "
    assert line[-1] == "█"


def test_heatmap_2d_ansi_formatting():
    """Verify 2D matrix heatmap produces valid ANSI color escapes and headers."""
    mat = np.arange(100, dtype=np.float32).reshape(10, 10)
    out = okl.viz.heatmap_2d(mat, max_rows=10, max_cols=10, use_color=True)

    assert "[OpenKL Tensor Heatmap: 10 x 10" in out
    assert "\033[" in out  # Contains ANSI escape codes


def test_histogram_generation():
    """Verify distribution histogram renders bins and bar characters."""
    np.random.seed(42)
    data = np.random.randn(500).astype(np.float32)
    hist_str = okl.viz.histogram(data, bins=10, bar_width=20)

    assert "[OpenKL Distribution Histogram: N=500" in hist_str
    assert "█" in hist_str
    assert ".." in hist_str


def test_sparsity_pattern_rendering():
    """Verify sparsity pattern distinguishes zero and non-zero entries."""
    mat = np.zeros((4, 4), dtype=np.float32)
    mat[0, 0] = 1.0
    mat[2, 3] = 5.5

    pattern = okl.viz.sparsity(mat, max_rows=4, max_cols=4)
    assert "[OpenKL Sparsity Pattern (4 x 4)]" in pattern
    assert "*" in pattern
    assert "." in pattern


def test_standalone_webgpu_html_generation():
    """Verify WebGPU viewer HTML5 output is valid and self-contained."""
    mat = np.random.rand(8, 8).astype(np.float32)
    html = okl.viz.generate_webgpu_html(mat, title="Custom Test Viewer")

    assert "<!DOCTYPE html>" in html
    assert "<canvas id=\"canvas\"></canvas>" in html
    assert "Custom Test Viewer" in html
    assert "WebGL / WebGPU" in html
    assert "const rows = 8;" in html
    assert "const cols = 8;" in html
