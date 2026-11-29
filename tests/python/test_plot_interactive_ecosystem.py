"""
Test Suite for Module 10: Interactive Canvas, WebGPU & Ecosystem Integration .
Validates 3D plots, hit testing, streaming, WebGPU canvas export, linked brushing, zero-copy pipeline, and v2.0 release milestone.
"""

import os
import tempfile
import pytest
import numpy as np
import openkl as okl
import openkl.numpy as knp
import openkl.plot as kplot
import openkl.pyplot as plt

def test_phase_191_native_window_and_show():
    fig = kplot.Figure(200, 200)
    fig.plot([0, 1], [0, 1])
    # Verify show() generates preview without exceptions
    fig.show(block=False)
    plt.show(block=False)

def test_phase_192_webgpu_canvas_engine():
    fig = kplot.Figure(800, 600)
    fig.plot([0, 10], [0, 10])
    html = fig.to_webgpu_html()
    assert "navigator.gpu" in html
    assert "gpuCanvas" in html

def test_phase_193_streaming_visualizer():
    stream = kplot.StreamingPlot(capacity=100)
    for i in range(25):
        stream.push(float(i), float(i * i))
    fig = stream.render_frame()
    pix = fig.to_numpy()
    assert pix.shape[2] == 4

def test_phase_194_spatial_queries_hit_test_and_selection():
    fig = kplot.Figure(400, 300)
    x = knp.array([10.0, 50.0, 100.0, 150.0])
    y = knp.array([10.0, 50.0, 100.0, 150.0])
    fig.scatter(x, y, s=5.0)

    # Hit test near (50, 50)
    idx = fig.hit_test(51.0, 49.0, max_dist=10.0)
    assert idx == 1

    # Select box around (0, 0) to (60, 60) -> points 0 and 1
    selected = fig.select_rect(0.0, 0.0, 60.0, 60.0)
    assert 0 in selected
    assert 1 in selected
    assert 2 not in selected

def test_phase_195_3d_surface_and_scatter():
    fig = kplot.Figure(400, 400)
    # 3D scatter
    x = knp.linspace(-5, 5, 20)
    y = knp.linspace(-5, 5, 20)
    z = knp.linspace(0, 10, 20)
    fig.scatter3d(x, y, z, s=3.0, color="red", elev=30.0, azim=45.0)
    pix = fig.to_numpy()
    assert pix.shape[2] == 4

    # 3D surface
    fig2, ax = plt.subplots()
    X = knp.zeros((10, 10))
    Y = knp.zeros((10, 10))
    Z = knp.zeros((10, 10))
    ax.plot_surface(X, Y, Z, cmap="viridis")
    pix2 = fig2.to_numpy()
    assert pix2.shape[2] == 4

def test_phase_196_linked_dashboard_brushing():
    fig1 = kplot.Figure(200, 200)
    fig2 = kplot.Figure(200, 200)
    dash = kplot.LinkedDashboard([fig1, fig2])
    dash.brush([0, 1, 2])
    assert dash.selected_indices == [0, 1, 2]

def test_phase_197_zero_copy_unified_pipeline():
    # End-to-end pipeline: DataFrame -> Filter -> NDArray math -> Plot
    df = okl.DataFrame({
        "time": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        "val": [10.0, 15.0, 13.0, 25.0, 30.0, 28.0]
    })
    filtered = df.filter(df["val"] > 12.0)
    arr_val = knp.array(filtered["val"].to_numpy())
    doubled = arr_val * 2.0

    fig = kplot.Figure(300, 200)
    fig.plot(filtered["time"], doubled, color="green", line_width=2.0)
    pix = fig.to_numpy()
    assert pix.shape == (200, 300, 4)

def test_phase_200_v2_unified_release_milestone():
    # The project was renumbered to 0.1.0; check the version agrees with the manifest.
    import re
    from pathlib import Path
    pyproject = (Path(__file__).resolve().parents[2] / "pyproject.toml").read_text(encoding="utf-8")
    declared = re.search(r'^version\s*=\s*"([^"]+)"', pyproject, re.MULTILINE).group(1)
    assert okl.__version__ == declared
    assert hasattr(okl, "numpy")
    assert hasattr(okl, "plot")
    assert hasattr(okl, "pyplot")
    assert hasattr(okl, "DataFrame")
