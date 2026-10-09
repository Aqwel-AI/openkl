"""
Test Suite for Module 7: Massive-Scale 10M+ Point Visualizations (Phases 161–170).
Validates high-performance visual primitives: scatter, heatmap, hist, candlestick, waveform, etc.
"""

import os
import tempfile
import pytest
import numpy as np
import openkl as okl
import openkl.numpy as knp
import openkl.plot as kplot
import openkl.pyplot as plt

def test_phase_161_massive_scatter_plot():
    # 100,000 points test (instantaneous subpixel rasterization)
    n = 100_000
    x = knp.random.uniform(0.0, 100.0, size=(n,))
    y = knp.random.uniform(0.0, 100.0, size=(n,))

    fig = kplot.Figure(400, 300)
    fig.scatter(x, y, s=2.0, color="blue", alpha=0.5)
    pix = fig.to_numpy()
    assert pix.shape == (300, 400, 4)
    assert pix.dtype == "uint8"

def test_phase_162_2d_density_heatmap():
    n = 50_000
    x = knp.random.normal(50.0, 15.0, size=(n,))
    y = knp.random.normal(50.0, 15.0, size=(n,))

    fig = kplot.Figure(300, 300)
    fig.hist2d(x, y, bins_x=30, bins_y=30, cmap="plasma")
    pix = fig.to_numpy()
    assert pix.shape == (300, 300, 4)

def test_phase_163_vectorized_histogram():
    x = knp.random.normal(0.0, 1.0, size=(10_000,))
    fig = kplot.Figure(400, 300)
    fig.hist(x, bins=20, color="green", density=True)
    pix = fig.to_numpy()
    assert pix.shape == (300, 400, 4)

def test_phase_164_candlestick_financial_engine():
    n = 50
    x = knp.arange(n)
    op = knp.random.uniform(100.0, 110.0, size=(n,))
    cl = knp.random.uniform(100.0, 110.0, size=(n,))
    hi = knp.maximum(op, cl) + knp.random.uniform(1.0, 5.0, size=(n,))
    lo = knp.minimum(op, cl) - knp.random.uniform(1.0, 5.0, size=(n,))

    fig = kplot.Figure(500, 300)
    fig.candlestick(x, op, hi, lo, cl, width=0.6)
    pix = fig.to_numpy()
    assert pix.shape == (300, 500, 4)

def test_phase_165_waveform_and_multiline():
    n = 20_000
    y = knp.random.normal(0.0, 1.0, size=(n,))
    fig = kplot.Figure(400, 200)
    fig.waveform(y, color="red")
    pix = fig.to_numpy()
    assert pix.shape == (200, 400, 4)

def test_phase_167_hexbin_visualization():
    n = 5_000
    x = knp.random.uniform(0.0, 50.0, size=(n,))
    y = knp.random.uniform(0.0, 50.0, size=(n,))
    df = okl.DataFrame({"x": x.to_numpy(), "y": y.to_numpy()})
    fig = df.plot.hexbin("x", "y")
    pix = fig.to_numpy()
    assert pix.shape[2] == 4

def test_phase_168_bar_and_barh():
    x = knp.array([1.0, 2.0, 3.0, 4.0])
    h = knp.array([10.0, 25.0, 15.0, 30.0])

    fig = kplot.Figure(400, 300)
    fig.bar(x, h, width=0.5, color="purple", label="Sales")
    pix = fig.to_numpy()
    assert pix.shape == (300, 400, 4)

    fig2 = kplot.Figure(400, 300)
    fig2.barh(x, h, height=0.5, color="orange")
    pix2 = fig2.to_numpy()
    assert pix2.shape == (300, 400, 4)

def test_phase_169_distribution_fill_between():
    x = knp.linspace(0.0, 10.0, 100)
    y1 = knp.array(np.sin(x.to_numpy()))
    y2 = y1 + 1.0

    fig = kplot.Figure(400, 300)
    fig.fill_between(x, y1, y2, color="blue", alpha=0.4, label="Confidence")
    pix = fig.to_numpy()
    assert pix.shape == (300, 400, 4)

def test_phase_170_network_topology_plot():
    # Nodes and edges
    x = knp.array([10.0, 50.0, 90.0, 30.0])
    y = knp.array([20.0, 80.0, 20.0, 40.0])

    fig = kplot.Figure(400, 300)
    fig.scatter(x, y, s=6.0, color="red")
    fig.plot(knp.array([10.0, 50.0]), knp.array([20.0, 80.0]), color="gray")
    fig.plot(knp.array([50.0, 90.0]), knp.array([80.0, 20.0]), color="gray")
    pix = fig.to_numpy()
    assert pix.shape == (300, 400, 4)
