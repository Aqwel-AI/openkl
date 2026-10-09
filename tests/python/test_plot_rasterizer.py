"""
Test Suite for Module 6: GPU Hardware Rasterization Pipeline (Phases 151–160).
Validates openkl.plot and openkl.pyplot bare-metal rendering engine.
"""

import os
import tempfile
import pytest
import numpy as np
import openkl as okl
import openkl.numpy as knp
import openkl.plot as kplot
import openkl.pyplot as plt

def test_phase_151_framebuffer_allocation():
    fig = kplot.Figure(400, 300, 100.0)
    fb = fig.framebuffer
    assert fb.width == 400
    assert fb.height == 300
    assert fb.size_bytes == 400 * 300 * 4

def test_phase_154_line_drawing_and_to_numpy():
    fig = kplot.Figure(200, 200, 100.0)
    x = knp.array([10.0, 100.0, 180.0])
    y = knp.array([10.0, 150.0, 30.0])
    fig.plot(x, y, color="blue", line_width=2.0)
    pix = fig.to_numpy()
    assert pix.shape == (200, 200, 4)
    assert pix.dtype == "uint8"
    assert np.any(pix.to_numpy() < 255) # Drawing occurred

def test_phase_152_scatter_and_alpha():
    fig = kplot.Figure(200, 200, 100.0)
    x = knp.random.uniform(0, 10, size=(100,))
    y = knp.random.uniform(0, 10, size=(100,))
    fig.scatter(x, y, s=5.0, color="red", alpha=0.5)
    pix = fig.to_numpy()
    assert pix.shape == (200, 200, 4)

def test_phase_160_png_export():
    plt.clf()
    plt.figure(figsize=(4, 3), dpi=100)
    x = knp.linspace(0, 10, 50)
    y = knp.sin(x)
    plt.plot(x, y, color="green", linewidth=2.0)
    plt.title("OpenKL Wave")
    plt.xlabel("Time (s)")
    plt.ylabel("Amplitude")
    plt.grid(True)

    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
        tmp_path = tmp.name

    try:
        plt.savefig(tmp_path)
        assert os.path.exists(tmp_path)
        assert os.path.getsize(tmp_path) > 100 # Valid PNG header & data
        with open(tmp_path, "rb") as f:
            header = f.read(8)
            assert header == b"\x89PNG\r\n\x1a\n"
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
