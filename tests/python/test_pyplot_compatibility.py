"""
Test Suite for Module 8: Matplotlib Drop-In API Compatibility (Phases 171–180).
Validates openkl.pyplot state machine, Axes hierarchy, styling, and DataFrame.plot.
"""

import os
import tempfile
import pytest
import numpy as np
import openkl as okl
import openkl.numpy as knp
import openkl.pyplot as plt

def test_phase_171_state_machine_interface():
    plt.clf()
    fig = plt.figure(figsize=(6, 4), dpi=100)
    assert plt.gcf() is fig

    x = knp.linspace(0, 10, 50)
    y = knp.array(np.cos(x.to_numpy()))

    plt.plot(x, y, label="Cosine", color="blue")
    plt.title("Cos Wave")
    plt.xlabel("Time")
    plt.ylabel("Amp")
    plt.grid(True)
    plt.xlim(0.0, 10.0)
    plt.ylim(-1.5, 1.5)

    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
        tmp_name = tmp.name
    try:
        plt.savefig(tmp_name)
        assert os.path.exists(tmp_name)
        assert os.path.getsize(tmp_name) > 0
    finally:
        if os.path.exists(tmp_name):
            os.remove(tmp_name)

def test_phase_172_axes_and_subplots():
    fig, ax = plt.subplots(nrows=1, ncols=1)
    assert isinstance(ax, plt.Axes)
    ax.plot([0, 1, 2], [10, 20, 15], color="red")
    ax.set_title("Subplot 1")
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.grid(True)
    pix = fig.to_numpy()
    assert pix.shape[2] == 4

def test_phase_173_dataframe_plot_accessor():
    df = okl.DataFrame({
        "time": [1.0, 2.0, 3.0, 4.0, 5.0],
        "val": [10.0, 14.0, 12.0, 18.0, 22.0],
    })
    # Line plot
    fig1 = df.plot.line(x="time", y="val")
    assert fig1.width == 800

    # Scatter plot
    fig2 = df.plot.scatter(x="time", y="val")
    assert fig2.height == 600

    # Bar plot
    fig3 = df.plot.bar(x="time", y="val")
    assert fig3.to_numpy().shape[2] == 4

def test_phase_174_legends_and_spans():
    fig, ax = plt.subplots()
    ax.plot([1, 2, 3], [4, 5, 6], label="Line 1", color="blue")
    ax.scatter([1, 2, 3], [6, 5, 4], label="Scatter 1", c="red")
    ax.legend(loc="best")
    ax.axvline(2.0, color="gray", linewidth=1.0)
    ax.axhline(5.0, color="gray", linewidth=1.0)
    ax.axvspan(1.5, 2.5, color="green", alpha=0.1)
    ax.text(2.0, 5.5, "Intersection")
    pix = fig.to_numpy()
    assert pix.shape[2] == 4

def test_phase_175_twin_axes():
    fig, ax1 = plt.subplots()
    ax1.plot([1, 2, 3], [10, 20, 30], color="blue")
    ax2 = ax1.twinx()
    ax2.plot([1, 2, 3], [100, 200, 300], color="red")
    assert ax2 is not None

def test_phase_176_ticker_and_formatters():
    loc1 = plt.LinearLocator(numticks=6)
    assert loc1.numticks == 6
    loc2 = plt.MaxNLocator(nbins=8)
    assert loc2.nbins == 8
    fmt = plt.FuncFormatter(lambda x, pos: f"{x:.2f}")
    assert fmt.func(3.14159, None) == "3.14"

def test_phase_178_style_sheets():
    plt.style.use("dark_background")
    assert plt.rcParams["axes.facecolor"] == "black"
    plt.style.use("default")
    assert plt.rcParams["axes.facecolor"] == "white"

def test_phase_179_image_imshow():
    img_data = knp.random.uniform(0.0, 1.0, size=(64, 64))
    fig, ax = plt.subplots()
    ax.imshow(img_data, cmap="viridis")
    pix = fig.to_numpy()
    assert pix.shape[2] == 4
