"""
Test Suite for Module 9: Headless Export & Multi-Format Rendering (Phases 181–190).
Validates PNG, BMP, PPM, SVG, PDF, EPS, HTML, Jupyter display protocols, and memory resilience.
"""

import os
import tempfile
import pytest
import numpy as np
import openkl as okl
import openkl.numpy as knp
import openkl.plot as kplot
import openkl.pyplot as plt

def test_phase_181_submillisecond_png_export():
    fig = kplot.Figure(200, 200)
    fig.plot([0, 1, 2], [0, 1, 4])
    png_bytes = fig.to_png_bytes()
    assert len(png_bytes) > 8
    assert png_bytes[:8] == b"\x89PNG\r\n\x1a\n"

def test_phase_182_bmp_and_ppm_export():
    fig = kplot.Figure(100, 100)
    fig.plot([0, 1], [0, 1])

    with tempfile.NamedTemporaryFile(suffix=".bmp", delete=False) as tmp_bmp:
        bmp_path = tmp_bmp.name
    with tempfile.NamedTemporaryFile(suffix=".ppm", delete=False) as tmp_ppm:
        ppm_path = tmp_ppm.name

    try:
        fig.savefig(bmp_path)
        assert os.path.exists(bmp_path)
        with open(bmp_path, "rb") as f:
            header = f.read(2)
            assert header == b"BM"

        fig.savefig(ppm_path)
        assert os.path.exists(ppm_path)
        with open(ppm_path, "rb") as f:
            header = f.read(2)
            assert header == b"P6"
    finally:
        if os.path.exists(bmp_path): os.remove(bmp_path)
        if os.path.exists(ppm_path): os.remove(ppm_path)

def test_phase_183_vector_svg_export():
    fig = kplot.Figure(300, 200)
    fig.plot([0, 10, 20], [5, 15, 25], color="red", line_width=2.0)
    fig.set_title("Test SVG")
    svg_str = fig.to_svg()
    assert "<svg" in svg_str
    assert "</svg>" in svg_str
    assert "Test SVG" in svg_str

def test_phase_184_pdf_and_eps_export():
    fig = kplot.Figure(200, 200)
    fig.plot([0, 1], [1, 2])

    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp_pdf:
        pdf_path = tmp_pdf.name
    with tempfile.NamedTemporaryFile(suffix=".eps", delete=False) as tmp_eps:
        eps_path = tmp_eps.name

    try:
        fig.savefig(pdf_path)
        assert os.path.exists(pdf_path)
        with open(pdf_path, "rb") as f:
            assert f.read(4) == b"%PDF"

        fig.savefig(eps_path)
        assert os.path.exists(eps_path)
        with open(eps_path, "r", errors="ignore") as f:
            assert "%!PS" in f.read(20)
    finally:
        if os.path.exists(pdf_path): os.remove(pdf_path)
        if os.path.exists(eps_path): os.remove(eps_path)

def test_phase_185_jupyter_repr_protocols():
    fig = kplot.Figure(150, 150)
    fig.plot([0, 1], [0, 1])

    # _repr_png_
    png = fig._repr_png_()
    assert isinstance(png, bytes)
    assert png.startswith(b"\x89PNG")

    # _repr_html_
    html = fig._repr_html_()
    assert isinstance(html, str)
    assert '<img src="data:image/png;base64,' in html

    # _repr_svg_
    svg = fig._repr_svg_()
    assert "<svg" in svg

def test_phase_186_animation_generator():
    fig = kplot.Figure(100, 100)
    def update(frame):
        fig.plot([0, frame], [0, frame])

    anim = kplot.Animation(fig, update, frames=5)
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
        path = tmp.name
    try:
        anim.save(path)
        assert os.path.exists(path)
    finally:
        if os.path.exists(path): os.remove(path)

def test_phase_187_batch_headless_report_generator():
    figs = [kplot.Figure(100, 100) for _ in range(4)]
    for i, f in enumerate(figs):
        f.plot([0, 1], [0, i])

    tmps = [tempfile.NamedTemporaryFile(suffix=".png", delete=False).name for _ in range(4)]
    try:
        kplot.batch_render(figs, tmps, n_workers=2)
        for p in tmps:
            assert os.path.exists(p)
            assert os.path.getsize(p) > 0
    finally:
        for p in tmps:
            if os.path.exists(p): os.remove(p)

def test_phase_188_standalone_html_dashboard():
    fig = kplot.Figure(200, 150)
    fig.plot([1, 2, 3], [4, 5, 6])
    with tempfile.NamedTemporaryFile(suffix=".html", delete=False) as tmp:
        path = tmp.name
    try:
        fig.save_html(path)
        assert os.path.exists(path)
        with open(path, "r") as f:
            content = f.read()
            assert "<!DOCTYPE html>" in content
            assert "data:image/png;base64," in content
    finally:
        if os.path.exists(path): os.remove(path)

def test_phase_189_streamlit_and_dash_connectors():
    fig = kplot.Figure(120, 120)
    fig.plot([0, 1], [1, 0])
    stream = fig.to_streamlit()
    assert hasattr(stream, "read")
    data_uri = fig.to_dash_image()
    assert data_uri.startswith("data:image/png;base64,")

def test_phase_190_memory_resilience_and_context_manager():
    # Context manager
    with kplot.Figure(100, 100) as fig:
        fig.plot([0, 1], [0, 1])
        assert not fig._is_closed
    assert fig._is_closed

    # plt.close
    fig = plt.figure()
    plt.plot([1, 2], [3, 4])
    plt.close("all")
    assert plt.gcf() is not fig
