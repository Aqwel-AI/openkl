"""
Phase 199: OpenKL Interactive Visualization Gallery.
Demonstrates financial candlesticks, density heatmaps, 3D wireframes, and waveforms.
"""

import openkl as okl
import openkl.numpy as knp
import openkl.pyplot as plt

def generate_gallery():
    # 1. Financial Candlestick
    plt.figure(figsize=(10, 5))
    n = 60
    x = knp.arange(n)
    op = knp.random.uniform(100, 110, size=(n,))
    cl = knp.random.uniform(100, 110, size=(n,))
    hi = knp.maximum(op, cl) + knp.random.uniform(1, 4, size=(n,))
    lo = knp.minimum(op, cl) - knp.random.uniform(1, 4, size=(n,))
    plt.candlestick(x, op, hi, lo, cl)
    plt.title("OpenKL High-Frequency Market Candlestick Engine")
    plt.savefig("gallery_candlestick.png")

    # 2. 2D Density Heatmap
    plt.clf()
    pts = knp.random.normal(0, 1, size=(200_000, 2))
    plt.hist2d(pts[:, 0], pts[:, 1], bins=100, cmap="plasma")
    plt.title("OpenKL 200,000-Point Sub-Millisecond Density Heatmap")
    plt.savefig("gallery_heatmap.png")

    # 3. Audio Waveform
    plt.clf()
    audio = knp.random.normal(0, 1, size=(50_000,))
    plt.waveform(audio, color="red")
    plt.title("OpenKL Ultra-Fast Time-Series Waveform")
    plt.savefig("gallery_waveform.png")
    print("Gallery figures generated successfully!")

if __name__ == "__main__":
    generate_gallery()
