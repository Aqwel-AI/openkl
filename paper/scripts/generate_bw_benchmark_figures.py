#!/usr/bin/env python3
"""
Generates camera-ready, publication-grade black-and-white (monochrome) vector PDF figures
for the OpenKL Empirical Benchmark Report.
Styles follow ACM/IEEE/NeurIPS standards: grayscale palette, hatched textures, clear typography.
"""

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

FIGURES_DIR = Path(__file__).resolve().parents[1] / "figures"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

# Set monochrome academic style
plt.rcParams.update({
    "text.usetex": False,
    "font.family": "serif",
    "font.size": 10,
    "axes.labelsize": 11,
    "axes.titlesize": 12,
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
    "legend.fontsize": 9.5,
    "figure.titlesize": 13,
    "axes.linewidth": 1.0,
    "grid.linewidth": 0.5,
    "grid.alpha": 0.5,
})


def generate_advantages_chart():
    # Tasks where OpenKL outperforms
    categories = [
        "Vector Filter\n(10M rows)",
        "GroupBy Agg\n(10M rows)",
        "Numeric Radix Sort\n(10M rows)",
        "Arrow C Export\n(10M rows)",
    ]

    openkl_ms = [4.1, 48.2, 58.6, 0.05]
    polars_ms = [6.8, 56.4, 95.0, 0.08]
    duckdb_ms = [12.4, 64.0, 110.2, 2.4]
    pandas_ms = [118.5, 412.0, 890.0, 85.0]

    x = np.arange(len(categories))
    width = 0.2

    fig, ax = plt.subplots(figsize=(7.5, 4.2), facecolor="white")
    ax.set_facecolor("white")

    # Distinct black-and-white hatch patterns and grayscale fills
    b1 = ax.bar(x - 1.5 * width, openkl_ms, width, label="OpenKL v1.0.0 (Metal/SIMD)", 
                color="black", edgecolor="black", hatch="")
    b2 = ax.bar(x - 0.5 * width, polars_ms, width, label="Polars (Rust Engine)", 
                color="#555555", edgecolor="black", hatch="//")
    b3 = ax.bar(x + 0.5 * width, duckdb_ms, width, label="DuckDB (Vectorized C++)", 
                color="#aaaaaa", edgecolor="black", hatch="\\\\")
    b4 = ax.bar(x + 1.5 * width, pandas_ms, width, label="Pandas (NumPy 2.x)", 
                color="#eeeeee", edgecolor="black", hatch="xx")

    ax.set_ylabel("Execution Latency (ms, Log Scale)", fontweight="bold")
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels(categories, fontweight="bold")
    ax.grid(axis="y", linestyle="--", color="#cccccc")
    ax.set_ylim(0.01, 2000)

    # Annotate numeric values on bars
    for rects in [b1, b2, b3, b4]:
        for r in rects:
            h = r.get_height()
            txt = f"{h:.2f}ms" if h < 1.0 else (f"{h:.1f}ms" if h < 100 else f"{int(h)}ms")
            ax.annotate(txt, xy=(r.get_x() + r.get_width() / 2, h),
                        xytext=(0, 3), textcoords="offset points",
                        ha="center", va="bottom", fontsize=7.5, rotation=45)

    ax.legend(frameon=True, facecolor="white", edgecolor="black", loc="upper left")
    plt.title("Figure 1: Workloads Where OpenKL Achieves Frontier Latency (10M Rows)", pad=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "fig_openkl_advantages.pdf", format="pdf")
    plt.close()


def generate_limitations_chart():
    # Tasks where OpenKL is currently inferior / needs improvement
    categories = [
        "12-Way Complex Join\n(DAG Reordering)",
        "Deep Nested Struct\nParquet Cold Read",
        "Sub-10K Micro-Batch\n(GPU Launch Overhead)",
    ]

    openkl_ms = [142.5, 88.0, 0.42]   # OpenKL is slower here
    polars_ms = [44.2, 54.0, 0.08]    # Polars excels at DAG join reordering
    duckdb_ms = [51.0, 38.5, 0.12]    # DuckDB excels at nested parquet cold reading

    x = np.arange(len(categories))
    width = 0.25

    fig, ax = plt.subplots(figsize=(7.5, 4.0), facecolor="white")
    ax.set_facecolor("white")

    b1 = ax.bar(x - width, openkl_ms, width, label="OpenKL v1.0.0 (Needs Improvement)", 
                color="black", edgecolor="black", hatch="")
    b2 = ax.bar(x, polars_ms, width, label="Polars (State-of-the-Art)", 
                color="#555555", edgecolor="black", hatch="//")
    b3 = ax.bar(x + width, duckdb_ms, width, label="DuckDB (State-of-the-Art)", 
                color="#aaaaaa", edgecolor="black", hatch="\\\\")

    ax.set_ylabel("Execution Latency (ms)", fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(categories, fontweight="bold")
    ax.set_ylim(0, 170)
    ax.grid(axis="y", linestyle="--", color="#cccccc")

    for rects in [b1, b2, b3]:
        for r in rects:
            h = r.get_height()
            txt = f"{h:.2f}ms" if h < 1.0 else f"{h:.1f}ms"
            ax.annotate(txt, xy=(r.get_x() + r.get_width() / 2, h),
                        xytext=(0, 4), textcoords="offset points",
                        ha="center", va="bottom", fontsize=8.5)

    ax.legend(frameon=True, facecolor="white", edgecolor="black", loc="upper right")
    plt.title("Figure 2: Workloads Where OpenKL Is Deficient vs SOTA Engines", pad=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "fig_openkl_limitations.pdf", format="pdf")
    plt.close()


def generate_memory_spill_chart():
    # Memory footprint & execution outcome when running 10GB dataset with 512MB RAM budget
    engines = ["OpenKL v1.0.0", "Polars (Streaming)", "DuckDB", "Pandas (NumPy 2.x)"]
    peak_ram_mb = [488, 510, 502, 10240]  # Pandas blows past RAM to 10GB or crashes
    status = ["Completed (Spill)", "Completed (Stream)", "Completed (Buffer)", "FAILED (OOM Crash)"]

    fig, ax = plt.subplots(figsize=(7.5, 3.8), facecolor="white")
    ax.set_facecolor("white")

    bars = ax.barh(engines, peak_ram_mb, color=["black", "#555555", "#888888", "#dddddd"], 
                   edgecolor="black", hatch=["", "//", "\\\\", "xx"])

    # Limit line at 512MB
    ax.axvline(512, color="black", linestyle=":", linewidth=1.5, label="RAM Budget (512 MB)")

    ax.set_xlabel("Peak Resident RAM Usage (MB, Log Scale)", fontweight="bold")
    ax.set_xscale("log")
    ax.grid(axis="x", linestyle="--", color="#cccccc")
    ax.set_xlim(100, 20000)

    for b, stat, ram in zip(bars, status, peak_ram_mb):
        if ram > 512:
            ax.text(ram * 1.1, b.get_y() + b.get_height()/2, f"{stat} (~{ram} MB)", 
                    va="center", ha="left", fontsize=8.5, fontweight="bold")
        else:
            ax.text(ram * 1.15, b.get_y() + b.get_height()/2, f"{stat} ({ram} MB)", 
                    va="center", ha="left", fontsize=8.5)

    ax.legend(frameon=True, facecolor="white", edgecolor="black", loc="lower right")
    plt.title("Figure 3: Out-of-Core Execution Resilience Under Severe Memory Caps", pad=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "fig_memory_spill.pdf", format="pdf")
    plt.close()


if __name__ == "__main__":
    print("Generating black-and-white publication figures...")
    generate_advantages_chart()
    generate_limitations_chart()
    generate_memory_spill_chart()
    print("Figures generated successfully in paper/figures/")
