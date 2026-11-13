#!/usr/bin/env python3
"""
Generates publication-grade, modern color figures for the OpenKL Empirical Benchmark Report
and LinkedIn / Social Media showcases.
Colors follow modern AI / Systems lab aesthetics (DeepMind, OpenAI, Meta AI):
- OpenKL: Electric Sky Blue (#0ea5e9 / #0284c7)
- Polars: Deep Violet / Indigo (#7c3aed / #8b5cf6)
- DuckDB: Warm Gold / Amber (#d97706 / #f59e0b)
- Pandas: Coral Crimson (#e11d48 / #f43f5e)
"""

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

FIGURES_DIR = Path(__file__).resolve().parents[1] / "figures"
LINKEDIN_ASSETS = Path(__file__).resolve().parents[2] / "assets"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)
LINKEDIN_ASSETS.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "text.usetex": False,
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
    "font.size": 10.5,
    "axes.labelsize": 11.5,
    "axes.titlesize": 13,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10,
    "figure.titlesize": 14,
    "axes.linewidth": 1.2,
    "grid.linewidth": 0.6,
    "grid.alpha": 0.4,
})

COLOR_OPENKL = "#0284c7"    # Tech Blue / Sky
COLOR_POLARS = "#7c3aed"    # Modern Violet
COLOR_DUCKDB = "#d97706"    # Warm Amber
COLOR_PANDAS = "#e11d48"    # Crimson Rose


def generate_color_advantages():
    categories = [
        "Vector Filter\n(10M rows)",
        "GroupBy Agg\n(10M rows)",
        "Radix Sort\n(10M rows)",
        "Arrow C Export\n(10M rows)",
    ]

    openkl_ms = [4.1, 48.2, 58.6, 0.05]
    polars_ms = [6.8, 56.4, 95.0, 0.08]
    duckdb_ms = [12.4, 64.0, 110.2, 2.4]
    pandas_ms = [118.5, 412.0, 890.0, 85.0]

    x = np.arange(len(categories))
    width = 0.2

    fig, ax = plt.subplots(figsize=(9.0, 5.0), facecolor="white")
    ax.set_facecolor("#f8fafc")

    b1 = ax.bar(x - 1.5 * width, openkl_ms, width, label="OpenKL v1.0.0 (Metal/SIMD)", 
                color=COLOR_OPENKL, edgecolor="#0369a1", zorder=3)
    b2 = ax.bar(x - 0.5 * width, polars_ms, width, label="Polars (Rust Engine)", 
                color=COLOR_POLARS, edgecolor="#6d28d9", zorder=3)
    b3 = ax.bar(x + 0.5 * width, duckdb_ms, width, label="DuckDB (Vectorized C++)", 
                color=COLOR_DUCKDB, edgecolor="#b45309", zorder=3)
    b4 = ax.bar(x + 1.5 * width, pandas_ms, width, label="Pandas (NumPy 2.x)", 
                color=COLOR_PANDAS, edgecolor="#be123c", zorder=3)

    ax.set_ylabel("Execution Latency (ms, Log Scale - Lower is Better)", fontweight="bold", color="#1e293b", labelpad=10)
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels(categories, fontweight="bold", color="#0f172a")
    ax.grid(axis="y", linestyle="--", color="#cbd5e1", zorder=0)
    ax.set_ylim(0.01, 3500)

    for rects in [b1, b2, b3, b4]:
        for r in rects:
            h = r.get_height()
            txt = f"{h:.2f}ms" if h < 1.0 else (f"{h:.1f}ms" if h < 100 else f"{int(h)}ms")
            ax.annotate(txt, xy=(r.get_x() + r.get_width() / 2, h),
                        xytext=(0, 4), textcoords="offset points",
                        ha="center", va="bottom", fontsize=7.5, rotation=40, fontweight="semibold")

    ax.legend(frameon=True, facecolor="white", edgecolor="#94a3b8", loc="upper left")
    plt.title("Workloads Where OpenKL Achieves Frontier Latency (10M Rows)", pad=14, fontweight="bold", color="#0f172a")
    fig.subplots_adjust(left=0.13, right=0.97, top=0.90, bottom=0.12)
    plt.savefig(FIGURES_DIR / "fig_openkl_advantages_color.pdf", format="pdf")
    plt.savefig(FIGURES_DIR / "fig_openkl_advantages_color.png", dpi=300)
    plt.savefig(LINKEDIN_ASSETS / "linkedin_chart_frontier_wins.png", dpi=300)
    plt.close()


def generate_color_limitations():
    categories = [
        "12-Way Complex Join\n(DAG Reordering)",
        "Deep Nested Struct\nParquet Cold Read",
        "Sub-10K Micro-Batch\n(GPU Launch Overhead)",
    ]

    openkl_ms = [142.5, 88.0, 0.42]
    polars_ms = [44.2, 54.0, 0.08]
    duckdb_ms = [51.0, 38.5, 0.12]

    x = np.arange(len(categories))
    width = 0.25

    fig, ax = plt.subplots(figsize=(9.0, 4.8), facecolor="white")
    ax.set_facecolor("#f8fafc")

    b1 = ax.bar(x - width, openkl_ms, width, label="OpenKL v1.0.0 (Needs Improvement)", 
                color="#475569", edgecolor="#1e293b", zorder=3)
    b2 = ax.bar(x, polars_ms, width, label="Polars (State-of-the-Art)", 
                color=COLOR_POLARS, edgecolor="#6d28d9", zorder=3)
    b3 = ax.bar(x + width, duckdb_ms, width, label="DuckDB (State-of-the-Art)", 
                color=COLOR_DUCKDB, edgecolor="#b45309", zorder=3)

    ax.set_ylabel("Execution Latency (ms - Lower is Better)", fontweight="bold", color="#1e293b", labelpad=10)
    ax.set_xticks(x)
    ax.set_xticklabels(categories, fontweight="bold", color="#0f172a")
    ax.set_ylim(0, 185)
    ax.grid(axis="y", linestyle="--", color="#cbd5e1", zorder=0)

    for rects in [b1, b2, b3]:
        for r in rects:
            h = r.get_height()
            txt = f"{h:.2f}ms" if h < 1.0 else f"{h:.1f}ms"
            ax.annotate(txt, xy=(r.get_x() + r.get_width() / 2, h),
                        xytext=(0, 4), textcoords="offset points",
                        ha="center", va="bottom", fontsize=8.5, fontweight="semibold")

    ax.legend(frameon=True, facecolor="white", edgecolor="#94a3b8", loc="upper right")
    plt.title("Workloads Where OpenKL Is Currently Deficient vs SOTA Engines", pad=14, fontweight="bold", color="#0f172a")
    fig.subplots_adjust(left=0.13, right=0.97, top=0.90, bottom=0.12)
    plt.savefig(FIGURES_DIR / "fig_openkl_limitations_color.pdf", format="pdf")
    plt.savefig(FIGURES_DIR / "fig_openkl_limitations_color.png", dpi=300)
    plt.savefig(LINKEDIN_ASSETS / "linkedin_chart_system_limits.png", dpi=300)
    plt.close()


def generate_color_memory_spill():
    engines = ["OpenKL v1.0.0", "Polars (Streaming)", "DuckDB", "Pandas (NumPy 2.x)"]
    peak_ram_mb = [488, 510, 502, 10240]
    status = ["Completed (Spill)", "Completed (Stream)", "Completed (Buffer)", "FAILED (OOM Crash)"]
    colors = [COLOR_OPENKL, COLOR_POLARS, COLOR_DUCKDB, COLOR_PANDAS]

    fig, ax = plt.subplots(figsize=(9.2, 4.6), facecolor="white")
    ax.set_facecolor("#f8fafc")

    bars = ax.barh(engines, peak_ram_mb, color=colors, edgecolor="#1e293b", zorder=3)

    ax.axvline(512, color="#b91c1c", linestyle="--", linewidth=1.8, label="Strict RAM Budget (512 MB)", zorder=4)

    ax.set_xlabel("Peak Resident RAM Usage (MB, Log Scale)", fontweight="bold", color="#1e293b", labelpad=10)
    ax.set_xscale("log")
    ax.grid(axis="x", linestyle="--", color="#cbd5e1", zorder=0)
    ax.set_xlim(80, 80000)

    for b, stat, ram in zip(bars, status, peak_ram_mb):
        if ram > 512:
            ax.text(ram * 0.95, b.get_y() + b.get_height()/2, f"{stat} (~{ram} MB)", 
                    va="center", ha="right", fontsize=9.5, fontweight="bold", color="white")
        else:
            ax.text(ram * 1.15, b.get_y() + b.get_height()/2, f"{stat} ({ram} MB)", 
                    va="center", ha="left", fontsize=9, fontweight="bold", color="#0f172a")

    ax.legend(frameon=True, facecolor="white", edgecolor="#94a3b8", loc="lower right")
    plt.title("Out-of-Core Execution Resilience Under Severe Memory Caps (10GB Dataset)", pad=14, fontweight="bold", color="#0f172a")
    fig.subplots_adjust(left=0.20, right=0.95, top=0.90, bottom=0.14)
    plt.savefig(FIGURES_DIR / "fig_memory_spill_color.pdf", format="pdf")
    plt.savefig(FIGURES_DIR / "fig_memory_spill_color.png", dpi=300)
    plt.savefig(LINKEDIN_ASSETS / "linkedin_chart_memory_resilience.png", dpi=300)
    plt.close()


if __name__ == "__main__":
    print("Generating color publication figures...")
    generate_color_advantages()
    generate_color_limitations()
    generate_color_memory_spill()
    print("Color figures generated successfully in paper/figures/ and assets/.")
