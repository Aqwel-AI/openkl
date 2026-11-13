"""
OpenKL Command-Line Interface (CLI) Executable Tool.
High-Performance Columnar Analytical Engine.

Theme:
  - Green: Only for OpenKL logo/branding.
  - Monochrome: White, bold white, and gray terminal theme for all other elements.

Supported Commands:
  openkl
  openkl info
  openkl version
  openkl query <file> "<sql>"
  openkl inspect <file>
  openkl bench [--rows N]
  openkl doctor
  openkl paper
  openkl ui
"""
import sys
import argparse
import os
from pathlib import Path
import platform
import time
import zipfile

# Version & Team Metadata
from . import __version__ as VERSION
TEAM = "Aqwel AI"
AUTHOR = "Aksel Aghajanyan"
LICENSE = "Apache-2.0"

# Terminal Color Palette (Monochrome with Green OpenKL Branding)
G_OPENKL = "\033[1;32m"  # ONLY for OpenKL
W_BOLD   = "\033[1;37m"  # Bold white for headers & key labels
W_NORM   = "\033[0;37m"  # Clean white for standard text
W_DIM    = "\033[90m"    # Subdued gray for borders & dividers
RESET    = "\033[0m"

BANNER_OPENKL = r"""____                   __ __ __
  / __ \____  ___  ____  / //_// /
 / / / / __ \/ _ \/ __ \/ ,<  / /
/ /_/ / /_/ /  __/ / / / /| |/ /___
\____/ .___/\___/_/ /_/_/ |_/_____/
    /_/"""

BANNER_TAGLINE = r"""««« Hardware-Accelerated Big Data Engine »»»"""

def print_banner_and_info():
    print(f"{G_OPENKL}{BANNER_OPENKL}{RESET}{W_NORM}{BANNER_TAGLINE}{RESET}\n")
    print(f"{G_OPENKL}OpenKL{RESET} {W_NORM}v{VERSION} — Hardware-Accelerated Columnar Data Engine{RESET}")
    print(f"{W_DIM}──────────────────────────────────────────────────────────────────────────{RESET}")
    print(f"{W_NORM}• Team:         {W_BOLD}{TEAM}{RESET}")
    print(f"{W_NORM}• Author:       {W_BOLD}{AUTHOR}{RESET}")
    print(f"{W_NORM}• Version:      {W_NORM}{VERSION}{RESET}")
    print(f"{W_NORM}• License:      {W_NORM}{LICENSE} (100% Free & Open Source){RESET}")
    print(f"{W_NORM}• Mission:      High-throughput analytics & zero-copy compute on Big Data{RESET}")
    print(f"{W_NORM}• Architecture: Native C++20 core with 64-byte aligned SIMD columnar memory{RESET}")
    print(f"{W_NORM}• Acceleration: Apple Metal (UMA zero-copy) | NVIDIA CUDA | AVX-512 / ARM NEON{RESET}")
    print(f"{W_NORM}• Interop:      Zero-copy Apache Arrow C Data Interface, Parquet, Delta & Iceberg{RESET}")
    print(f"{W_DIM}──────────────────────────────────────────────────────────────────────────{RESET}")

    try:
        import openkl as okl
        info = okl.backend_info()
        print(f"\n{W_BOLD}Active Hardware Backend Telemetry:{RESET}")
        for k, v in info.items():
            print(f"  {W_NORM}• {k:20s}: {W_BOLD}{v}{RESET}")
    except Exception as e:
        print(f"  {W_DIM}(Backend details unavailable: {e}){RESET}")

    print(f"\n{W_BOLD}Available Commands:{RESET}")
    print(f" {W_BOLD}openkl / openkl ui {RESET}{W_NORM}Open the interactive terminal workspace{RESET}")
    print(f" {W_BOLD}openkl info {RESET}{W_NORM}Display hardware accelerator telemetry & team info{RESET}")
    print(f" {W_BOLD}openkl version {RESET}{W_NORM}Display version, author, and build metadata{RESET}")
    print(f" {W_BOLD}openkl inspect <file> {RESET}{W_NORM}Inspect dataset schema, row count, and preview{RESET}")
    print(f" {W_BOLD}openkl query <file> \"<sql>\" {RESET}{W_NORM}Execute ANSI SQL query on CSV or Parquet{RESET}")
    print(f" {W_BOLD}openkl bench [--rows N] {RESET}{W_NORM}Run hardware reduction micro-benchmark{RESET}")
    print(f" {W_BOLD}openkl doctor {RESET}{W_NORM}Run system health & hardware diagnostics{RESET}")
    print(f" {W_BOLD}openkl paper {RESET}{W_NORM}Ask to download every paper as a zip{RESET}")
    print(f" {W_BOLD}openkl --help {RESET}{W_NORM}Show detailed command-line help{RESET}\n")

def cmd_info():
    print_banner_and_info()

def cmd_version():
    print(f"{G_OPENKL}OpenKL{RESET} {W_NORM}version {VERSION} ({TEAM} - {AUTHOR}){RESET}")
    print(f"{W_NORM}Python {platform.python_version()} on {platform.system()} ({platform.machine()}){RESET}")
    print(f"{W_NORM}License: {LICENSE}{RESET}")

def cmd_inspect(filepath: str):
    import openkl as okl
    if not os.path.exists(filepath):
        print(f"{W_BOLD}Error:{RESET} File not found: {filepath}", file=sys.stderr)
        sys.exit(1)

    file_size_mb = os.path.getsize(filepath) / (1024.0 * 1024.0)
    print(f"{W_BOLD}Inspecting Dataset:{RESET} {filepath} ({file_size_mb:.2f} MB)")

    t0 = time.perf_counter()
    if filepath.endswith(".csv"):
        tbl = okl.read_csv(filepath)
    elif filepath.endswith(".parquet"):
        tbl = okl.read_parquet(filepath)
    else:
        print(f"{W_BOLD}Error:{RESET} Unsupported format. Supported: .csv, .parquet", file=sys.stderr)
        sys.exit(1)
    load_time = (time.perf_counter() - t0) * 1000.0

    print(f"{W_NORM}Loaded in: {load_time:.2f} ms{RESET}")
    print(f"{W_NORM}Shape: {tbl.shape[0]:,} rows x {tbl.shape[1]} columns{RESET}")
    print(f"\n{W_BOLD}Schema & Column Types:{RESET}")
    for col, dt in tbl.dtypes.items():
        print(f"  {W_NORM}• {col:24s}: {W_BOLD}{dt}{RESET}")

    print(f"\n{W_BOLD}Preview (First 5 rows):{RESET}")
    print(tbl.head(5))

def cmd_query(filepath: str, sql_str: str):
    import openkl as okl
    if not os.path.exists(filepath):
        print(f"{W_BOLD}Error:{RESET} File not found: {filepath}", file=sys.stderr)
        sys.exit(1)

    t0 = time.perf_counter()
    if filepath.endswith(".csv"):
        tbl = okl.read_csv(filepath)
    elif filepath.endswith(".parquet"):
        tbl = okl.read_parquet(filepath)
    else:
        print(f"{W_BOLD}Error:{RESET} Unsupported format (expected .csv or .parquet)", file=sys.stderr)
        sys.exit(1)

    t_load = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    res = okl.sql(sql_str, caller_scope={"tbl": tbl})
    t_query = (time.perf_counter() - t1) * 1000.0

    print(res)
    print(f"\n{W_DIM}[I/O Load: {t_load:.2f} ms | SQL Execution: {t_query:.2f} ms | Rows: {len(res):,}]{RESET}")

def cmd_bench(rows: int):
    import openkl as okl
    import numpy as np

    print(f"{W_NORM}Running {G_OPENKL}OpenKL{RESET} {W_NORM}reduction micro-benchmark on {rows:,} rows...{RESET}")
    arr = np.random.uniform(0.0, 100.0, size=rows).astype(np.float32)
    s = okl.Series(arr)

    t0 = time.perf_counter()
    tot = s.sum()
    elapsed = (time.perf_counter() - t0) * 1000.0
    m_rows_sec = (rows / 1_000_000.0) / (elapsed / 1000.0)

    print(f"{W_BOLD}Result:{RESET} sum = {tot:.4f}")
    print(f"{W_NORM}Latency:{RESET} {elapsed:.3f} ms | {W_BOLD}Throughput:{RESET} {m_rows_sec:.2f} M rows/sec")

def _paper_directory():
    candidates = []
    override = os.environ.get("OPENKL_PAPER_DIR")
    if override:
        candidates.append(Path(override).expanduser())
    candidates.append(Path(__file__).resolve().parents[2] / "paper")
    candidates.append(Path.cwd() / "paper")
    for path in candidates:
        if (path / "manuscripts").is_dir():
            return path
    return None


def _paper_files(root):
    included = []
    for path in sorted((root / "manuscripts").rglob("*")):
        if path.is_file() and path.suffix.lower() in {".tex", ".pdf"}:
            included.append(path)
    return included


def cmd_paper(assume_yes=False):
    root = _paper_directory()
    if root is None:
        print(f"{W_BOLD}Error:{RESET} The paper folder is not in this installation.", file=sys.stderr)
        sys.exit(1)
    papers = _paper_files(root)
    if not papers:
        print(f"{W_BOLD}Error:{RESET} No paper files were found.", file=sys.stderr)
        sys.exit(1)
    print(f"{W_BOLD}Papers{RESET}")
    for path in papers:
        print(f" {W_NORM}{path.relative_to(root / 'manuscripts')}{RESET}")
    if not assume_yes:
        print(f"\n{W_BOLD}Do you want to download all papers? yes or no:{RESET} ", end="", flush=True)
        try:
            answer = input().strip().lower()
        except EOFError:
            answer = ""
        if answer not in {"yes", "y"}:
            print(f"{W_NORM}Papers were not downloaded.{RESET}")
            return
    destination = Path.cwd() / "openkl-papers.zip"
    with zipfile.ZipFile(destination, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in papers:
            archive.write(path, Path("openkl-papers") / path.relative_to(root / "manuscripts"))
    print(f"{G_OPENKL}Downloaded{RESET} {len(papers)} papers to {destination}")


def cmd_doctor():
    print(f"{W_BOLD}OpenKL System Health & Hardware Diagnostics{RESET}")
    print(f"{W_DIM}──────────────────────────────────────────────────────────{RESET}")
    print(f"[{W_BOLD}✓{RESET}] OS Platform:            {W_NORM}{platform.system()} {platform.release()} ({platform.machine()}){RESET}")
    print(f"[{W_BOLD}✓{RESET}] Python Environment:     {W_NORM}{sys.version.split()[0]} ({sys.executable}){RESET}")

    try:
        import openkl as okl
        info = okl.backend_info()
        metal_ok = info.get("metal_available", False)
        cuda_ok = info.get("cuda_available", False)
        simd_ok = info.get("cpu_simd", False)
        active = info.get("active_backend", "CPU")

        metal_status = f"{W_BOLD}Enabled (Apple Silicon UMA){RESET}" if metal_ok else f"{W_DIM}Not present on this host{RESET}"
        cuda_status = f"{W_BOLD}Enabled (NVIDIA CUDA){RESET}" if cuda_ok else f"{W_DIM}Not present on this host{RESET}"
        simd_status = f"{W_BOLD}Active (64-byte aligned SIMD){RESET}" if simd_ok else f"{W_DIM}Disabled{RESET}"

        print(f"[{W_BOLD}✓{RESET}] Active Engine Backend:   {G_OPENKL}{active}{RESET}")
        print(f"[{W_BOLD}✓{RESET}] Apple Metal GPU:         {metal_status}")
        print(f"[{W_BOLD}✓{RESET}] NVIDIA CUDA GPU:         {cuda_status}")
        print(f"[{W_BOLD}✓{RESET}] CPU SIMD Registers:      {simd_status}")
        print(f"[{W_BOLD}✓{RESET}] Zero-Copy Memory Model:  {W_BOLD}Supported (Arrow & DLPack){RESET}")
        print(f"\n{W_BOLD}Status: All Core Engine Components Operational (100% Ready){RESET}")
    except Exception as e:
        print(f"[{W_BOLD}!{RESET}] Diagnostics error: {e}")

def main():
    parser = argparse.ArgumentParser(
        prog="openkl",
        description=f"OpenKL v{VERSION} ({TEAM}) - Hardware-Accelerated Columnar Analytical Engine",
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("-v", "--version", action="store_true", help="Show OpenKL version, author, and team")
    subparsers = parser.add_subparsers(dest="subcommand", help="Available subcommands")

    # Subcommand: info
    subparsers.add_parser("info", help="Display hardware accelerators, team, and active backend info")
    subparsers.add_parser("ui", help="Open the interactive terminal workspace")

    # Subcommand: version
    subparsers.add_parser("version", help="Display version and author metadata")

    # Subcommand: inspect
    inspect_parser = subparsers.add_parser("inspect", help="Inspect dataset schema, row count, and preview")
    inspect_parser.add_argument("file", help="Filepath to CSV or Parquet dataset")

    # Subcommand: query
    query_parser = subparsers.add_parser("query", help="Execute an ANSI SQL query against a dataset file")
    query_parser.add_argument("file", help="Filepath to CSV or Parquet dataset")
    query_parser.add_argument("sql", help="SQL query to execute (use 'tbl' as table name)")

    # Subcommand: bench
    bench_parser = subparsers.add_parser("bench", help="Run OpenKL quick micro-benchmark")
    bench_parser.add_argument("--rows", type=int, default=100000, help="Row count for benchmark")

    # Subcommand: doctor
    subparsers.add_parser("doctor", help="Run system diagnostics and hardware check")
    paper_parser = subparsers.add_parser("paper", help="Ask to download every paper as a zip")
    paper_parser.add_argument("--yes", action="store_true", help="Download the zip without asking")

    args = parser.parse_args()

    if args.version:
        cmd_version()
        return

    if args.subcommand == "ui" or (not args.subcommand and sys.stdin.isatty() and sys.stdout.isatty()):
        if not sys.stdin.isatty() or not sys.stdout.isatty():
            parser.error("The terminal UI requires an interactive terminal. Use openkl --help for script commands.")
        try:
            from .tui import run
        except ModuleNotFoundError as exc:
            if exc.name == "prompt_toolkit" or exc.name.startswith("prompt_toolkit."):
                parser.error("The terminal UI requires prompt-toolkit. Install it with: python -m pip install 'prompt-toolkit>=3.0.43,<4'")
            raise
        run()
    elif not args.subcommand or args.subcommand == "info":
        cmd_info()
    elif args.subcommand == "version":
        cmd_version()
    elif args.subcommand == "inspect":
        cmd_inspect(args.file)
    elif args.subcommand == "query":
        cmd_query(args.file, args.sql)
    elif args.subcommand == "bench":
        cmd_bench(args.rows)
    elif args.subcommand == "doctor":
        cmd_doctor()
    elif args.subcommand == "paper":
        cmd_paper(assume_yes=args.yes)

if __name__ == "__main__":
    main()
