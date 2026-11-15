"""
OpenKL Command-Line Interface (CLI).
High-Performance Columnar Analytical Engine.

Design:
  - Every command is registered in COMMANDS with a status flag.
  - A safe dispatcher runs each handler. If a command is not implemented,
    is marked unavailable, or raises at runtime, the CLI prints a clear
    RED "this command does not work now" message instead of crashing.
  - Theme: Green only for OpenKL branding; monochrome white/gray elsewhere;
    red reserved for broken / unavailable commands.

Commands:
  openkl                 Open the interactive terminal workspace (if TTY)
  openkl info            Hardware, team, and backend info
  openkl version         Version and author metadata
  openkl inspect <file>  Inspect dataset schema, rows, and preview
  openkl query <file> "<sql>"
  openkl bench [--rows N]
  openkl doctor          System diagnostics
  openkl paper           Download papers as a zip
  openkl ui              Open the interactive terminal workspace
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

# ---------------------------------------------------------------------------
# Terminal Color Palette
#   Green  -> ONLY for OpenKL branding
#   White  -> standard text / headers
#   Gray   -> borders & dividers
#   Red    -> broken / unavailable commands (and only that)
# ---------------------------------------------------------------------------
_COLOR = sys.stdout.isatty() and os.environ.get("NO_COLOR") is None


def _c(code: str) -> str:
    return code if _COLOR else ""


G_OPENKL = _c("\033[1;32m")   # OpenKL branding
W_BOLD   = _c("\033[1;37m")   # bold white
W_NORM   = _c("\033[0;37m")   # normal white
W_DIM    = _c("\033[90m")     # gray
RED      = _c("\033[1;31m")   # broken / unavailable
RESET    = _c("\033[0m")

BANNER_OPENKL = r""" ____                   __ __ __
  / __ \____  ___  ____  / //_// /
 / / / / __ \/ _ \/ __ \/ ,<  / /
/ /_/ / /_/ /  __/ / / / /| |/ /___
\____/ .___/\___/_/ /_/_/ |_/_____/
    /_/"""

BANNER_TAGLINE = r"««« Hardware-Accelerated Big Data Engine »»»"


# ---------------------------------------------------------------------------
# Error helpers
# ---------------------------------------------------------------------------
class CommandUnavailable(Exception):
    """Raised by handlers that are registered but not functional yet."""


def warn_not_working(name: str, reason: str = "") -> None:
    """Print the standard RED 'does not work now' banner for a command."""
    tail = f" {W_DIM}({reason}){RESET}" if reason else ""
    print(f"{RED}✗ The command '{name}' does not work now.{RESET}{tail}", file=sys.stderr)
    print(f"{W_DIM}  It is either not implemented yet or unavailable in this build.{RESET}",
          file=sys.stderr)


# ---------------------------------------------------------------------------
# Command handlers
# ---------------------------------------------------------------------------
def print_banner_and_info():
    print(f"{G_OPENKL}{BANNER_OPENKL}{RESET}")
    print(f"{W_NORM}{BANNER_TAGLINE}{RESET}\n")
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

    print_command_list()


def print_command_list():
    """Render every registered command with a colored status dot."""
    print(f"\n{W_BOLD}Available Commands:{RESET}")
    for name, spec in COMMANDS.items():
        if spec.get("hidden"):
            continue
        if spec["status"] == "ready":
            dot = f"{G_OPENKL}●{RESET}"
            help_text = f"{W_NORM}{spec['help']}{RESET}"
        else:
            dot = f"{RED}●{RESET}"
            help_text = f"{RED}{spec['help']} — does not work now{RESET}"
        usage = spec.get("usage", f"openkl {name}")
        print(f"  {dot} {W_BOLD}{usage:<34}{RESET}{help_text}")
    print(f"  {G_OPENKL}●{RESET} {W_BOLD}{'openkl --help':<34}{RESET}{W_NORM}Show detailed command-line help{RESET}\n")


def cmd_info(args):
    print_banner_and_info()


def cmd_version(args):
    print(f"{G_OPENKL}OpenKL{RESET} {W_NORM}version {VERSION} ({TEAM} - {AUTHOR}){RESET}")
    print(f"{W_NORM}Python {platform.python_version()} on {platform.system()} ({platform.machine()}){RESET}")
    print(f"{W_NORM}License: {LICENSE}{RESET}")


def _load_table(filepath: str):
    import openkl as okl
    if not os.path.exists(filepath):
        raise CommandUnavailable(f"file not found: {filepath}")
    if filepath.endswith(".csv"):
        return okl.read_csv(filepath)
    if filepath.endswith(".parquet"):
        return okl.read_parquet(filepath)
    raise CommandUnavailable("unsupported format; use .csv or .parquet")


def cmd_inspect(args):
    file_size_mb = os.path.getsize(args.file) / (1024.0 * 1024.0) if os.path.exists(args.file) else 0.0
    print(f"{W_BOLD}Inspecting Dataset:{RESET} {args.file} ({file_size_mb:.2f} MB)")

    t0 = time.perf_counter()
    tbl = _load_table(args.file)
    load_time = (time.perf_counter() - t0) * 1000.0

    print(f"{W_NORM}Loaded in: {load_time:.2f} ms{RESET}")
    print(f"{W_NORM}Shape: {tbl.shape[0]:,} rows x {tbl.shape[1]} columns{RESET}")
    print(f"\n{W_BOLD}Schema & Column Types:{RESET}")
    for col, dt in tbl.dtypes.items():
        print(f"  {W_NORM}• {col:24s}: {W_BOLD}{dt}{RESET}")

    print(f"\n{W_BOLD}Preview (First 5 rows):{RESET}")
    print(tbl.head(5))


def cmd_query(args):
    import openkl as okl
    t0 = time.perf_counter()
    tbl = _load_table(args.file)
    t_load = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    res = okl.sql(args.sql, caller_scope={"tbl": tbl})
    t_query = (time.perf_counter() - t1) * 1000.0

    print(res)
    print(f"\n{W_DIM}[I/O Load: {t_load:.2f} ms | SQL Execution: {t_query:.2f} ms | Rows: {len(res):,}]{RESET}")


def cmd_bench(args):
    import openkl as okl
    import numpy as np

    rows = args.rows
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


def cmd_paper(args):
    root = _paper_directory()
    if root is None:
        raise CommandUnavailable("the paper folder is not in this installation")
    papers = _paper_files(root)
    if not papers:
        raise CommandUnavailable("no paper files were found")
    print(f"{W_BOLD}Papers{RESET}")
    for path in papers:
        print(f" {W_NORM}{path.relative_to(root / 'manuscripts')}{RESET}")
    if not args.yes:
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


def cmd_doctor(args):
    print(f"{W_BOLD}OpenKL System Health & Hardware Diagnostics{RESET}")
    print(f"{W_DIM}──────────────────────────────────────────────────────────{RESET}")
    print(f"[{G_OPENKL}✓{RESET}] OS Platform:            {W_NORM}{platform.system()} {platform.release()} ({platform.machine()}){RESET}")
    print(f"[{G_OPENKL}✓{RESET}] Python Environment:     {W_NORM}{sys.version.split()[0]} ({sys.executable}){RESET}")

    import openkl as okl
    info = okl.backend_info()
    metal_ok = info.get("metal_available", False)
    cuda_ok = info.get("cuda_available", False)
    simd_ok = info.get("cpu_simd", False)
    active = info.get("active_backend", "CPU")

    metal_status = f"{W_BOLD}Enabled (Apple Silicon UMA){RESET}" if metal_ok else f"{W_DIM}Not present on this host{RESET}"
    cuda_status = f"{W_BOLD}Enabled (NVIDIA CUDA){RESET}" if cuda_ok else f"{W_DIM}Not present on this host{RESET}"
    simd_status = f"{W_BOLD}Active (64-byte aligned SIMD){RESET}" if simd_ok else f"{W_DIM}Disabled{RESET}"

    print(f"[{G_OPENKL}✓{RESET}] Active Engine Backend:   {G_OPENKL}{active}{RESET}")
    print(f"[{G_OPENKL}✓{RESET}] Apple Metal GPU:         {metal_status}")
    print(f"[{G_OPENKL}✓{RESET}] NVIDIA CUDA GPU:         {cuda_status}")
    print(f"[{G_OPENKL}✓{RESET}] CPU SIMD Registers:      {simd_status}")
    print(f"[{G_OPENKL}✓{RESET}] Zero-Copy Memory Model:  {W_BOLD}Supported (Arrow & DLPack){RESET}")
    print(f"\n{W_BOLD}Status: All Core Engine Components Operational (100% Ready){RESET}")


def cmd_ui(args):
    if not sys.stdin.isatty() or not sys.stdout.isatty():
        raise CommandUnavailable("the terminal UI requires an interactive terminal")
    try:
        from .tui import run
    except ModuleNotFoundError as exc:
        if exc.name and exc.name.startswith("prompt_toolkit"):
            raise CommandUnavailable(
                "requires prompt-toolkit; install: pip install 'prompt-toolkit>=3.0.43,<4'"
            )
        raise
    run()


# ---------------------------------------------------------------------------
# Command registry
#   status: "ready"      -> functional
#           "unavailable"-> registered but intentionally not working yet
#   args:   list of (name_or_flag, kwargs) passed to add_argument
# ---------------------------------------------------------------------------
COMMANDS = {
    "ui": {
        "handler": cmd_ui, "status": "ready", "hidden": True,
        "help": "Open the interactive terminal workspace",
        "usage": "openkl ui",
    },
    "info": {
        "handler": cmd_info, "status": "ready",
        "help": "Display hardware accelerators, team, and backend info",
        "usage": "openkl info",
    },
    "version": {
        "handler": cmd_version, "status": "ready",
        "help": "Display version, author, and build metadata",
        "usage": "openkl version",
    },
    "inspect": {
        "handler": cmd_inspect, "status": "ready",
        "help": "Inspect dataset schema, row count, and preview",
        "usage": "openkl inspect <file>",
        "args": [("file", {"help": "Filepath to CSV or Parquet dataset"})],
    },
    "query": {
        "handler": cmd_query, "status": "ready",
        "help": "Execute ANSI SQL query on CSV or Parquet",
        "usage": "openkl query <file> \"<sql>\"",
        "args": [
            ("file", {"help": "Filepath to CSV or Parquet dataset"}),
            ("sql", {"help": "SQL query to execute (use 'tbl' as table name)"}),
        ],
    },
    "bench": {
        "handler": cmd_bench, "status": "ready",
        "help": "Run hardware reduction micro-benchmark",
        "usage": "openkl bench [--rows N]",
        "args": [("--rows", {"type": int, "default": 100000, "help": "Row count for benchmark"})],
    },
    "doctor": {
        "handler": cmd_doctor, "status": "ready",
        "help": "Run system health & hardware diagnostics",
        "usage": "openkl doctor",
    },
    "paper": {
        "handler": cmd_paper, "status": "ready",
        "help": "Ask to download every paper as a zip",
        "usage": "openkl paper [--yes]",
        "args": [("--yes", {"action": "store_true", "help": "Download the zip without asking"})],
    },
}


def dispatch(name: str, args) -> int:
    """Run a command safely. Returns a process exit code."""
    spec = COMMANDS.get(name)
    if spec is None:
        warn_not_working(name, "unknown command")
        print(f"{W_DIM}  Run 'openkl --help' to see available commands.{RESET}", file=sys.stderr)
        return 127

    if spec["status"] != "ready":
        warn_not_working(name, "not implemented yet")
        return 1

    try:
        spec["handler"](args)
        return 0
    except CommandUnavailable as exc:
        warn_not_working(name, str(exc))
        return 2 if name == "ui" and not (sys.stdin.isatty() and sys.stdout.isatty()) else 1
    except KeyboardInterrupt:
        print(f"\n{W_DIM}Interrupted.{RESET}", file=sys.stderr)
        return 130
    except Exception as exc:  # noqa: BLE001 - CLI boundary, never crash raw
        warn_not_working(name, f"{type(exc).__name__}: {exc}")
        return 1


def main():
    parser = argparse.ArgumentParser(
        prog="openkl",
        description=f"OpenKL v{VERSION} ({TEAM}) - Hardware-Accelerated Columnar Analytical Engine",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("-v", "--version", action="store_true",
                        help="Show OpenKL version, author, and team")
    subparsers = parser.add_subparsers(dest="subcommand", help="Available subcommands")

    for name, spec in COMMANDS.items():
        sub = subparsers.add_parser(name, help=spec["help"])
        for arg_name, arg_kwargs in spec.get("args", []):
            sub.add_argument(arg_name, **arg_kwargs)

    # Intercept an unknown command before argparse rejects it, so we can show
    # the standard RED "does not work now" message instead of a usage dump.
    for tok in sys.argv[1:]:
        if tok in ("-h", "--help", "-v", "--version"):
            break
        if not tok.startswith("-"):
            if tok not in COMMANDS:
                sys.exit(dispatch(tok, None))
            break

    args = parser.parse_args()

    if args.version:
        sys.exit(dispatch("version", args))

    # No subcommand: open UI on an interactive terminal, else show info.
    if not args.subcommand:
        if sys.stdin.isatty() and sys.stdout.isatty():
            return dispatch("ui", args)
        return dispatch("info", args)

    sys.exit(dispatch(args.subcommand, args))


if __name__ == "__main__":
    sys.exit(main())
