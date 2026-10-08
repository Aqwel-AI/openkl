"""
OpenKL Command-Line Interface (CLI) Executable Tool.
Provides terminal analytics commands:
  openkl info
  openkl query <path> "<sql>"
  openkl bench [--rows N]
"""
import sys
import argparse
import os

def main():
    parser = argparse.ArgumentParser(prog="openkl", description="OpenKL Hardware-Accelerated Columnar CLI")
    subparsers = parser.add_subparsers(dest="subcommand", help="Available subcommands")

    # Subcommand: info
    subparsers.add_parser("info", help="Display hardware accelerators and active backend info")

    # Subcommand: query
    query_parser = subparsers.add_parser("query", help="Execute an ANSI SQL query against a dataset file")
    query_parser.add_argument("file", help="Filepath to CSV or Parquet dataset")
    query_parser.add_argument("sql", help="SQL query to execute (use 'tbl' as table name)")

    # Subcommand: bench
    bench_parser = subparsers.add_parser("bench", help="Run OpenKL quick micro-benchmark")
    bench_parser.add_argument("--rows", type=int, default=100000, help="Row count for benchmark")

    args = parser.parse_args()

    if not args.subcommand or args.subcommand == "info":
        import openkl as okl
        info = okl.backend_info()
        print("==================================================")
        print("          OpenKL Hardware Engine Information      ")
        print("==================================================")
        for k, v in info.items():
            print(f"  {k:20s}: {v}")
        print("==================================================")

    elif args.subcommand == "query":
        import openkl as okl
        filepath = args.file
        if not os.path.exists(filepath):
            print(f"Error: File not found: {filepath}", file=sys.stderr)
            sys.exit(1)

        if filepath.endswith(".csv"):
            tbl = okl.read_csv(filepath)
        elif filepath.endswith(".parquet"):
            tbl = okl.read_parquet(filepath)
        else:
            print("Error: Unsupported file format (expected .csv or .parquet)", file=sys.stderr)
            sys.exit(1)

        res = okl.sql(args.sql, caller_scope={"tbl": tbl})
        print(res)

    elif args.subcommand == "bench":
        import openkl as okl
        import numpy as np
        import time

        n = args.rows
        print(f"Running OpenKL quick reduction benchmark on {n:,} rows...")
        arr = np.random.uniform(0.0, 100.0, size=n).astype(np.float32)
        s = okl.Series(arr)

        t0 = time.perf_counter()
        tot = s.sum()
        elapsed = (time.perf_counter() - t0) * 1000.0
        m_rows_sec = (n / 1_000_000.0) / (elapsed / 1000.0)

        print(f"Result: sum = {tot:.4f}")
        print(f"Latency: {elapsed:.3f} ms | Throughput: {m_rows_sec:.2f} M rows/sec")

if __name__ == "__main__":
    main()
