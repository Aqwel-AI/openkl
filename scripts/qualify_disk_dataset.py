"""Run against an installed wheel inside an OS memory-limited Linux container.

Example: python -I qualify_disk_dataset.py --rows 4000000 --directory /work/bigdata
The caller supplies the hard memory limit; this script does not set one.
"""
import argparse
import csv
import json
import os
from pathlib import Path
import resource
import sys
import time

from openkl import DiskDataset


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", type=int, default=4_000_000)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--require-beyond-ram", action="store_true")
    args = parser.parse_args()
    if args.rows < 1:
        parser.error("rows must be positive")
    def cgroup_limit(name):
        path = Path("/sys/fs/cgroup") / name
        try:
            value = path.read_text().strip()
            return int(value) if value != "max" else None
        except (OSError, ValueError):
            return None
    memory_limit = cgroup_limit("memory.max")
    swap_limit = cgroup_limit("memory.swap.max")
    if args.require_beyond_ram and (
        memory_limit is None or args.rows * 8 * 8 <= memory_limit or swap_limit != 0
    ):
        parser.error("qualification requires cgroup v2, zero swap, and logical data larger than memory.max")
    args.directory.mkdir(parents=True, exist_ok=True)
    def progress(stage):
        print(f"{stage}: peak RSS {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}", file=sys.stderr, flush=True)
    progress("imported OpenKL")
    source = args.directory / "facts.csv"
    columns = ["id"] + [f"v{i}" for i in range(7)]
    started = time.monotonic()
    with source.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(columns)
        for i in range(args.rows):
            writer.writerow([i] + [i * 10 + j for j in range(7)])
            # Bound dirty output pages during fixture generation as well as
            # Python allocations. Docker counts filesystem cache in memory.max.
            if (i + 1) % 65536 == 0:
                handle.flush()
                os.fsync(handle.fileno())
        handle.flush()
        os.fsync(handle.fileno())
    progress("generated CSV")
    if args.require_beyond_ram:
        assert source.stat().st_size > memory_limit
    database = args.directory / "facts.sqlite"
    if database.exists():
        raise RuntimeError("Use a fresh directory for each qualification run")
    with DiskDataset(database, cache_mib=8) as dataset:
        assert dataset.import_csv(source, "facts", dict.fromkeys(columns, "int64")) == args.rows
        progress("imported CSV")
        # Grouped aggregate checks every value in v6 using an independent formula.
        expected = []
        for key in range(min(97, args.rows)):
            count = (args.rows - 1 - key) // 97 + 1
            ids_sum = count * key + 97 * count * (count - 1) // 2
            expected.append((key, count, ids_sum * 10 + 6 * count))
        with dataset.query_batches("SELECT id % 97 AS k, COUNT(*), SUM(v6) FROM facts GROUP BY k ORDER BY k") as batches:
            assert [row for batch in batches for row in batch] == expected
        progress("verified grouped aggregate")
        # Stream a complete wide sort, checking every field of every result.
        remaining = args.rows - 1
        with dataset.query_batches("SELECT * FROM facts ORDER BY v0 DESC", batch_size=2048) as batches:
            for batch in batches:
                for row in batch:
                    assert row == tuple([remaining] + [remaining * 10 + j for j in range(7)])
                    remaining -= 1
        assert remaining == -1
        progress("verified full sorted output")
        dimension = args.directory / "dimension.csv"
        with dimension.open("w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["k"])
            writer.writerows((i,) for i in range(97))
        dataset.import_csv(dimension, "dimension", {"k": "int64"})
        with dataset.query_batches("SELECT COUNT(*), SUM(f.v6) FROM facts f JOIN dimension d ON f.id % 97=d.k WHERE f.id >= ?", (0,)) as batches:
            assert [row for batch in batches for row in batch] == [
                (args.rows, 10 * args.rows * (args.rows - 1) // 2 + 6 * args.rows)]
    result = {
        "rows": args.rows, "columns": len(columns),
        "csv_bytes": source.stat().st_size,
        "logical_int64_bytes": args.rows * len(columns) * 8,
        "database_bytes": database.stat().st_size,
        "cgroup_memory_limit_bytes": memory_limit,
        "cgroup_swap_limit_bytes": swap_limit,
        "cgroup_peak_bytes": cgroup_limit("memory.peak"),
        "required_beyond_ram": args.require_beyond_ram,
        "peak_rss_platform_units": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "peak_child_rss_platform_units": resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,
        "platform": sys.platform, "elapsed_seconds": time.monotonic() - started,
        "checks": ["exact grouped sums", "full wide descending sort", "join/filter aggregate"],
    }
    (args.directory / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
