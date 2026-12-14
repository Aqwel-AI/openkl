"""Compare equivalent two-file Parquet reads in isolated processes.

Example: PYTHONPATH=python python benchmarks/bench_file_reads.py --rows 100000 --repeats 3 --output /tmp/openkl-file-reads.json
"""
import argparse
import importlib.metadata
import json
from pathlib import Path
import platform
import resource
import statistics
import subprocess
import sys
import tempfile
import time


def worker(engine, paths, expected_rows):
    # Imports are outside the timed region but included in process peak RSS.
    if engine == 'openkl':
        import openkl as okl
        import pyarrow.dataset  # Load the same reader dependency before timing.
        run = lambda: okl.files.read_many(paths)
    elif engine == 'pyarrow':
        import pyarrow.dataset as ds
        run = lambda: ds.dataset(paths, format='parquet').to_table()
    else:
        import polars as pl
        run = lambda: pl.read_parquet(paths)
    started = time.perf_counter()
    table = run()
    seconds = time.perf_counter() - started
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform != 'darwin':
        peak *= 1024
    if engine == 'polars':
        values = table.get_column('id').to_list()
    else:
        values = table.column('id').to_pylist()
    if values != list(range(expected_rows)):
        raise RuntimeError(f'{engine} produced unexpected rows or order')
    return {'seconds': seconds, 'peak_process_bytes': peak, 'rows': len(values)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--rows', type=int, default=100000)
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--output')
    parser.add_argument('--worker', choices=['openkl', 'pyarrow', 'polars'], help=argparse.SUPPRESS)
    parser.add_argument('--inputs', nargs=2, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.rows < 2 or args.repeats < 1:
        parser.error('rows must be at least 2 and repeats must be positive')
    if args.worker:
        if not args.inputs:
            parser.error('worker requires two inputs')
        print(json.dumps(worker(args.worker, args.inputs, args.rows)))
        return
    import pyarrow as pa
    import pyarrow.parquet as pq
    versions = {name: importlib.metadata.version(name) for name in ('openkl', 'pyarrow', 'polars')}
    with tempfile.TemporaryDirectory(prefix='openkl-file-bench-') as temp:
        midpoint = args.rows // 2
        paths = [str(Path(temp) / 'part0.parquet'), str(Path(temp) / 'part1.parquet')]
        for path, start, end in zip(paths, (0, midpoint), (midpoint, args.rows)):
            pq.write_table(pa.table({'id': pa.array(range(start, end), type=pa.int64())}), path)
        samples = {name: [] for name in ('openkl', 'pyarrow', 'polars')}
        for repeat in range(args.repeats):
            engines = list(samples)
            engines = engines[repeat % len(engines):] + engines[:repeat % len(engines)]
            for engine in engines:
                result = subprocess.run([sys.executable, __file__, '--worker', engine,
                                         '--rows', str(args.rows), '--inputs', *paths],
                                        text=True, capture_output=True, check=True)
                samples[engine].append(json.loads(result.stdout))
        report = {'rows': args.rows, 'repeats': args.repeats, 'versions': versions,
                  'platform': platform.platform(), 'python': platform.python_version(),
                  'policy': 'Two Parquet files; fresh process per run; imports excluded from time but included in process peak RSS; OS cache and library thread defaults uncontrolled; full row values and order checked after timing.',
                  'results': {name: {'median_seconds': statistics.median(x['seconds'] for x in entries),
                                     'median_peak_process_bytes': statistics.median(x['peak_process_bytes'] for x in entries),
                                     'samples': entries} for name, entries in samples.items()}}
    text = json.dumps(report, indent=2)
    if args.output:
        Path(args.output).write_text(text + '\n', encoding='utf-8')
    print(text)


if __name__ == '__main__':
    main()
