"""Compare CSV and Parquet file workloads in isolated processes."""

import argparse
from datetime import datetime, timezone
from hashlib import sha256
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


ENGINES = ('openkl', 'pyarrow', 'polars')
WORKLOADS = ('parquet_read', 'parquet_filter_project', 'csv_read', 'parquet_filter_write')
PROJECTED = ['id', 'value']


def worker(engine, workload, paths, rows, output):
    from pyarrow import dataset as ds, parquet as pq

    projected = workload == 'parquet_filter_project'
    writing = workload == 'parquet_filter_write'
    selected = PROJECTED if projected else None
    cutoff = rows * 3 // 4
    predicate = ds.field('id') >= cutoff if projected or writing else None
    if engine == 'openkl':
        from openkl import files

        def run():
            if writing:
                return files.filter_to_file(paths[0], output, filter=predicate)
            if workload == 'csv_read':
                return files.read(paths[0])
            return files.read_many(paths, columns=selected, filter=predicate)
    elif engine == 'pyarrow':
        def run():
            data = ds.dataset(paths, format='csv' if workload == 'csv_read' else 'parquet')
            if writing:
                with pq.ParquetWriter(output, data.schema, compression='snappy') as writer:
                    for batch in data.scanner(filter=predicate).to_batches():
                        if batch.num_rows:
                            writer.write_batch(batch)
                return None
            return data.to_table(columns=selected, filter=predicate)
    else:
        import polars as pl

        def run():
            if workload == 'csv_read':
                return pl.read_csv(paths[0])
            if workload == 'parquet_read':
                return pl.read_parquet(paths)
            scan = pl.scan_parquet(paths).filter(pl.col('id') >= cutoff)
            if writing:
                scan.sink_parquet(output, compression='snappy')
                return None
            return scan.select(selected).collect()

    started = time.perf_counter()
    table = run()
    seconds = time.perf_counter() - started
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform != 'darwin':
        peak *= 1024
    if writing:
        table = pq.read_table(output)
    if engine == 'polars' and not writing:
        actual = table.to_dict(as_series=False)
    else:
        actual = table.to_pydict()
    ids = list(range(cutoff if predicate is not None else 0, rows))
    expected = {'id': ids, 'value': [None if i % 11 == 0 else i % 97 for i in ids]}
    if not projected:
        expected['group'] = [f'group-{i % 32}' for i in ids]
    if list(actual) != list(expected) or actual != expected:
        raise RuntimeError(f'{engine} produced unexpected columns, values or row order for {workload}')
    return {'seconds': seconds, 'peak_process_bytes': peak, 'rows': len(ids)}


def fixtures(directory, rows):
    import pyarrow as pa
    import pyarrow.csv as csv
    import pyarrow.parquet as pq

    combined = directory / 'combined.parquet'
    csv_path = directory / 'input.csv'
    parts = [directory / 'part0.parquet', directory / 'part1.parquet']
    schema = pa.schema([('id', pa.int64()), ('value', pa.int64()), ('group', pa.string())])
    midpoint = rows // 2
    with pq.ParquetWriter(combined, schema) as parquet, csv.CSVWriter(csv_path, schema) as csv_writer:
        for path, start, end in zip(parts, (0, midpoint), (midpoint, rows)):
            with pq.ParquetWriter(path, schema) as part:
                for offset in range(start, end, 65536):
                    ids = range(offset, min(end, offset + 65536))
                    batch = pa.RecordBatch.from_pydict({
                        'id': list(ids),
                        'value': [None if i % 11 == 0 else i % 97 for i in ids],
                        'group': [f'group-{i % 32}' for i in ids],
                    }, schema=schema)
                    part.write_batch(batch)
                    parquet.write_batch(batch)
                    csv_writer.write_batch(batch)
    return {'parquet_read': parts, 'parquet_filter_project': parts,
            'csv_read': [csv_path], 'parquet_filter_write': [combined]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--rows', type=int, default=100000)
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--workload', choices=WORKLOADS, action='append')
    parser.add_argument('--worker', choices=ENGINES, help=argparse.SUPPRESS)
    parser.add_argument('--inputs', nargs='+', help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.rows < 4 or args.repeats < 1:
        parser.error('rows must be at least 4 and repeats must be positive')
    workloads = args.workload or WORKLOADS
    if args.worker:
        print(json.dumps(worker(args.worker, workloads[0], args.inputs, args.rows, args.output)))
        return

    import openkl

    versions = {'openkl': openkl.__version__,
                **{name: importlib.metadata.version(name) for name in ('pyarrow', 'polars')}}
    native = Path(openkl._openkl.__file__)
    native_digest = sha256()
    with native.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            native_digest.update(chunk)
    started = datetime.now(timezone.utc).isoformat()
    results = {}
    with tempfile.TemporaryDirectory(prefix='openkl-file-bench-') as temp:
        directory = Path(temp)
        inputs = fixtures(directory, args.rows)
        for workload in workloads:
            samples = {name: [] for name in ENGINES}
            for repeat in range(args.repeats):
                start = repeat % len(ENGINES)
                for engine in ENGINES[start:] + ENGINES[:start]:
                    output = directory / f'{workload}-{engine}-{repeat}.parquet'
                    result = subprocess.run(
                        [sys.executable, __file__, '--worker', engine, '--workload', workload,
                         '--rows', str(args.rows), '--output', str(output), '--inputs', *inputs[workload]],
                        text=True, capture_output=True,
                    )
                    if result.returncode:
                        raise RuntimeError(f'{workload}/{engine} failed: {result.stderr}')
                    samples[engine].append(json.loads(result.stdout))
                    output.unlink(missing_ok=True)
            results[workload] = {
                'input_bytes': sum(path.stat().st_size for path in inputs[workload]),
                'engines': {
                    name: {'median_seconds': statistics.median(x['seconds'] for x in entries),
                           'median_peak_process_bytes': statistics.median(x['peak_process_bytes'] for x in entries),
                           'samples': entries}
                    for name, entries in samples.items()
                },
            }
    report = {'rows': args.rows, 'repeats': args.repeats, 'versions': versions,
              'platform': platform.platform(), 'python': platform.python_version(),
              'started_utc': started, 'openkl_native_sha256': native_digest.hexdigest(),
              'benchmark_sha256': sha256(Path(__file__).read_bytes()).hexdigest(),
              'policy': 'Fresh process per sample. Imports excluded from runtime and included in peak RSS. '
                        'OS cache and library thread defaults uncontrolled. Output values, column order and '
                        'row order verified after measurement. Write time includes closing a Snappy Parquet file.',
              'results': results}
    serialized = json.dumps(report, indent=2)
    if args.output:
        args.output.write_text(serialized + '\n', encoding='utf-8')
    print(serialized)


if __name__ == '__main__':
    main()
