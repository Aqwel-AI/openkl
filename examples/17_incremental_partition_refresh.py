"""Reconcile additions, replacements and removals; verify against full pandas reads.

Run: PYTHONPATH=python python examples/17_incremental_partition_refresh.py --output /tmp/partition-refresh
Requires PyArrow and pandas. Uses fictional data in a dedicated output directory.
"""
from pathlib import Path

import openkl as okl


def run_example(output_dir):
    import pandas as pd
    import pyarrow as pa
    import pyarrow.parquet as pq

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    inputs = output / 'sample-partitions'
    inputs.mkdir(exist_ok=True)

    def write(name, regions, amounts):
        path = inputs / name
        pq.write_table(pa.table({'region': pa.array(regions, type=pa.string()),
                                'amount': pa.array(amounts, type=pa.int64())}), path)
        return path

    rollup = okl.PartitionRollup(by='region', value='amount', allow_updates=True)
    checkpoint = output / 'checkpoint.json'
    reports = []

    def refresh(label, paths):
        report = rollup.refresh(paths)
        expected = pd.read_parquet(list(map(str, paths))).groupby('region').amount.agg(amount_sum='sum', amount_count='count')
        actual = pd.DataFrame(report['groups']).set_index('region').sort_index()
        pd.testing.assert_frame_equal(actual, expected.sort_index(), check_dtype=False)
        report.to_html(output / f'{label}.html')
        report.to_json(output / f'{label}.json')
        reports.append(report)
        rollup.save(checkpoint)
        return report

    a = write('january.parquet', ['East', 'East', 'West'], [100, 40, None])
    b = write('february.parquet', ['East', 'West'], [60, 200])
    refresh('01-initial', [a, b])
    rollup = okl.PartitionRollup.load(checkpoint)
    c = write('march.parquet', ['East', 'North'], [80, 90])
    refresh('02-added', [a, b, c])
    write('january.parquet', ['East', 'West'], [150, 30])
    refresh('03-replaced', [a, b, c])
    a.unlink()
    refresh('04-removed', [b, c])
    assert reports[-1]['read_files'] == []
    (output / 'index.html').write_text('''<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>OpenKL · Partition refresh</title>
<style>body{font:16px/1.6 system-ui,sans-serif;color:#152c3c;background:#f6f9fb;margin:0}main{max-width:960px;margin:auto;padding:clamp(24px,6vw,72px)}
h1{font-size:clamp(32px,5vw,56px);line-height:1.1;letter-spacing:-.04em}.eyebrow{font-size:11px;letter-spacing:.18em;color:#08796f;font-weight:750}
nav{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:16px;margin:32px 0}a{display:block;text-decoration:none;color:inherit;border:1px solid #d9e3e8;border-radius:14px;padding:24px;background:white}a:hover,a:focus-visible{border-color:#168875}a strong{display:block;color:#08796f}p{color:#526576}</style>
<main><div class="eyebrow">OPENKL / INCREMENTAL ANALYTICS</div><h1>Your data changed.<br>Your rollup kept up.</h1>
<p>Four refreshes, including a checkpoint restart. Every result is independently checked against a complete pandas recomputation.</p>
<nav><a href="01-initial.html"><strong>01 / Initial load</strong>Read January and February.</a>
<a href="02-added.html"><strong>02 / Add March</strong>Read one new file; reuse two.</a>
<a href="03-replaced.html"><strong>03 / Correct January</strong>Read the replacement; reuse two.</a>
<a href="04-removed.html"><strong>04 / Remove January</strong>Recombine cached aggregates; read no files.</a></nav>
<p>Each report includes changed groups and file evidence. Matching JSON reports and a versioned checkpoint are saved alongside the HTML.</p>
<p>Fictional local sample data · Offline HTML · Update handling is explicitly enabled</p></main></html>''', encoding='utf-8')
    return reports


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', default='partition-refresh')
    args = parser.parse_args()
    run_example(args.output)
    print(f'Refresh dashboard written to {Path(args.output).resolve() / "index.html"}')
