"""Export sum, average and conversion-rate explorers, checked against pandas.

Run: PYTHONPATH=python python examples/16_metric_change_explorer.py --output /tmp/metric-explorer
Requires pandas for independent result verification. Output works offline.
"""
from html import escape
from pathlib import Path

import numpy as np
import openkl as okl


def run_example(output_dir):
    import pandas as pd

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    snapshots = [
        {'id': [1, 2, 3, 4, 5, 6], 'customer': [10, 10, 11, 12, 13, 14],
         'amount': np.array([100, 40, 80, 60, 20, 30], dtype=np.float64),
         'converted': np.array([1, 0, 1, 1, 0, 1], dtype=np.float64)},
        {'id': [1, 2, 3, 4, 5, 7, 8], 'customer': [10, 10, 11, 12, 13, 10, 15],
         'amount': np.array([120, 40, 80, 60, 20, 200, 90], dtype=np.float64),
         'converted': np.array([1, 0, 0, 1, 1, 1, 1], dtype=np.float64)},
    ]
    dimensions = [
        {'customer': [10, 11, 12, 13, 14], 'region': ['East', 'East', 'West', 'West', 'West']},
        {'customer': [10, 11, 12, 13, 15], 'region': ['East', 'West', 'West', 'West', 'North']},
    ]
    metrics = [('revenue', 'Revenue', 'amount', 'sum'),
               ('average-order', 'Average order value', 'amount', 'mean'),
               ('conversion', 'Conversion rate', 'converted', 'rate')]
    reports, cards = {}, []
    for slug, title, value, aggregation in metrics:
        traces = []
        for raw, dimension in zip(snapshots, dimensions):
            frame = okl.DataFrame(raw)
            result = frame.custom.trace_grouped_metric(
                okl.DataFrame(dimension), row_key='id', right_key='customer', on='customer',
                by='region', value=value, predicate=[True] * len(frame), aggregation=aggregation)
            reference = pd.DataFrame(raw).merge(pd.DataFrame(dimension), on='customer', validate='many_to_one')
            expected = reference.groupby('region')[value].agg('sum' if aggregation == 'sum' else 'mean').sort_index()
            actual = result['data'].to_pandas().set_index('region')[f'{value}_{aggregation}'].sort_index()
            assert list(actual.index) == list(expected.index)
            np.testing.assert_allclose(actual, expected, rtol=1e-14)
            traces.append(result)
        report = traces[0]['data'].custom.compare_traces(*traces)
        for group in report['groups']:
            if group['delta'] is not None and aggregation != 'sum':
                deltas = [a['delta'] for row in report['changed_rows'] for a in row['allocations']
                          if a['group'] == group['group']]
                np.testing.assert_allclose(sum(deltas), group['delta'], atol=1e-12)
        report.to_html(output / f'{slug}.html')
        report.to_json(output / f'{slug}.json')
        reports[slug] = report
        cards.append(f'<a class="card" href="{slug}.html"><span>{escape(aggregation.upper())}</span>'
                     f'<h2>{escape(title)}</h2><p>{len(report["groups"])} changed groups · '
                     f'{len(report["changed_rows"])} rows to investigate</p><strong>Explore evidence →</strong></a>')
    (output / 'index.html').write_text('''<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>OpenKL · Change intelligence</title>
<style>
body{margin:0;background:#f6f9fb;color:#152c3c;font:16px/1.6 system-ui,sans-serif}
main{max-width:1100px;margin:auto;padding:clamp(24px,6vw,80px)}
.eyebrow{font-size:11px;font-weight:750;letter-spacing:.18em;color:#08796f}
h1{font-size:clamp(36px,6vw,64px);letter-spacing:-.05em;line-height:1.1;max-width:750px}
.intro{max-width:680px;color:#526576}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(240px,1fr));gap:20px;margin:40px 0}
.card{display:block;text-decoration:none;color:inherit;background:white;border:1px solid #d9e3e8;border-radius:16px;padding:28px}
.card:hover,.card:focus-visible{border-color:#168875;box-shadow:0 8px 24px #152c3c0d}
.card span{font-size:11px;letter-spacing:.12em;font-weight:700;color:#08796f}
.card h2{font-size:24px;letter-spacing:-.03em}.card p{font-size:14px;color:#526576}.card strong{color:#08796f;font-size:14px}
aside{border-left:3px solid #527f9e;padding:8px 20px;max-width:750px;font-size:14px}
footer{margin-top:40px;font-size:12px;color:#526576}
</style><main><p class="eyebrow">OPENKL / CHANGE INTELLIGENCE</p>
<h1>One change. Every contributing row.</h1>
<p class="intro">Investigate revenue, average order value and conversion across two snapshots.
Follow a group movement to its source values, join outcomes and denominator changes.</p>
<div class="grid">''' + ''.join(cards) + '''</div>
<aside>All three metrics are independently checked against pandas. Means and rates skip nulls;
a new or all-null group's comparison delta is undefined. Rates are fractions, not percentages.
Source allocations are an arithmetic decomposition, subject to floating-point rounding.</aside>
<footer>Self-contained HTML · Runs offline · Fictional demonstration data</footer></main></html>''', encoding='utf-8')
    return reports


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', default='metric-explorer')
    args = parser.parse_args()
    run_example(args.output)
    print(f'Explorer written to {Path(args.output).resolve() / "index.html"}')
