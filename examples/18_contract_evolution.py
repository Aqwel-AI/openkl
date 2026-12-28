"""Preview restrictive, relaxed and schema-changing contracts without changing data.

Run: PYTHONPATH=python python examples/18_contract_evolution.py --output /tmp/contract-evolution
Requires pandas for independent acceptance-mask checks. Uses fictional data.
"""
from pathlib import Path

import numpy as np
import openkl as okl


def run_example(output_dir):
    import pandas as pd

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    raw = {'order_id': np.arange(1, 6, dtype=np.int64),
           'amount': np.array([-5, 5, 50, 250, 100], dtype=np.int64),
           'status': ['paid', 'paid', 'paid', 'paid', 'pending']}
    frame = okl.DataFrame(raw)
    before = {'amount': {'min': 0, 'max': 500}, 'status': {'allowed': ['paid', 'pending', 'refunded']}}
    strict = {'amount': {'min': 10, 'max': 200}, 'status': {'allowed': ['paid', 'refunded']}}
    schema_change = {**before, 'currency': {'dtype': 'string'}}
    scenarios = [('01-tighten', before, strict), ('02-relax', strict, before),
                 ('03-required-column', before, schema_change)]
    reference = pd.DataFrame(raw)

    def accepted(contract):
        if 'currency' in contract:
            return np.zeros(len(reference), dtype=bool)
        return (reference.amount.between(contract['amount']['min'], contract['amount']['max']) &
                reference.status.isin(contract['status']['allowed'])).to_numpy()

    reports = []
    for name, old, new in scenarios:
        report = frame.custom.preview_contract_change(old, new)
        old_ok, new_ok = accepted(old), accepted(new)
        assert report['newly_rejected_positions'] == np.flatnonzero(old_ok & ~new_ok).tolist()
        assert report['newly_accepted_positions'] == np.flatnonzero(~old_ok & new_ok).tolist()
        assert report['after']['accepted_rows'] == int(new_ok.sum())
        report.to_html(output / f'{name}.html')
        report.to_json(output / f'{name}.json')
        reports.append(report)
    (output / 'index.html').write_text('''<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>OpenKL · Contract evolution</title>
<style>body{margin:0;background:#f6f9fb;color:#152c3c;font:16px/1.6 system-ui,sans-serif}main{max-width:1100px;margin:auto;padding:clamp(24px,6vw,80px)}
.eyebrow{font-size:11px;font-weight:750;letter-spacing:.18em;color:#08796f}h1{font-size:clamp(36px,6vw,60px);letter-spacing:-.05em;line-height:1.1;max-width:800px}
p{max-width:740px;color:#526576}nav{display:grid;grid-template-columns:repeat(auto-fit,minmax(240px,1fr));gap:20px;margin:36px 0}a{display:block;padding:28px;background:white;border:1px solid #d9e3e8;border-radius:16px;color:inherit;text-decoration:none}
a:hover,a:focus-visible{border-color:#168875}strong{display:block;color:#08796f}footer{font-size:12px;color:#526576}</style>
<main><div class="eyebrow">OPENKL / CONTRACT EVOLUTION</div><h1>Change the contract.<br>Understand the consequences.</h1>
<p>Review possible compatibility breaks separately from the impact on today's data. Compare rules, inspect newly rejected rows and catch batch-level schema failures before adopting a proposal.</p>
<nav><a href="01-tighten.html"><strong>01 / Tighten validation</strong>New minimum, maximum and category limits. Three previously accepted rows are rejected.</a>
<a href="02-relax.html"><strong>02 / Relax validation</strong>Recover three rows by restoring broader limits.</a>
<a href="03-required-column.html"><strong>03 / Add a required column</strong>A missing column rejects the whole batch.</a></nav>
<p>Acceptance masks are independently checked against pandas. Previewing never changes the data or the contracts. Compatibility classifications are conservative and concern validation acceptance.</p>
<footer>Offline HTML · Matching JSON reports · Fictional demonstration data</footer></main></html>''', encoding='utf-8')
    return reports


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', default='contract-evolution')
    args = parser.parse_args()
    run_example(args.output)
    print(f'Contract dashboard written to {Path(args.output).resolve() / "index.html"}')
