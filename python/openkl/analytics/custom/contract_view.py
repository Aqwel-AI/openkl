"""Offline contract evolution reports with bounded positional evidence."""
from html import escape
from pathlib import Path

from ._utils import positive_int
from .reports import WorkflowReport


def _text(value):
    return '—' if value is None else escape(str(value))


def _table(headers, rows):
    return ('<div class="okl-contract-scroll"><table><thead><tr>' +
            ''.join(f'<th>{escape(header)}</th>' for header in headers) + '</tr></thead><tbody>' +
            ''.join('<tr>' + ''.join(f'<td>{cell}</td>' for cell in row) + '</tr>' for row in rows) + '</tbody></table></div>')


class ContractEvolutionReport(WorkflowReport):
    def to_html(self, path=None, *, fields=None, max_examples=100):
        if fields is not None:
            return super().to_html(path, fields=fields)
        html = ('<!doctype html><html lang="en"><meta charset="utf-8">'
                '<meta name="viewport" content="width=device-width,initial-scale=1">'
                '<title>OpenKL contract evolution</title><body>' + self._render(max_examples) + '</body></html>')
        if path is not None:
            Path(path).write_text(html, encoding='utf-8')
        return html

    def _repr_html_(self):
        return self._render(100)

    def _render(self, max_examples):
        positive_int(max_examples, 'max_examples', zero=True)
        parts = ['<section class="okl-contract"><header><p class="okl-contract-eyebrow">OPENKL / CONTRACT EVOLUTION</p>'
                 '<h2>Review the rules.<br>See the impact.</h2></header>', '<div class="okl-contract-stats">',
                 f'<div><span>Rule changes</span><strong>{len(self["changes"])}</strong></div>',
                 f'<div><span>Potential breaking changes</span><strong>{self["breaking_changes"]}</strong></div>']
        if 'rows' in self:
            parts.append(f'<div><span>Newly rejected rows</span><strong>{len(self["newly_rejected_positions"])}</strong></div>'
                         f'<div><span>Newly accepted rows</span><strong>{len(self["newly_accepted_positions"])}</strong></div>')
        parts.append('</div><aside>' + _text(self['compatibility_note']) + '</aside>')
        parts.append('<h3>Rule comparison</h3>')
        if not self['changes']:
            parts.append('<p>No semantic rule changes.</p>')
        else:
            parts.append(_table(['Column', 'Rule', 'Before', 'After', 'Assessment'], [
                [_text(item['column']), _text(item['rule']), _text(item['before']), _text(item['after']),
                 ('Potentially breaking' if item['breaking'] else 'Non-breaking') + '<br>' + _text(item['reason'])]
                for item in self['changes'][:max_examples]]))
            parts.append(f'<p>Showing {min(max_examples, len(self["changes"]))} of {len(self["changes"])} changes.</p>')
        if 'rows' in self:
            parts.append(f'<h3>Impact on this dataset</h3><p>{self["rows"]} rows evaluated. '
                         'Row references are zero-based positions; source cell values are omitted.</p>')
            parts.append(_table(['Contract', 'Accepted rows', 'Rejected rows', 'Batch-level failure'], [
                [label, _text(self[key]['accepted_rows']), _text(self[key]['rejected_rows']),
                 'Yes' if self[key]['batch_failed'] else 'No'] for label, key in [('Before', 'before'), ('After', 'after')]]))
            impacts = self.get('rule_impacts', [])
            if impacts:
                parts.append('<h3>Failure impact by rule</h3><p>Counts overlap when one row violates multiple rules.</p>')
                parts.append(_table(['Column', 'Rule', 'Before affected rows', 'After affected rows'], [
                    [_text(item['column']), _text(item['rule']),
                     _text(item['before']['rows']) + (' · entire batch' if item['before']['batch_failed'] else ''),
                     _text(item['after']['rows']) + (' · entire batch' if item['after']['batch_failed'] else '')]
                    for item in impacts[:max_examples]]))
                if len(impacts) > max_examples:
                    parts.append(f'<p>{len(impacts) - max_examples} more rule impacts in JSON.</p>')
            for label, key in [('Newly rejected', 'newly_rejected_positions'), ('Newly accepted', 'newly_accepted_positions')]:
                positions = self[key]
                parts.append(f'<details><summary>{label} ({len(positions)})</summary><p>' +
                             (', '.join(map(str, positions[:max_examples])) or 'No displayed positions.') + '</p>')
                if len(positions) > max_examples:
                    parts.append(f'<p>{len(positions) - max_examples} more positions in JSON.</p>')
                parts.append('</details>')
            for label, key in [('Before', 'before'), ('After', 'after')]:
                failures = self[key]['failures']
                parts.append(f'<details><summary>{label} validation failures ({len(failures)})</summary>')
                parts.append(_table(['Column', 'Rule', 'Row position'], [
                    [_text(item['column']), _text(item['rule']), 'Entire batch' if item['row'] is None else _text(item['row'])]
                    for item in failures[:max_examples]]))
                if len(failures) > max_examples:
                    parts.append(f'<p>{len(failures) - max_examples} more failures in JSON.</p>')
                parts.append('</details>')
        parts.append(_STYLE + '</section>')
        return ''.join(parts)


_STYLE = '''<style>
.okl-contract{font:15px/1.6 system-ui,sans-serif;max-width:1100px;margin:auto;padding:clamp(18px,4vw,48px);background:#f6f9fb;color:#152c3c;border-radius:20px}
.okl-contract *{box-sizing:border-box}.okl-contract h2{font-size:clamp(28px,4vw,44px);line-height:1.15;letter-spacing:-.04em}
.okl-contract .okl-contract-eyebrow{font-size:11px;letter-spacing:.18em;font-weight:750;color:#08796f}
.okl-contract .okl-contract-stats{display:grid;grid-template-columns:repeat(auto-fit,minmax(160px,1fr));gap:12px;margin:24px 0}
.okl-contract .okl-contract-stats>div{background:white;border:1px solid #d9e3e8;border-radius:12px;padding:18px}.okl-contract span{display:block;color:#526576;font-size:12px}.okl-contract strong{display:block;font-size:30px}
.okl-contract table{width:100%;border-collapse:collapse;background:white}.okl-contract th,.okl-contract td{text-align:left;vertical-align:top;padding:12px;border-bottom:1px solid #d9e3e8;overflow-wrap:anywhere}.okl-contract .okl-contract-scroll{overflow:auto}
.okl-contract aside{background:#edf4fa;border-left:3px solid #527f9e;padding:16px}.okl-contract details{padding:14px;background:white;border:1px solid #d9e3e8;border-radius:10px;margin:12px 0}.okl-contract summary{cursor:pointer;font-weight:650}.okl-contract :focus-visible{outline:3px solid #168875;outline-offset:3px}
</style>'''
