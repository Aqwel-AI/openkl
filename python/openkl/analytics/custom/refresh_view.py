"""Offline summaries of incremental partition refreshes."""
from html import escape
from pathlib import Path

from ._utils import positive_int
from .reports import WorkflowReport


def _text(value):
    return '—' if value is None else escape(str(value))


def _table(headers, rows):
    return ('<div class="okl-refresh-scroll"><table><thead><tr>' +
            ''.join(f'<th>{escape(header)}</th>' for header in headers) +
            '</tr></thead><tbody>' + ''.join('<tr>' + ''.join(f'<td>{cell}</td>' for cell in row) +
                                           '</tr>' for row in rows) + '</tbody></table></div>')


class PartitionRefreshReport(WorkflowReport):
    """Refresh outcomes with bounded examples and optional path omission."""

    def to_html(self, path=None, *, fields=None, max_examples=100, show_paths=True):
        if fields is not None:
            return super().to_html(path, fields=fields)
        html = ('<!doctype html><html lang="en"><meta charset="utf-8">'
                '<meta name="viewport" content="width=device-width,initial-scale=1">'
                '<title>OpenKL partition refresh</title><body>' +
                self._render(max_examples, show_paths) + '</body></html>')
        if path is not None:
            Path(path).write_text(html, encoding='utf-8')
        return html

    def _repr_html_(self):
        return self._render(100, True)

    def _render(self, max_examples, show_paths):
        positive_int(max_examples, 'max_examples', zero=True)
        if not isinstance(show_paths, bool):
            raise TypeError('show_paths must be a bool')
        parts = ['<section class="okl-refresh"><header><p class="okl-refresh-eyebrow">OPENKL / INCREMENTAL ANALYTICS</p>'
                 '<h2>Refresh only what changed.</h2><p>File reconciliation, cached results and group movements.</p></header>',
                 '<div class="okl-refresh-stats">']
        for label, field in [('Added', 'added_files'), ('Updated', 'updated_files'),
                             ('Removed', 'removed_files'), ('Reused', 'reused_files')]:
            parts.append(f'<div><span>{label}</span><strong>{len(self[field])}</strong></div>')
        parts.append('</div>')
        parts.append(f'<p>{self["partition_count"]} current partitions · {len(self["read_files"])} files read · '
                     f'{len(self["changed_groups"])} changed groups</p>')
        if self['checkpoint_migrated']:
            parts.append('<aside>Legacy checkpoint upgraded: current files were reread once to build the partition cache.</aside>')
        parts.append('<h3>Group movements</h3>')
        changes = self['changed_groups']
        if not changes:
            parts.append('<p>No aggregate changes in this refresh.</p>')
        else:
            rows = []
            for change in changes[:max_examples]:
                before, after = change['before'], change['after']
                group = ' / '.join(f'{_text(k)}: {_text(v)}' for k, v in change['group'].items())
                rows.append([group, _text(before['sum'] if before else None),
                             _text(after['sum'] if after else None),
                             _text(before['count'] if before else None), _text(after['count'] if after else None)])
            parts.append(_table(['Group', 'Before sum', 'After sum', 'Before count', 'After count'], rows))
            parts.append(f'<p>Showing {min(len(changes), max_examples)} of {len(changes)} changed groups.</p>')
        if show_paths:
            parts.append('<h3>Partition evidence</h3>')
            for label, field in [('Added', 'added_files'), ('Updated', 'updated_files'),
                                 ('Removed', 'removed_files'), ('Read', 'read_files'), ('Reused', 'reused_files')]:
                files = self[field]
                parts.append(f'<details><summary>{label} ({len(files)})</summary><ul>' +
                             ''.join(f'<li>{_text(file)}</li>' for file in files[:max_examples]) + '</ul>')
                if len(files) > max_examples:
                    parts.append(f'<p>{len(files) - max_examples} more files; full evidence is available in JSON.</p>')
                parts.append('</details>')
        else:
            parts.append('<p>Partition paths omitted from this HTML export.</p>')
        parts.append('<footer>Local file metadata detects changes. Refresh takes the complete current file list. '
                     'Cached partition aggregates use memory proportional to groups per partition. '
                     'Floating-point totals may round differently from a full row-by-row recomputation.</footer>')
        parts.append(_STYLE + '</section>')
        return ''.join(parts)


_STYLE = '''<style>
.okl-refresh{font:15px/1.6 system-ui,sans-serif;max-width:1100px;margin:auto;padding:clamp(18px,4vw,48px);background:#f6f9fb;color:#152c3c;border-radius:20px}
.okl-refresh *{box-sizing:border-box}.okl-refresh h2{font-size:clamp(28px,4vw,44px);line-height:1.15;letter-spacing:-.04em;margin:12px 0}
.okl-refresh .okl-refresh-eyebrow{font-size:11px;letter-spacing:.18em;font-weight:750;color:#08796f}
.okl-refresh .okl-refresh-stats{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:12px;margin:24px 0}
.okl-refresh .okl-refresh-stats>div{padding:18px;background:white;border:1px solid #d9e3e8;border-radius:12px}
.okl-refresh .okl-refresh-stats span{display:block;color:#526576;font-size:12px}.okl-refresh strong{display:block;font-size:30px}
.okl-refresh table{width:100%;border-collapse:collapse;background:white;font-variant-numeric:tabular-nums}.okl-refresh th,.okl-refresh td{text-align:left;padding:12px;border-bottom:1px solid #d9e3e8}
.okl-refresh .okl-refresh-scroll{overflow:auto}.okl-refresh details{padding:14px;background:white;border:1px solid #d9e3e8;border-radius:10px;margin:12px 0}
.okl-refresh summary{cursor:pointer;font-weight:650}.okl-refresh li{overflow-wrap:anywhere}.okl-refresh footer{margin-top:32px;color:#526576;font-size:12px}
.okl-refresh aside{border-left:3px solid #527f9e;background:#edf4fa;padding:16px}.okl-refresh :focus-visible{outline:3px solid #168875;outline-offset:3px}
@media(max-width:560px){.okl-refresh .okl-refresh-stats{grid-template-columns:repeat(2,minmax(0,1fr))}}
</style>'''
