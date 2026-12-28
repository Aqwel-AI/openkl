"""Standalone, metadata-only views of measured query and workflow execution."""
from html import escape
from pathlib import Path
from uuid import uuid4

from .reports import WorkflowReport


def _text(value):
    return 'unknown' if value is None else escape(str(value))


def _ms(value):
    return 'unknown' if value is None else f'{value / 1e6:,.3f} ms'


def _table(headers, rows):
    return ('<div class="okl-scroll"><table><thead><tr>' +
            ''.join(f'<th>{escape(h)}</th>' for h in headers) +
            '</tr></thead><tbody>' + ''.join(
                '<tr>' + ''.join(f'<td>{cell}</td>' for cell in row) + '</tr>' for row in rows) +
            '</tbody></table></div>')


def _events(events):
    if not events:
        return '<p>No native events recorded. Backend placement is unrecorded.</p>'
    return _table(['Operation', 'Backend', 'Host time', 'Device time', 'Transfer time',
                   'Transfer bytes', 'Fallback reason'], [
        [_text(e.get('op_name')), _text(e.get('device')), _ms(e.get('duration_ns')),
         _ms(e.get('device_duration_ns')), _ms(e.get('transfer_duration_ns')),
         _text(e.get('bytes_transferred')), _text(e.get('fallback_reason') or 'none recorded')]
        for e in events])


class ExecutionReport(WorkflowReport):
    """Execution metadata with visual timing bars and expandable native telemetry.

    JSON and field-selected HTML retain the standard WorkflowReport format.
    """

    def to_html(self, path=None, *, fields=None):
        if fields is not None:
            return super().to_html(path, fields=fields)
        text = ('<!doctype html><html lang="en"><meta charset="utf-8">'
                '<meta name="viewport" content="width=device-width,initial-scale=1">'
                '<title>OpenKL execution report</title><body>' + self._repr_html_() + '</body></html>')
        if path is not None:
            Path(path).write_text(text, encoding='utf-8')
        return text

    def _repr_html_(self):
        prefix = 'okl-plan-' + uuid4().hex
        wall = self.get('wall_ns')
        parts = ['<section class="okl-execution"><h2>OpenKL execution report</h2>',
                 f'<p>Host wall time: {_ms(wall)} · Dropped events: {_text(self.get("dropped_events"))}</p>',
                 '<p>Bars show measured host durations relative to session wall time. '
                 'Intervals may overlap; device and transfer times must not be added to host wall time. '
                 'Unknown measurements remain unknown. Output buffers are not peak memory.</p>']
        if self.get('dropped_events', 0):
            parts.append('<p role="note"><strong>Telemetry is incomplete: native events were dropped.</strong></p>')
        if 'plan' in self:
            parts.append('<details><summary>Query plan</summary><pre>' + _text(self['plan']) + '</pre></details>')
        diagnostics = self.get('memory_diagnostics')
        if diagnostics:
            parts.append('<h3>Memory diagnostics</h3><p>Diagnostic threshold: ' +
                         _text(diagnostics['warning_bytes']) + ' bytes</p>')
            parts.append('<p>' + _text(diagnostics['note']) + '</p>')
            parts.append(_table(['Node', 'Operation', 'Known output bytes', 'Coverage', 'Unknown columns'], [
                [_text(item['node_id']), _text(item['operation']), _text(item['known_output_bytes']),
                 'complete' if item['complete'] else 'partial', _text(item['unknown_columns'])]
                for item in diagnostics['ranked_outputs']]))
            for warning in diagnostics['warnings']:
                parts.append('<p><strong>' + _text(warning['message']) + '</strong></p>')
            if diagnostics['recommendations']:
                parts.append('<ul>' + ''.join('<li>' + _text(advice) + '</li>'
                                             for advice in diagnostics['recommendations']) + '</ul>')
        operations = self.get('operations', [])
        nodes = [op for op in operations if 'node_id' in op]
        if nodes:
            parts.append('<h3>Measured operators</h3><p>Input links follow execution dependencies.</p>')
            for op in nodes:
                node_id = op['node_id']
                parts.append(f'<article id="{prefix}-{int(node_id)}"><h4>#{int(node_id)} '
                             f'{_text(op["operation"])}</h4>')
                links = ', '.join(f'<a href="#{prefix}-{int(i)}">#{int(i)}</a>' for i in op.get('input_nodes', []))
                parts.append('<p>Inputs: ' + (links or 'source') + '</p>')
                parts.append(self._bar(op.get('wall_ns'), wall))
                parts.append(_table(['Input rows', 'Output rows', 'Output buffer bytes', 'Peak memory bytes',
                                     'Requested device', 'Recorded placement'], [[
                    _text(op.get('input_rows')), _text(op.get('output_rows')),
                    _text(op.get('output_buffer_bytes')), _text(op.get('peak_memory_bytes')),
                    _text(op.get('requested_device')), _text(op.get('execution_device'))]]))
                if 'output_column_bytes' in op:
                    parts.append('<details><summary>Output column payloads</summary>' +
                                 _table(['Column', 'Bytes'], [[_text(name), _text(size)]
                                        for name, size in op['output_column_bytes'].items()]) + '</details>')
                reasons = op.get('fallback_reasons', [])
                if reasons:
                    parts.append('<p>Fallback: ' + '; '.join(_text(r) for r in reasons) + '</p>')
                parts.append('<details><summary>Native telemetry</summary>' + _events(op.get('events', [])) + '</details></article>')
        stages = self.get('stages', [])
        if stages:
            parts.append('<h3>Named stages</h3>')
            for stage in stages:
                parts.append('<details><summary>' + _text(stage['name']) + ' · ' +
                             _ms(stage.get('wall_ns')) + '</summary>' +
                             self._bar(stage.get('wall_ns'), wall) + _events(stage.get('events', [])) + '</details>')
        if not nodes and 'operations' in self:
            parts.append('<h3>All native events</h3><p>Includes events outside named stages. '
                         'Native events do not measure row counts or peak memory.</p>' + _events(operations))
        if not nodes and not stages and 'operations' not in self:
            parts.append('<p>No stages or operations recorded.</p>')
        for note in ('timing_note', 'memory_note'):
            if self.get(note):
                parts.append('<p>' + _text(self[note]) + '</p>')
        parts.append(_STYLE + '</section>')
        return ''.join(parts)

    @staticmethod
    def _bar(duration, wall):
        if duration is None or not wall:
            return '<p>Host duration: ' + _ms(duration) + '</p>'
        percent = min(100, max(0, duration / wall * 100))
        return (f'<p>Host duration: {_ms(duration)} ({duration / wall * 100:.1f}% of session)</p>'
                f'<div class="okl-bar" aria-hidden="true"><span style="width:{percent:.3f}%"></span></div>')


_STYLE = '''<style>
.okl-execution {font:15px/1.5 system-ui,sans-serif;max-width:1100px;margin:auto;padding:1rem;background:#fff;color:#172333}
.okl-execution article,.okl-execution details {border:1px solid #ccd5df;border-radius:6px;padding:.7rem;margin:.7rem 0}
.okl-execution summary {cursor:pointer;font-weight:600}
.okl-execution table {border-collapse:collapse;width:100%}
.okl-execution th,.okl-execution td {text-align:left;padding:.5rem;border-bottom:1px solid #ccd5df}
.okl-execution .okl-scroll {overflow:auto}
.okl-execution .okl-bar {background:#e8edf3;height:12px;border-radius:6px;overflow:hidden}
.okl-execution .okl-bar span {display:block;height:100%;background:#2563b8}
.okl-execution pre {white-space:pre-wrap}
</style>'''
