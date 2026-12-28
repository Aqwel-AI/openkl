"""Post-execution payload diagnostics; these are not allocator or RSS limits."""


def diagnose(operations, warning_bytes=None):
    """Rank measured logical output payloads without summing shared buffers."""
    outputs = sorted(({
        'node_id': op['node_id'], 'operation': op['operation'],
        'known_output_bytes': op['known_output_bytes'],
        'complete': op['output_buffer_bytes'] is not None,
        'unknown_columns': op['unknown_buffer_columns'],
    } for op in operations), key=lambda item: (-item['known_output_bytes'], item['node_id']))
    warnings = []
    if warning_bytes is not None:
        for item in outputs:
            if item['known_output_bytes'] > warning_bytes:
                warnings.append({
                    'code': 'large_output', 'node_id': item['node_id'],
                    'message': f"Node #{item['node_id']} ({item['operation']}) has "
                               f"{item['known_output_bytes']} known output bytes, exceeding "
                               f"the diagnostic threshold of {warning_bytes} bytes.",
                })
    unknown = [item['node_id'] for item in outputs if not item['complete']]
    advice = []
    if warnings:
        advice.append('Project unused columns and apply selective filters before large intermediates.')
        advice.append('For supported plans, consume collect_batches() incrementally; do not concatenate all batches.')
        if any(op['operation'] in {'JoinNode', 'SortNode', 'GroupByAggNode'} for op in operations):
            advice.append('Consider collect_batches(spill=True) for supported CPU joins, sorts and grouped aggregates; this requires PyArrow and temporary disk space.')
    if unknown:
        advice.append('Some column payloads are unknown; their full outputs may be larger than the measured numeric payload.')
    return {'warning_bytes': warning_bytes, 'ranked_outputs': outputs,
            'unknown_output_nodes': unknown, 'warnings': warnings, 'recommendations': advice,
            'note': 'Post-execution diagnostics only: the threshold does not prevent allocations. '
                    'Logical output payloads exclude validity buffers, allocator overhead and temporary workspaces. '
                    'Outputs may share storage; do not sum them as peak memory or RSS. '
                    'Batch budgets also do not cap process RSS.'}
