"""Operator-level eager execution measurements without modifying the user's plan."""

import copy
import time


def analyze(frame, *, device="auto", optimized=True, memory_warning_bytes=None):
    from .lazy import QueryOptimizer, DataFrameScan, JoinNode, _copy_plan
    from ..device_context import require_cpu
    from ..profiler import profile
    from .custom.execution_view import ExecutionReport
    from .custom._utils import positive_int
    from .memory_diagnostics import diagnose
    if memory_warning_bytes is not None:
        positive_int(memory_warning_bytes, "memory_warning_bytes")
    require_cpu("LazyFrame.analyze")

    plan = _copy_plan(frame._plan)
    if optimized:
        plan = QueryOptimizer.optimize(plan)
    operations = []

    def run(node, session):
        local = copy.copy(node)
        inputs = []
        input_nodes = []
        if hasattr(node, "input_node"):
            inputs = [run(node.input_node, session)]
            input_nodes = [operations[-1]["node_id"]]
            local.input_node = DataFrameScan(inputs[0])
        elif isinstance(node, JoinNode):
            inputs = [run(node.left_node, session)]
            input_nodes.append(operations[-1]["node_id"])
            inputs.append(run(node.right_node, session))
            input_nodes.append(operations[-1]["node_id"])
            local.left_node, local.right_node = map(DataFrameScan, inputs)
        start_event = len(session.events())
        start = time.perf_counter_ns()
        output = local.execute(device=device)
        wall = time.perf_counter_ns() - start
        events = session.events()[start_event:]
        # Numeric payload size excludes allocator overhead and validity buffers.
        # No Arrow dependency is required for this measurement.
        memory = 0
        buffers = {}
        unknown_columns = []
        for name in output.columns:
            values = output[name].to_numpy()
            if values.dtype.kind in "OUS":
                unknown_columns.append(name)
                buffers[name] = None
                continue
            buffers[name] = values.nbytes
            memory += values.nbytes
        devices = sorted({event["device"].lower() for event in events})
        operations.append({"node_id": len(operations), "operation": type(node).__name__, "input_nodes": input_nodes,
            "input_rows": [len(item) for item in inputs], "output_rows": len(output),
            "wall_ns": wall, "output_buffer_bytes": None if unknown_columns else memory,
            "known_output_bytes": memory, "output_column_bytes": buffers,
            "unknown_buffer_columns": unknown_columns, "peak_memory_bytes": None,
            "requested_device": device, "recorded_devices": devices,
            "execution_device": devices[0] if len(devices) == 1 else "mixed" if devices else "unrecorded",
            "fallback_reasons": sorted({event["fallback_reason"] for event in events
                                         if event.get("fallback_reason")}), "events": events})
        return output

    with profile() as session:
        data = run(plan, session)
    return ExecutionReport({"data": data, "plan": plan.explain(), "operations": operations,
        "memory_diagnostics": diagnose(operations, memory_warning_bytes),
        "wall_ns": session.execution_report()["wall_ns"],
        "dropped_events": session.execution_report()["dropped_events"],
        "memory_note": "Output buffer bytes exclude allocator overhead and intermediates; peak memory is unknown.",
        "timing_note": "Per-node host wall time excludes child execution. Device events may overlap."},
        name="query_execution")


def format_execution(report):
    lines = [report["plan"].rstrip(), "", "Operation | input rows | output rows | wall ms | output bytes | recorded devices"]
    for item in report["operations"]:
        lines.append(f"{item['operation']} | {item['input_rows']} | {item['output_rows']} | "
                     f"{item['wall_ns'] / 1e6:.3f} | {item['output_buffer_bytes']} | "
                     f"{', '.join(item['recorded_devices']) or 'unrecorded'}")
        lines.extend("  fallback: " + reason for reason in item["fallback_reasons"])
    lines.append(report["memory_note"])
    return "\n".join(lines)
