"""Explicit workflow execution with schema, parameters, counts and timing history."""

import time

from ._utils import check_frame
from .reports import WorkflowReport, decode, encode


def _parameters(value):
    if callable(value):
        return {"callable": getattr(value, "__qualname__", type(value).__name__)}
    if isinstance(value, dict):
        return {str(key): _parameters(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_parameters(item) for item in value]
    return encode(value)


def _schema(frame):
    return {key: str(value) for key, value in frame.dtypes.items()}


class WorkflowHistory:
    """Run custom operations explicitly and retain an execution record.

    Successful operations returning one data frame advance frame. Reports,
    lists and split results leave frame unchanged. Factory methods are excluded.
    Failures are recorded before their original exception is re-raised.
    """
    def __init__(self, frame):
        self.frame = check_frame(frame)
        self._records = []

    def run(self, operation, **arguments):
        if (not isinstance(operation, str) or operation.startswith("_")
                or operation in {"report", "pipeline", "history", "fit_monitor"}):
            raise ValueError("Expected an executable custom workflow name")
        method = getattr(type(self.frame.custom), operation, None)
        if not callable(method):
            raise ValueError(f"Unknown custom operation: {operation}")
        record = {"operation": operation, "arguments": _parameters(arguments),
                  "input_schema": _schema(self.frame), "input_rows": len(self.frame)}
        start = time.perf_counter()
        try:
            result = method(self.frame.custom, **arguments)
            from collections.abc import Mapping
            from...core.dataframe import DataFrame
            if isinstance(result, Mapping):
                record["result_summary"] = WorkflowReport(result, name=operation).summary()
                if "parameters" in result:
                    record["fitted_parameters"] = encode(result["parameters"])
                if isinstance(result.get("data"), DataFrame):
                    self.frame = result["data"]
            else:
                record["result_type"] = type(result).__name__
            record.update(status="success", output_rows=len(self.frame), output_schema=_schema(self.frame))
        except Exception as error:
            record.update(status="failed", error_type=type(error).__name__, error=str(error))
            raise
        finally:
            record["elapsed_seconds"] = time.perf_counter() - start
            self._records.append(record)
        return result

    def explain(self):
        """Return a detached execution history; this is not a lazy optimizer plan."""
        return {"engine": "cpu_eager", "records": decode(encode(self._records)),
                "note": "Recorded executions; no lazy fusion or replay of callable code."}

    def report(self):
        return WorkflowReport({"data": self.frame, "records": self.explain()["records"]}, name="workflow_history")


class HistoryFunctions:
    def history(self):
        """Start an explicit WorkflowHistory at this frame."""
        return WorkflowHistory(self._frame)
