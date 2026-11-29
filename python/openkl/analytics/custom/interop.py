"""Optional-library adapters and explicit conversion diagnostics."""

import numpy as np

from ._utils import columns
from .reports import WorkflowReport


class InteropFunctions:
    def fused_string_transform(self, column, operations, *, output=None):
        """Apply a declared chain of common text operations in one row traversal."""
        from ._utils import scalar_values, series, transformed
        if not isinstance(operations, (list, tuple)) or not operations:
            raise ValueError("operations must be a non-empty sequence")
        values = scalar_values(self._frame, column)
        allowed = {"strip", "lower", "upper", "casefold", "replace"}
        parsed = []
        for operation in operations:
            if isinstance(operation, str):
                name, args = operation, ()
            elif isinstance(operation, dict) and set(operation) <= {"op", "old", "new"}:
                name, args = operation.get("op"), (operation.get("old"), operation.get("new"))
            else:
                raise TypeError("Each operation must be a string or operation mapping")
            if name not in allowed or name == "replace" and (not isinstance(args[0], str) or not isinstance(args[1], str)):
                raise ValueError("Use strip/lower/upper/casefold or replace with string old/new values")
            parsed.append((name, args))
        result = []
        for value in values:
            if value is None:
                result.append(None)
                continue
            if not isinstance(value, str):
                raise TypeError(f"Column {column!r} must contain strings")
            for name, args in parsed:
                value = value.strip() if name == "strip" else value.lower() if name == "lower" else value.upper() if name == "upper" else value.casefold() if name == "casefold" else value.replace(*args)
            result.append(value)
        name = column if output is None else output
        return transformed(self._frame, {name: series(result, name, kind="text")})["data"]

    def estimate_device_placement(self, stages, *, cpu_rows_per_second, gpu_rows_per_second,
                                  transfer_bytes_per_second, launch_overhead_seconds=0.0):
        """Estimate CPU/GPU stage times from measured throughput and transfer costs."""
        from ._utils import real, positive_int
        cpu_rate = real(cpu_rows_per_second, "cpu_rows_per_second", low=0)
        gpu_rate = real(gpu_rows_per_second, "gpu_rows_per_second", low=0)
        bandwidth = real(transfer_bytes_per_second, "transfer_bytes_per_second", low=0)
        overhead = real(launch_overhead_seconds, "launch_overhead_seconds", low=0)
        if cpu_rate == 0 or gpu_rate == 0 or bandwidth == 0:
            raise ValueError("Throughput and bandwidth measurements must be positive")
        estimates = []
        for stage in stages:
            if not isinstance(stage, dict):
                raise TypeError("Each stage must be a mapping")
            rows = positive_int(stage.get("rows"), "stage.rows", zero=True)
            byte_count = positive_int(stage.get("bytes"), "stage.bytes", zero=True)
            supported = bool(stage.get("gpu_supported", True))
            cpu_time = rows / cpu_rate
            gpu_time = rows / gpu_rate + byte_count / bandwidth + overhead
            device = "GPU" if supported and gpu_time < cpu_time else "CPU"
            estimates.append({"stage": stage.get("name"), "rows": rows, "bytes": byte_count,
                              "cpu_seconds": cpu_time, "gpu_seconds": gpu_time,
                              "gpu_supported": supported, "recommended_device": device})
        return WorkflowReport({"stages": estimates, "measurements": {
            "cpu_rows_per_second": cpu_rate, "gpu_rows_per_second": gpu_rate,
            "transfer_bytes_per_second": bandwidth, "launch_overhead_seconds": overhead}},
            name="device_placement_estimate")

    def apply_expression_plugin(self, name, input_columns, *, output, **kwargs):
        """Apply a registered vectorized expression plugin as an eager column."""
        from ..expr import col, plugin_expr
        from ._utils import gather
        names = [input_columns] if isinstance(input_columns, str) else list(input_columns)
        columns(self._frame, names)
        if not isinstance(output, str) or not output:
            raise ValueError("output must be a non-empty column name")
        expression = plugin_expr(name, *(col(column) for column in names), **kwargs)
        result = expression.evaluate(self._frame)
        frame = gather(self._frame, np.arange(len(self._frame), dtype=np.uint64))
        frame[output] = result
        return frame

    def review_data_change(self, reference, *, contract=None, metrics=()):
        """Build a pull-request-ready schema, contract, and metric change summary."""
        from ._utils import check_frame
        reference = check_frame(reference)
        before, after = reference, self._frame
        old_names, new_names = list(before.columns), list(after.columns)
        old_schema = {name: str(before[name].dtype) for name in old_names}
        new_schema = {name: str(after[name].dtype) for name in new_names}
        schema_changes = [{"column": name, "before": old_schema.get(name), "after": new_schema.get(name)}
                          for name in dict.fromkeys([*old_names, *new_names])
                          if old_schema.get(name) != new_schema.get(name)]
        contract_report = None if contract is None else after.custom.validate_contract(contract)
        metric_changes = []
        for spec in metrics:
            definition = dict(spec)
            left = before.custom.evaluate_metric(definition)
            right = after.custom.evaluate_metric(definition)
            metric_changes.append({"metric": definition["name"], "before": left["groups"], "after": right["groups"]})
        return WorkflowReport({"before_rows": len(before), "after_rows": len(after),
                               "schema_changes": schema_changes,
                               "contract": contract_report,
                               "metrics": metric_changes,
                               "passed": contract_report is None or contract_report["passed"]},
                              name="data_change_review")

    def explain_io_error(self, operation, error, *, path=None, column=None, examples=(), setting=None):
        """Wrap an ingestion failure with file context and likely next checks."""
        hints = []
        message = str(error)
        lowered = message.lower()
        if "column" in lowered or "schema" in lowered:
            hints.append("Inspect the source headers and pass an explicit schema or column mapping.")
        if "encoding" in lowered or "utf" in lowered:
            hints.append("Try the source file's declared text encoding or convert it to UTF-8.")
        if "date" in lowered or "time" in lowered:
            hints.append("Declare the date format and timezone explicitly.")
        if "delimiter" in lowered or "csv" in str(operation).lower():
            hints.append("Check the delimiter, quoting, and header-row settings.")
        if not hints:
            hints.append("Inspect the source file and supply an explicit schema for ambiguous columns.")
        if column is None:
            import re
            match = re.search(r"column\s+['\"]?([^'\" ,:]+)", message, re.IGNORECASE)
            column = match.group(1) if match else None
        if setting is not None:
            hints.insert(0, f"Try setting {setting} explicitly.")
        return WorkflowReport({"operation": str(operation), "path": None if path is None else str(path),
                               "column": column, "examples": list(examples)[:10],
                               "error_type": type(error).__name__, "message": message,
                               "hints": hints}, name="io_error")

    def pandas_conversion_diagnostics(self):
        """Report dtype changes and likely copy/nullability reasons per column."""
        pandas = self._frame.to_pandas()
        report = []
        for name in self._frame.columns:
            source = str(self._frame[name].dtype)
            target = str(pandas[name].dtype)
            reasons = []
            if source != target:
                reasons.append("dtype_conversion")
            if pandas[name].dtype == object:
                reasons.append("object_storage")
            if bool(pandas[name].isna().any()) and not str(pandas[name].dtype).startswith(("Int", "UInt", "boolean", "string")):
                reasons.append("nullable_representation")
            report.append({"column": name, "openkl_dtype": source, "pandas_dtype": target,
                           "copy_reason_candidates": reasons,
                           "metadata_preserved": False})
        return WorkflowReport({"rows": len(self._frame), "columns": report,
                               "note": "Copy reasons are conservative indicators; runtime memory sharing is not inferred."},
                              name="pandas_conversion_diagnostics")

    def check_polars_roundtrip(self, *, columns_to_check=None):
        """Check scalar schema and values across OpenKL → Polars → OpenKL."""
        import polars as pl
        from ...core.dataframe import DataFrame
        names = columns(self._frame, columns_to_check, nonempty=False)
        arrow = self._frame[names].to_arrow()
        roundtrip = pl.from_arrow(arrow).to_arrow()
        restored = DataFrame.from_arrow(roundtrip)
        differences = []
        for name in names:
            left, right = self._frame[name].to_list(), restored[name].to_list()
            if left != right or str(self._frame[name].dtype) != str(restored[name].dtype):
                differences.append({"column": name, "left_dtype": str(self._frame[name].dtype),
                                    "right_dtype": str(restored[name].dtype), "values_equal": left == right})
        return WorkflowReport({"passed": not differences, "checked_columns": names,
                               "differences": differences}, name="polars_roundtrip")

    def query_duckdb(self, connection, query, *, table="openkl_input"):
        """Register this frame as Arrow input, execute DuckDB SQL, return an OpenKL frame."""
        if not isinstance(query, str) or not query.strip() or not isinstance(table, str) or not table.isidentifier():
            raise ValueError("query must be non-empty and table must be an identifier")
        connection.register(table, self._frame.to_arrow())
        try:
            result = connection.execute(query)
            arrow = result.to_arrow_table() if hasattr(result, "to_arrow_table") else result.fetch_arrow_table()
        finally:
            connection.unregister(table)
        import pyarrow as pa
        from ...core.dataframe import DataFrame
        # DuckDB may return Arrow extension/dictionary types that this build's
        # C Data importer maps to text; materialize scalar values to preserve
        # SQL numeric result types through OpenKL inference.
        converted = {}
        for field in arrow.schema:
            values = arrow[field.name].to_pylist()
            if pa.types.is_decimal(field.type):
                values = [None if value is None else (int(value) if field.type.scale == 0 else float(value))
                          for value in values]
            if all(value is not None for value in values):
                converted[field.name] = np.asarray(values)
            else:
                converted[field.name] = values
        return DataFrame(converted)

    def capability_report(self):
        """List scalar dtypes and optional interchange packages available now."""
        import importlib.util
        optional = {name: importlib.util.find_spec(name) is not None
                    for name in ("pyarrow", "pandas", "polars", "duckdb", "sklearn")}
        columns_report = [{"name": name, "dtype": str(self._frame[name].dtype),
                           "null_count": int(self._frame[name].is_null().sum())}
                          for name in self._frame.columns]
        matrix = {"custom_scalar_analytics": {"dtypes": sorted({str(self._frame[n].dtype) for n in self._frame.columns}),
                                                "device": "CPU", "available": True},
                  "arrow_batches": {"dtypes": "Arrow schema types", "device": "CPU", "available": optional["pyarrow"]},
                  "pandas_interchange": {"dtypes": "scalar pandas-convertible columns", "device": "CPU", "available": optional["pandas"]},
                  "polars_roundtrip": {"dtypes": "Arrow-compatible columns", "device": "CPU", "available": optional["polars"]}}
        return WorkflowReport({"device": str(getattr(self._frame, "device", "cpu")),
                               "columns": columns_report, "optional_dependencies": optional,
                               "capabilities": matrix,
                               "operations": {"custom_scalar_analytics": True,
                                              "arrow_batches": optional["pyarrow"],
                                              "polars_roundtrip": optional["polars"],
                                              "duckdb_sql": optional["duckdb"]}}, name="capabilities")
