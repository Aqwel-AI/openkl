"""Fitted cleaning with a small, explicit operation allowlist and JSON state."""

import hashlib
from pathlib import Path

from ._utils import (check_frame, columns, gather, key_rows, positive_int, scalar_values, series, transformed)
from .cleaning import _text
from .reports import WorkflowReport, dumps, loads


_OPTIONS = {
    "normalize_text": {"columns", "form", "strip", "collapse_whitespace", "case"},
    "parse_numeric": {"columns", "decimal", "thousands", "errors"},
    "winsorize": {"columns", "quantiles", "bounds"},
    "rare_categories": {"columns", "min_count", "min_fraction", "replacement"},
    "fill_by_group": {"columns", "by", "method", "fallback"},
}


def _copy(value):
    return loads(dumps(value))


class CleaningPipeline:
    """Fit once on reference data, then transform without recomputing statistics.

    steps is a nonempty sequence of dictionaries with 'operation' and 'columns'.
    Supported operations: normalize_text, parse_numeric, winsorize,
    rare_categories, fill_by_group. Later steps fit on earlier steps' output.
    Transform requires all fitted input columns with matching dtype strings;
    additional columns are permitted. Row order is preserved.
    """
    def __init__(self, steps):
        if isinstance(steps, (str, bytes, dict)):
            raise TypeError("steps must be a sequence of operation dictionaries")
        steps = list(steps)
        if not steps:
            raise ValueError("At least one pipeline step is required")
        for step in steps:
            if not isinstance(step, dict) or step.get("operation") not in _OPTIONS:
                raise ValueError("Unsupported pipeline operation")
            operation = step["operation"]
            if "columns" not in step or step["columns"] is None:
                raise ValueError("Each step must explicitly select columns")
            if set(step) - (_OPTIONS[operation] | {"operation"}):
                raise ValueError(f"Unsupported options for {operation}")
            if operation == "fill_by_group" and ("by" not in step or step["by"] is None):
                raise ValueError("fill_by_group requires explicit by columns")
        self._steps = _copy(steps)
        self._fitted = None
        self._input_schema = None

    @property
    def is_fitted(self):
        return self._fitted is not None

    def fit(self, frame):
        """Atomically fit all steps; return self. A failed fit retains previous state."""
        frame = check_frame(frame)
        current = gather(frame, range(len(frame)))
        fitted = []
        for step in self._steps:
            operation = step["operation"]
            arguments = {key: value for key, value in step.items() if key != "operation"}
            arguments["columns"] = columns(current, arguments["columns"])
            if "by" in arguments:
                arguments["by"] = columns(current, arguments["by"])
            result = getattr(current.custom, operation)(**arguments)
            fitted.append({"operation": operation, "arguments": _copy(arguments),
                           "parameters": _copy(result["parameters"])})
            current = result["data"]
        self._input_schema = {name: str(dtype) for name, dtype in frame.dtypes.items()}
        self._fitted = fitted
        return self

    @staticmethod
    def _apply(frame, step):
        operation, arguments, fitted = step["operation"], step["arguments"], step["parameters"]
        if operation in {"normalize_text", "parse_numeric"}:
            return getattr(frame.custom, operation)(**arguments, _owned=True)
        if operation == "winsorize":
            return frame.custom.winsorize(arguments["columns"], bounds=fitted["bounds"], _owned=True)
        replacements = {}
        if operation == "rare_categories":
            for name in arguments["columns"]:
                values = _text(frame, name)
                counts = fitted["counts"][name]
                replacement = fitted["replacement"]
                if replacement in values:
                    raise ValueError("replacement collides with an input category")
                total = sum(counts.values())
                def rare(value):
                    count = counts.get(value, 0)
                    return count < fitted["min_count"] or (count / total if total else 0) < fitted["min_fraction"]
                output = [replacement if v is not None and rare(v) else v for v in values]
                replacements[name] = series(output, name, kind="text")
        elif operation == "fill_by_group":
            keys = key_rows(frame, arguments["by"])
            for name in arguments["columns"]:
                lookup = {tuple(item["key"]): item["value"] for item in fitted["statistics"][name]}
                output = [lookup.get(keys[row], fitted["fallback"]) if value is None else value
                          for row, value in enumerate(scalar_values(frame, name))]
                replacements[name] = series(output, name)
        else:
            raise ValueError("Unsupported fitted operation")
        return transformed(frame, replacements, _copy(fitted), owned=True)

    def transform(self, frame):
        """Return a WorkflowReport with transformed data, step reports and cell changes."""
        frame = check_frame(frame)
        if not self.is_fitted:
            raise RuntimeError("Fit or load the pipeline before transforming")
        actual = {name: str(dtype) for name, dtype in frame.dtypes.items()}
        mismatches = [name for name, dtype in self._input_schema.items() if actual.get(name) != dtype]
        if mismatches:
            raise ValueError(f"Pipeline input schema mismatch: {mismatches}")
        current = gather(frame, range(len(frame)))
        reports, changes = [], []
        for index, step in enumerate(self._fitted):
            result = self._apply(current, step)
            reports.append({"operation": step["operation"],
                            "report": {key: value for key, value in result.items() if key != "data"}})
            changes.extend(dict(change, step=index) for change in result["changes"])
            current = result["data"]
        return WorkflowReport({"data": current, "steps": reports, "changes": changes,
                               "input_schema": actual,
                               "output_schema": {k: str(v) for k, v in current.dtypes.items()}}, name="cleaning_pipeline")

    def fit_transform(self, frame):
        """Fit on frame and return its transformed data/report."""
        return self.fit(frame).transform(frame)

    def preview(self, frame, *, max_examples=20):
        """Run a dry preview without modifying the input or this pipeline's fitted state."""
        positive_int(max_examples, "max_examples", zero=True)
        pipeline = self if self.is_fitted else type(self)(self._steps).fit(frame)
        result = pipeline.transform(frame)
        changes = result["changes"]
        failures = [{"step": index, **failure}
                    for index, step in enumerate(result["steps"])
                    for failure in step["report"].get("failures", ())]
        original, updated = result["input_schema"], result["output_schema"]
        dtypes = [{"column": name, "before": original[name], "after": dtype}
                  for name, dtype in updated.items() if original.get(name) != dtype]
        return WorkflowReport({"change_count": len(changes), "changes": changes[:max_examples],
                               "failure_count": len(failures), "failures": failures[:max_examples],
                               "changed_dtypes": dtypes}, name="cleaning_preview")

    def compare(self, other, frame, *, keys, by=None, totals=None):
        """Compare outputs of two fitted pipelines on the same input."""
        if not isinstance(other, CleaningPipeline):
            raise TypeError("other must be a CleaningPipeline")
        if (by is None) != (totals is None):
            raise ValueError("Specify both by and totals for aggregate comparisons")
        reference = self.transform(frame)
        candidate = other.transform(frame)
        before, after = reference["data"], candidate["data"]
        report = {"schema": after.custom.schema_diff(before),
                  "rows": after.custom.compare_rows(before, keys=keys),
                  "reference_changes": len(reference["changes"]),
                  "candidate_changes": len(candidate["changes"])}
        if by is not None:
            report["totals"] = after.custom.reconcile_totals(before, by=by, columns=totals)
        return WorkflowReport(report, name="cleaning_comparison")

    def explain(self):
        """Describe steps, fitted parameters and CPU materialization; no execution occurs."""
        return {"engine": "cpu_eager", "is_fitted": self.is_fitted,
                "input_schema": _copy(self._input_schema),
                "steps": _copy(self._fitted if self.is_fitted else self._steps),
                "materialization": "Transform validates the schema once, copies the frame once, and replaces only changed columns in that private copy."}

    def to_json(self):
        if not self.is_fitted:
            raise RuntimeError("Fit the pipeline before saving")
        state = {"steps": self._steps, "input_schema": self._input_schema, "fitted": self._fitted}
        checksum = hashlib.sha256(dumps(state).encode("utf-8")).hexdigest()
        return dumps({"format": "openkl.cleaning_pipeline", "version": 1, "sha256": checksum, "state": state})

    def save(self, path):
        """Write versioned JSON with a corruption-detection checksum, never executable pickle."""
        path = Path(path)
        path.write_text(self.to_json(), encoding="utf-8")
        return path

    @classmethod
    def from_json(cls, text):
        value = loads(text)
        if not isinstance(value, dict) or value.get("format") != "openkl.cleaning_pipeline" or value.get("version") != 1:
            raise ValueError("Unsupported pipeline format/version")
        state = value.get("state")
        checksum = hashlib.sha256(dumps(state).encode("utf-8")).hexdigest()
        if checksum != value.get("sha256"):
            raise ValueError("Pipeline state checksum mismatch")
        if not isinstance(state, dict) or set(state) != {"steps", "input_schema", "fitted"}:
            raise ValueError("Malformed pipeline state")
        pipeline = cls(state["steps"])
        schema, fitted = state["input_schema"], state["fitted"]
        if not isinstance(schema, dict) or any(not isinstance(k, str) or not isinstance(v, str) for k, v in schema.items()):
            raise ValueError("Malformed input schema")
        if not isinstance(fitted, list) or len(fitted) != len(pipeline._steps):
            raise ValueError("Malformed fitted steps")
        for step, original in zip(fitted, pipeline._steps):
            if not isinstance(step, dict) or set(step) != {"operation", "arguments", "parameters"}:
                raise ValueError("Malformed fitted step")
            if step["operation"] != original["operation"] or not isinstance(step["parameters"], dict):
                raise ValueError("Fitted operation mismatch")
            cls([dict(step["arguments"], operation=step["operation"])])
        pipeline._input_schema, pipeline._fitted = schema, fitted
        return pipeline

    @classmethod
    def load(cls, path):
        return cls.from_json(Path(path).read_text(encoding="utf-8"))


class PipelineFunctions:
    def pipeline(self, steps):
        """Construct and fit a CleaningPipeline on this frame."""
        return CleaningPipeline(steps).fit(self._frame)
