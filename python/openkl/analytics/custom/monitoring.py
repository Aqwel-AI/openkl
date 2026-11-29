"""Persistable reference summaries with explicit distribution and null-rate limits."""

from collections import Counter
import hashlib
from pathlib import Path

import numpy as np

from ._utils import check_frame, columns as select_columns, numeric, positive_int, real, scalar_values
from .reports import WorkflowReport, dumps, loads


def _distribution(values, spec):
    if spec["kind"] == "constant_numeric":
        value = spec["value"]
        return [int(np.count_nonzero(values < value)), int(np.count_nonzero(values == value)),
                int(np.count_nonzero(values > value))]
    return np.histogram(values.astype(np.float64), bins=spec["edges"])[0].tolist()


class BaselineMonitor:
    """Monitor selected scalar columns using persisted summary statistics.

    Numeric drift is fixed-reference-bin histogram total variation, not KS.
    Constant numeric baselines use less/equal/greater buckets. Categorical
    drift is exact total variation of category frequencies. No automatic
    statistical significance or threshold selection is implied.
    """
    def __init__(self, state):
        self._state = loads(dumps(state))

    @classmethod
    def fit(cls, frame, columns=None, *, bins=10, include_missing=True):
        """Fit a baseline; numeric bins are quantile-based and capped at 1024."""
        frame = check_frame(frame)
        positive_int(bins, "bins")
        if bins > 1024:
            raise ValueError("bins must not exceed 1024")
        if not isinstance(include_missing, bool):
            raise TypeError("include_missing must be bool")
        summaries = {}
        for name in select_columns(frame, columns):
            values = scalar_values(frame, name)
            missing = values.count(None)
            item = {"dtype": str(frame[name].dtype), "rows": len(frame),
                    "missing_rate": missing / len(frame) if len(frame) else None}
            arr = np.asarray(frame[name].to_numpy())
            if arr.ndim == 1 and arr.dtype.kind in "iuf":
                data, valid = numeric(frame, name)
                clean = data[valid]
                if clean.size and np.all(clean == clean[0]):
                    item.update(kind="constant_numeric", value=clean[0].item())
                else:
                    scaled = clean.astype(np.float64)
                    scale = max(abs(scaled)) if scaled.size else 1
                    scale = scale or 1
                    cutpoints = (np.unique(np.quantile(scaled / scale, np.arange(1, bins) / bins) * scale).tolist()
                                 if clean.size and bins > 1 else [])
                    item.update(kind="numeric", edges=[-np.inf] + cutpoints + [np.inf])
                item["counts"] = _distribution(clean, item)
                item["observations"] = int(clean.size)
            else:
                counts = Counter(value for value in values if include_missing or value is not None)
                item.update(kind="categorical", counts=[{"value": value, "count": count} for value, count in counts.items()],
                            observations=sum(counts.values()))
            summaries[name] = item
        return cls({"columns": summaries, "bins": int(bins), "include_missing": include_missing})

    def compare(self, frame, thresholds=None):
        """Return metrics and threshold violations; schema mismatches always fail.

        thresholds maps monitored columns to drift, missing_rate or
        missing_rate_increase limits in [0,1]. An unavailable requested metric
        fails with insufficient_data. Unmonitored extra columns are reported
        but permitted. Omitting thresholds reports metrics without inventing limits.
        """
        frame = check_frame(frame)
        thresholds = {} if thresholds is None else thresholds
        if not isinstance(thresholds, dict):
            raise TypeError("thresholds must be a column mapping")
        baseline = self._state["columns"]
        for name, limits in thresholds.items():
            if name not in baseline or not isinstance(limits, dict):
                raise ValueError("Thresholds must name monitored columns")
            if set(limits) - {"drift", "missing_rate", "missing_rate_increase"}:
                raise ValueError("Unknown monitoring threshold")
            for key, value in limits.items():
                real(value, key, low=0, high=1)
        failures, metrics, warnings = [], {}, []
        schema = {"missing": [], "changed": [], "extra": [name for name in frame.columns if name not in baseline]}
        for name, spec in baseline.items():
            if name not in frame.columns:
                schema["missing"].append(name)
                failures.append({"column": name, "rule": "missing_column"})
                continue
            if str(frame[name].dtype) != spec["dtype"]:
                schema["changed"].append(name)
                failures.append({"column": name, "rule": "dtype_changed", "reference": spec["dtype"],
                                 "current": str(frame[name].dtype)})
                continue
            values = scalar_values(frame, name)
            missing_rate = values.count(None) / len(values) if values else None
            delta = missing_rate - spec["missing_rate"] if missing_rate is not None and spec["missing_rate"] is not None else None
            distance = None
            if spec["kind"] in {"numeric", "constant_numeric"}:
                data, valid = numeric(frame, name)
                counts = _distribution(data[valid], spec)
                total = sum(counts)
                if total and spec["observations"]:
                    distance = sum(abs(a / total - b / spec["observations"])
                                   for a, b in zip(counts, spec["counts"])) / 2
                metric = "histogram_total_variation"
            else:
                a = Counter(value for value in values if self._state["include_missing"] or value is not None)
                b = {item["value"]: item["count"] for item in spec["counts"]}
                total = sum(a.values())
                if total and spec["observations"]:
                    distance = sum(abs(a.get(v, 0) / total - b.get(v, 0) / spec["observations"])
                                   for v in set(a) | set(b)) / 2
                metric = "categorical_total_variation"
            metrics[name] = {"drift": distance, "drift_metric": metric, "missing_rate": missing_rate,
                             "missing_rate_increase": delta, "reference_observations": spec["observations"]}
            if distance is None:
                warnings.append({"column": name, "reason": "no_comparable_distribution"})
            for key, limit in thresholds.get(name, {}).items():
                value = metrics[name][key]
                if value is None:
                    failures.append({"column": name, "rule": key, "reason": "insufficient_data"})
                elif value > limit:
                    failures.append({"column": name, "rule": key, "value": value, "limit": limit})
        return WorkflowReport({"passed": not failures, "failures": failures, "metrics": metrics,
                               "schema": schema, "warnings": warnings, "parameters": {"thresholds": thresholds}}, name="baseline_monitor")

    def describe(self):
        return loads(dumps(self._state))

    def to_json(self):
        checksum = hashlib.sha256(dumps(self._state).encode("utf-8")).hexdigest()
        return dumps({"format": "openkl.baseline_monitor", "version": 1, "sha256": checksum, "state": self._state})

    def save(self, path):
        path = Path(path)
        path.write_text(self.to_json(), encoding="utf-8")
        return path

    @classmethod
    def from_json(cls, text):
        value = loads(text)
        if not isinstance(value, dict) or value.get("format") != "openkl.baseline_monitor" or value.get("version") != 1:
            raise ValueError("Unsupported monitor format/version")
        state = value.get("state")
        if hashlib.sha256(dumps(state).encode("utf-8")).hexdigest() != value.get("sha256"):
            raise ValueError("Monitor state checksum mismatch")
        if not isinstance(state, dict) or set(state) != {"columns", "bins", "include_missing"} or not isinstance(state["columns"], dict):
            raise ValueError("Malformed monitor state")
        for spec in state["columns"].values():
            if not isinstance(spec, dict) or spec.get("kind") not in {"numeric", "constant_numeric", "categorical"}:
                raise ValueError("Malformed monitor column")
        return cls(state)

    @classmethod
    def load(cls, path):
        return cls.from_json(Path(path).read_text(encoding="utf-8"))


class MonitoringFunctions:
    def fit_monitor(self, columns=None, *, bins=10, include_missing=True):
        """Fit a persistable BaselineMonitor on this frame."""
        return BaselineMonitor.fit(self._frame, columns, bins=bins, include_missing=include_missing)
