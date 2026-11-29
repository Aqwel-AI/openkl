"""Portable, leakage-conscious helpers for common model data workflows."""

from collections import defaultdict
from hashlib import sha256
import json

import numpy as np

from ._utils import check_frame, columns, key_rows, numeric, positive_int, real, scalar_values
from collections.abc import Mapping
from .reports import WorkflowReport


class MLFeatureFunctions:
    def fit_features(self, features, *, categorical=(), numeric_fill="mean"):
        """Fit simple numeric median/mean and categorical one-hot encoders.

        Returns JSON-serializable state; fitting is explicit so callers fit on
        training rows only and reuse the state for validation/production.
        """
        frame = self._frame
        names = columns(frame, features)
        cats = set(columns(frame, list(categorical), nonempty=False))
        if not cats.issubset(names):
            raise ValueError("categorical columns must be included in features")
        if numeric_fill not in {"mean", "median"}:
            raise ValueError("numeric_fill must be mean or median")
        state = {"format": "openkl.feature_recipe", "version": 1, "columns": []}
        for name in names:
            values = scalar_values(frame, name)
            if name in cats:
                levels = sorted({str(v) for v in values if v is not None})
                state["columns"].append({"name": name, "kind": "categorical", "levels": levels})
            else:
                arr, valid = numeric(frame, name)
                present = arr[valid].astype(float)
                fill = float(np.mean(present) if numeric_fill == "mean" else np.median(present)) if len(present) else 0.0
                state["columns"].append({"name": name, "kind": "numeric", "fill": fill})
        return state

    def transform_features(self, recipe):
        """Apply a fitted feature recipe; unknown categories become all zeros."""
        if not isinstance(recipe, dict) or recipe.get("format") != "openkl.feature_recipe" or recipe.get("version") != 1:
            raise ValueError("Unsupported feature recipe")
        output, names = [], []
        for spec in recipe.get("columns", []):
            name, kind = spec["name"], spec["kind"]
            vals = scalar_values(self._frame, name)
            if kind == "numeric":
                arr, valid = numeric(self._frame, name)
                output.append(np.where(valid, arr.astype(float), float(spec["fill"])))
                names.append(name)
            elif kind == "categorical":
                for level in spec["levels"]:
                    output.append(np.asarray([float(v is not None and str(v) == level) for v in vals]))
                    names.append(f"{name}={level}")
            else:
                raise ValueError(f"Unknown feature kind: {kind}")
        matrix = np.column_stack(output) if output else np.empty((len(self._frame), 0))
        return WorkflowReport({"matrix": matrix, "feature_names": names}, name="feature_transform")

    def compare_feature_parity(self, production, *, by, features, atol=0.0, rtol=0.0):
        """Compare feature values for matching entity keys, including coverage."""
        production = check_frame(production)
        names = columns(self._frame, features)
        columns(production, names)
        keys_a, keys_b = key_rows(self._frame, by, allow_null=False), key_rows(production, by, allow_null=False)
        if len(set(keys_a)) != len(keys_a) or len(set(keys_b)) != len(keys_b):
            raise ValueError("Entity keys must be unique in each frame")
        right = {key: i for i, key in enumerate(keys_b)}
        left = {key: i for i, key in enumerate(keys_a)}
        shared = [key for key in keys_a if key in right]
        changes = []
        for name in names:
            a, b = scalar_values(self._frame, name), scalar_values(production, name)
            different = []
            for key in shared:
                x, y = a[left[key]], b[right[key]]
                equal = (x is None and y is None) or (x is not None and y is not None and
                         (bool(np.isclose(x, y, atol=atol, rtol=rtol)) if isinstance(x, (int, float)) and isinstance(y, (int, float)) else x == y))
                if not equal:
                    different.append(key)
            changes.append({"feature": name, "mismatch_count": len(different), "examples": different[:10]})
        return WorkflowReport({"training_rows": len(keys_a), "production_rows": len(keys_b),
                               "shared_entities": len(shared), "training_only": len(set(keys_a)-set(keys_b)),
                               "production_only": len(set(keys_b)-set(keys_a)), "features": changes}, name="feature_parity")

    def target_encode_oof(self, category, target, *, folds=5, seed=0, smoothing=10.0, entity=None):
        """Return out-of-fold smoothed category means; optional entities stay in one fold."""
        positive_int(folds, "folds")
        smoothing = real(smoothing, "smoothing", low=0)
        categories, y = scalar_values(self._frame, category), scalar_values(self._frame, target)
        if any(v is None for v in y) or not y:
            raise ValueError("target must be non-null and non-empty")
        if any(not isinstance(v, (int, float, bool)) or not np.isfinite(v) for v in y):
            raise TypeError("target must be finite numeric")
        entities = key_rows(self._frame, entity, allow_null=False) if entity is not None else [(i,) for i in range(len(y))]
        distinct = sorted(set(entities), key=repr)
        assignment = {key: int.from_bytes(sha256(f"{seed}:{key!r}".encode()).digest(), "big") % folds
                      for key in distinct}
        # Avoid accidental single-fold assignment on small datasets where hash
        # buckets collide: stable sorted round-robin keeps entities separated.
        if len(distinct) >= 2 and len({assignment[k] for k in distinct}) == 1 and folds > 1:
            assignment = {key: i % folds for i, key in enumerate(distinct)}
        fold_ids = [assignment[key] for key in entities]
        prior, encoded = float(np.mean(y)), [None] * len(y)
        for fold in range(folds):
            sums, counts = defaultdict(float), defaultdict(int)
            train_total = 0.0
            train_count = 0
            for i, (cat, value) in enumerate(zip(categories, y)):
                if fold_ids[i] != fold:
                    sums[cat] += float(value); counts[cat] += 1
                    train_total += float(value); train_count += 1
            fold_prior = train_total / train_count if train_count else prior
            for i, cat in enumerate(categories):
                if fold_ids[i] == fold:
                    encoded[i] = (sums[cat] + smoothing * fold_prior) / (counts[cat] + smoothing) if counts[cat] + smoothing else fold_prior
        return WorkflowReport({"encoded": encoded, "folds": fold_ids, "prior": prior}, name="target_encoding")

    def feature_dependencies(self, recipe):
        """Describe source columns behind each transformed model input."""
        transformed = []
        for spec in recipe.get("columns", []):
            outputs = [spec["name"]] if spec["kind"] == "numeric" else [f"{spec['name']}={v}" for v in spec["levels"]]
            transformed.extend({"feature": out, "sources": [spec["name"]], "operation": spec["kind"]} for out in outputs)
        return WorkflowReport({"features": transformed}, name="feature_dependencies")

    def evaluate_slices(self, prediction, target, *, by, task="classification"):
        """Report accuracy or regression MAE by slice with sample counts."""
        if task not in {"classification", "regression"}:
            raise ValueError("task must be classification or regression")
        pred, truth = scalar_values(self._frame, prediction), scalar_values(self._frame, target)
        groups = key_rows(self._frame, by, allow_null=True)
        buckets = defaultdict(list)
        for key, p, y in zip(groups, pred, truth):
            if p is not None and y is not None:
                buckets[key].append((p, y))
        values = []
        for key, pairs in buckets.items():
            score = sum(float(p == y) for p, y in pairs) / len(pairs) if task == "classification" else float(np.mean([abs(float(p)-float(y)) for p,y in pairs]))
            values.append({"slice": key, "count": len(pairs), "metric": "accuracy" if task == "classification" else "mae", "value": score})
        return WorkflowReport({"task": task, "slices": values}, name="slice_evaluation")

    def compare_ml_datasets(self, other, *, label, split=None, features=()):
        """Compare schema, label balance, entity overlap, and feature coverage."""
        other = check_frame(other)
        labels_a, labels_b = scalar_values(self._frame, label), scalar_values(other, label)
        def distribution(values):
            result = defaultdict(int)
            for v in values:
                result[str(v)] += 1
            return dict(result)
        report = {"schema_equal": [(n, str(self._frame[n].dtype)) for n in self._frame.columns] == [(n, str(other[n].dtype)) for n in other.columns],
                  "left_rows": len(self._frame), "right_rows": len(other),
                  "left_label_distribution": distribution(labels_a), "right_label_distribution": distribution(labels_b),
                  "feature_coverage": {n: {"left": n in self._frame.columns, "right": n in other.columns} for n in features}}
        if split:
            a, b = set(key_rows(self._frame, split, allow_null=False)), set(key_rows(other, split, allow_null=False))
            report["split_overlap"] = len(a & b)
        return WorkflowReport(report, name="ml_dataset_comparison")

    def batch_inference(self, model, *, features, batch_size=4096, row_id=None):
        """Yield model predictions in bounded batches, preserving optional row IDs."""
        positive_int(batch_size, "batch_size")
        names = columns(self._frame, features)
        if not callable(model):
            raise TypeError("model must be callable on a NumPy feature batch")
        ids = scalar_values(self._frame, row_id) if row_id else list(range(len(self._frame)))
        def batches():
            for start in range(0, len(self._frame), batch_size):
                end = min(start + batch_size, len(self._frame))
                matrix = np.column_stack([numeric(self._frame.iloc[list(range(start, end))], n)[0] for n in names])
                yield {"row_ids": ids[start:end], "predictions": np.asarray(model(matrix))}
        return batches()

    def explain_splits(self, split_report, *, on=None, label=None):
        """Summarize the assignment, date boundaries, and optional class balance of splits."""
        if not isinstance(split_report, Mapping) or "splits" not in split_report:
            raise TypeError("split_report must be a rolling_time_splits result")
        times = scalar_values(self._frame, on) if on else None
        labels = scalar_values(self._frame, label) if label else None
        result = []
        for index, split in enumerate(split_report["splits"]):
            train, test = split["train_positions"], split["test_positions"]
            item = {"index": index, "train_rows": len(train), "test_rows": len(test),
                    "train_positions": train, "test_positions": test,
                    "overlap": len(set(train) & set(test))}
            if times is not None:
                item["train_time"] = [min(times[i] for i in train), max(times[i] for i in train)] if train else None
                item["test_time"] = [min(times[i] for i in test), max(times[i] for i in test)] if test else None
            if labels is not None:
                item["train_label_counts"] = dict((str(v), sum(labels[i] == v for i in train)) for v in set(labels[i] for i in train))
                item["test_label_counts"] = dict((str(v), sum(labels[i] == v for i in test)) for v in set(labels[i] for i in test))
            result.append(item)
        return WorkflowReport({"splits": result, "skipped": split_report.get("skipped", [])}, name="split_diagnostics")


class OpenKLFeatureTransformer:
    """Scikit-learn-compatible transformer backed by OpenKL fit/transform recipes.

    Importing this class does not import scikit-learn. Input may be an OpenKL
    frame or a pandas/NumPy object; output is a NumPy feature matrix.
    """
    def __init__(self, features=None, categorical=(), numeric_fill="mean"):
        self.features = features
        self.categorical = categorical
        self.numeric_fill = numeric_fill

    def get_params(self, deep=True):
        return {"features": self.features, "categorical": self.categorical,
                "numeric_fill": self.numeric_fill}

    def set_params(self, **params):
        for key, value in params.items():
            if key not in self.get_params():
                raise ValueError(f"Unknown parameter {key}")
            setattr(self, key, value)
        return self

    @staticmethod
    def _frame(X, names=None):
        from ...core.dataframe import DataFrame
        if isinstance(X, DataFrame):
            return X
        import pandas as pd
        if isinstance(X, pd.DataFrame):
            from ...storage.io import from_arrow
            return from_arrow(X)
        array = np.asarray(X)
        if array.ndim != 2:
            raise ValueError("X must be a two-dimensional table")
        cols = list(names or [f"x{i}" for i in range(array.shape[1])])
        if len(cols) != array.shape[1]:
            raise ValueError("Feature names do not match input width")
        return DataFrame({name: array[:, i] for i, name in enumerate(cols)})

    def fit(self, X, y=None):
        frame = self._frame(X, self.features)
        self.feature_names_in_ = list(frame.columns)
        self.recipe_ = frame.custom.fit_features(self.features or self.feature_names_in_,
                                                 categorical=self.categorical,
                                                 numeric_fill=self.numeric_fill)
        self.feature_names_out_ = frame.custom.feature_dependencies(self.recipe_)["features"]
        self.output_names_ = [entry["feature"] for entry in self.feature_names_out_]
        return self

    def transform(self, X):
        if not hasattr(self, "recipe_"):
            raise RuntimeError("Transformer is not fitted")
        frame = self._frame(X, self.feature_names_in_)
        return frame.custom.transform_features(self.recipe_)["matrix"]

    def get_feature_names_out(self, input_features=None):
        if not hasattr(self, "output_names_"):
            raise RuntimeError("Transformer is not fitted")
        return np.asarray(self.output_names_, dtype=object)
