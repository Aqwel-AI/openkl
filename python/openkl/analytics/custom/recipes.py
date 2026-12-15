"""Versioned, declarative recipes pinned to content-addressed local inputs."""

from hashlib import sha256
import os
from operator import eq, ge, gt, le, lt, ne
from pathlib import Path
import re
from tempfile import TemporaryDirectory

import numpy as np

from ._utils import gather
from .reports import WorkflowReport, dumps, loads


_COMPARISONS = {"eq": eq, "ne": ne, "lt": lt, "le": le, "gt": gt, "ge": ge}
_STEP_FIELDS = {
    "select": ({"columns"}, set()),
    "filter": ({"column", "comparison", "value"}, set()),
    "join": ({"right", "on"}, {"how", "validate", "max_rows"}),
    "groupby": ({"by", "aggregations"}, set()),
    "sample": ({"keys", "fraction", "seed"}, set()),
    "validate": ({"contract"}, {"allow_extra"}),
    "clean": ({"steps"}, set()),
}


def _file_snapshot(path):
    digest = sha256()
    size = 0
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            size += len(chunk)
            digest.update(chunk)
    return {"bytes": size, "sha256": digest.hexdigest()}


def _check_path(path):
    path = Path(path)
    if path.is_absolute() or ".." in path.parts or not path.parts:
        raise ValueError("Use paths relative to the dataset root")
    return path


def _source_path(root, path):
    full = (root / _check_path(path)).resolve()
    if not full.is_relative_to(root):
        raise ValueError(f"Input resolves outside the dataset root: {path}")
    return full


class DatasetManifest:
    """Names and fingerprints for local CSV or Parquet files relative to a root."""

    def __init__(self, entries):
        if not isinstance(entries, dict) or not entries:
            raise ValueError("A manifest requires at least one named input")
        for name, entry in entries.items():
            if not isinstance(name, str) or not name:
                raise TypeError("Manifest input names must be nonempty strings")
            valid = (isinstance(entry, dict) and set(entry) == {"path", "bytes", "sha256"}
                     and isinstance(entry["path"], str) and type(entry["bytes"]) is int
                     and entry["bytes"] >= 0 and isinstance(entry["sha256"], str)
                     and re.fullmatch(r"[a-f0-9]{64}", entry["sha256"]))
            if not valid:
                raise ValueError(f"Invalid fingerprint for input {name!r}")
            if _check_path(entry["path"]).suffix.lower() not in {".csv", ".parquet"}:
                raise ValueError("Manifest inputs must be CSV or Parquet files")
        self._entries = loads(dumps(entries))

    @classmethod
    def capture(cls, root, inputs):
        """Fingerprint the paths in a mapping of input name to relative file path."""
        root = Path(root).resolve()
        return cls({name: {"path": _check_path(path).as_posix(),
                           **_file_snapshot(_source_path(root, path))}
                    for name, path in inputs.items()})

    def save(self, path):
        Path(path).write_text(dumps({"version": 1, "inputs": self._entries}) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path):
        payload = loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(payload, dict) or set(payload) != {"version", "inputs"} or payload["version"] != 1:
            raise ValueError("Unsupported dataset manifest")
        return cls(payload["inputs"])

    def verify(self, root):
        """Return a report listing missing and changed files."""
        root = Path(root).resolve()
        failures = []
        for name, entry in self._entries.items():
            try:
                actual = _file_snapshot(_source_path(root, entry["path"]))
            except FileNotFoundError:
                failures.append({"input": name, "reason": "missing"})
                continue
            if actual["sha256"] != entry["sha256"] or actual["bytes"] != entry["bytes"]:
                failures.append({"input": name, "reason": "changed"})
        return WorkflowReport({"passed": not failures, "failures": failures,
                               "files": len(self._entries)}, name="dataset_manifest")


class DatasetRecipe:
    """Replay CPU operations on a saved manifest without loading arbitrary code."""

    def __init__(self, manifest, *, source, steps):
        if not isinstance(manifest, DatasetManifest) or source not in manifest._entries:
            raise ValueError("Choose a source from the dataset manifest")
        steps = list(steps)
        for step in steps:
            if not isinstance(step, dict) or step.get("operation") not in _STEP_FIELDS:
                raise ValueError("Unknown dataset recipe operation")
            required, optional = _STEP_FIELDS[step["operation"]]
            fields = step.keys() - {"operation"}
            if not required <= fields <= required | optional:
                raise ValueError(f"Invalid options for {step['operation']}")
            if step["operation"] == "filter" and step["comparison"] not in _COMPARISONS:
                raise ValueError("Unsupported filter comparison")
            if step["operation"] == "join" and step["right"] not in manifest._entries:
                raise ValueError("Join source is not in the dataset manifest")
        self._manifest, self._source, self._steps = manifest, source, loads(dumps(steps))

    def save(self, path):
        payload = {"version": 1, "inputs": self._manifest._entries,
                   "source": self._source, "steps": self._steps}
        Path(path).write_text(dumps(payload) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path):
        payload = loads(Path(path).read_text(encoding="utf-8"))
        fields = {"version", "inputs", "source", "steps"}
        if not isinstance(payload, dict) or set(payload) != fields or payload["version"] != 1:
            raise ValueError("Unsupported dataset recipe")
        return cls(DatasetManifest(payload["inputs"]), source=payload["source"], steps=payload["steps"])

    def run(self, root):
        """Load verified inputs and return a frame, output schema and lineage."""
        from ... import __version__
        from ...device_context import device
        from ...storage.io import read_csv, read_parquet

        root = Path(root).resolve()
        manifest = self._manifest.verify(root)
        if not manifest["passed"]:
            raise ValueError(f"Dataset inputs do not match recipe: {manifest['failures']}")

        def read(name):
            path = _source_path(root, self._manifest._entries[name]["path"])
            reader = read_csv if path.suffix.lower() == ".csv" else read_parquet
            return reader(path, device="cpu")

        audit = []
        used_inputs = {self._source: self._manifest._entries[self._source]}
        with device("cpu"):
            frame = read(self._source)
            for step in self._steps:
                op = step["operation"]
                args = {key: value for key, value in step.items() if key != "operation"}
                if op == "select":
                    frame = frame[args["columns"]]
                elif op == "filter":
                    column = frame[args["column"]]
                    mask = _COMPARISONS[args["comparison"]](column, args["value"])
                    keep = np.array(mask.to_numpy(), dtype=bool, copy=True)
                    keep &= ~np.asarray(column.is_null().to_numpy(), dtype=bool)
                    frame = gather(frame, np.flatnonzero(keep))
                elif op == "join":
                    right_name = args.pop("right")
                    used_inputs[right_name] = self._manifest._entries[right_name]
                    right = read(right_name)
                    frame = frame.custom.checked_merge(right, **args)["data"]
                elif op == "groupby":
                    frame = frame.groupby(args["by"]).agg(args["aggregations"])
                elif op == "sample":
                    frame = frame.custom.sample_by_hash(**args)["data"]
                elif op == "validate":
                    checked = frame.custom.validate_contract(**args)
                    if not checked["passed"]:
                        raise ValueError(f"Recipe contract failed with {len(checked['failures'])} violations")
                elif op == "clean":
                    frame = frame.custom.pipeline(args["steps"]).fit_transform(frame)["data"]
                audit.append({"operation": op, "rows": len(frame)})

        if not self._manifest.verify(root)["passed"]:
            raise ValueError("A dataset input changed while replaying the recipe")
        return WorkflowReport({"data": frame, "rows": len(frame),
                               "schema": {name: str(dtype) for name, dtype in frame.dtypes.items()},
                               "openkl_version": __version__, "steps": audit,
                               "lineage": loads(dumps({"inputs": used_inputs, "source": self._source,
                                                       "transformations": self._steps}))},
                              name="dataset_recipe")

    def run_to_file(self, root, output):
        """Replay the recipe and publish a new CSV or Parquet file with lineage."""
        output = Path(output)
        suffix = output.suffix.lower()
        if suffix not in {".csv", ".parquet"}:
            raise ValueError("Output must be CSV or Parquet")
        result = self.run(root)
        with TemporaryDirectory(dir=output.parent, prefix=".openkl-") as directory:
            staged = Path(directory) / output.name
            frame = result["data"]
            writer = frame.to_csv if suffix == ".csv" else frame.to_parquet
            writer(str(staged))
            fingerprint = _file_snapshot(staged)
            os.link(staged, output)
        return WorkflowReport({key: result[key] for key in result if key != "data"} |
                              {"output": {"path": str(output), **fingerprint}}, name="dataset_recipe_output")
