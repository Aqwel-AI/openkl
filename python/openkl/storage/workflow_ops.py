"""Small filesystem primitives for repeatable data workflows."""

from hashlib import sha256
import csv
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

class ResumableBatchJob:
    """A JSON checkpoint keyed by batch IDs and caller-provided signatures."""
    def __init__(self, checkpoint):
        self.path = Path(checkpoint)
        if self.path.exists():
            payload = json.loads(self.path.read_text(encoding="utf-8"))
            if payload.get("format") != "openkl.batch_checkpoint" or payload.get("version") != 1:
                raise ValueError("Unsupported batch checkpoint")
            self.completed = payload["completed"]
        else:
            self.completed = {}

    def is_complete(self, batch_id, signature):
        return self.completed.get(str(batch_id)) == str(signature)

    def mark_complete(self, batch_id, signature):
        self.completed[str(batch_id)] = str(signature)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temp = self.path.with_name(self.path.name + ".tmp")
        temp.write_text(json.dumps({"format": "openkl.batch_checkpoint", "version": 1,
                                    "completed": self.completed}, sort_keys=True), encoding="utf-8")
        os.replace(temp, self.path)

    def pending(self, batches):
        """Filter ``(batch_id, signature, payload)`` tuples against checkpoint state."""
        return [item for item in batches if not self.is_complete(item[0], item[1])]


def publish_atomic_directory(output_dir, producer, *, validate=None):
    """Build a directory in staging, validate it, then atomically publish it."""
    output = Path(output_dir)
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(output)
    with TemporaryDirectory(prefix=f".{output.name}.staging-", dir=output.parent) as staging:
        staging_path = Path(staging)
        producer(staging_path)
        if validate is not None:
            result = validate(staging_path)
            if result is False or isinstance(result, dict) and not result.get("passed", True):
                raise ValueError("Output validation failed; publication cancelled")
        os.replace(staging_path, output)
    return output


def process_batches(batches, function, *, cancel=None, progress=None, checkpoint=None):
    """Process batches with cooperative cancellation, progress callbacks and resume.

    Each input is ``(batch_id, signature, payload)``; each yielded result is
    ``(batch_id, transformed_payload)``. The checkpoint advances only after
    the transformation succeeds.
    """
    for done, (batch_id, signature, payload) in enumerate(batches, start=1):
        if checkpoint is not None and checkpoint.is_complete(batch_id, signature):
            continue
        if cancel is not None and (cancel() if callable(cancel) else cancel.is_set()):
            return
        result = function(payload)
        if checkpoint is not None:
            checkpoint.mark_complete(batch_id, signature)
        if progress is not None:
            progress({"completed": done, "batch_id": batch_id})
        yield batch_id, result


def domain_rule_pack(kind, *, columns=None):
    """Return editable starter contract templates for common data domains."""
    columns = columns or {}
    templates = {
        "orders": {"order_id": {"required": True}, "order_total": {"min": 0},
                   "quantity": {"min": 0}, "order_time": {"required": True}},
        "events": {"event_id": {"required": True}, "entity_id": {"required": True},
                   "event_time": {"required": True}, "event_name": {"required": True}},
        "surveys": {"response_id": {"required": True}, "respondent_id": {"required": True},
                    "score": {"min": 0, "max": 10}},
        "time_series": {"timestamp": {"required": True}, "value": {"required": True}},
    }
    if kind not in templates:
        raise ValueError(f"Unknown rule pack {kind!r}; choose from {sorted(templates)}")
    return {columns.get(name, name): dict(spec) for name, spec in templates[kind].items()}


class DatasetArtifactManifest:
    """Manifest with content fingerprints plus publication metadata."""
    def __init__(self, artifacts):
        if not isinstance(artifacts, list):
            raise TypeError("artifacts must be a list")
        self.artifacts = artifacts

    @classmethod
    def capture(cls, paths, *, version=None, recipe=None):
        entries = []
        for path in map(Path, paths):
            digest = sha256()
            size = 0
            with path.open("rb") as stream:
                for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(chunk); size += len(chunk)
            entry = {"path": str(path), "bytes": size, "sha256": digest.hexdigest(),
                     "version": version, "recipe": recipe}
            if path.suffix.lower() == ".parquet":
                import pyarrow.parquet as pq
                metadata = pq.read_metadata(path)
                entry.update(rows=metadata.num_rows, schema=str(metadata.schema))
            elif path.suffix.lower() == ".csv":
                with path.open("r", encoding="utf-8-sig", newline="") as stream:
                    reader = csv.reader(stream)
                    header = next(reader, [])
                    entry.update(rows=sum(1 for _ in reader),
                                 schema=[{"name": name, "type": "inferred at read time"} for name in header])
            entries.append(entry)
        return cls(entries)

    def save(self, path):
        Path(path).write_text(json.dumps({"format": "openkl.dataset_manifest", "version": 1,
                                         "artifacts": self.artifacts}, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path):
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if payload.get("format") != "openkl.dataset_manifest" or payload.get("version") != 1:
            raise ValueError("Unsupported dataset artifact manifest")
        return cls(payload["artifacts"])

    def verify(self):
        failures = []
        for artifact in self.artifacts:
            path = Path(artifact["path"])
            digest = sha256()
            try:
                with path.open("rb") as stream:
                    for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                        digest.update(chunk)
            except FileNotFoundError:
                failures.append({"path": str(path), "reason": "missing"})
                continue
            if digest.hexdigest() != artifact["sha256"] or path.stat().st_size != artifact["bytes"]:
                failures.append({"path": str(path), "reason": "changed"})
        return {"passed": not failures, "failures": failures, "artifacts": len(self.artifacts)}


class DatasetHealthHistory:
    """Append-only JSONL history for health reports without storing source rows."""
    def __init__(self, path):
        self.path = Path(path)

    def append(self, dataset, report, *, recorded_at=None):
        if not isinstance(dataset, str) or not dataset:
            raise ValueError("dataset must be non-empty")
        summary = report.summary() if hasattr(report, "summary") else dict(report)
        record = {"dataset": dataset, "recorded_at": recorded_at, "summary": summary}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, default=str, sort_keys=True) + "\n")
        return record

    def read(self, dataset=None):
        if not self.path.exists():
            return []
        records = [json.loads(line) for line in self.path.read_text(encoding="utf-8").splitlines() if line]
        return [record for record in records if dataset is None or record["dataset"] == dataset]
