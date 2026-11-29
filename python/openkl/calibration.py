"""Opt-in placement calibration. Cached rates are invalidated by binary/driver changes."""
from __future__ import annotations

import hashlib
import json
import math
import platform
from pathlib import Path
import statistics
import tempfile
import time

SCHEMA = 1


def _identity(device):
    from . import _openkl
    binary = Path(_openkl.__file__)
    digest = hashlib.sha256()
    with binary.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return {
        "schema": SCHEMA,
        "device": device,
        "hardware_runtime": _openkl.gpu_runtime_identity(device),
        "os": platform.platform(),
        "python": platform.python_version(),
        "binary_sha256": digest.hexdigest(),
        "reduction_threads": _openkl.get_reduction_threads(),
    }


def _measure(function, repeats):
    function()  # Warmup excludes compilation and first touch.
    samples = []
    for _ in range(repeats):
        start = time.perf_counter_ns()
        function()
        samples.append(time.perf_counter_ns() - start)
    return {"median_ns": statistics.median(samples), "min_ns": min(samples), "max_ns": max(samples)}


def _fit_bandwidth(points):
    """Fit total latency = fixed overhead + bytes / effective bandwidth."""
    x = [float(item["bytes"]) for item in points]
    y = [float(item["median_ns"]) for item in points]
    xm, ym = statistics.mean(x), statistics.mean(y)
    slope = sum((a - xm) * (b - ym) for a, b in zip(x, y)) / sum((a - xm) ** 2 for a in x)
    # Noisy or cache-dominated fits fall back to the largest measured workload.
    if slope <= 0 or not math.isfinite(slope):
        slope = y[-1] / x[-1]
    return max(0.01, 1 / slope), max(0.0, ym - slope * xm)


def _store_report(path, report):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                         prefix=path.name + ".", suffix=".tmp", delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(json.dumps(report, indent=2) + "\n")
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def calibrate_devices(device=None, *, cache_path=None, force=False, repeats=5):
    """Measure Float32 add/GEMM costs and install a model for one available GPU.

    Rates describe end-to-end OpenKL workloads, including allocation and host
    invocation. They are effective rates, not hardware peak specifications.
    Nothing is persisted unless ``cache_path`` is supplied. Explicit placement
    is used during measurement, and the caller's device context is restored.
    """
    import numpy as np
    import openkl as okl
    from . import _openkl

    if not isinstance(repeats, int) or repeats < 3:
        raise ValueError("repeats must be an integer of at least 3")
    available = [name for name, present in (
        ("metal", okl.is_metal_available()), ("cuda", okl.is_cuda_available()), ("hip", okl.is_hip_available())
    ) if present]
    device = device or (available[0] if available else None)
    if device not in available:
        raise RuntimeError("Calibration requires an available Metal, CUDA, or HIP device")
    identity = _identity(device)
    path = Path(cache_path) if cache_path is not None else None
    if path is not None and path.exists() and not force:
        try:
            cached = json.loads(path.read_text())
            if cached.get("identity") == identity:
                _openkl.set_dispatch_cost_model(device, cached["rates"])
                return {**cached, "cache_hit": True}
        except (ValueError, KeyError, TypeError, AttributeError):
            pass  # Invalid cache contents never become placement policy.

    measurements = {"cpu_add": [], "gpu_add": []}
    for target, key in (("cpu", "cpu_add"), (device, "gpu_add")):
        with okl.device(target):
            for elements in (65536, 262144, 1048576):
                values = np.ones(elements, dtype=np.float32)
                left = okl.array(values, dtype="float32", device=target)
                right = okl.array(values, dtype="float32", device=target)
                sample = _measure(lambda: (left + right).to_numpy(), repeats)
                measurements[key].append({"elements": elements, "bytes": elements * 12, **sample})
    cpu_bw, _ = _fit_bandwidth(measurements["cpu_add"])
    gpu_bw, launch_ns = _fit_bandwidth(measurements["gpu_add"])
    elements = 1048576
    source = okl.array(np.ones(elements, dtype=np.float32), dtype="float32", device="cpu")
    with okl.device(device):
        def staged():
            left, right = source.to_device(device), source.to_device(device)
            return (left + right).to_numpy()
        measurements["staged_add"] = _measure(staged, repeats)
    extra_ns = measurements["staged_add"]["median_ns"] - measurements["gpu_add"][-1]["median_ns"]
    transfer_bw = elements * 8 / extra_ns if extra_ns > 0 else cpu_bw
    compute = {}
    matrix = np.ones((192, 192), dtype=np.float32)
    for target in ("cpu", device):
        with okl.device(target):
            left = okl.array(matrix, dtype="float32", device=target)
            right = okl.array(matrix, dtype="float32", device=target)
            sample = _measure(lambda: (left @ right).to_numpy(), repeats)
            compute[target] = sample
    measurements["matmul"] = compute
    rates = {
        "cpu_gflops": 2 * 192 ** 3 / compute["cpu"]["median_ns"],
        "gpu_gflops": 2 * 192 ** 3 / compute[device]["median_ns"],
        "cpu_bandwidth_gbps": cpu_bw,
        "gpu_bandwidth_gbps": gpu_bw,
        "transfer_bandwidth_gbps": max(0.01, transfer_bw),
        "launch_ns": launch_ns,
    }
    _openkl.set_dispatch_cost_model(device, rates)
    report = {"identity": identity, "rates": rates, "measurements": measurements, "cache_hit": False,
              "method": "warm median; effective Float32 add and 192x192 GEMM costs; staged transfer includes allocation"}
    if path is not None:
        # Each writer owns its temporary file; replace publishes one complete
        # report atomically even when several callers share a cache path.
        _store_report(path, report)
    return report
