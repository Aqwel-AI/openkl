"""Track V Synthesis Benchmark: High-Throughput Serving & Deployment Pipeline.
Measures p50, p90, p99, and p99.9 server latencies across 100,000 requests.
"""

import time
import numpy as np
import openkl as okl
from openkl.serve import MicroServer, HttpRequest
from openkl.polyhedral import SymbolicGraph, SymbolicFusionEngine
from openkl.snapshot import CoWCheckpoint


def run_benchmark():
    # 1. Polyhedral symbolic computation graph
    graph = SymbolicGraph()
    x = graph.placeholder("x", shape=("Batch", 8))
    w = np.ones((4, 8), dtype=np.float32) * 0.1
    b = np.ones(4, dtype=np.float32) * 0.05
    y = x.linear(w, b).gelu()

    poly_engine = SymbolicFusionEngine()
    kernel = poly_engine.compile(y)

    # 2. CoW Checkpoint verification
    chk = CoWCheckpoint({"weights": w, "bias": b})
    _ = chk.create_checkpoint("initial_weights")

    # 3. MicroServer inference engine
    def inference_handler(inputs):
        b_size = len(inputs) // 8
        in_arr = np.array(inputs, dtype=np.float32)
        return kernel.execute({"x": in_arr}, {"Batch": b_size})

    server = MicroServer(handler=inference_handler)

    req = HttpRequest()
    req.method = "POST"
    req.path = "/predict"
    req.content_type = "application/octet-stream"
    req.tensor_payload = [1.0] * 8

    # Warmup
    for _ in range(1000):
        _ = server.process_request(req)

    # 100,000 queries latency measurement
    iterations = 100000
    latencies_us = np.empty(iterations, dtype=np.float64)

    t_start = time.perf_counter()
    for i in range(iterations):
        t0 = time.perf_counter_ns()
        _ = server.process_request(req)
        t1 = time.perf_counter_ns()
        latencies_us[i] = (t1 - t0) / 1000.0
    t_end = time.perf_counter()

    total_time_sec = t_end - t_start
    throughput = iterations / total_time_sec

    # Percentiles
    latencies_us.sort()
    p50 = float(np.percentile(latencies_us, 50))
    p90 = float(np.percentile(latencies_us, 90))
    p99 = float(np.percentile(latencies_us, 99))
    p99_9 = float(np.percentile(latencies_us, 99.9))

    print("\n" + "=" * 65)
    print("      TRACK V SYNTHESIS BENCHMARK: High-Throughput Serving")
    print("=" * 65)
    print(f"Total Requests Processed:     {iterations:,}")
    print(f"Total Serving Time:           {total_time_sec * 1000.0:.2f} ms")
    print(f"Aggregate Throughput:         {throughput:,.1f} requests/second")
    print(f"Latency p50 (Median):         {p50:.3f} us")
    print(f"Latency p90:                  {p90:.3f} us")
    print(f"Latency p99:                  {p99:.3f} us (Target < 1,000 us = 1 ms)")
    print(f"Latency p99.9:                {p99_9:.3f} us")
    print(f"Symbolic Recompilations:      {poly_engine.total_recompilations} (Target = 0)")
    print("=" * 65)

    assert p99 < 1000.0, f"p99 latency {p99} us exceeded 1000 us (1 ms) limit"
    assert poly_engine.total_recompilations == 0, f"Recompilations detected: {poly_engine.total_recompilations}"
    print("[PASS] Track V High-Throughput Deployment Benchmark Verified!")


if __name__ == "__main__":
    run_benchmark()
