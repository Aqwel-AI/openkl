"""Phase 317 Microbenchmark: In-Engine Microsecond Asynchronous Serving Engine.
Verifies > 120,000 req/s in-process inference dispatch and < 15 us per-request overhead.
"""

import time
import openkl as okl
from openkl.serve import MicroServer, HttpRequest


def run_benchmark():
    def linear_model(inputs):
        return [x * 1.5 + 0.5 for x in inputs]

    server = MicroServer(handler=linear_model)

    req = HttpRequest()
    req.method = "POST"
    req.path = "/predict"
    req.content_type = "application/octet-stream"
    req.tensor_payload = [1.0, 2.0, 3.0, 4.0]

    # Warmup
    for _ in range(1000):
        _ = server.process_request(req)

    # Benchmark iterations
    iterations = 250000
    t0 = time.perf_counter()
    for _ in range(iterations):
        _ = server.process_request(req)
    t1 = time.perf_counter()

    elapsed_sec = t1 - t0
    req_per_sec = iterations / elapsed_sec
    latency_us = (elapsed_sec / iterations) * 1e6

    print("\n" + "=" * 60)
    print("  PHASE 317 BENCHMARK: In-Engine Microsecond Serving Engine")
    print("=" * 60)
    print(f"Total Requests Processed:  {iterations:,}")
    print(f"Total Elapsed Time:        {elapsed_sec * 1000.0:.2f} ms")
    print(f"Throughput:                {req_per_sec:,.1f} requests/second (Target > 120,000 req/s)")
    print(f"Per-Request Latency:       {latency_us:.3f} us (Target < 15.0 us)")
    print("=" * 60)

    assert req_per_sec >= 120000.0, f"Throughput {req_per_sec} < 120,000 req/s"
    assert latency_us <= 15.0, f"Latency {latency_us} us > 15.0 us"
    print("[PASS] Phase 317 Microbenchmark Successfully Verified!")


if __name__ == "__main__":
    run_benchmark()
