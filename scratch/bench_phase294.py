import time
import openkl as okl
from openkl import array as ka

def main():
    print("=" * 100)
    print("OpenKL Phase 294: Hardware Telemetry, Execution Tracer & Auto-Placement Micro-Profiler")
    print("=" * 100)

    # 1. Traced Profiling Session with Real Operations
    with okl.profile() as p:
        # Micro vector ops
        a_micro = ka.ones((16, 16), dtype="float32", device="cpu")
        b_micro = ka.ones((16, 16), dtype="float32", device="cpu")
        t0 = time.perf_counter_ns()
        c_micro = a_micro + b_micro
        dt_ns = time.perf_counter_ns() - t0
        okl.profiler.record_profile_event(
            "add_micro", [16, 16], "float32", "cpu", dt_ns, 256, 256 * 4 * 3
        )

        # Medium reduction
        a_med = ka.ones((1024, 1024), dtype="float32", device="cpu")
        t0 = time.perf_counter_ns()
        s = a_med.sum()
        dt_ns = time.perf_counter_ns() - t0
        okl.profiler.record_profile_event(
            "sum_reduction", [1024, 1024], "float32", "cpu", dt_ns, 1024 * 1024, 1024 * 1024 * 4
        )

        # Large Compute-Bound GEMM
        a_gemm = ka.ones((1024, 1024), dtype="float32", device="metal")
        b_gemm = ka.ones((1024, 1024), dtype="float32", device="metal")
        t0 = time.perf_counter_ns()
        c_gemm = a_gemm @ b_gemm
        dt_ns = time.perf_counter_ns() - t0
        okl.profiler.record_profile_event(
            "gemm_1024", [1024, 1024], "float32", "metal", dt_ns,
            2 * 1024 * 1024 * 1024, 3 * 1024 * 1024 * 4
        )

    # Print Summary Table
    print("\n" + p.summary())

    # Print Roofline Model
    print(p.roofline())

    # 2. Benchmark Autotune Mechanism
    print("\n[Autotune Routing Benchmark]")
    
    @okl.autotune(warmup=2, reps=5)
    def gemm_pipeline(x, y):
        return x @ y

    a_tune = ka.ones((512, 512), dtype="float32")
    b_tune = ka.ones((512, 512), dtype="float32")
    _ = gemm_pipeline(a_tune, b_tune)
    print(f"  - 512x512 GEMM Autotune: Selected '{gemm_pipeline.best_device}'")
    for d, t in gemm_pipeline.timings.items():
        print(f"      * {d.upper()}: {t*1000:.3f} ms")

    @okl.autotune(warmup=2, reps=5)
    def micro_pipeline(x, y):
        return x + y

    a_tiny = ka.ones((16, 16), dtype="float32")
    b_tiny = ka.ones((16, 16), dtype="float32")
    _ = micro_pipeline(a_tiny, b_tiny)
    print(f"  - 16x16 Micro-Vector Autotune: Selected '{micro_pipeline.best_device}'")
    for d, t in micro_pipeline.timings.items():
        print(f"      * {d.upper()}: {t*1e6:.2f} µs")

    print("\n" + "=" * 100)
    print("Conclusion: Nanosecond hardware telemetry and automated Roofline model advisories active.")
    print("=" * 100)

if __name__ == "__main__":
    main()
