import time
import numpy as np
import openkl as okl

def run_benchmarks():
    print("=" * 70)
    print("   OpenKL Phase 304: Relational Autograd & Subgradient Benchmark   ")
    print("=" * 70)

    n_rows = 500_000
    n_groups = 1_000
    iters = 25

    print(f"\n[Test 1] GroupBy-Sum Forward vs Backward Timing ({n_rows:,} rows, {n_groups:,} groups)...")
    cats = [f"group_{i % n_groups}" for i in range(n_rows)]
    vals = np.random.randn(n_rows).astype(np.float32)

    df = okl.DataFrame({
        "cat": cats,
        "val": okl.Series(vals, dtype=np.float32, requires_grad=True, name="val")
    })

    # Warmup
    grouped = df.groupby("cat")["val"].sum()
    loss = (grouped ** 2).sum()
    loss.backward()

    # Forward pass timing
    t0 = time.perf_counter()
    for _ in range(iters):
        df["val"].grad = None
        grouped = df.groupby("cat")["val"].sum()
        loss = (grouped ** 2).sum()
    t1 = time.perf_counter()
    fwd_time_ms = ((t1 - t0) / iters) * 1000.0

    # Backward pass timing
    t0 = time.perf_counter()
    for _ in range(iters):
        df["val"].grad = None
        loss.backward()
    t1 = time.perf_counter()
    bwd_time_ms = ((t1 - t0) / iters) * 1000.0

    ratio = bwd_time_ms / fwd_time_ms
    print(f"  -> Forward Pass:  {fwd_time_ms:.3f} ms")
    print(f"  -> Backward Pass: {bwd_time_ms:.3f} ms")
    print(f"  -> Backward Overhead Ratio: {ratio:.2f}x (Target: < 1.2x)")

    # 2. Relational Join Autograd
    print(f"\n[Test 2] Relational Inner Join Forward vs Backward Timing...")
    left_n = 200_000
    right_n = 200_000
    df_l = okl.DataFrame({
        "key": [f"k_{i % 50000}" for i in range(left_n)],
        "v_left": okl.Series(np.random.randn(left_n).astype(np.float32), requires_grad=True, name="v_left")
    })
    df_r = okl.DataFrame({
        "key": [f"k_{i % 50000}" for i in range(right_n)],
        "v_right": okl.Series(np.random.randn(right_n).astype(np.float32), requires_grad=True, name="v_right")
    })

    t0 = time.perf_counter()
    merged = df_l.merge(df_r, on="key")
    loss_join = (merged["v_left"] * merged["v_right"]).sum()
    t1 = time.perf_counter()
    join_fwd_ms = (t1 - t0) * 1000.0

    t0 = time.perf_counter()
    loss_join.backward()
    t1 = time.perf_counter()
    join_bwd_ms = (t1 - t0) * 1000.0

    join_ratio = join_bwd_ms / join_fwd_ms
    print(f"  -> Join Forward Pass:  {join_fwd_ms:.3f} ms ({len(merged):,} merged rows)")
    print(f"  -> Join Backward Pass: {join_bwd_ms:.3f} ms")
    print(f"  -> Join Backward Overhead Ratio: {join_ratio:.2f}x")

    print("\n" + "=" * 70)
    print("   BENCHMARK COMPLETED SUCCESSFULLY   ")
    print("=" * 70)

if __name__ == "__main__":
    run_benchmarks()
