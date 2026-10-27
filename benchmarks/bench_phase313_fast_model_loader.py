"""
Microbenchmark for Phase 313: Pure C++ Zero-Copy GGUF (v1-v3) & Safetensors Fast Direct Loader.
Measures model file opening latency, metadata parsing throughput,
and zero-copy tensor acquisition latency across large model checkpoints.
Target: < 50 ms load time; instant memory availability with zero allocation spikes.
"""

import os
import time
import tempfile
import numpy as np
import openkl as okl


def bench_fast_model_loader():
    print("================================================================================")
    print("Phase 313: Pure C++ Zero-Copy GGUF & Safetensors Fast Direct Loader Benchmark")
    print("================================================================================")

    with tempfile.TemporaryDirectory() as tmpdir:
        # Create a synthetic 12-layer transformer model checkpoint (~120 MB weights)
        num_layers = 12
        hidden_dim = 1024
        tensors = {}
        total_bytes = 0

        print(f"[*] Generating synthetic model weights ({num_layers} transformer layers, {hidden_dim} dim)...")
        for i in range(num_layers):
            w = np.random.randn(hidden_dim, hidden_dim).astype(np.float32)
            b = np.zeros(hidden_dim, dtype=np.float32)
            tensors[f"layers.{i}.attention.wq.weight"] = okl.array(w)
            tensors[f"layers.{i}.attention.wq.bias"] = okl.array(b)
            tensors[f"layers.{i}.feed_forward.w1.weight"] = okl.array(w)
            tensors[f"layers.{i}.feed_forward.w2.weight"] = okl.array(w)
            total_bytes += (w.nbytes * 3 + b.nbytes)

        print(f"[*] Total checkpoint weight size: {total_bytes / (1024**2):.2f} MB across {len(tensors)} tensors")

        # 1. Benchmark Safetensors
        st_path = os.path.join(tmpdir, "model.safetensors")
        native_tensors = {k: getattr(v, "_handle", v) for k, v in tensors.items()}
        okl._openkl.FastModelLoader.save_dummy_safetensors(st_path, native_tensors, {"format": "openkl_pt"})

        # Measure Safetensors opening & parsing latency
        iterations = 500
        start = time.perf_counter()
        for _ in range(iterations):
            loader = okl.load_safetensors_fast(st_path)
            loader.close()
        st_time = time.perf_counter() - start
        avg_st_ms = (st_time / iterations) * 1000.0

        loader_st = okl.load_safetensors_fast(st_path)
        # Measure tensor zero-copy access latency
        start = time.perf_counter()
        t_iters = 5000
        for _ in range(t_iters):
            _ = loader_st["layers.0.attention.wq.weight"]
        access_time = time.perf_counter() - start
        avg_access_ns = (access_time / t_iters) * 1e9

        print("\n[*] Safetensors Performance:")
        print(f"    - Model Open + Parse Latency: {avg_st_ms:.3f} ms (Target: < 50 ms)")
        print(f"    - Zero-Copy Tensor Get Latency: {avg_access_ns:.2f} ns per tensor")
        print(f"    - Effective Bandwidth:       {(total_bytes / (1024**3)) / (avg_st_ms / 1000.0):.2f} GB/s equivalent")

        # 2. Benchmark GGUF v3
        gguf_path = os.path.join(tmpdir, "model.gguf")
        okl._openkl.FastModelLoader.save_dummy_gguf(gguf_path, 3, native_tensors, {"general.architecture": "llama"})

        start = time.perf_counter()
        for _ in range(iterations):
            loader = okl.load_gguf(gguf_path)
            loader.close()
        gguf_time = time.perf_counter() - start
        avg_gguf_ms = (gguf_time / iterations) * 1000.0

        loader_gguf = okl.load_gguf(gguf_path)
        start = time.perf_counter()
        for _ in range(t_iters):
            _ = loader_gguf["layers.0.attention.wq.weight"]
        gguf_access_time = time.perf_counter() - start
        avg_gguf_access_ns = (gguf_access_time / t_iters) * 1e9

        print("\n[*] GGUF v3 Performance:")
        print(f"    - Model Open + Parse Latency: {avg_gguf_ms:.3f} ms (Target: < 50 ms)")
        print(f"    - Zero-Copy Tensor Get Latency: {avg_gguf_access_ns:.2f} ns per tensor")
        print(f"    - Effective Bandwidth:       {(total_bytes / (1024**3)) / (avg_gguf_ms / 1000.0):.2f} GB/s equivalent")
        print("================================================================================")


if __name__ == "__main__":
    bench_fast_model_loader()
