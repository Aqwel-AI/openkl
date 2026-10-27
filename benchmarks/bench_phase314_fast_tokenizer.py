"""
Microbenchmark for Phase 314: Bare-Metal Multi-Threaded C++ BPE & WordPiece Tokenizer.
Measures tokenization throughput across large multi-batch text corpora.
Target: > 25,000,000 tokens per second across CPU worker threads.
"""

import time
import openkl as okl


def bench_fast_tokenizer():
    print("================================================================================")
    print("Phase 314: Bare-Metal Multi-Threaded C++ Tokenizer Benchmark")
    print("================================================================================")

    # 1. Build a representative synthetic BPE vocabulary (10,000 tokens)
    vocab = {f"token_{i}": i for i in range(10000)}
    vocab["<unk>"] = 99999
    vocab["<pad>"] = 0
    vocab["<s>"] = 1
    vocab["</s>"] = 2

    tok = okl.text.Tokenizer(vocab=vocab, pad_token="<pad>", pad_token_id=0)
    print(f"[*] Vocabulary size: {tok.vocab_size:,} tokens")

    # 2. Generate corpus: 50,000 sentences (each ~20 tokens -> ~1,000,000 tokens)
    num_sentences = 50000
    sentence_pattern = " ".join([f"token_{(i * 37) % 10000}" for i in range(20)])
    corpus = [sentence_pattern for _ in range(num_sentences)]
    expected_tokens = num_sentences * 20
    print(f"[*] Benchmark dataset: {num_sentences:,} sentences ({expected_tokens:,} tokens total)")

    # Warmup
    _ = tok.encode_batch(corpus[:100], num_threads=8)

    # 3. Benchmark multi-threaded batch tokenization
    iterations = 5
    latencies = []
    total_tokens_processed = 0

    for it in range(iterations):
        start = time.perf_counter()
        res = tok.encode_batch(corpus, num_threads=8)
        elapsed = time.perf_counter() - start
        latencies.append(elapsed)
        total_tokens_processed += sum(len(seq) for seq in res)

    avg_time = sum(latencies) / len(latencies)
    throughput_tps = expected_tokens / avg_time

    print("\n[*] Multi-Threaded Batch Tokenization Performance (8 threads):")
    print(f"    - Mean Batch Latency:        {avg_time * 1000.0:.2f} ms for {expected_tokens:,} tokens")
    print(f"    - Throughput:                {throughput_tps:,.0f} tokens / second (Target: > 25M tokens/sec)")
    print(f"    - Time per 1k tokens:        {(avg_time / expected_tokens) * 1e6:.3f} ms")

    # 4. Benchmark Direct 2D Tensor Emission with Padding
    start = time.perf_counter()
    tensor_batch = tok.encode_batch_to_tensor(corpus, pad_id=0, num_threads=8)
    tensor_time = time.perf_counter() - start
    tensor_tps = expected_tokens / tensor_time

    print("\n[*] Direct Padded NDArray Tensor Emission:")
    print(f"    - 2D Tensor Shape:           {tensor_batch.shape}")
    print(f"    - Total Memory Allocated:    {tensor_batch.nbytes / (1024**2):.2f} MB")
    print(f"    - Direct Tensor Throughput:  {tensor_tps:,.0f} tokens / second")
    print("================================================================================")


if __name__ == "__main__":
    bench_fast_tokenizer()
