"""
Microbenchmark for Phase 312: Zero-Copy Paged Key-Value Cache with Native Radix Tree De-duplication.
Measures prefix lookup latency (< 400 ns target), memory deduplication savings,
and prefill compute elimination ratio across conversational LLM workloads.
"""

import time
import openkl as okl


def bench_paged_radix_kv_cache():
    print("================================================================================")
    print("Phase 312: Zero-Copy Paged Radix KV-Cache Microbenchmark")
    print("================================================================================")

    # 1. Cache Configuration
    config = okl.llm.RadixCacheConfig()
    config.num_blocks = 2048
    config.block_size = 16
    config.num_heads = 8
    config.head_dim = 64
    
    cache = okl.llm.PagedRadixKVCache(config)
    print(f"[*] Total Blocks: {cache.total_blocks}, Free Blocks: {cache.free_blocks}")

    # Common system prompt: 256 tokens (16 blocks)
    system_prompt = list(range(100, 356))
    iterations = 5000

    # Register system prompt initially
    req_sys = cache.register_prompt(system_prompt)

    # 2. Benchmark Prefix Lookup Latency (match_prefix)
    queries = [system_prompt + [1000 + i, 2000 + i] for i in range(iterations)]

    # Warmup
    for i in range(20):
        _ = cache.match_prefix(queries[i])

    start = time.perf_counter()
    for query in queries:
        res = cache.match_prefix(query)
    lookup_time = time.perf_counter() - start
    avg_lookup_ns = (lookup_time / iterations) * 1e9

    print(f"[*] Prefix Lookup Performance:")
    print(f"    - Iterations:             {iterations}")
    print(f"    - Mean Lookup Latency:    {avg_lookup_ns:.2f} ns per request (Target: < 400 ns)")
    print(f"    - Lookups / Sec:          {iterations / lookup_time:,.0f} req/s")

    # 3. Conversational Multi-Turn Benchmark (De-duplication & Prefill Savings)
    print("\n[*] Simulating Multi-Turn Chat Workload (100 concurrent sessions):")
    conv_cfg = okl.llm.RadixCacheConfig()
    conv_cfg.num_blocks = 2048
    conv_cfg.block_size = 16
    conv_cfg.num_heads = 8
    conv_cfg.head_dim = 64
    conv_cache = okl.llm.PagedRadixKVCache(conv_cfg)

    # 100 concurrent conversations sharing the system prompt
    _ = conv_cache.register_prompt(system_prompt)

    total_tokens_requested = 0
    num_sessions = 100
    active_reqs = []

    for s in range(num_sessions):
        user_prompt = system_prompt + [s * 10 + j for j in range(32)] # 256 sys + 32 user tokens
        total_tokens_requested += len(user_prompt)
        rid = conv_cache.register_prompt(user_prompt)
        active_reqs.append(rid)

    stats = conv_cache.get_stats()
    print(f"    - Total Prompt Tokens:    {total_tokens_requested:,} tokens")
    print(f"    - Prefix Hit Tokens:      {stats['total_tokens_saved']:,} tokens saved from prefill")
    print(f"    - Prefill Savings Ratio:  {(stats['total_tokens_saved'] / total_tokens_requested) * 100:.2f}%")
    print(f"    - Memory Saved Ratio:     {stats['memory_saved_ratio'] * 100:.2f}%")
    print(f"    - Allocated Blocks:       {stats['allocated_blocks']}")
    print(f"    - Free Blocks:            {stats['free_blocks']}")

    # Clean up
    for rid in active_reqs:
        conv_cache.free_request(rid)
    print("================================================================================")


if __name__ == "__main__":
    bench_paged_radix_kv_cache()
