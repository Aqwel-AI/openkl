"""
Unit tests for Phase 312: Zero-Copy Paged Key-Value Cache with Native Prefix Tree De-duplication (Track U, TSK-312).
Validates prompt prefix matching, zero-copy physical block sharing across concurrent requests,
dynamic token appending across block boundaries, and LRU block eviction under memory pressure.
"""

import numpy as np
import pytest
import openkl as okl
from openkl.llm import PagedRadixKVCache, RadixCacheConfig


class TestPhase312PagedRadixKVCache:

    def test_paged_radix_cache_initialization_and_config(self):
        cfg = RadixCacheConfig()
        cfg.num_blocks = 128
        cfg.block_size = 16
        cfg.num_heads = 8
        cfg.head_dim = 64

        cache = PagedRadixKVCache(cfg)
        assert cache.total_blocks == 128
        assert cache.free_blocks == 128
        assert cache.block_size == 16
        assert cache.num_heads == 8
        assert cache.head_dim == 64

    def test_prompt_registration_and_prefix_matching(self):
        cfg = RadixCacheConfig()
        cfg.num_blocks = 64
        cfg.block_size = 16
        cache = PagedRadixKVCache(cfg)

        # Prompt 1: 16 tokens (exact 1 block)
        prompt1 = list(range(100, 116))
        req1 = cache.register_prompt(prompt1)
        assert req1 > 0
        bt1 = cache.get_block_table(req1)
        assert len(bt1) == 1
        initial_free = cache.free_blocks
        assert initial_free == 63  # 64 - 1

        # Match prefix without registering
        match = cache.match_prefix(prompt1)
        assert match.matched_tokens == 16
        assert match.physical_block_ids == bt1

        # Prompt 2: exact same 16 tokens prefix + 16 new tokens
        prompt2 = prompt1 + list(range(200, 216))
        req2 = cache.register_prompt(prompt2)
        bt2 = cache.get_block_table(req2)
        assert len(bt2) == 2
        # First block MUST be shared with req1!
        assert bt2[0] == bt1[0]
        # Only 1 additional block should have been allocated from free pool
        assert cache.free_blocks == initial_free - 1

        stats = cache.get_stats()
        assert stats["total_requests"] == 2
        assert stats["prefix_hits"] == 1
        assert stats["total_tokens_saved"] == 16

        cache.free_request(req1)
        cache.free_request(req2)

    def test_multi_turn_conversation_prefix_sharing(self):
        cfg = RadixCacheConfig()
        cfg.num_blocks = 128
        cfg.block_size = 16
        cache = PagedRadixKVCache(cfg)

        # 32 tokens of common system prompt (2 blocks of 16 tokens)
        system_prompt = [1] + [42] * 31

        # 3 independent user conversations starting with the same system prompt
        req_ids = []
        for u in range(3):
            user_tokens = system_prompt + [1000 + u] * 16
            r = cache.register_prompt(user_tokens)
            req_ids.append(r)

        # Check block tables
        tables = [cache.get_block_table(r) for r in req_ids]
        for tbl in tables:
            assert len(tbl) == 3  # 2 blocks for system prompt + 1 block for user message

        # The first 2 blocks (system prompt) must be 100% IDENTICAL across all 3 users
        assert tables[0][0] == tables[1][0] == tables[2][0]
        assert tables[0][1] == tables[1][1] == tables[2][1]

        # The 3rd block (unique user message) must be distinct
        assert len({tables[0][2], tables[1][2], tables[2][2]}) == 3

        # Memory savings: 3 requests x 3 blocks = 9 logical blocks.
        # But physically, only 2 (system) + 3 (users) = 5 physical blocks allocated!
        stats = cache.get_stats()
        assert stats["prefix_hits"] == 2
        assert stats["total_tokens_saved"] == 64  # 32 tokens saved for req2 and req3

        for r in req_ids:
            cache.free_request(r)

    def test_token_append_and_block_expansion(self):
        cfg = RadixCacheConfig()
        cfg.num_blocks = 32
        cfg.block_size = 8
        cfg.num_heads = 4
        cfg.head_dim = 16
        cache = PagedRadixKVCache(cfg)

        # Prompt with 7 tokens (fits in 1 block of size 8)
        prompt = list(range(1, 8))
        req = cache.register_prompt(prompt)
        assert len(cache.get_block_table(req)) == 1
        assert cache.get_seq_length(req) == 7

        k_dummy = okl.zeros([4, 16], dtype="float32")
        v_dummy = okl.zeros([4, 16], dtype="float32")

        # Append 8th token (fills block 1)
        cache.append_token(req, 8, k_dummy, v_dummy)
        assert len(cache.get_block_table(req)) == 1
        assert cache.get_seq_length(req) == 8

        # Append 9th token (crosses boundary, must allocate block 2)
        cache.append_token(req, 9, k_dummy, v_dummy)
        assert len(cache.get_block_table(req)) == 2
        assert cache.get_seq_length(req) == 9

        cache.free_request(req)

    def test_lru_prefix_eviction_under_memory_pressure(self):
        cfg = RadixCacheConfig()
        cfg.num_blocks = 4  # Very tight pool: exactly 4 blocks
        cfg.block_size = 16
        cache = PagedRadixKVCache(cfg)

        # Allocate 4 distinct requests of 16 tokens (consuming all 4 blocks)
        r1 = cache.register_prompt([10] * 16)
        r2 = cache.register_prompt([20] * 16)
        r3 = cache.register_prompt([30] * 16)
        r4 = cache.register_prompt([40] * 16)

        assert cache.free_blocks == 0

        # Free r1: its block is unreferenced by active requests, but kept in Radix cache
        cache.free_request(r1)

        # Register r5 (needs 1 block): should evict r1's unreferenced prefix block via LRU
        r5 = cache.register_prompt([50] * 16)
        assert r5 > 0

        stats = cache.get_stats()
        assert stats["evictions"] > 0

        cache.free_request(r2)
        cache.free_request(r3)
        cache.free_request(r4)
        cache.free_request(r5)
