"""
OpenKL LLM Acceleration Engine (openkl.llm).
Phase 312: Zero-Copy Paged Key-Value Cache with Native Prefix Tree De-duplication.
"""

from typing import List, Optional, Tuple, Any
import numpy as np

try:
    from . import _openkl
except (ImportError, ValueError):
    try:
        from .. import _openkl
    except ImportError:
        import _openkl

from .ndarray import NDArray
from . import array as ka

RadixCacheConfig = getattr(_openkl, "RadixCacheConfig", None)
_NativePagedRadixKVCache = getattr(_openkl, "PagedRadixKVCache", None)
PrefixMatchResult = getattr(_openkl, "PrefixMatchResult", None)


class PagedRadixKVCache:
    """
    Zero-Copy Paged Key-Value Cache with Native C++ Radix Tree Prefix De-duplication.
    """

    def __init__(self, config: Optional[Any] = None):
        if config is None:
            config = RadixCacheConfig()
        self._cache = _NativePagedRadixKVCache(config)

    def register_prompt(self, prompt_tokens: List[int]) -> int:
        return self._cache.register_prompt(list(prompt_tokens))

    def match_prefix(self, tokens: List[int]):
        return self._cache.match_prefix(list(tokens))

    def append_token(self, request_id: int, token: int, k_token: Any, v_token: Any):
        if not isinstance(k_token, NDArray):
            k_token = ka(k_token)
        if not isinstance(v_token, NDArray):
            v_token = ka(v_token)
        h_k = getattr(k_token, "_handle", k_token)
        h_v = getattr(v_token, "_handle", v_token)
        return self._cache.append_token(int(request_id), int(token), h_k, h_v)

    def append_kv_block(self, request_id: int, tokens: List[int], k_block: Any, v_block: Any):
        if not isinstance(k_block, NDArray):
            k_block = ka(k_block)
        if not isinstance(v_block, NDArray):
            v_block = ka(v_block)
        h_k = getattr(k_block, "_handle", k_block)
        h_v = getattr(v_block, "_handle", v_block)
        return self._cache.append_kv_block(int(request_id), list(tokens), h_k, h_v)

    def free_request(self, request_id: int):
        return self._cache.free_request(int(request_id))

    def get_block_table(self, request_id: int) -> List[int]:
        return list(self._cache.get_block_table(int(request_id)))

    def get_seq_length(self, request_id: int) -> int:
        return self._cache.get_seq_length(int(request_id))

    @property
    def total_blocks(self) -> int:
        return self._cache.total_blocks

    @property
    def free_blocks(self) -> int:
        return self._cache.free_blocks

    @property
    def block_size(self) -> int:
        return self._cache.block_size

    @property
    def num_heads(self) -> int:
        return self._cache.num_heads

    @property
    def head_dim(self) -> int:
        return self._cache.head_dim

    def get_stats(self) -> dict:
        return self._cache.get_stats()

    def reset_stats(self):
        return self._cache.reset_stats()


PagedKVCache = PagedRadixKVCache
