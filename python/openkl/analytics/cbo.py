"""
Adaptive Query Optimization & Cost-Based Optimizer (CBO) (Phase 30).

Provides:
- HyperLogLog cardinality sketches for sub-millisecond distinct count estimation.
- Count-Min Sketches for frequency estimation and heavy-hitter detection.
- Dynamic Bloom Filters for runtime join pushdown across distributed stages.
- Adaptive Query Optimizer for dynamic join strategy selection and relation reordering.
"""

import math
import struct
from typing import List, Dict, Any, Optional, Tuple, Union
import numpy as np

from ..core.dataframe import DataFrame
from ..core.series import Series


def _splitmix64(x: int) -> int:
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9 & 0xFFFFFFFFFFFFFFFF
    x = (x ^ (x >> 27)) * 0x94d049bb133111eb & 0xFFFFFFFFFFFFFFFF
    return x ^ (x >> 31)


def _hash_val(val: Any, seed: int = 0) -> int:
    h = 14695981039346656037 ^ seed
    b = str(val).encode('utf-8')
    for byte in b:
        h = ((h ^ byte) * 1099511628211) & 0xFFFFFFFFFFFFFFFF
    return _splitmix64(h)


class HyperLogLog:
    """HyperLogLog cardinality estimator."""

    def __init__(self, precision: int = 10):
        self.p = max(4, min(16, precision))
        self.m = 1 << self.p
        if self.m == 16:
            self.alpha = 0.673
        elif self.m == 32:
            self.alpha = 0.697
        elif self.m == 64:
            self.alpha = 0.709
        else:
            self.alpha = 0.7213 / (1.0 + 1.079 / self.m)
        self.registers = bytearray(self.m)

    def add(self, val: Any):
        h = _hash_val(val)
        idx = h >> (64 - self.p)
        w = (h << self.p) & 0xFFFFFFFFFFFFFFFF
        if w == 0:
            lz = 64 - self.p + 1
        else:
            # Count leading zeros of 64-bit int
            lz = (64 - w.bit_length()) + 1
        if lz > self.registers[idx]:
            self.registers[idx] = lz

    def update(self, col: Union[Series, np.ndarray, List[Any]]):
        arr = col.to_numpy() if isinstance(col, Series) else np.asarray(col)
        for v in arr:
            self.add(v)

    def cardinality(self) -> float:
        z_inv = sum(2.0 ** (-r) for r in self.registers)
        e = self.alpha * (self.m ** 2) / z_inv
        zero_regs = self.registers.count(0)
        if e <= 2.5 * self.m and zero_regs > 0:
            e = self.m * math.log(self.m / zero_regs)
        return e


class CountMinSketch:
    """Count-Min Sketch frequency estimation for point queries & heavy hitters."""

    def __init__(self, width: int = 1024, depth: int = 4):
        self.w = max(64, width)
        self.d = max(1, depth)
        self.table = [[0] * self.w for _ in range(self.d)]
        self.seeds = [_splitmix64(0x9e3779b97f4a7c15 * (i + 1)) for i in range(self.d)]

    def update(self, item: Any, count: int = 1):
        for i in range(self.d):
            h = _hash_val(item, self.seeds[i])
            col = h % self.w
            self.table[i][col] += count

    def update_column(self, col: Union[Series, np.ndarray, List[Any]]):
        arr = col.to_numpy() if isinstance(col, Series) else np.asarray(col)
        for v in arr:
            self.update(v)

    def estimate(self, item: Any) -> int:
        res = float('inf')
        for i in range(self.d):
            h = _hash_val(item, self.seeds[i])
            col = h % self.w
            res = min(res, self.table[i][col])
        return int(res)


class DynamicBloomFilter:
    """Dynamic Bloom filter for runtime join predicate pushdown."""

    def __init__(self, expected_items: int = 10000, fpp: float = 0.01):
        n = max(10, expected_items)
        p = max(0.0001, min(0.9999, fpp))
        m = int(math.ceil(-n * math.log(p) / (0.69314718 ** 2)))
        self.num_bits = max(64, m)
        k = int(round((self.num_bits / n) * 0.69314718))
        self.num_hashes = max(1, min(16, k))
        self.bit_array = bytearray((self.num_bits + 7) // 8)

    def insert(self, item: Any):
        h1 = _hash_val(item, 0)
        h2 = _splitmix64(h1)
        for i in range(self.num_hashes):
            comb = (h1 + i * h2) & 0xFFFFFFFFFFFFFFFF
            bit_idx = comb % self.num_bits
            self.bit_array[bit_idx // 8] |= (1 << (bit_idx % 8))

    def insert_column(self, col: Union[Series, np.ndarray, List[Any]]):
        arr = col.to_numpy() if isinstance(col, Series) else np.asarray(col)
        for v in arr:
            self.insert(v)

    def contains(self, item: Any) -> bool:
        h1 = _hash_val(item, 0)
        h2 = _splitmix64(h1)
        for i in range(self.num_hashes):
            comb = (h1 + i * h2) & 0xFFFFFFFFFFFFFFFF
            bit_idx = comb % self.num_bits
            if not (self.bit_array[bit_idx // 8] & (1 << (bit_idx % 8))):
                return False
        return True

    def filter(self, df: DataFrame, probe_col: str) -> DataFrame:
        if probe_col not in df.columns:
            return df
        arr = df[probe_col].to_numpy()
        mask = [self.contains(v) for v in arr]
        indices = [i for i, m in enumerate(mask) if m]
        return df.iloc[indices] if indices else DataFrame({c: [] for c in df.columns})


class AdaptiveQueryOptimizer:
    """Adaptive Cost-Based Optimizer choosing execution paths based on runtime sketches."""

    @staticmethod
    def select_join_strategy(left_df: DataFrame, right_df: DataFrame, broadcast_threshold: int = 10000) -> str:
        """Dynamically choose between 'broadcast' and 'hash_shuffle' join."""
        min_size = min(len(left_df), len(right_df))
        if min_size <= broadcast_threshold:
            return "broadcast"
        return "hash_shuffle"

    @staticmethod
    def reorder_joins(dfs: List[DataFrame]) -> List[int]:
        """Reorder join sequence: smallest intermediate relations first."""
        order = list(range(len(dfs)))
        order.sort(key=lambda i: len(dfs[i]))
        return order

    @staticmethod
    def pushdown_bloom_filter(build_df: DataFrame, build_key: str, probe_df: DataFrame, probe_key: str) -> DataFrame:
        """Build runtime Bloom filter on build_df and push down into probe_df."""
        bf = DynamicBloomFilter(len(build_df), fpp=0.01)
        bf.insert_column(build_df[build_key])
        return bf.filter(probe_df, probe_key)
