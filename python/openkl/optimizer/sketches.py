"""
Approximate Cardinality & Frequency Sketches (Phase 281).
Provides 64-bit HyperLogLog and Count-Min Sketch with Heavy Hitters.
"""

from .. import _openkl

HyperLogLog64 = _openkl.HyperLogLog64
CountMinSketch64 = _openkl.CountMinSketch64
HeavyHitter = _openkl.HeavyHitter

__all__ = [
    "HyperLogLog64",
    "CountMinSketch64",
    "HeavyHitter",
]
