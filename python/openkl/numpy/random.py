"""
openkl.numpy.random: GPU & SIMD Multi-Core PRNG.
Written 100% from scratch with counter-based and Xoroshiro generators.
"""

from typing import Any, Tuple, Optional, Union, List
from ..ndarray import NDArray
from . import asarray, get_device
from .. import _openkl

def _wrap(raw: Any) -> NDArray:
    arr = NDArray(raw)
    dev = get_device()
    if dev and dev != "cpu":
        return arr.to_device(dev)
    return arr

def seed(s: int) -> None:
    _openkl.random_seed(int(s))

def uniform(low: float = 0.0, high: float = 1.0, size: Optional[Any] = None) -> NDArray:
    sz = [size] if isinstance(size, int) else (list(size) if size is not None else [])
    return _wrap(_openkl.random_uniform(float(low), float(high), sz, "float64"))

def random(size: Optional[Any] = None) -> NDArray:
    sz = [size] if isinstance(size, int) else (list(size) if size is not None else [])
    return _wrap(_openkl.random_random(sz))

def rand(*shape: int) -> NDArray:
    sz = list(shape) if len(shape) > 0 else []
    return _wrap(_openkl.random_random(sz))

def randn(*shape: int) -> NDArray:
    sz = list(shape) if len(shape) > 0 else []
    return _wrap(_openkl.random_randn(sz))

def normal(loc: float = 0.0, scale: float = 1.0, size: Optional[Any] = None) -> NDArray:
    sz = [size] if isinstance(size, int) else (list(size) if size is not None else [])
    return _wrap(_openkl.random_normal(float(loc), float(scale), sz))

def randint(low: int, high: Optional[int] = None, size: Optional[Any] = None, dtype: str = "int64") -> NDArray:
    if high is None:
        high = low
        low = 0
    sz = [size] if isinstance(size, int) else (list(size) if size is not None else [])
    return _wrap(_openkl.random_randint(int(low), int(high), sz, str(dtype)))

def integers(low: int, high: Optional[int] = None, size: Optional[Any] = None, dtype: str = "int64") -> NDArray:
    return randint(low, high, size, dtype)

def poisson(lam: float = 1.0, size: Optional[Any] = None) -> NDArray:
    sz = [size] if isinstance(size, int) else (list(size) if size is not None else [])
    return _wrap(_openkl.random_poisson(float(lam), sz))

def binomial(n: int, p: float, size: Optional[Any] = None) -> NDArray:
    sz = [size] if isinstance(size, int) else (list(size) if size is not None else [])
    return _wrap(_openkl.random_binomial(int(n), float(p), sz))

def exponential(scale: float = 1.0, size: Optional[Any] = None) -> NDArray:
    sz = [size] if isinstance(size, int) else (list(size) if size is not None else [])
    return _wrap(_openkl.random_exponential(float(scale), sz))

def gamma(shape: float, scale: float = 1.0, size: Optional[Any] = None) -> NDArray:
    sz = [size] if isinstance(size, int) else (list(size) if size is not None else [])
    return _wrap(_openkl.random_gamma(float(shape), float(scale), sz))

def geometric(p: float, size: Optional[Any] = None) -> NDArray:
    sz = [size] if isinstance(size, int) else (list(size) if size is not None else [])
    return _wrap(_openkl.random_geometric(float(p), sz))

def permutation(x: Union[int, Any]) -> NDArray:
    if isinstance(x, int):
        return NDArray(_openkl.random_permutation_n(x))
    arr = asarray(x)
    return NDArray(_openkl.random_permutation_arr(arr._handle))

def shuffle(x: Any) -> None:
    arr = asarray(x)
    _openkl.random_shuffle(arr._handle)

def choice(a: Any, size: Optional[int] = None, replace: bool = True, p: Optional[Any] = None) -> NDArray:
    arr = asarray(a) if not isinstance(a, int) else NDArray.zeros(a)
    sz = int(size) if size is not None else 1
    ph = asarray(p)._handle if p is not None else None
    return NDArray(_openkl.random_choice(arr._handle, sz, replace, ph))

__all__ = [
    "seed", "uniform", "random", "rand", "randn", "normal",
    "randint", "integers", "poisson", "binomial", "exponential",
    "gamma", "geometric", "permutation", "shuffle", "choice"
]
