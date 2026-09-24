"""
OpenKL: Hardware-accelerated columnar data engine.
"""

from .series import Series
from .dataframe import DataFrame

try:
    from . import _openkl
    from ._openkl import (
        DataType,
        DeviceType,
        Buffer,
        Column,
        Table,
        is_metal_available,
        is_cuda_available,
        get_device_info,
        sum,
        mean,
        add,
        add_scalar,
        greater_than,
        filter
    )
except ImportError:
    pass

__version__ = "0.1.0"
__all__ = [
    "Series",
    "DataFrame",
    "DataType",
    "DeviceType",
    "Buffer",
    "Column",
    "Table",
    "is_metal_available",
    "is_cuda_available",
    "get_device_info",
    "sum",
    "mean",
    "add",
    "add_scalar",
    "greater_than",
    "filter"
]
