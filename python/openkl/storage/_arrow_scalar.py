"""Checked conversion for scalar ingestion APIs using the Arrow C Data ABI."""

from ..core.c_data import from_c_array


def scalar_storage_type(dtype, pa):
    """Use the physical formats that the native scalar importer reads exactly."""
    kinds = pa.types
    if kinds.is_signed_integer(dtype):
        return pa.int32() if dtype.bit_width <= 32 else pa.int64()
    if kinds.is_unsigned_integer(dtype):
        if dtype.bit_width == 8:
            return pa.uint8()
        if dtype.bit_width <= 32:
            return pa.int64()
    if kinds.is_floating(dtype):
        return pa.float32() if dtype.bit_width <= 32 else pa.float64()
    if kinds.is_timestamp(dtype) and dtype.tz is None:
        return pa.timestamp("ns")
    if kinds.is_null(dtype):
        return pa.float64()
    if kinds.is_boolean(dtype) or kinds.is_string(dtype) or kinds.is_large_string(dtype) or kinds.is_decimal128(dtype):
        return dtype
    raise TypeError(f"OpenKL scalar ingestion does not support Arrow type {dtype}")


def frame_from_scalar_table(table):
    """Import one contiguous record batch, retaining empty schemas and null bitmaps."""
    import pyarrow as pa

    if not table.num_columns:
        raise ValueError("Import requires at least one column")
    arrays = []
    for column in table.columns:
        dtype = scalar_storage_type(column.type, pa)
        if column.type != dtype:
            column = column.cast(dtype, safe=True)
        arrays.append(column.combine_chunks())
    batch = pa.RecordBatch.from_arrays(arrays, names=table.column_names)
    return from_c_array(*batch.__arrow_c_array__())


def declared_array(values, dtype):
    """Build a declared Arrow column without truncating numeric inputs."""
    from math import isfinite
    from numbers import Integral, Real

    import numpy as np
    import pyarrow as pa

    if not isinstance(dtype, pa.DataType):
        raise TypeError("Expected an Arrow data type")
    if pa.types.is_integer(dtype):
        if any(value is not None and (isinstance(value, bool) or not isinstance(value, Integral))
               for value in values):
            raise TypeError("Expected integral inputs for an integer column")
    elif pa.types.is_floating(dtype):
        if any(value is not None and (isinstance(value, bool) or not isinstance(value, Real))
               for value in values):
            raise TypeError("Expected numeric inputs for a floating-point column")
        if any(isinstance(value, Integral) and float(value) != int(value) for value in values):
            raise ValueError("An integer cannot be represented exactly as a float")
        if dtype.bit_width < 64:
            limit = np.finfo(f"float{dtype.bit_width}").max.item()
            if any(value is not None and isfinite(value) and abs(value) > limit for value in values):
                raise OverflowError(f"A finite value is outside the supported range for {dtype}")
    return pa.array(values, type=dtype, safe=True)
