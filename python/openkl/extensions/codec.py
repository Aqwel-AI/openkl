"""
OpenKL Hardware-Accelerated Dynamic Codec & Compressed Execution (openkl.codec).

Provides Bit-Packing (BFOR), Frame-Of-Reference (FOR/PFOR), Delta-of-Delta, and Dictionary
compression with direct compute-over-compressed-data without decompressing into RAM.
"""

from typing import Union, Optional, List
from .. import _openkl

# Re-export C++ primitives
CompressionType = _openkl.CompressionType
compression_type_to_string = _openkl.compression_type_to_string
string_to_compression_type = _openkl.string_to_compression_type
CompressedColumn = _openkl.CompressedColumn
CompressedTable = _openkl.CompressedTable
DynamicCodecEngine = _openkl.DynamicCodecEngine

# Wrap decompress to return OpenKL Series and DataFrame
_orig_col_decompress = CompressedColumn.decompress
_orig_tbl_decompress = CompressedTable.decompress


def _col_decompress(self):
    from ..core.series import Series
    col = _orig_col_decompress(self)
    return Series(col, name=self.name)


def _tbl_decompress(self):
    from ..core.dataframe import DataFrame
    tbl = _orig_tbl_decompress(self)
    return DataFrame(tbl)


CompressedColumn.decompress = _col_decompress
CompressedTable.decompress = _tbl_decompress


def _resolve_codec_type(codec: Union[str, CompressionType]) -> CompressionType:
    if isinstance(codec, CompressionType):
        return codec
    return string_to_compression_type(str(codec))


def compress(obj, codec: Union[str, CompressionType] = "auto"):
    """
    Compress a Series or DataFrame using the specified or automatically recommended codec.
    """
    from ..core.series import Series
    from ..core.dataframe import DataFrame

    c_type = _resolve_codec_type(codec)

    if isinstance(obj, Series):
        return DynamicCodecEngine.compress(obj._col, c_type)
    elif isinstance(obj, DataFrame):
        return DynamicCodecEngine.compress_table(obj._tbl, c_type)
    else:
        raise TypeError(f"Expected Series or DataFrame, got {type(obj)}")


class CodecAccessor:
    """Accessor for dynamic compression and compute-over-compressed-data on Series and DataFrames."""

    def __init__(self, obj):
        self._obj = obj

    def compress(self, codec: Union[str, CompressionType] = "auto"):
        """Compress the Series or DataFrame."""
        return compress(self._obj, codec)

    def recommend(self) -> str:
        """Recommend optimal codec for Series."""
        from ..core.series import Series
        if isinstance(self._obj, Series):
            ctype = DynamicCodecEngine.recommend_codec(self._obj._col)
            return compression_type_to_string(ctype)
        return "Auto"
