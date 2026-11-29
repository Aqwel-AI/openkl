"""Chunked, parameterized database reads through a caller-owned DB-API connection."""

from collections.abc import Mapping
from contextlib import closing

from ..analytics.custom._utils import positive_int
from ._arrow_scalar import declared_array, frame_from_scalar_table, scalar_storage_type


def read_sql_batches(query, connection, *, schema, params=None, batch_size=65536):
    """Yield typed OpenKL batches from a DB-API query.

    Schema maps query column names to Arrow data types or aliases. Unlisted
    query columns are ignored. Use SQL aliases to name computed columns.
    The cursor closes on exhaustion or when the iterator is closed, while
    the connection and transaction remain caller-owned.
    """
    import pyarrow as pa

    batch_size = positive_int(batch_size, "batch_size")
    if not isinstance(schema, Mapping) or not schema or any(
            not isinstance(name, str) or not name for name in schema):
        raise ValueError("Pass a nonempty mapping of query columns to Arrow types")
    types = {name: pa.type_for_alias(dtype) if isinstance(dtype, str) else dtype
             for name, dtype in schema.items()}
    for dtype in types.values():
        if not isinstance(dtype, pa.DataType):
            raise TypeError("Schema values must be Arrow types or aliases")
        scalar_storage_type(dtype, pa)

    with closing(connection.cursor()) as cursor:
        if params is None:
            cursor.execute(query)
        else:
            cursor.execute(query, params)
        if cursor.description is None:
            raise ValueError("Query must return rows")
        names = [field[0] for field in cursor.description]
        if len(set(names)) != len(names):
            raise ValueError("Use distinct query column names or aliases")
        missing = set(types) - set(names)
        if missing:
            raise ValueError(f"Query result missing schema columns: {sorted(missing)}")
        positions = {name: names.index(name) for name in types}
        while rows := cursor.fetchmany(batch_size):
            arrays = []
            for name, dtype in types.items():
                try:
                    arrays.append(declared_array([row[positions[name]] for row in rows], dtype))
                except (ValueError, TypeError, OverflowError) as exc:
                    raise ValueError(f"Invalid database values in column {name!r}: {exc}") from exc
            yield frame_from_scalar_table(pa.Table.from_arrays(arrays, names=list(types)))
