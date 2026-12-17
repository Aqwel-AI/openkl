"""
OpenKL Embedded SQL Engine & Database Interoperability Module.
SQL over OpenKL DataFrames, plus DBAPI / SQLite read_sql and to_sql.

Single-table analytic queries (SELECT / WHERE / GROUP BY / ORDER BY / LIMIT
with SUM, AVG, MIN, MAX, COUNT) run natively on the columns; see
``sql_native.py``. Other queries copy the referenced tables into an in-memory
SQLite database, which costs time and memory proportional to the data.
"""

import re
import math
import inspect
import sqlite3
import numpy as np

from ..core.dataframe import DataFrame

# Register standard NumPy scalar adapters with SQLite for native REAL and INTEGER binding
sqlite3.register_adapter(np.float32, float)
sqlite3.register_adapter(np.float64, float)
sqlite3.register_adapter(np.int32, int)
sqlite3.register_adapter(np.int64, int)
sqlite3.register_adapter(np.int16, int)
sqlite3.register_adapter(np.int8, int)
sqlite3.register_adapter(np.uint32, int)
sqlite3.register_adapter(np.uint16, int)
sqlite3.register_adapter(np.uint8, int)
sqlite3.register_adapter(np.bool_, int)

def _extract_referenced_tables(query: str):
    """Extract candidate table identifiers following FROM (including comma-separated) or JOIN in the SQL query."""
    tables = set()
    from_match = re.search(r'\bFROM\s+([^;]+?)(?=\s+\b(?:WHERE|GROUP|ORDER|LIMIT|HAVING|WINDOW|JOIN)\b|$|;)', query, re.IGNORECASE)
    if from_match:
        from_clause = from_match.group(1)
        # Split on commas (e.g. "FROM a, b" or "FROM t[0:10, :], u")
        # Watch out for commas inside brackets [0:10, :]
        parts = re.split(r',\s*(?![^\[]*\])', from_clause)
        for part in parts:
            part = part.strip()
            # Extract first identifier
            m = re.match(r'([a-zA-Z_][a-zA-Z0-9_]*)', part)
            if m:
                tables.add(m.group(1))

    # Also match explicit JOINs
    join_matches = re.findall(r'\bJOIN\s+([a-zA-Z_][a-zA-Z0-9_]*)', query, re.IGNORECASE)
    for jm in join_matches:
        tables.add(jm)

    return tables

def _get_sql_type(dtype_val):
    dt_str = str(dtype_val).lower()
    if "vector" in dt_str:
        return "TEXT"
    elif "float" in dt_str:
        return "REAL"
    elif any(k in dt_str for k in ("int", "bool", "uint")):
        return "INTEGER"
    elif any(k in dt_str for k in ("string", "str", "cat")):
        return "TEXT"
    else:
        return "BLOB"

def _register_dataframe(conn, table_name: str, df: DataFrame):
    """Register an OpenKL DataFrame as an in-memory SQLite table."""
    cols_def = []
    for col_name in df.columns:
        sql_type = _get_sql_type(df[col_name].dtype)
        cols_def.append(f'"{col_name}" {sql_type}')
    
    conn.execute(f'CREATE TABLE "{table_name}" ({", ".join(cols_def)});')

    if len(df) == 0:
        return

    placeholders = ", ".join(["?"] * len(df.columns))
    insert_stmt = f'INSERT INTO "{table_name}" VALUES ({placeholders});'

    col_data = []
    for col_name in df.columns:
        col = df[col_name]
        dt_str = str(col.dtype).lower()
        if "vector" in dt_str:
            vec_arr = col.to_numpy()
            col_data.append([str(v.tolist()) for v in vec_arr])
        elif "string" in dt_str or "cat" in dt_str:
            col_data.append(col.to_list())
        else:
            col_data.append(col.to_numpy().tolist())

    rows = zip(*col_data)
    conn.executemany(insert_stmt, rows)

def _register_tensor(conn, table_name: str, tensor, layout: str = "auto"):
    """Register an OpenKL NDArray tensor as a virtual SQL table."""
    try:
        from .. import _openkl
    except ImportError:
        import _openkl
    layout_enum = _openkl.TensorTableLayout.Auto
    if layout.lower() == "wide":
        layout_enum = _openkl.TensorTableLayout.Wide
    elif layout.lower() in ("coordinate", "coord"):
        layout_enum = _openkl.TensorTableLayout.Coordinate

    handle = getattr(tensor, "_handle", tensor)
    vtab = _openkl.TensorVirtualTable(handle, table_name, layout_enum)
    df_tbl = DataFrame(vtab.to_table())
    _register_dataframe(conn, table_name, df_tbl)
    return vtab

def _create_engine_connection():
    """Create an in-memory SQLite connection enriched with mathematical functions."""
    conn = sqlite3.connect(":memory:")
    # Register extended mathematical functions for complete ANSI SQL parity
    conn.create_function("sqrt", 1, math.sqrt)
    conn.create_function("log", 1, math.log)
    conn.create_function("log10", 1, math.log10)
    conn.create_function("exp", 1, math.exp)
    conn.create_function("pow", 2, math.pow)
    conn.create_function("power", 2, math.pow)
    conn.create_function("ceil", 1, math.ceil)
    conn.create_function("floor", 1, math.floor)
    conn.create_function("abs", 1, abs)
    return conn

def sql(query: str, **tables) -> DataFrame:
    """
    Execute an ANSI SQL query directly over OpenKL DataFrames and NDArray Tensors.

    Tables and tensors referenced in the query can be passed explicitly via keyword arguments
    or are automatically discovered from the caller's local/global scope.
    """
    from ..device_context import require_cpu
    require_cpu("sql")
    try:
        from .. import _openkl
    except ImportError:
        import _openkl
    from ..ndarray import NDArray

    # Caller scope inspect
    caller_frame = inspect.currentframe().f_back
    caller_scope = {}
    if caller_frame:
        caller_scope.update(caller_frame.f_globals)
        caller_scope.update(caller_frame.f_locals)

    def resolve_obj(name):
        if name in tables:
            return tables[name]
        if name in caller_scope:
            return caller_scope[name]
        return None

    # Check for tensor slicing syntax e.g. T[0:10, :]
    scanner_plan = _openkl.TensorSqlScanner.analyze_query(query)
    rewritten_query = scanner_plan["rewritten_sql"]
    slices = scanner_plan["slices"]

    # Fast-path for dot-product
    if scanner_plan["is_fast_path"] and scanner_plan["op_type"] == "dot":
        needed = _extract_referenced_tables(query)
        if len(needed) == 2:
            t_names = list(needed)
            obj_a = resolve_obj(t_names[0])
            obj_b = resolve_obj(t_names[1])
            if isinstance(obj_a, NDArray) and isinstance(obj_b, NDArray):
                dot_val = _openkl.TensorVirtualTable.compute_vectorized_dot(obj_a._handle, obj_b._handle)
                return DataFrame({"dot_product": [dot_val]})

    # Native path for single-table analytic queries; None means "use SQLite".
    if not slices and rewritten_query == query:
        from .sql_native import try_native_sql
        native = try_native_sql(query, resolve_obj, _create_engine_connection)
        if native is not None:
            return native

    conn = _create_engine_connection()
    registered_tables = {}

    # Handle slices
    for s in slices:
        t_name = s["tensor_name"]
        alias = s["alias"]
        base_obj = resolve_obj(t_name)
        if base_obj is not None and isinstance(base_obj, NDArray):
            expr = s["original_expression"]
            inside = expr[expr.find("[") + 1 : expr.rfind("]")]
            dim_parts = [p.strip() for p in inside.split(",")]
            slice_keys = []
            for p in dim_parts:
                if p in (":", "..."):
                    slice_keys.append(slice(None, None, None))
                elif ":" in p:
                    st, sp = p.split(":")
                    start_val = int(st.strip()) if st.strip() else None
                    stop_val = int(sp.strip()) if sp.strip() else None
                    slice_keys.append(slice(start_val, stop_val, None))
                else:
                    slice_keys.append(int(p))
            key = slice_keys[0] if len(slice_keys) == 1 else tuple(slice_keys)
            sliced_tensor = base_obj[key]
            _register_tensor(conn, alias, sliced_tensor)
            registered_tables[alias] = sliced_tensor

    # 1. Register explicitly passed tables / tensors
    for tbl_name, tbl_obj in tables.items():
        if isinstance(tbl_obj, DataFrame):
            _register_dataframe(conn, tbl_name, tbl_obj)
            registered_tables[tbl_name] = tbl_obj
        elif isinstance(tbl_obj, NDArray):
            _register_tensor(conn, tbl_name, tbl_obj)
            registered_tables[tbl_name] = tbl_obj

    # 2. Extract referenced tables from rewritten query and auto-discover
    needed_tables = _extract_referenced_tables(rewritten_query)
    unregistered = [t for t in needed_tables if t not in registered_tables]

    for tbl_name in unregistered:
        val = resolve_obj(tbl_name)
        if val is not None:
            if isinstance(val, DataFrame):
                _register_dataframe(conn, tbl_name, val)
                registered_tables[tbl_name] = val
            elif isinstance(val, NDArray):
                _register_tensor(conn, tbl_name, val)
                registered_tables[tbl_name] = val

    # 3. Execute the SQL query
    cur = conn.cursor()
    try:
        cur.execute(rewritten_query)
    except sqlite3.Error as e:
        conn.close()
        raise ValueError(f"OpenKL SQL Syntax or Execution Error: {e}") from e

    if not cur.description:
        # Non-SELECT statement or empty
        conn.commit()
        conn.close()
        return DataFrame({})

    col_names = [d[0] for d in cur.description]
    rows = cur.fetchall()
    conn.close()

    if not rows:
        return DataFrame({c: [] for c in col_names})

    col_data = list(zip(*rows))
    data_dict = {}
    for i, col_name in enumerate(col_names):
        col_vals = col_data[i]
        sample = next((v for v in col_vals if v is not None), None)
        if isinstance(sample, float):
            data_dict[col_name] = np.array([np.nan if v is None else v for v in col_vals], dtype=np.float64)
        elif isinstance(sample, int) and not isinstance(sample, bool):
            data_dict[col_name] = np.array([0 if v is None else v for v in col_vals], dtype=np.int64)
        elif isinstance(sample, bool):
            data_dict[col_name] = np.array([False if v is None else v for v in col_vals], dtype=bool)
        elif isinstance(sample, str):
            data_dict[col_name] = ["" if v is None else str(v) for v in col_vals]
        else:
            data_dict[col_name] = list(col_vals)

    return DataFrame(data_dict)

def read_sql(sql_query: str, con, params=None, device="auto") -> DataFrame:
    """
    Read SQL query results into an OpenKL DataFrame from any DBAPI or SQLite connection.

    Parameters
    ----------
    sql_query : str
        SQL query to be executed.
    con : DBAPI connection or SQLite connection
        Database connection object.
    params : tuple or dict, optional
        Parameters to pass to the query execution.
    device : str, default "auto"
        Target device for OpenKL columnar storage.

    Returns
    -------
    DataFrame
        OpenKL DataFrame containing query results.
    """
    cur = con.cursor()
    if params:
        cur.execute(sql_query, params)
    else:
        cur.execute(sql_query)

    if not cur.description:
        return DataFrame({}, device=device)

    col_names = [d[0] for d in cur.description]
    rows = cur.fetchall()

    if not rows:
        return DataFrame({c: [] for c in col_names}, device=device)

    col_data = list(zip(*rows))
    data_dict = {}
    for i, col_name in enumerate(col_names):
        col_vals = col_data[i]
        sample = next((v for v in col_vals if v is not None), None)
        if isinstance(sample, float):
            data_dict[col_name] = np.array([np.nan if v is None else v for v in col_vals], dtype=np.float64)
        elif isinstance(sample, int) and not isinstance(sample, bool):
            data_dict[col_name] = np.array([0 if v is None else v for v in col_vals], dtype=np.int64)
        elif isinstance(sample, bool):
            data_dict[col_name] = np.array([False if v is None else v for v in col_vals], dtype=bool)
        elif isinstance(sample, str):
            data_dict[col_name] = ["" if v is None else str(v) for v in col_vals]
        else:
            data_dict[col_name] = list(col_vals)

    return DataFrame(data_dict, device=device)

def to_sql(df: DataFrame, name: str, con, if_exists="fail", index=False):
    """
    Write records from an OpenKL DataFrame to a SQL database.

    Parameters
    ----------
    df : DataFrame
        OpenKL DataFrame to write.
    name : str
        Name of the target SQL table.
    con : DBAPI or SQLite connection
        Database connection object.
    if_exists : {'fail', 'replace', 'append'}, default 'fail'
        How to behave if the table already exists:
        - fail: Raise a ValueError.
        - replace: Drop the table before inserting new records.
        - append: Insert new records into existing table.
    index : bool, default False
        Write DataFrame index as a column (currently reserved for pandas compatibility).
    """
    if not isinstance(df, DataFrame):
        raise TypeError("df must be an OpenKL DataFrame")

    cur = con.cursor()

    # Check if table exists
    table_exists = False
    try:
        cur.execute(f'SELECT 1 FROM "{name}" LIMIT 1;')
        table_exists = True
    except Exception:
        table_exists = False

    if table_exists:
        if if_exists == "fail":
            raise ValueError(f"Table '{name}' already exists in database.")
        elif if_exists == "replace":
            cur.execute(f'DROP TABLE IF EXISTS "{name}";')
            table_exists = False
        elif if_exists == "append":
            pass
        else:
            raise ValueError(f"Invalid if_exists value '{if_exists}'. Must be 'fail', 'replace', or 'append'.")

    if not table_exists:
        cols_def = []
        for col_name in df.columns:
            sql_type = _get_sql_type(df[col_name].dtype)
            cols_def.append(f'"{col_name}" {sql_type}')
        cur.execute(f'CREATE TABLE "{name}" ({", ".join(cols_def)});')

    if len(df) == 0:
        con.commit()
        return

    placeholders = ", ".join(["?"] * len(df.columns))
    insert_stmt = f'INSERT INTO "{name}" VALUES ({placeholders});'

    col_data = []
    for col_name in df.columns:
        col = df[col_name]
        dt_str = str(col.dtype).lower()
        if "string" in dt_str or "cat" in dt_str:
            col_data.append(col.to_list())
        else:
            col_data.append(col.to_numpy().tolist())

    rows = zip(*col_data)
    cur.executemany(insert_stmt, rows)
    con.commit()
