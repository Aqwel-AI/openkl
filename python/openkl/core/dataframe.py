import numpy as np
from typing import Any, Optional, List, Dict, Union
from .series import Series, _parse_device
try:
    from .. import _openkl
except ImportError:
    import _openkl

class Vector:
    """
    First-Class Vector / Embedding Column Type descriptor .
    Specifies dense vector embeddings with fused SIMD/Metal acceleration.
    """
    def __init__(self, dimension: int):
        d = int(dimension)
        if d <= 0:
            raise ValueError(f"Vector dimension must be positive, got {dimension}")
        self.dimension = d

    def __repr__(self) -> str:
        return f"Vector({self.dimension})"

    def __str__(self) -> str:
        return f"Vector({self.dimension})"

    def __eq__(self, other) -> bool:
        if isinstance(other, Vector):
            return self.dimension == other.dimension
        if hasattr(_openkl, "DataType") and other == _openkl.DataType.Vector:
            return True
        return False

    def __hash__(self) -> int:
        return hash(("openkl.Vector", self.dimension))

class DataFrame:
    """
    OpenKL hardware-accelerated 2D columnar DataFrame.
    Provides Pandas-like tabular operations with Apple Metal GPU and CPU SIMD acceleration.
    """
    def __init__(self, data=None, columns=None, device="auto"):
        self._device = _parse_device(device)
        self._struct_cols = {}
        self._list_cols = {}
        self._multiindex = None
        self._index = None
        self._cols = {}

        if isinstance(data, _openkl.Table):
            self._tbl = data
            return

        self._tbl = _openkl.Table()

        if data is None:
            return

        # 1. From Dictionary of lists, arrays, or Series
        if isinstance(data, dict):
            expected_len = None
            col_list = []
            for col_name, col_data in data.items():
                if isinstance(col_data, _openkl.StructColumn):
                    self._struct_cols[str(col_name)] = col_data
                    str_vals = [f"{{{col_data.name}}}" for _ in range(col_data.size)]
                    s = Series(str_vals, name=str(col_name), device=self._device)
                    s._struct_col = col_data
                elif isinstance(col_data, _openkl.ListColumn):
                    self._list_cols[str(col_name)] = col_data
                    str_vals = ["[" + ", ".join(col_data.get_as_strings(i)) + "]" for i in range(col_data.size)]
                    s = Series(str_vals, name=str(col_name), device=self._device)
                    s._list_col = col_data
                elif isinstance(col_data, Series):
                    s = col_data
                    if s.name != str(col_name):
                        s.name = str(col_name)
                    if hasattr(s, "_struct_col") and s._struct_col is not None:
                        self._struct_cols[str(col_name)] = s._struct_col
                    if hasattr(s, "_list_col") and s._list_col is not None:
                        self._list_cols[str(col_name)] = s._list_col
                else:
                    s = Series(col_data, name=str(col_name), device=self._device)

                self._cols[str(col_name)] = s

                if expected_len is None:
                    expected_len = len(s)
                elif len(s) != expected_len:
                    raise ValueError(
                        f"All arrays must be of equal length. Expected {expected_len}, got {len(s)} for column '{col_name}'"
                    )
                col_list.append(s._col)

            self._tbl = _openkl.Table(col_list)

        # 2. From 2D NumPy array
        elif isinstance(data, np.ndarray):
            if data.ndim != 2:
                raise ValueError(f"NumPy array must be 2-dimensional. Got {data.ndim} dimensions.")
            rows, cols = data.shape
            col_names = [str(columns[i]) if (columns and i < len(columns)) else f"col_{i}" for i in range(cols)]
            col_list = []
            for i in range(cols):
                col_vec = np.ascontiguousarray(data[:, i])
                s = Series(col_vec, name=col_names[i], device=self._device)
                col_list.append(s._col)
            self._tbl = _openkl.Table(col_list)

        else:
            raise TypeError(f"Unsupported data type for DataFrame: {type(data)}")

    # ── Pickle / serialization support (required for Ray) ───────────
    def __getstate__(self):
        """Serialize the DataFrame for pickling (Ray, multiprocessing, etc.).

        The C++ ``_openkl.Table`` is not directly picklable.  We convert
        each column to a (name, dtype_str, numpy_array | string_list) tuple.
        """
        state = {"device": str(self._device)}
        columns = []
        for col_name in self.columns:
            col_obj = self._tbl.get_column(col_name)
            dtype = col_obj.type()
            dtype_str = str(dtype).replace("DataType.", "")
            if dtype in (_openkl.DataType.String, _openkl.DataType.Categorical):
                data = col_obj.to_list()
            else:
                data = col_obj.to_numpy()
            columns.append((col_name, dtype_str, data))
        state["columns"] = columns
        return state

    def __setstate__(self, state):
        """Reconstruct a DataFrame from pickled state."""
        self._device = _parse_device(state.get("device", "auto"))
        col_list = []
        for col_name, dtype_str, data in state["columns"]:
            dtype_lower = dtype_str.lower()
            if dtype_lower in ("string",):
                s = Series(list(data), name=col_name, device=self._device)
            elif dtype_lower in ("categorical",):
                s = Series(list(data), name=col_name, dtype="category", device=self._device)
            elif dtype_lower in ("timestamp",):
                s = Series(data, name=col_name, dtype="timestamp", device=self._device)
            else:
                s = Series(np.ascontiguousarray(data), name=col_name, device=self._device)
            col_list.append(s._col)
        self._tbl = _openkl.Table(col_list)

    @property
    def shape(self):
        """Return a tuple representing the dimensionality: (rows, columns)."""
        return (self._tbl.num_rows, self._tbl.num_columns)

    @property
    def columns(self):
        """Return the column labels of the DataFrame."""
        return self._tbl.column_names()

    @property
    def dtypes(self):
        """Return the data types in the DataFrame."""
        return {name: self._tbl.get_column(name).type() for name in self.columns}

    @property
    def device(self):
        """Return the device where the DataFrame memory resides."""
        return self._device

    @property
    def empty(self):
        """Indicator whether DataFrame is empty."""
        return self._tbl.num_rows == 0 or self._tbl.num_columns == 0

    @property
    def data_ptr(self) -> int:
        """Raw memory address of the first column buffer."""
        if self._tbl.num_columns == 0:
            return 0
        return self._tbl.get_column(0).data_ptr()

    def to_tensor_view(self, columns=None, copy=False, device="auto"):
        """Expose 2D strided NDArray tensor view with zero copy.

        If columns satisfy zero-copy requirements (identical numeric dtype,
        no nulls, and contiguous column-major memory layout), returns an NDArray view
        sharing the exact underlying buffer (0 bytes allocated).
        If copy=True, will fall back to copying data if zero-copy is impossible.
        """
        from ..ndarray import NDArray
        dev_code = _parse_device(device)
        col_names = [str(c) for c in columns] if columns else []
        res = self._tbl.to_tensor_view(col_names, copy, dev_code)
        return NDArray(res.tensor)

    def can_zero_copy_tensor_view(self, columns=None) -> bool:
        """Return True if the specified columns can form a zero-copy tensor view."""
        col_names = [str(c) for c in columns] if columns else []
        return self._tbl.can_zero_copy_tensor_view(col_names)

    def to_tensor(self, columns=None, copy=True, device="auto"):
        """Convert DataFrame to an NDArray tensor, copying if necessary."""
        return self.to_tensor_view(columns=columns, copy=copy, device=device)

    @classmethod
    def from_tensor_view(cls, tensor, columns=None, copy=False):
        """Construct a DataFrame viewing the memory of an NDArray.

        For Fortran-contiguous (column-major) 2D tensors, each column in the
        resulting DataFrame points directly to the tensor's memory with zero copies.
        """
        handle = getattr(tensor, "_handle", tensor)
        col_names = [str(c) for c in columns] if columns else []
        tbl = _openkl.Table.from_tensor_view(handle, col_names, copy)
        return cls(tbl)

    @classmethod
    def create_contiguous(cls, num_rows: int, columns: list, dtype="float64", device="cpu"):
        """Create an empty DataFrame backed by a single contiguous 2D buffer."""
        col_names = [str(c) for c in columns]
        s = str(dtype).lower()
        if "float64" in s or s == "f8" or s == "double":
            dt = _openkl.DataType.Float64
        elif "float32" in s or s == "f4" or s == "float":
            dt = _openkl.DataType.Float32
        elif "float16" in s or s == "f2":
            dt = _openkl.DataType.Float16
        elif "bfloat16" in s or "bf16" in s:
            dt = _openkl.DataType.BFloat16
        elif "int64" in s or s == "i8":
            dt = _openkl.DataType.Int64
        elif "int32" in s or s == "i4" or s == "int":
            dt = _openkl.DataType.Int32
        elif "int16" in s or s == "i2":
            dt = _openkl.DataType.Int16
        elif "int8" in s or s == "i1":
            dt = _openkl.DataType.Int8
        elif "uint64" in s or s == "u8":
            dt = _openkl.DataType.UInt64
        elif "uint32" in s or s == "u4":
            dt = _openkl.DataType.UInt32
        elif "uint16" in s or s == "u2":
            dt = _openkl.DataType.UInt16
        elif "uint8" in s or s == "u1":
            dt = _openkl.DataType.UInt8
        elif "bool" in s:
            dt = _openkl.DataType.Bool
        else:
            dt = _openkl.DataType.Float64
        dev = _parse_device(device)
        tbl = _openkl.Table.create_contiguous(num_rows, col_names, dt, dev)
        return cls(tbl)

    def __len__(self):
        return self._tbl.num_rows

    @property
    def custom(self):
        """Auditable profiling, cleaning, event, comparison and dataset workflows."""
        from ..device_context import require_cpu
        require_cpu("DataFrame.custom")
        from..analytics.custom import CustomAccessor
        return CustomAccessor(self)

    def sessionize(self, on, gap, by=None, name="session_id"):
        """Return chronological session IDs; gap uses the numeric time column's units.

        See :func:`openkl.analytics.diagnostics.sessionize` for boundary rules.
        """
        from..analytics.diagnostics import sessionize
        return sessionize(self, on, gap, by=by, name=name)

    def drift_report(self, reference, columns=None):
        """Return numeric KS distances and invalid rates against a reference frame."""
        from..analytics.diagnostics import drift_report
        return drift_report(self, reference, columns=columns)

    def outlier_scores(self, columns=None):
        """Return absolute median/MAD scores; nulls and nonfinite inputs score NaN."""
        from..analytics.diagnostics import outlier_scores
        return outlier_scores(self, columns=columns)

    def sql(self, query: str):
        """Execute an ANSI SQL query directly over this DataFrame.

        The DataFrame is exposed to the query as 'self' or by its variable name.
        """
        from ..analytics.sql import sql as _sql
        return _sql(query, self=self)

    def similarity_search(
        self,
        column: str,
        query_vector: Union[List[float], np.ndarray],
        top_k: int = 10,
        metric: str = "cosine",
        score_column: str = "_score"
    ) -> "DataFrame":
        """
         Hardware-accelerated Top-K similarity search over a Vector column.
        Executes fused NEON/AVX/Metal kernels for ultra-high throughput (>5M vectors/sec).

        Parameters
        ----------
        column : str
            The name of the Vector column.
        query_vector : list or np.ndarray
            1D array of float32 embeddings matching the column's dimension.
        top_k : int, default 10
            Number of nearest neighbors to retrieve.
        metric : str, default 'cosine'
            Distance metric ('cosine', 'dot_product', 'euclidean', 'squared_l2', 'manhattan').
        score_column : str, default '_score'
            Column name to store the calculated similarity / distance scores.

        Returns
        -------
        DataFrame
            A new DataFrame containing the top-K matching rows, sorted by similarity,
            with the score column appended.
        """
        if column not in self.columns:
            raise KeyError(f"Column '{column}' does not exist in DataFrame")
        col = self._tbl.get_column(str(column))
        if not col.is_vector():
            raise TypeError(f"Column '{column}' is of type {col.type()}, expected DataType.Vector")

        q_arr = np.ascontiguousarray(query_vector, dtype=np.float32).flatten()
        if q_arr.shape[0] != col.dimension():
            raise ValueError(
                f"Query vector dimension mismatch: expected {col.dimension()}, got {q_arr.shape[0]}"
            )

        if len(self) == 0 or top_k <= 0:
            res = self.take(np.array([], dtype=np.uint64))
            res[score_column] = Series([], name=score_column, dtype=np.float32, device=self._device)
            return res

        entries = col.search_top_k(q_arr, int(top_k), str(metric))
        if not entries:
            res = self.take(np.array([], dtype=np.uint64))
            res[score_column] = Series([], name=score_column, dtype=np.float32, device=self._device)
            return res

        indices = np.array([e.index for e in entries], dtype=np.uint64)
        scores = np.array([e.score for e in entries], dtype=np.float32)

        sub_df = self.take(indices)
        sub_df[score_column] = Series(scores, name=score_column, device=self._device)
        return sub_df

    def filter_by_similarity(
        self,
        column: str,
        query_vector: Union[List[float], np.ndarray],
        threshold: Optional[float] = None,
        metric: str = "cosine",
        top_k: Optional[int] = None,
        score_column: str = "_score"
    ) -> "DataFrame":
        """
         Filter rows by vector similarity threshold and/or retrieve top-K matches.

        Parameters
        ----------
        column : str
            The name of the Vector column.
        query_vector : list or np.ndarray
            The query embedding vector.
        threshold : float, optional
            Similarity cutoff threshold. If provided, rows not meeting the threshold are pruned.
            For Cosine/DotProduct, scores >= threshold are retained.
            For Euclidean/Manhattan, distances <= threshold are retained.
        metric : str, default 'cosine'
            Distance metric ('cosine', 'dot_product', 'euclidean', 'squared_l2', 'manhattan').
        top_k : int, optional
            Maximum number of top-scoring matching rows to retain.
        score_column : str, default '_score'
            Column name to store the calculated similarity / distance scores.

        Returns
        -------
        DataFrame
            Filtered DataFrame with the score column appended.
        """
        if threshold is None and top_k is not None:
            return self.similarity_search(
                column=column,
                query_vector=query_vector,
                top_k=top_k,
                metric=metric,
                score_column=score_column
            )

        if column not in self.columns:
            raise KeyError(f"Column '{column}' does not exist in DataFrame")
        col = self._tbl.get_column(str(column))
        if not col.is_vector():
            raise TypeError(f"Column '{column}' is of type {col.type()}, expected DataType.Vector")

        q_arr = np.ascontiguousarray(query_vector, dtype=np.float32).flatten()
        if q_arr.shape[0] != col.dimension():
            raise ValueError(
                f"Query vector dimension mismatch: expected {col.dimension()}, got {q_arr.shape[0]}"
            )

        if len(self) == 0:
            res = self.take(np.array([], dtype=np.uint64))
            res[score_column] = Series([], name=score_column, dtype=np.float32, device=self._device)
            return res

        all_scores = np.array(col.compute_similarity(q_arr, str(metric)), dtype=np.float32)
        metric_lower = metric.lower()
        higher_better = metric_lower in ("cosine", "cos", "dot", "dot_product", "ip", "inner_product")

        if threshold is not None:
            if higher_better:
                mask = (all_scores >= float(threshold))
            else:
                mask = (all_scores <= float(threshold))
            valid_indices = np.where(mask)[0]
        else:
            valid_indices = np.arange(len(all_scores))

        if len(valid_indices) == 0:
            res = self.take(np.array([], dtype=np.uint64))
            res[score_column] = Series([], name=score_column, dtype=np.float32, device=self._device)
            return res

        valid_scores = all_scores[valid_indices]
        if higher_better:
            sorted_order = np.argsort(-valid_scores)
        else:
            sorted_order = np.argsort(valid_scores)

        if top_k is not None and top_k > 0:
            sorted_order = sorted_order[:int(top_k)]

        final_indices = valid_indices[sorted_order].astype(np.uint64)
        final_scores = valid_scores[sorted_order]

        sub_df = self.take(final_indices)
        sub_df[score_column] = Series(final_scores, name=score_column, device=self._device)
        return sub_df


    def soft_filter(self, condition_column: str, value_column: str, beta: float = 1.0, threshold: float = 0.0) -> Series:
        """
         Differentiable Soft Filter operator with continuous subgradients.
        y_i = x_i * sigmoid(beta * (cond_i - threshold))
        Allows loss gradients to flow back through filter boundaries into condition parameters.
        """
        x_s = self[value_column]
        cond_s = self[condition_column]
        x_np = np.ascontiguousarray(x_s.to_numpy(), dtype=np.float32).flatten()
        cond_np = np.ascontiguousarray(cond_s.to_numpy(), dtype=np.float32).flatten()

        try:
            from .. import _openkl
            y_np, weights_np = _openkl.autograd_soft_filter_forward(x_np, cond_np, float(beta), float(threshold))
        except Exception:
            z = float(beta) * (cond_np - float(threshold))
            weights_np = 1.0 / (1.0 + np.exp(-np.clip(z, -16.0, 16.0)))
            y_np = x_np * weights_np

        res = Series(y_np, name=f"soft_filtered_{value_column}", device=self.device)
        from ..autograd import is_grad_enabled, SoftFilterBackward
        if is_grad_enabled() and (getattr(x_s, "requires_grad", False) or getattr(cond_s, "requires_grad", False)):
            res.requires_grad = True
            res._grad_fn = SoftFilterBackward(x_s, cond_s, weights_np, float(beta))
        return res

    def __getitem__(self, key):
        # 1. Boolean mask filtering: df[df['col'] > 10]
        if isinstance(key, Series):
            filtered_tbl = self._tbl.filter(key._col)
            return DataFrame(filtered_tbl)

        # 2. Single column access: df['a']
        if isinstance(key, str):
            cols_map = getattr(self, "_cols", None)
            if isinstance(cols_map, dict) and key in cols_map:
                return cols_map[key]
            col = self._tbl.get_column(key)
            s = Series(col, name=key)
            if isinstance(cols_map, dict):
                cols_map[key] = s
            struct_cols = getattr(self, "_struct_cols", None)
            if isinstance(struct_cols, dict) and key in struct_cols:
                s._struct_col = struct_cols[key]
            list_cols = getattr(self, "_list_cols", None)
            if isinstance(list_cols, dict) and key in list_cols:
                s._list_col = list_cols[key]
            return s

        # 3. Multi-column projection: df[['a', 'b']]
        if isinstance(key, (list, tuple)):
            str_keys = [str(k) for k in key]
            sub_tbl = self._tbl.select(str_keys)
            return DataFrame(sub_tbl)

        raise TypeError(f"Invalid key type for DataFrame indexing: {type(key)}")

    def filter(self, mask):
        """Filter rows according to a boolean Series mask."""
        return self[mask]

    def __setitem__(self, key, value):
        col_name = str(key)
        n_rows = self._tbl.num_rows

        if not hasattr(self, "_cols") or not isinstance(self._cols, dict):
            self._cols = {}

        if isinstance(value, Series):
            if n_rows > 0 and len(value) != n_rows:
                raise ValueError(f"Length mismatch: DataFrame has {n_rows} rows, new column has {len(value)} rows")
            value.name = col_name
            self._tbl.set_column(col_name, value._col)
            self._cols[col_name] = value

        elif isinstance(value, (int, float, np.number)):
            if n_rows == 0:
                raise ValueError("Cannot broadcast scalar to empty DataFrame")
            arr = np.full(n_rows, value, dtype=np.float32)
            s = Series(arr, name=col_name, device=self._device)
            self._tbl.set_column(col_name, s._col)
            self._cols[col_name] = s

        elif isinstance(value, (list, tuple, np.ndarray)):
            s = Series(value, name=col_name, device=self._device)
            if n_rows > 0 and len(s) != n_rows:
                raise ValueError(f"Length mismatch: DataFrame has {n_rows} rows, new column has {len(s)} rows")
            self._tbl.set_column(col_name, s._col)
            self._cols[col_name] = s

        else:
            raise TypeError(f"Cannot assign value of type {type(value)} to DataFrame column")

    @property
    def iloc(self):
        """Pure integer-location based indexing for DataFrame (.iloc)."""
        from .indexing import _ILocIndexer
        return _ILocIndexer(self)

    @property
    def loc(self):
        """Label and boolean-mask based indexing for DataFrame (.loc)."""
        from .indexing import _LocIndexer
        return _LocIndexer(self)

    # =========================================================================
    # Data Cleaning & Conversion (Pandas API Parity)
    # =========================================================================

    def fillna(self, value=None, method=None, axis=None, inplace=False):
        """Fill NA/NaN values across DataFrame columns."""
        res_dict = {}
        for c in self.columns:
            val = value.get(c) if isinstance(value, dict) else value
            res_dict[c] = self[c].fillna(value=val, method=method)
        res_df = DataFrame(res_dict, device=self.device)
        if inplace:
            self._tbl = res_df._tbl
            return None
        return res_df

    def isna(self):
        """Detect missing values across all DataFrame columns."""
        return DataFrame({c: self[c].isna() for c in self.columns}, device=self.device)

    def isnull(self):
        """Alias for isna."""
        return self.isna()

    def notna(self):
        """Detect non-missing values across all DataFrame columns."""
        return DataFrame({c: self[c].notna() for c in self.columns}, device=self.device)

    def notnull(self):
        """Alias for notna."""
        return self.notna()

    def dropna(self, axis=0, how="any", subset=None, inplace=False):
        """Remove missing values along row axis."""
        cols_to_check = [str(c) for c in subset] if subset is not None else list(self.columns)
        if not cols_to_check or self.empty:
            return self.copy() if not inplace else None

        valid_masks = [self[c].notna().to_numpy() for c in cols_to_check]
        if how == "all":
            combined_mask = np.bitwise_or.reduce(valid_masks)
        else: # "any"
            combined_mask = np.bitwise_and.reduce(valid_masks)

        res_df = self.filter(Series(combined_mask))
        if inplace:
            self._tbl = res_df._tbl
            return None
        return res_df

    def replace(self, to_replace, value=None, inplace=False):
        """Replace values given in to_replace with value."""
        res_dict = {}
        for c in self.columns:
            if isinstance(to_replace, dict) and c in to_replace:
                res_dict[c] = self[c].replace(to_replace[c])
            else:
                res_dict[c] = self[c].replace(to_replace, value)
        res_df = DataFrame(res_dict, device=self.device)
        if inplace:
            self._tbl = res_df._tbl
            return None
        return res_df

    def astype(self, dtype):
        """Cast DataFrame column(s) to specified dtype."""
        res_dict = {}
        if isinstance(dtype, dict):
            for c in self.columns:
                if c in dtype:
                    res_dict[c] = self[c].astype(dtype[c])
                else:
                    res_dict[c] = self[c]
        else:
            for c in self.columns:
                res_dict[c] = self[c].astype(dtype)
        return DataFrame(res_dict, device=self.device)

    def rename(self, columns=None, inplace=False):
        """Alter column labels."""
        if columns is None or not isinstance(columns, dict):
            return self.copy() if not inplace else None
        res_dict = {}
        for c in self.columns:
            new_name = columns.get(c, c)
            res_dict[str(new_name)] = self[c].to_numpy()
        res_df = DataFrame(res_dict, device=self.device)
        if inplace:
            self._tbl = res_df._tbl
            return None
        return res_df

    def reset_index(self, drop=True, inplace=False):
        """Reset DataFrame index to default sequential integers."""
        return self.copy() if not inplace else None

    def copy(self, deep=True):
        """Return a copy of the DataFrame."""
        return DataFrame({c: self[c].to_numpy().copy() for c in self.columns}, device=self.device)

    def to_records(self, index=False):
        """Convert DataFrame to a NumPy structured record array."""
        cols = [self[c].to_numpy() for c in self.columns]
        dtypes = [(c, cols[i].dtype) for i, c in enumerate(self.columns)]
        n = len(self)
        rec = np.empty(n, dtype=dtypes)
        for c in self.columns:
            rec[c] = self[c].to_numpy()
        return rec

    def __getattr__(self, name):
        if name.startswith("_"):
            raise AttributeError(f"'DataFrame' object has no attribute '{name}'")
        from ..analytics.pandas_compat import is_pandas_compat_enabled, execute_pandas_fallback
        if is_pandas_compat_enabled():
            return lambda *args, **kwargs: execute_pandas_fallback(self, name, *args, **kwargs)
        raise AttributeError(f"'DataFrame' object has no attribute '{name}'")

    # =========================================================================
    # Reductions & Statistics
    # =========================================================================

    def sum(self, device="auto"):
        """Calculate column-wise sum, accelerated via Metal or CPU."""
        return {name: self[name].sum(device=device) for name in self.columns}

    def mean(self, device="auto"):
        """Calculate column-wise mean."""
        return {name: self[name].mean(device=device) for name in self.columns}

    def min(self, device="auto"):
        """Calculate column-wise minimum."""
        return {name: self[name].min(device=device) for name in self.columns}

    def max(self, device="auto"):
        """Calculate column-wise maximum."""
        return {name: self[name].max(device=device) for name in self.columns}

    def var(self, ddof=1, device="auto"):
        """Calculate column-wise variance."""
        return {name: self[name].var(ddof=ddof, device=device) for name in self.columns}

    def std(self, ddof=1, device="auto"):
        """Calculate column-wise standard deviation."""
        return {name: self[name].std(ddof=ddof, device=device) for name in self.columns}

    # =========================================================================
    # Unary Math & Transforms
    # =========================================================================

    def abs(self, device="auto"):
        """Element-wise absolute value across all columns."""
        return DataFrame({name: self[name].abs(device=device) for name in self.columns})

    def sqrt(self, device="auto"):
        """Element-wise square root across all columns."""
        return DataFrame({name: self[name].sqrt(device=device) for name in self.columns})

    def exp(self, device="auto"):
        """Element-wise exponential across all columns."""
        return DataFrame({name: self[name].exp(device=device) for name in self.columns})

    def log(self, device="auto"):
        """Element-wise natural logarithm across all columns."""
        return DataFrame({name: self[name].log(device=device) for name in self.columns})

    def cumsum(self, device="auto"):
        """Cumulative sum down columns."""
        return DataFrame({name: self[name].cumsum(device=device) for name in self.columns})

    def cumprod(self):
        """Cumulative product down columns."""
        return DataFrame({name: self[name].cumprod() for name in self.columns})

    def cummin(self):
        """Cumulative minimum down columns."""
        return DataFrame({name: self[name].cummin() for name in self.columns})

    def cummax(self):
        """Cumulative maximum down columns."""
        return DataFrame({name: self[name].cummax() for name in self.columns})

    def shift(self, periods=1, fill_value=None):
        """Shift columns by desired number of periods."""
        return DataFrame({name: self[name].shift(periods=periods, fill_value=fill_value) for name in self.columns})

    def diff(self, periods=1):
        """First discrete difference across columns."""
        return DataFrame({name: self[name].diff(periods=periods) for name in self.columns})

    def pct_change(self, periods=1):
        """Percentage change across columns."""
        return DataFrame({name: self[name].pct_change(periods=periods) for name in self.columns})

    def rank(self, method="average", ascending=True):
        """Compute numerical data ranks across columns."""
        return DataFrame({name: self[name].rank(method=method, ascending=ascending) for name in self.columns})

    def rolling(self, window, min_periods=None, on=None):
        """Provide rolling window calculations across DataFrame columns or time duration window (e.g. '30s')."""
        if isinstance(window, str):
            from ..analytics.resample import TimeRolling
            return TimeRolling(self, window=window, on=on, min_periods=min_periods)
        return DataFrameRolling(self, window, min_periods)

    def ewm(self, com=None, span=None, halflife=None, alpha=None, min_periods=0, adjust=True, ignore_na=False):
        """Provide exponentially weighted (EW) calculations across DataFrame numeric columns."""
        return DataFrameExponentialMovingWindow(
            self, com=com, span=span, halflife=halflife, alpha=alpha, min_periods=min_periods, adjust=adjust, ignore_na=ignore_na
        )

    def quantile(self, q=0.5, interpolation="linear"):
        """Return values at the given quantile across numeric columns."""
        numeric_cols = [c for c in self.columns if self[c].dtype in (
            _openkl.DataType.Float32, _openkl.DataType.Float64, _openkl.DataType.Int32, _openkl.DataType.Int64, _openkl.DataType.UInt8
        )]
        if isinstance(q, (list, tuple, np.ndarray)):
            data = {c: self[c].quantile(q=q, interpolation=interpolation) for c in numeric_cols}
            return DataFrame(data, device=self.device)
        res = {c: self[c].quantile(q=q, interpolation=interpolation) for c in numeric_cols}
        return Series(list(res.values()), index=list(res.keys()), name="quantile", device=self.device)

    def ffill(self, limit=None):
        """Hardware-accelerated forward fill across all columns."""
        res_dict = {}
        for c in self.columns:
            try:
                res_dict[c] = self[c].ffill(limit=limit)
            except Exception:
                res_dict[c] = self[c]
        return DataFrame(res_dict, device=self.device)

    def bfill(self, limit=None):
        """Hardware-accelerated backward fill across all columns."""
        res_dict = {}
        for c in self.columns:
            try:
                res_dict[c] = self[c].bfill(limit=limit)
            except Exception:
                res_dict[c] = self[c]
        return DataFrame(res_dict, device=self.device)

    def interpolate(self, method="linear"):
        """Hardware-accelerated linear interpolation across numeric columns."""
        res_dict = {}
        for c in self.columns:
            col = self[c]
            if col._col.type() in (
                _openkl.DataType.Float32, _openkl.DataType.Float64,
                _openkl.DataType.Int32, _openkl.DataType.Int64
            ):
                try:
                    res_dict[c] = col.interpolate(method=method)
                except Exception:
                    res_dict[c] = col
            else:
                res_dict[c] = col
        return DataFrame(res_dict, device=self.device)

    # =========================================================================
    # Arithmetic Operator Overloads
    # =========================================================================

    def __add__(self, other):
        if isinstance(other, (int, float, np.number)):
            return DataFrame({col: self[col] + other for col in self.columns})
        elif isinstance(other, DataFrame):
            return DataFrame({col: self[col] + other[col] for col in self.columns})
        elif isinstance(other, Series):
            return DataFrame({col: self[col] + other for col in self.columns})
        return NotImplemented

    def __radd__(self, other):
        return self.__add__(other)

    def __sub__(self, other):
        if isinstance(other, (int, float, np.number)):
            return DataFrame({col: self[col] - other for col in self.columns})
        elif isinstance(other, DataFrame):
            return DataFrame({col: self[col] - other[col] for col in self.columns})
        elif isinstance(other, Series):
            return DataFrame({col: self[col] - other for col in self.columns})
        return NotImplemented

    def __rsub__(self, other):
        if isinstance(other, (int, float, np.number)):
            return DataFrame({col: other - self[col] for col in self.columns})
        return NotImplemented

    def __mul__(self, other):
        if isinstance(other, (int, float, np.number)):
            return DataFrame({col: self[col] * other for col in self.columns})
        elif isinstance(other, DataFrame):
            return DataFrame({col: self[col] * other[col] for col in self.columns})
        elif isinstance(other, Series):
            return DataFrame({col: self[col] * other for col in self.columns})
        return NotImplemented

    def __rmul__(self, other):
        return self.__mul__(other)

    def __truediv__(self, other):
        if isinstance(other, (int, float, np.number)):
            return DataFrame({col: self[col] / other for col in self.columns})
        elif isinstance(other, DataFrame):
            return DataFrame({col: self[col] / other[col] for col in self.columns})
        elif isinstance(other, Series):
            return DataFrame({col: self[col] / other for col in self.columns})
        return NotImplemented

    def __rtruediv__(self, other):
        if isinstance(other, (int, float, np.number)):
            return DataFrame({col: other / self[col] for col in self.columns})
        return NotImplemented

    def __mod__(self, other):
        if isinstance(other, (int, float, np.number)):
            return DataFrame({col: self[col] % other for col in self.columns})
        elif isinstance(other, DataFrame):
            return DataFrame({col: self[col] % other[col] for col in self.columns})
        elif isinstance(other, Series):
            return DataFrame({col: self[col] % other for col in self.columns})
        return NotImplemented

    def __pow__(self, other):
        if isinstance(other, (int, float, np.number)):
            return DataFrame({col: self[col] ** other for col in self.columns})
        elif isinstance(other, DataFrame):
            return DataFrame({col: self[col] ** other[col] for col in self.columns})
        elif isinstance(other, Series):
            return DataFrame({col: self[col] ** other for col in self.columns})
        return NotImplemented

    def __rpow__(self, other):
        if isinstance(other, (int, float, np.number)):
            return DataFrame({col: other ** self[col] for col in self.columns})
        return NotImplemented

    def __neg__(self):
        return DataFrame({col: -self[col] for col in self.columns})

    # =========================================================================
    # Slicing & Exploration
    # =========================================================================

    def head(self, n=5):
        """Return the first n rows, preserving schema and validity."""
        return self.iloc[:n]

    def tail(self, n=5):
        """Return the last n rows, preserving schema and validity."""
        return self.iloc[-n:] if n else self.iloc[:0]

    def to_dict(self, orient="dict"):
        """
        Convert the DataFrame to a dictionary.
        Supports orient='dict' (default), 'list', or 'records'.
        """
        if orient == "list":
            return {name: self[name].to_list() if hasattr(self[name], "to_list") else list(self[name].to_numpy()) for name in self.columns}
        elif orient == "records":
            n = len(self)
            cols = self.columns
            col_data = {c: self[c].to_numpy() for c in cols}
            return [{c: col_data[c][i] for c in cols} for i in range(n)]
        return {name: self[name].to_numpy() for name in self.columns}

    def to_numpy(self):
        """Convert DataFrame numeric columns to a 2D NumPy array."""
        if self.empty:
            return np.empty((0, 0))
        cols = [self[name].to_numpy() for name in self.columns]
        return np.column_stack(cols)

    def to_csv(self, filepath, delimiter=','):
        """Write DataFrame directly to CSV file."""
        from ..storage.io import to_csv
        to_csv(self, filepath, delimiter=delimiter)

    def to_parquet(self, filepath, compression='snappy'):
        """Write DataFrame directly to compressed Parquet file."""
        from ..storage.io import to_parquet
        to_parquet(self, filepath, compression=compression)

    def to_arrow(self):
        """Convert OpenKL DataFrame to PyArrow Table."""
        from ..storage.io import to_arrow
        return to_arrow(self)

    def to_polars(self):
        """Zero-copy convert OpenKL DataFrame to Polars DataFrame."""
        from .interop import to_polars
        return to_polars(self)

    def to_pandas(self):
        """Zero-copy convert OpenKL DataFrame to Pandas DataFrame."""
        from .interop import to_pandas
        return to_pandas(self)

    def to_ipc(self, sink=None, compression=None, format="file"):
        """Serialize OpenKL DataFrame to Apache Arrow / OpenKL IPC format."""
        from .interop import to_ipc
        return to_ipc(self, sink=sink, compression=compression, format=format)

    def to_feather(self, filepath, compression="lz4"):
        """Write OpenKL DataFrame directly to Feather format."""
        from .interop import to_feather
        return to_feather(self, filepath, compression=compression)

    def is_null(self):
        """Return boolean mask DataFrame indicating null values."""
        from .nulls import is_null
        return is_null(self)

    isna = is_null
    isnull = is_null

    def is_not_null(self):
        """Return boolean mask DataFrame indicating valid (non-null) values."""
        from .nulls import is_not_null
        return is_not_null(self)

    notna = is_not_null
    notnull = is_not_null

    def null_count(self):
        """Return dict of null value counts per column."""
        from .nulls import null_count
        return null_count(self)

    def fill_null(self, value=None, strategy=None, method=None):
        """Fill null values with scalar value or strategy."""
        from .nulls import fill_null
        return fill_null(self, value=value, strategy=strategy, method=method)

    fillna = fill_null

    def drop_nulls(self, subset=None, axis=0, how="any"):
        """Drop rows containing null values."""
        from .nulls import drop_nulls
        return drop_nulls(self, subset=subset)

    dropna = drop_nulls

    def groupby_spill(self, by, agg, max_in_memory_keys=10000, num_radix_bits=8, spill_dir="", cleanup_temp=True):
        """Out-of-core spillable GroupBy aggregation with radix partitioning."""
        from ..analytics.groupby_spill import groupby_spill
        return groupby_spill(self, by, agg, max_in_memory_keys=max_in_memory_keys, num_radix_bits=num_radix_bits, spill_dir=spill_dir, cleanup_temp=cleanup_temp)

    @property
    def index(self):
        """Return the index (MultiIndex or list of row labels) of this DataFrame."""
        if hasattr(self, "_multiindex") and self._multiindex is not None:
            return self._multiindex
        if hasattr(self, "_index") and self._index is not None:
            return self._index
        return list(range(len(self)))

    @index.setter
    def index(self, value):
        from .multiindex import MultiIndex
        if isinstance(value, MultiIndex):
            self._multiindex = value
        elif isinstance(value, _openkl.NativeMultiIndex):
            self._multiindex = MultiIndex(value)
        else:
            self._index = value
            self._multiindex = None

    def set_index(self, keys, drop=True):
        """Set the DataFrame index (labels or MultiIndex) using existing columns."""
        from .multiindex import MultiIndex
        key_cols = [keys] if isinstance(keys, str) else list(keys)
        arrays = [self[k].to_list() for k in key_cols]
        mi = MultiIndex.from_arrays(arrays, names=key_cols)

        data = {c: self[c] for c in self.columns if not drop or c not in key_cols}
        from .dataframe import DataFrame
        new_df = DataFrame(data, device=self._device)
        new_df._multiindex = mi
        return new_df

    def reset_index(self, drop=False):
        """Reset the index of the DataFrame."""
        from .dataframe import DataFrame
        if not hasattr(self, "_multiindex") or self._multiindex is None:
            return self
        mi = self._multiindex
        data = {}
        if not drop:
            for l_idx, name in enumerate(mi.names):
                data[name] = mi.get_level_values(l_idx)
        for c in self.columns:
            data[c] = self[c]
        new_df = DataFrame(data, device=self._device)
        new_df._multiindex = None
        return new_df

    def xs(self, key, level=0):
        """Extract cross-section from DataFrame with a MultiIndex."""
        from .multiindex import xs
        return xs(self, key, level=level)

    def unstack(self, level=-1):
        """Pivot a level of the MultiIndex into columns."""
        from .multiindex import unstack
        return unstack(self, level=level)

    def stack(self, columns=None):
        """Pivot specified columns into innermost level of MultiIndex."""
        from .multiindex import stack
        return stack(self, columns=columns)

    def to_sql(self, name, con, if_exists="fail", index=False):
        """Write records stored in a DataFrame to a SQL database."""
        from ..analytics.sql import to_sql
        return to_sql(self, name, con, if_exists=if_exists, index=index)

    def to_spill(self, filepath):
        """Write DataFrame directly to an out-of-core binary spill file (.okls)."""
        _openkl.write_table_spill(self._tbl, str(filepath))

    def to_delta(self, table_uri, mode="append", partition_by=None, storage_options=None):
        """Write DataFrame directly to a Delta Lake table with ACID transaction guarantees."""
        from ..storage.lakehouse import to_delta
        to_delta(self, table_uri, mode=mode, partition_by=partition_by, storage_options=storage_options)

    def to_adbc(self, uri: str, table_name: str, mode: str = "create") -> int:
        """Write DataFrame directly to an ADBC database destination table."""
        from ..storage.adbc import to_adbc
        return to_adbc(self, uri, table_name, mode=mode)

    def melt(self, id_vars=None, value_vars=None, var_name="variable", value_name="value"):
        """Unpivot a DataFrame from wide to long format."""
        from ..analytics.reshape import melt
        return melt(self, id_vars=id_vars, value_vars=value_vars, var_name=var_name, value_name=value_name)

    def unpivot(self, index=None, on=None, variable_name="variable", value_name="value", id_vars=None, value_vars=None, var_name=None):
        """Polars-compatible alias for melt()."""
        from ..analytics.reshape import unpivot
        return unpivot(self, index=index, on=on, variable_name=variable_name, value_name=value_name, id_vars=id_vars, value_vars=value_vars, var_name=var_name)

    def pivot_table(self, index, columns, values, aggfunc="mean", fill_value=0.0):
        """Create a spreadsheet-style pivot table."""
        from ..analytics.reshape import pivot_table
        return pivot_table(self, index=index, columns=columns, values=values, aggfunc=aggfunc, fill_value=fill_value)

    def pivot(self, index, columns, values, fill_value=0.0):
        """Reshape data based on column values."""
        from ..analytics.reshape import pivot
        return pivot(self, index=index, columns=columns, values=values, fill_value=fill_value)

    def explode(self, column, delimiter=","):
        """Explode a delimited string or array column into multiple rows."""
        from ..analytics.reshape import explode
        return explode(self, column=column, delimiter=delimiter)

    def unnest(self, columns, prefix=""):
        """Unnest one or more Struct columns into individual columns."""
        from .nested import unnest
        return unnest(self, columns=columns, prefix=prefix)

    def select(self, *exprs):
        """Evaluate one or more expressions or column projections (Polars-parity df.select)."""
        from ..analytics.expr import select
        return select(self, *exprs)

    def with_columns(self, *exprs):
        """Add or overwrite columns using expressions (Polars-parity df.with_columns)."""
        from ..analytics.expr import with_columns
        return with_columns(self, *exprs)

    def group_by(self, by):
        """Polars-compatible alias for groupby()."""
        return self.groupby(by)

    def merge_into(self, source, on):
        """
        Create an ACID MergeBuilder to execute MERGE INTO (upsert) queries.
        Supports when_matched_update, when_matched_delete, and when_not_matched_insert.
        """
        from ..storage.catalog import MergeBuilder
        return MergeBuilder(target=self, source=source, on=on)

    def iter_batches(self, batch_size=50000):
        """Yield DataFrame chunks of batch_size with constant memory footprint."""
        n = len(self)
        if batch_size <= 0:
            batch_size = 50000
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            indices = np.arange(start, end, dtype=np.uint64)
            yield self.take(indices)

    def lazy(self):
        """
        Convert this eager DataFrame into an OpenKL LazyFrame.
        Enables symbolic query building with projection and predicate pushdown.
        """
        from ..analytics.lazy import LazyFrame, DataFrameScan
        return LazyFrame(DataFrameScan(self))

    # =========================================================================
    # Relational Algebra, Sorting, GroupBy & Joins
    # =========================================================================

    def take(self, indices):
        """Gather rows according to specified row indices."""
        idx_arr = np.ascontiguousarray(indices, dtype=np.uint64)
        tbl = _openkl.take(self._tbl, idx_arr)
        return DataFrame(tbl, device=self.device)

    def argsort(self, by, ascending=True):
        """Return the row indices that would sort this DataFrame by the specified column(s)."""
        by_cols = [by] if isinstance(by, str) else list(by)
        if isinstance(ascending, bool):
            asc_list = [ascending] * len(by_cols)
        else:
            asc_list = list(ascending)
        return np.asarray(_openkl.argsort(self._tbl, by_cols, asc_list), dtype=np.uint64)

    def sort_values(self, by, ascending=True, max_chunk_size=None, temp_dir=""):
        """
        Sort DataFrame by values.
        When max_chunk_size is provided, uses out-of-core External Merge Sort,
        spilling sorted runs to disk with minimal RAM footprint.
        """
        by_cols = [by] if isinstance(by, str) else list(by)
        if isinstance(ascending, bool):
            asc_list = [ascending] * len(by_cols)
        else:
            asc_list = list(ascending)
        if max_chunk_size is not None and len(self) > max_chunk_size:
            tbl = _openkl.external_sort(self._tbl, by_cols, asc_list, int(max_chunk_size), str(temp_dir))
        else:
            tbl = _openkl.sort(self._tbl, by_cols, asc_list)
        return DataFrame(tbl, device=self.device)

    def groupby(self, by):
        """Group DataFrame using a mapper or by a Series of columns."""
        return DataFrameGroupBy(self, by)

    def merge(self, right, on=None, left_on=None, right_on=None, how="inner", suffixes=("_x", "_y"), max_partitions=None, temp_dir="", strategy=None):
        """
        Merge DataFrame with another DataFrame using a high-performance hash join or sorted merge join.
        Supports 'inner', 'left', 'right', 'outer', 'cross', 'semi', and 'anti' joins.
        When max_partitions is set, executes an out-of-core Partitioned Grace Hash Join.
        """
        if not isinstance(right, DataFrame):
            raise TypeError(f"right must be an OpenKL DataFrame, got {type(right)}")

        how_lower = how.lower()
        if how_lower == "cross":
            from ..analytics.join import cross_join
            return cross_join(self, right, suffixes=suffixes)

        if on is not None:
            left_on = on
            right_on = on

        if left_on is None or right_on is None:
            raise ValueError("Must specify either `on` or both `left_on` and `right_on`")

        def single_key(key):
            if isinstance(key, str):
                return key
            if isinstance(key, (list, tuple)):
                if not key or not all(isinstance(name, str) for name in key):
                    raise ValueError("Join keys must be nonempty column names")
                if len(key) == 1:
                    return key[0]
                raise NotImplementedError(
                    "Eager merge supports one key column; use custom.checked_merge for non-null "
                    "composite keys or collect_batches(spill=True) for supported composite joins")
            raise TypeError("Join key must be a column name or a sequence of column names")

        left_on, right_on = single_key(left_on), single_key(right_on)

        if how_lower == "semi":
            from ..analytics.join import semi_join
            return semi_join(self, right, left_on=left_on, right_on=right_on)
        elif how_lower == "anti":
            from ..analytics.join import anti_join
            return anti_join(self, right, left_on=left_on, right_on=right_on)

        if strategy == "sort_merge":
            from ..analytics.join import merge_sorted
            return merge_sorted(self, right, left_on=left_on, right_on=right_on, how=how, suffixes=suffixes)

        if how_lower == "inner":
            join_type = _openkl.JoinType.Inner
        elif how_lower == "left":
            join_type = _openkl.JoinType.Left
        elif how_lower == "right":
            join_type = _openkl.JoinType.Right
        elif how_lower in ("outer", "full"):
            join_type = _openkl.JoinType.Outer
        else:
            raise ValueError(f"Unsupported join type '{how}'. Expected 'inner', 'left', 'right', 'outer', 'cross', 'semi', or 'anti'.")

        if max_partitions is not None:
            tbl = _openkl.external_merge(self._tbl, right._tbl, str(left_on), str(right_on), join_type, suffixes[0], suffixes[1], int(max_partitions), str(temp_dir))
        else:
            tbl = _openkl.merge(self._tbl, right._tbl, str(left_on), str(right_on), join_type, suffixes[0], suffixes[1])
        res = DataFrame(tbl, device=self.device)

        from ..autograd import is_grad_enabled, FilterBackward
        if is_grad_enabled():
            grad_self_cols = [c for c in self.columns if getattr(self[c], "requires_grad", False)]
            grad_right_cols = [c for c in right.columns if getattr(right[c], "requires_grad", False)]
            if grad_self_cols or grad_right_cols:
                left_keys = self[str(left_on)].to_list() if hasattr(self[str(left_on)], "to_list") else list(self[str(left_on)])
                right_keys = right[str(right_on)].to_list() if hasattr(right[str(right_on)], "to_list") else list(right[str(right_on)])
                left_map = {}
                for idx, k in enumerate(left_keys):
                    left_map.setdefault(k, []).append(idx)
                left_indices = []
                right_indices = []
                for r_idx, k in enumerate(right_keys):
                    if k in left_map:
                        for l_idx in left_map[k]:
                            left_indices.append(l_idx)
                            right_indices.append(r_idx)
                left_idx_arr = np.array(left_indices, dtype=np.uint64)
                right_idx_arr = np.array(right_indices, dtype=np.uint64)

                for c in grad_self_cols:
                    out_c = c if c in res.columns else (c + suffixes[0])
                    if out_c in res.columns:
                        res[out_c].requires_grad = True
                        res[out_c]._grad_fn = FilterBackward(self[c], left_idx_arr, len(self))
                for c in grad_right_cols:
                    out_c = c if c in res.columns else (c + suffixes[1])
                    if out_c in res.columns:
                        res[out_c].requires_grad = True
                        res[out_c]._grad_fn = FilterBackward(right[c], right_idx_arr, len(right))
        return res

    def join(self, other, on=None, how="left", lsuffix="", rsuffix="", strategy=None):
        """Join columns with other DataFrame."""
        return self.merge(other, on=on, how=how, suffixes=(lsuffix, rsuffix), strategy=strategy)

    def join_asof(self, other, on, by=None, direction="backward", tolerance=None, allow_exact_matches=True, suffixes=("_x", "_y")):
        """
        Polars & Pandas-parity As-of join aligning asynchronous time/numeric series.
        direction: 'backward' (default), 'forward', or 'nearest'
        tolerance: maximum difference (e.g. '1s', '50ms', 1.5)
        allow_exact_matches: whether exact matches are permitted
        """
        from ..analytics.join import join_asof
        return join_asof(self, other, on=on, by=by, direction=direction, tolerance=tolerance, allow_exact_matches=allow_exact_matches, suffixes=suffixes)

    def merge_asof(self, right, on, by=None, direction="backward", tolerance=None, allow_exact_matches=True, suffixes=("_x", "_y")):
        """
        High-performance as-of join aligning asynchronous time series.
        direction: 'backward' (default), 'forward', or 'nearest'
        tolerance: maximum difference (e.g. '1s', '500ms', 1000000000)
        """
        return self.join_asof(right, on=on, by=by, direction=direction, tolerance=tolerance, allow_exact_matches=allow_exact_matches, suffixes=suffixes)

    def resample(self, rule, on=None, closed="left", label="left"):
        """
        Resample time-series data using bucketing and high-throughput GroupBy aggregations.
        rule: frequency string (e.g. '1s', '5min', '1h', '1D')
        on: timestamp column name (defaults to first timestamp column)
        closed: 'left' or 'right'
        label: 'left' or 'right'
        """
        from ..analytics.resample import Resampler
        return Resampler(self, rule=rule, on=on, closed=closed, label=label)

    # =========================================================================
    # Partitioning & Distributed
    # =========================================================================

    def split(self, num_partitions):
        """Split the DataFrame into ``num_partitions`` contiguous row-slice DataFrames.

        Returns a list of DataFrames whose concatenation equals the original.
        """
        from ..distributed.partitioning import row_slice_partition
        pset = row_slice_partition(self, num_partitions)
        return [p.df for p in pset]

    def repartition(self, num_partitions, by=None, strategy="row_slice"):
        """Re-partition the DataFrame.

        Parameters
        ----------
        num_partitions : int
            Target number of partitions.
        by : str, optional
            Column name for hash-based partitioning.
        strategy : str
            ``"row_slice"`` (default), ``"hash"``, or ``"round_robin"``.

        Returns
        -------
        PartitionSet
            An ordered collection of ``Partition`` objects.
        """
        from ..distributed.partitioning import row_slice_partition, hash_partition, round_robin_partition
        if strategy == "hash" or by is not None:
            if by is None:
                raise ValueError("'by' column is required for hash partitioning")
            return hash_partition(self, by, num_partitions)
        elif strategy == "round_robin":
            return round_robin_partition(self, num_partitions)
        return row_slice_partition(self, num_partitions)

    def distributed(self, num_partitions=4, strategy="row_slice", key_column=None):
        """Create a ``DistributedDataFrame`` from this DataFrame.

        Requires ``ray`` to be installed and a cluster to be initialised
        (see ``openkl.distributed.init_cluster``).
        """
        from ..distributed.cluster import DistributedDataFrame
        return DistributedDataFrame.from_dataframe(
            self, num_partitions=num_partitions,
            strategy=strategy, key_column=key_column,
        )

    def __repr__(self):
        return self._tbl.to_string(10)


    def _repr_html_(self):
        """Render a clean HTML table representation in Jupyter Notebooks (Pandas-compatible styling)."""
        if self.empty:
            return "<em>Empty DataFrame</em>"

        show_rows = min(len(self), 10)
        html = [
            "<div>",
            "<style scoped>",
            "    .dataframe tbody tr th:only-of-type { vertical-align: middle; }",
            "    .dataframe tbody tr th { vertical-align: top; }",
            "    .dataframe thead th { text-align: right; font-weight: 600; }",
            "    .dataframe th, .dataframe td { padding: 6px 12px; }",
            "</style>",
            "<table border=\"1\" class=\"dataframe\">",
            "  <thead>",
            "    <tr style=\"text-align: right;\">",
            "      <th></th>"
        ]

        for col in self.columns:
            html.append(f"      <th>{col}</th>")
        html.append("    </tr>")
        html.append("  </thead>")
        html.append("  <tbody>")

        for r in range(show_rows):
            html.append("    <tr>")
            html.append(f"      <th>{r}</th>")
            for col in self.columns:
                val = self[col].to_numpy()[r]
                if isinstance(val, (float, np.floating)):
                    val_str = f"{val:.4g}" if abs(val) < 1e6 else f"{val:.2e}"
                else:
                    val_str = str(val)
                html.append(f"      <td>{val_str}</td>")
            html.append("    </tr>")

        html.append("  </tbody>")
        html.append("</table>")
        if len(self) > show_rows:
            html.append(f"<p>{len(self)} rows × {len(self.columns)} columns (showing first {show_rows})</p>")
        else:
            html.append(f"<p>{len(self)} rows × {len(self.columns)} columns</p>")
        html.append("</div>")
        return "\n".join(html)

    # =========================================================================
    # JIT UDF Compilation & Row-wise Transforms
    # =========================================================================

    def apply(self, func_or_expr, axis=1, columns=None, engine="auto", out_dtype="float64", fastmath=True, parallel=True):
        """Apply a custom function or MSL expression across DataFrame rows or columns with JIT acceleration.

        Parameters
        ----------
        func_or_expr : callable or str
            Function or MSL expression.
        axis : int, default 1
            1 for row-wise execution, 0 for column-wise execution.
        columns : sequence of str, optional
            Columns to pass to the function. If None, uses all columns.
        engine : str, default 'auto'
            'auto', 'metal', 'numba', or 'cpu'.
        out_dtype : str, default 'float64'
            Result dtype.
        """
        if axis == 1:
            from ..compute.jit import apply_dataframe_rows
            return apply_dataframe_rows(self, func_or_expr, columns=columns, engine=engine, out_dtype=out_dtype, fastmath=fastmath, parallel=parallel)
        elif axis == 0:
            res_dict = {}
            for col in (columns or self.columns):
                res_dict[col] = self[col].apply(func_or_expr, engine=engine, out_dtype=out_dtype, fastmath=fastmath, parallel=parallel)
            return DataFrame(res_dict)
        else:
            raise ValueError("axis must be 0 or 1")

    def map_rows(self, func, columns=None, engine="auto", out_dtype="float64"):
        """Map a function over rows with JIT acceleration."""
        return self.apply(func, axis=1, columns=columns, engine=engine, out_dtype=out_dtype)

    def apply_metal(self, msl_expr, columns=None, out_dtype="float32"):
        """Execute a dynamic Metal Shading Language (MSL) expression on GPU across columns."""
        return self.apply(msl_expr, axis=1, columns=columns, engine="metal", out_dtype=out_dtype)

    # =========================================================================
    # Multi-GPU Parallelism & Device Orchestration
    # =========================================================================

    def scatter(self, num_devices: int):
        """Scatter this DataFrame across multiple device chunks for data-parallel execution."""
        from ..compute.multi_gpu import scatter
        return scatter(self, num_devices)

    @classmethod
    def gather(cls, dataframes):
        """Gather and concatenate a sequence of scattered DataFrames."""
        from ..compute.multi_gpu import gather
        return gather(dataframes)

    # =========================================================================
    # GPUDirect Storage (GDS) & NVMe Direct Streaming
    # =========================================================================

    def to_nvme(self, filepath: str):
        """Save this DataFrame to NVMe direct streaming binary format."""
        from ..storage.nvme_stream import write_nvme
        write_nvme(filepath, self)

    # =========================================================================
    # AI & LLM Native Vector Analytics
    # =========================================================================

    def top_k_vector(
        self,
        vector_col: str,
        query: Any,
        k: int = 10,
        metric: str = "cosine",
        filter: Optional[Any] = None,
        device: str = "auto",
    ):
        """Hardware-accelerated Top-K vector retrieval over embeddings.

        Evaluates cosine similarity, dot product, or L2 distance and returns a
        sub-DataFrame of the Top-K rows with a similarity score column attached.
        Check profiler events for the device that actually ran.
        """
        from ..ai.vector import _ensure_float_list
        from .series import Series, _parse_device
        if vector_col not in self.columns:
            raise KeyError(f"Column '{vector_col}' not found in DataFrame")

        col = self[vector_col]._col
        q_list = _ensure_float_list(query)
        dev = _parse_device(device)

        filter_mask = None
        if filter is not None:
            if isinstance(filter, Series):
                filter_mask = filter._col
            elif isinstance(filter, _openkl.Column):
                filter_mask = filter

        results = _openkl.vector_top_k(col, q_list, int(k), str(metric).lower(), filter_mask, dev)
        if not results:
            empty_df = self.head(0)
            empty_df["score"] = Series([], dtype=np.float32)
            return empty_df

        matched_indices = np.array([r["index"] for r in results], dtype=np.uint64)
        scores = [r["score"] for r in results]

        gathered_tbl = _openkl.take(self._tbl, matched_indices)
        res_df = DataFrame(gathered_tbl, device=self._device)
        score_name = "similarity" if str(metric).lower() in ("cosine", "cos") else "score"
        res_df[score_name] = Series(np.array(scores, dtype=np.float32), name=score_name)
        return res_df

    def create_vector_index(self, vector_col: str, metric: str = "cosine", index_type: str = "ivf", nlist: int = 16):
        """Build an integrated IVF-Flat / HNSW vector index over a vector column."""
        from ..ai.vector import VectorIndex
        return VectorIndex(self[vector_col], metric=metric, index_type=index_type, nlist=nlist)

    @property
    def geo(self):
        """GeoSpatial accessor for geodesic distance, radius filtering, and PIP containment."""
        from ..extensions.geo import GeoAccessor
        return GeoAccessor(self)

    def spatial_join(
        self,
        other: "DataFrame",
        left_on: tuple = ("lat", "lon"),
        right_on: tuple = ("lat", "lon"),
        max_distance_km: float = 1.0,
        how: str = "inner"
    ) -> "DataFrame":
        """High-Performance Spatial Join joining two DataFrames where geodesic distance <= max_distance_km."""
        from ..extensions.geo import spatial_join
        return spatial_join(self, other, left_on=left_on, right_on=right_on, max_distance_km=max_distance_km, how=how)

    @property
    def ml(self):
        """Machine learning and feature preprocessing accessor."""
        from ..ai.ml import MLAccessor
        return MLAccessor(self)

    def to_torch(self, device: str = "cpu"):
        """Zero-copy export of numeric columns into a PyTorch Tensor."""
        from ..ai.ml import to_torch
        return to_torch(self, device=device)

    def to_jax(self):
        """Zero-copy export of numeric columns into a JAX array."""
        from ..ai.ml import to_jax
        return to_jax(self)

    def to_dlpack(self, stream=None, max_version=None, dl_device=None, copy=None):
        """Zero-copy export to DLPack capsule."""
        from ..ai.ml import to_dlpack
        return to_dlpack(self)

    def __dlpack__(self, stream=None, max_version=None, dl_device=None, copy=None):
        """Standard Python Array API DLPack export protocol."""
        return self.to_dlpack(stream=stream, max_version=max_version, dl_device=dl_device, copy=copy)

    def __dlpack_device__(self):
        """Standard Python Array API DLPack device inquiry protocol."""
        return (1, 0)

    def __arrow_c_array__(self, requested_schema=None):
        """Standard Apache Arrow C Data Interface PyCapsule export protocol (Struct Array / RecordBatch)."""
        return _openkl.export_table_to_c_array_capsule(self._tbl)

    def __arrow_c_stream__(self, requested_schema=None):
        """Standard Apache Arrow C Stream Interface PyCapsule export protocol."""
        return _openkl.export_table_to_c_stream_capsule(self._tbl)

    def to_arrow(self):
        """Export DataFrame to PyArrow Table via zero-copy PyCapsules."""
        from .c_data import to_arrow
        return to_arrow(self)

    @classmethod
    def from_arrow(cls, arrow_obj, device: str = "cpu") -> "DataFrame":
        """Import DataFrame from PyArrow Table/RecordBatch or any object implementing Arrow PyCapsule protocols."""
        from .c_data import from_arrow
        res = from_arrow(arrow_obj, device=device)
        if isinstance(res, DataFrame):
            return res
        elif hasattr(res, "to_frame"):
            return res.to_frame()
        raise TypeError(f"Cannot convert {type(arrow_obj)} to DataFrame")

    @property
    def graph(self):
        """Columnar graph analytics accessor."""
        from ..extensions.graph import GraphAccessor
        return GraphAccessor(self)

    def to_wasm(self, title: str = "OpenKL Wasm Dashboard") -> str:
        """Generate standalone interactive HTML/JS/WebAssembly dashboard."""
        from ..extensions.wasm import WasmEngine
        return WasmEngine.to_dashboard_html(self, title=title)

    @property
    def crypto(self):
        """Hardware-accelerated encryption & differential privacy accessor."""
        from ..extensions.crypto import CryptoAccessor
        return CryptoAccessor(self)

    @property
    def ts(self):
        """Time-series forecasting & anomaly detection accessor."""
        from ..extensions.ts import TimeSeriesAccessor
        return TimeSeriesAccessor(self)

    @property
    def media(self):
        """Multi-modal columnar media accessor."""
        from ..extensions.media import MediaAccessor
        return MediaAccessor(self)

    @property
    def nlq(self):
        """Natural language to GPU SQL query accessor."""
        from ..extensions.nlq import NLQAccessor
        return NLQAccessor(self)

    @property
    def ivm(self):
        """Incremental View Maintenance (IVM) accessor for continuous materialized views."""
        from ..extensions.ivm import IVMAccessor
        return IVMAccessor(self)

    def create_materialized_view(self, name: str, group_by=None, aggs=None, base_table_name: str = "df"):
        """Create and populate an incremental materialized view from this DataFrame."""
        return self.ivm.create_view(name, group_by=group_by, aggs=aggs, base_table_name=base_table_name)

    @property
    def dl(self):
        """Deep learning zero-copy DataLoader accessor."""
        from ..ai.dl import DLAccessor
        return DLAccessor(self)

    def to_dataloader(
        self,
        batch_size: int = 256,
        feature_cols=None,
        label_col=None,
        shuffle: bool = False,
        seed: int = 42,
        drop_last: bool = False,
        prefetch_factor: int = 2,
        rank: int = 0,
        world_size: int = 1,
        device=None,
        as_torch: bool = True,
    ):
        """Export DataFrame as a high-performance zero-copy streaming DataLoader."""
        from ..ai.dl import DataLoader
        return DataLoader(
            df=self,
            batch_size=batch_size,
            feature_cols=feature_cols,
            label_col=label_col,
            shuffle=shuffle,
            seed=seed,
            drop_last=drop_last,
            prefetch_factor=prefetch_factor,
            rank=rank,
            world_size=world_size,
            device=device,
            as_torch=as_torch,
        )

    @property
    def codegen(self):
        """JIT dynamic kernel and shader code generation accessor."""
        from ..compute.codegen import CodeGenAccessor
        return CodeGenAccessor(self)

    def fused_pipeline(
        self,
        projections,
        filter_condition=None,
        aggregates=None,
        target="auto",
    ):
        """Execute a fused JIT shader pipeline in a single pass over device memory."""
        return self.codegen.fused(
            projections=projections,
            filter_condition=filter_condition,
            aggregates=aggregates,
            target=target,
        )

    @property
    def web(self):
        """Zero-Copy WebGPU and WebAssembly browser lakehouse accessor."""
        from ..extensions.web import WebAccessor
        return WebAccessor(self)

    def export_web_viewer(
        self,
        output_path=None,
        title="OpenKL In-Browser Lakehouse",
        enable_webgpu=True,
        enable_wasm_simd=True,
        page_size=50,
        theme="dark",
        include_charts=True,
    ):
        """Export DataFrame as a standalone interactive HTML5+WebGPU+Wasm dashboard."""
        return self.web.export_html(
            output_path=output_path,
            title=title,
            enable_webgpu=enable_webgpu,
            enable_wasm_simd=enable_wasm_simd,
            page_size=page_size,
            theme=theme,
            include_charts=include_charts,
        )

    @property
    def consensus(self):
        """Distributed Consensus & Multi-Master ACID Metadata Coordinator accessor."""
        from ..distributed.consensus import ConsensusAccessor
        return ConsensusAccessor(self)

    @property
    def h3(self):
        """Vectorized Geospatial H3 / S2 Hierarchical Hexagonal Indexing accessor."""
        from ..extensions.h3 import H3Accessor
        return H3Accessor(self)

    @property
    def codec(self):
        """Hardware-Accelerated Dynamic Codec & Compressed Execution accessor."""
        from ..extensions.codec import CodecAccessor
        return CodecAccessor(self)

    @property
    def tuner(self):
        """Autonomous Workload Auto-Tuner & Self-Driving Secondary Indices accessor."""
        from ..analytics.tuner import TunerAccessor
        return TunerAccessor(self)

    @property
    def rag(self):
        """Real-Time Vector Similarity Search & GPU Hybrid RAG Indexing accessor."""
        from ..ai.rag import RAGAccessor
        return RAGAccessor(self)

    @property
    def adbc(self):
        """Zero-Copy Arrow Database Connectivity (ADBC) accessor."""
        from ..storage.adbc import ADBCAccessor
        return ADBCAccessor(self)

    @property
    def reshape(self):
        """High-Performance Reshaping, Pivoting & Unpivoting accessor."""
        from ..analytics.reshape import ReshapeAccessor
        return ReshapeAccessor(self)

    @property
    def plot(self):
        """Hardware-Accelerated OpenKL Visualization Accessor."""
        from ..plot_accessor import PlotAccessor
        return PlotAccessor(self)

def _parse_agg_type(name):
    name = str(name).lower()
    if name in ("sum", "add"):
        return _openkl.AggType.Sum
    elif name in ("mean", "avg", "average"):
        return _openkl.AggType.Mean
    elif name in ("count", "len"):
        return _openkl.AggType.Count
    elif name in ("min", "minimum"):
        return _openkl.AggType.Min
    elif name in ("max", "maximum"):
        return _openkl.AggType.Max
    elif name in ("std", "stddev"):
        return _openkl.AggType.Std
    elif name in ("var", "variance"):
        return _openkl.AggType.Var
    raise ValueError(f"Unknown aggregation function: {name}")

class DataFrameGroupBy:
    """Grouped DataFrame supporting vectorized split-apply-combine aggregations."""
    def __init__(self, df, by):
        self.df = df
        if isinstance(by, str):
            self.by = [by]
        else:
            self.by = list(by)
        self._gb = _openkl.GroupBy(df._tbl, self.by)

    @property
    def ngroups(self):
        return self._gb.num_groups

    def __getitem__(self, item):
        if isinstance(item, str):
            return SeriesGroupBy(self.df, self.by, item, self._gb)
        elif isinstance(item, (list, tuple)):
            selected_cols = self.by + [c for c in item if c not in self.by]
            return DataFrameGroupBy(self.df[selected_cols], self.by)
        raise TypeError(f"Invalid column key: {type(item)}")

    def agg(self, *args, **kwargs):
        """
        Aggregate grouped DataFrame using expressions or standard aggregations.
        Supports both Polars-style Expressions (df.group_by("k").agg([col("v").sum(), col("v").mean()]))
        and Pandas-style dicts/strings (df.groupby("k").agg({"v": "sum"})).
        """
        # Flatten list if passed as [expr1, expr2] or as expr1, expr2
        flat_args = []
        for a in args:
            if isinstance(a, (list, tuple)):
                flat_args.extend(a)
            else:
                flat_args.append(a)

        from ..analytics.expr import Expr
        if flat_args and any(isinstance(x, Expr) for x in flat_args):
            cpp_exprs = [x.to_cpp_expr() for x in flat_args]
            res_tbl = _openkl.table_group_by_agg(self.df._tbl, self.by, cpp_exprs)
            return DataFrame(res_tbl)

        arg = flat_args[0] if flat_args else kwargs
        pairs = []
        if isinstance(arg, str):
            agg_type = _parse_agg_type(arg)
            for c in self.df.columns:
                if c not in self.by:
                    pairs.append((c, agg_type))
        elif isinstance(arg, (list, tuple)):
            for op in arg:
                agg_type = _parse_agg_type(op)
                for c in self.df.columns:
                    if c not in self.by:
                        pairs.append((c, agg_type))
        elif isinstance(arg, dict):
            for col, ops in arg.items():
                if isinstance(ops, str):
                    pairs.append((col, _parse_agg_type(ops)))
                elif isinstance(ops, (list, tuple)):
                    for op in ops:
                        pairs.append((col, _parse_agg_type(op)))
                else:
                    raise TypeError(f"Invalid aggregation for column {col}: {ops}")
        else:
            raise TypeError(f"Unsupported aggregation specification: {type(arg)}")

        tbl = self._gb.agg(pairs)
        return DataFrame(tbl, device=self.df.device)

    def sum(self):
        res = DataFrame(self._gb.sum(), device=self.df.device)
        from ..autograd import is_grad_enabled, GroupBySumBackward
        if is_grad_enabled():
            grad_cols = [c for c in self.df.columns if c not in self.by and getattr(self.df[c], "requires_grad", False)]
            if grad_cols:
                by_cols = self.by
                by_vals = self.df[by_cols[0]].to_list() if hasattr(self.df[by_cols[0]], "to_list") else list(self.df[by_cols[0]])
                unique_keys, group_ids = np.unique(by_vals, return_inverse=True)
                for c in grad_cols:
                    if c in res.columns:
                        res[c].requires_grad = True
                        res[c]._grad_fn = GroupBySumBackward(self.df[c], group_ids, len(unique_keys))
        return res

    def mean(self):
        res = DataFrame(self._gb.mean(), device=self.df.device)
        from ..autograd import is_grad_enabled, GroupByMeanBackward
        if is_grad_enabled():
            grad_cols = [c for c in self.df.columns if c not in self.by and getattr(self.df[c], "requires_grad", False)]
            if grad_cols:
                by_cols = self.by
                by_vals = self.df[by_cols[0]].to_list() if hasattr(self.df[by_cols[0]], "to_list") else list(self.df[by_cols[0]])
                unique_keys, group_ids = np.unique(by_vals, return_inverse=True)
                group_counts = np.bincount(group_ids)
                for c in grad_cols:
                    if c in res.columns:
                        res[c].requires_grad = True
                        res[c]._grad_fn = GroupByMeanBackward(self.df[c], group_ids, group_counts)
        return res

    def min(self):
        return DataFrame(self._gb.min(), device=self.df.device)

    def max(self):
        return DataFrame(self._gb.max(), device=self.df.device)

    def count(self):
        return DataFrame(self._gb.count(), device=self.df.device)

    def std(self):
        return DataFrame(self._gb.std(), device=self.df.device)

    def var(self):
        return DataFrame(self._gb.var(), device=self.df.device)

    def shift(self, periods=1, fill_value=None):
        fill = float("nan") if fill_value is None else float(fill_value)
        data = {}
        for c in self.df.columns:
            if c not in self.by:
                data[c] = Series(self._gb.shift(c, int(periods), fill), name=c)
            else:
                data[c] = self.df[c]
        return DataFrame(data)

    def diff(self, periods=1):
        data = {}
        for c in self.df.columns:
            if c not in self.by:
                data[c] = Series(self._gb.diff(c, int(periods)), name=c)
            else:
                data[c] = self.df[c]
        return DataFrame(data)

    def pct_change(self, periods=1):
        data = {}
        for c in self.df.columns:
            if c not in self.by:
                data[c] = Series(self._gb.pct_change(c, int(periods)), name=c)
            else:
                data[c] = self.df[c]
        return DataFrame(data)

    def cumsum(self):
        data = {}
        for c in self.df.columns:
            if c not in self.by:
                data[c] = Series(self._gb.cumsum(c), name=c)
            else:
                data[c] = self.df[c]
        return DataFrame(data)

    def cumprod(self):
        data = {}
        for c in self.df.columns:
            if c not in self.by:
                data[c] = Series(self._gb.cumprod(c), name=c)
            else:
                data[c] = self.df[c]
        return DataFrame(data)

    def cummin(self):
        data = {}
        for c in self.df.columns:
            if c not in self.by:
                data[c] = Series(self._gb.cummin(c), name=c)
            else:
                data[c] = self.df[c]
        return DataFrame(data)

    def cummax(self):
        data = {}
        for c in self.df.columns:
            if c not in self.by:
                data[c] = Series(self._gb.cummax(c), name=c)
            else:
                data[c] = self.df[c]
        return DataFrame(data)

    def rank(self, method="average", ascending=True):
        data = {}
        for c in self.df.columns:
            if c not in self.by:
                data[c] = Series(self._gb.rank(c, str(method).lower(), bool(ascending)), name=c)
            else:
                data[c] = self.df[c]
        return DataFrame(data)

    def rolling(self, window, min_periods=None):
        return GroupedRolling(self, window, min_periods)


class SeriesGroupBy:
    """Grouped single column supporting aggregations."""
    def __init__(self, df, by, target_col, gb=None):
        self.df = df
        self.by = by
        self.target_col = target_col
        self._gb = gb if gb is not None else _openkl.GroupBy(df._tbl, by)

    def agg(self, arg):
        if isinstance(arg, str):
            pairs = [(self.target_col, _parse_agg_type(arg))]
        elif isinstance(arg, (list, tuple)):
            pairs = [(self.target_col, _parse_agg_type(op)) for op in arg]
        else:
            raise TypeError(f"Unsupported aggregation: {arg}")
        tbl = self._gb.agg(pairs)
        return DataFrame(tbl, device=self.df.device)

    def sum(self):
        res = self.agg("sum")
        target_name = f"{self.target_col}_sum" if f"{self.target_col}_sum" in res.columns else (self.target_col if self.target_col in res.columns else res.columns[-1])
        out_s = res[target_name]
        from ..autograd import is_grad_enabled, GroupBySumBackward
        target_s = self.df[self.target_col]
        if is_grad_enabled() and getattr(target_s, "requires_grad", False):
            by_cols = self.by if isinstance(self.by, (list, tuple)) else [self.by]
            by_vals = self.df[by_cols[0]].to_list() if hasattr(self.df[by_cols[0]], "to_list") else list(self.df[by_cols[0]])
            unique_keys, group_ids = np.unique(by_vals, return_inverse=True)
            out_s.requires_grad = True
            out_s._grad_fn = GroupBySumBackward(target_s, group_ids, len(unique_keys))
        return out_s

    def mean(self):
        res = self.agg("mean")
        target_name = f"{self.target_col}_mean" if f"{self.target_col}_mean" in res.columns else (self.target_col if self.target_col in res.columns else res.columns[-1])
        out_s = res[target_name]
        from ..autograd import is_grad_enabled, GroupByMeanBackward
        target_s = self.df[self.target_col]
        if is_grad_enabled() and getattr(target_s, "requires_grad", False):
            by_cols = self.by if isinstance(self.by, (list, tuple)) else [self.by]
            by_vals = self.df[by_cols[0]].to_list() if hasattr(self.df[by_cols[0]], "to_list") else list(self.df[by_cols[0]])
            unique_keys, group_ids = np.unique(by_vals, return_inverse=True)
            group_counts = np.bincount(group_ids)
            out_s.requires_grad = True
            out_s._grad_fn = GroupByMeanBackward(target_s, group_ids, group_counts)
        return out_s

    def min(self):
        return self.agg("min")

    def max(self):
        return self.agg("max")

    def count(self):
        return self.agg("count")

    def std(self):
        return self.agg("std")

    def var(self):
        return self.agg("var")

    def shift(self, periods=1, fill_value=None):
        fill = float("nan") if fill_value is None else float(fill_value)
        return Series(self._gb.shift(self.target_col, int(periods), fill), name=self.target_col)

    def diff(self, periods=1):
        return Series(self._gb.diff(self.target_col, int(periods)), name=self.target_col)

    def pct_change(self, periods=1):
        return Series(self._gb.pct_change(self.target_col, int(periods)), name=self.target_col)

    def cumsum(self):
        return Series(self._gb.cumsum(self.target_col), name=self.target_col)

    def cumprod(self):
        return Series(self._gb.cumprod(self.target_col), name=self.target_col)

    def cummin(self):
        return Series(self._gb.cummin(self.target_col), name=self.target_col)

    def cummax(self):
        return Series(self._gb.cummax(self.target_col), name=self.target_col)

    def rank(self, method="average", ascending=True):
        return Series(self._gb.rank(self.target_col, str(method).lower(), bool(ascending)), name=self.target_col)

    def rolling(self, window, min_periods=None):
        return GroupedRolling(self, window, min_periods, target_col=self.target_col)


class DataFrameRolling:
    """Sliding window calculations across DataFrame columns."""
    def __init__(self, df, window, min_periods=None):
        self._df = df
        self._window = int(window)
        self._min_periods = int(min_periods) if min_periods is not None else 0

    def mean(self):
        data = {}
        for c in self._df.columns:
            s = self._df[c]
            if s.dtype in (_openkl.DataType.Float32, _openkl.DataType.Float64, _openkl.DataType.Int32, _openkl.DataType.Int64, _openkl.DataType.UInt8):
                data[c] = s.rolling(self._window, self._min_periods).mean()
        return DataFrame(data, device=self._df.device)

    def sum(self):
        data = {}
        for c in self._df.columns:
            s = self._df[c]
            if s.dtype in (_openkl.DataType.Float32, _openkl.DataType.Float64, _openkl.DataType.Int32, _openkl.DataType.Int64, _openkl.DataType.UInt8):
                data[c] = s.rolling(self._window, self._min_periods).sum()
        return DataFrame(data, device=self._df.device)

    def min(self):
        data = {}
        for c in self._df.columns:
            s = self._df[c]
            if s.dtype in (_openkl.DataType.Float32, _openkl.DataType.Float64, _openkl.DataType.Int32, _openkl.DataType.Int64, _openkl.DataType.UInt8):
                data[c] = s.rolling(self._window, self._min_periods).min()
        return DataFrame(data, device=self._df.device)

    def max(self):
        data = {}
        for c in self._df.columns:
            s = self._df[c]
            if s.dtype in (_openkl.DataType.Float32, _openkl.DataType.Float64, _openkl.DataType.Int32, _openkl.DataType.Int64, _openkl.DataType.UInt8):
                data[c] = s.rolling(self._window, self._min_periods).max()
        return DataFrame(data, device=self._df.device)

    def std(self, ddof=1):
        data = {}
        for c in self._df.columns:
            s = self._df[c]
            if s.dtype in (_openkl.DataType.Float32, _openkl.DataType.Float64, _openkl.DataType.Int32, _openkl.DataType.Int64, _openkl.DataType.UInt8):
                data[c] = s.rolling(self._window, self._min_periods).std(ddof)
        return DataFrame(data, device=self._df.device)

    def var(self, ddof=1):
        data = {}
        for c in self._df.columns:
            s = self._df[c]
            if s.dtype in (_openkl.DataType.Float32, _openkl.DataType.Float64, _openkl.DataType.Int32, _openkl.DataType.Int64, _openkl.DataType.UInt8):
                data[c] = s.rolling(self._window, self._min_periods).var(ddof)
        return DataFrame(data, device=self._df.device)

    def quantile(self, quantile=0.5, interpolation="linear"):
        data = {}
        for c in self._df.columns:
            s = self._df[c]
            if s.dtype in (_openkl.DataType.Float32, _openkl.DataType.Float64, _openkl.DataType.Int32, _openkl.DataType.Int64, _openkl.DataType.UInt8):
                data[c] = s.rolling(self._window, self._min_periods).quantile(quantile, interpolation)
        return DataFrame(data, device=self._df.device)

class DataFrameExponentialMovingWindow:
    """Exponential weighted moving window calculations across DataFrame columns."""
    def __init__(self, df, com=None, span=None, halflife=None, alpha=None, min_periods=0, adjust=True, ignore_na=False):
        self._df = df
        self._kwargs = dict(com=com, span=span, halflife=halflife, alpha=alpha, min_periods=min_periods, adjust=adjust, ignore_na=ignore_na)

    def mean(self):
        data = {}
        for c in self._df.columns:
            s = self._df[c]
            if s.dtype in (_openkl.DataType.Float32, _openkl.DataType.Float64, _openkl.DataType.Int32, _openkl.DataType.Int64, _openkl.DataType.UInt8):
                data[c] = s.ewm(**self._kwargs).mean()
        return DataFrame(data, device=self._df.device)

    def var(self, bias=False):
        data = {}
        for c in self._df.columns:
            s = self._df[c]
            if s.dtype in (_openkl.DataType.Float32, _openkl.DataType.Float64, _openkl.DataType.Int32, _openkl.DataType.Int64, _openkl.DataType.UInt8):
                data[c] = s.ewm(**self._kwargs).var(bias=bias)
        return DataFrame(data, device=self._df.device)

    def std(self, bias=False):
        data = {}
        for c in self._df.columns:
            s = self._df[c]
            if s.dtype in (_openkl.DataType.Float32, _openkl.DataType.Float64, _openkl.DataType.Int32, _openkl.DataType.Int64, _openkl.DataType.UInt8):
                data[c] = s.ewm(**self._kwargs).std(bias=bias)
        return DataFrame(data, device=self._df.device)


class GroupedRolling:
    """Sliding window calculations across partitioned groups."""
    def __init__(self, gb, window, min_periods=None, target_col=None):
        self._gb = gb
        self._window = int(window)
        self._min_periods = int(min_periods) if min_periods is not None else 0
        self._target_col = target_col

    def mean(self):
        if self._target_col:
            col = self._gb._gb.rolling_mean(self._target_col, self._window, self._min_periods)
            return Series(col, name=self._target_col)
        data = {}
        for c in self._gb.df.columns:
            if c not in self._gb.by:
                col = self._gb._gb.rolling_mean(c, self._window, self._min_periods)
                data[c] = Series(col, name=c)
            else:
                data[c] = self._gb.df[c]
        return DataFrame(data)

    def sum(self):
        if self._target_col:
            col = self._gb._gb.rolling_sum(self._target_col, self._window, self._min_periods)
            return Series(col, name=self._target_col)
        data = {}
        for c in self._gb.df.columns:
            if c not in self._gb.by:
                col = self._gb._gb.rolling_sum(c, self._window, self._min_periods)
                data[c] = Series(col, name=c)
            else:
                data[c] = self._gb.df[c]
        return DataFrame(data)

    def min(self):
        if self._target_col:
            col = self._gb._gb.rolling_min(self._target_col, self._window, self._min_periods)
            return Series(col, name=self._target_col)
        data = {}
        for c in self._gb.df.columns:
            if c not in self._gb.by:
                col = self._gb._gb.rolling_min(c, self._window, self._min_periods)
                data[c] = Series(col, name=c)
            else:
                data[c] = self._gb.df[c]
        return DataFrame(data)

    def max(self):
        if self._target_col:
            col = self._gb._gb.rolling_max(self._target_col, self._window, self._min_periods)
            return Series(col, name=self._target_col)
        data = {}
        for c in self._gb.df.columns:
            if c not in self._gb.by:
                col = self._gb._gb.rolling_max(c, self._window, self._min_periods)
                data[c] = Series(col, name=c)
            else:
                data[c] = self._gb.df[c]
        return DataFrame(data)

    def std(self, ddof=1):
        if self._target_col:
            col = self._gb._gb.rolling_std(self._target_col, self._window, self._min_periods, int(ddof))
            return Series(col, name=self._target_col)
        data = {}
        for c in self._gb.df.columns:
            if c not in self._gb.by:
                col = self._gb._gb.rolling_std(c, self._window, self._min_periods, int(ddof))
                data[c] = Series(col, name=c)
            else:
                data[c] = self._gb.df[c]
        return DataFrame(data)

    def var(self, ddof=1):
        if self._target_col:
            col = self._gb._gb.rolling_var(self._target_col, self._window, self._min_periods, int(ddof))
            return Series(col, name=self._target_col)
        data = {}
        for c in self._gb.df.columns:
            if c not in self._gb.by:
                col = self._gb._gb.rolling_var(c, self._window, self._min_periods, int(ddof))
                data[c] = Series(col, name=c)
            else:
                data[c] = self._gb.df[c]
        return DataFrame(data)


# Strict GPU policies reject unqualified tabular compute before execution.
from ..device_context import _guard_methods
_guard_methods(DataFrame, allow={"lazy", "to_numpy", "to_pandas", "to_arrow", "to_dict",
    "to_csv", "to_parquet", "to_records", "copy", "from_arrow", "from_pandas",
    "create_contiguous", "from_tensor_view", "to_tensor_view", "to_tensor",
    "can_zero_copy_tensor_view"})
_guard_methods(DataFrameGroupBy)
_guard_methods(SeriesGroupBy)
