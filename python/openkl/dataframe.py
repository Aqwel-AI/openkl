import numpy as np
from .series import Series, _parse_device
try:
    from . import _openkl
except ImportError:
    import _openkl

class DataFrame:
    """
    OpenKL hardware-accelerated 2D columnar DataFrame.
    Provides Pandas-like tabular operations with Apple Metal GPU and CPU SIMD acceleration.
    """
    def __init__(self, data=None, columns=None, device="auto"):
        self._device = _parse_device(device)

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
                if isinstance(col_data, Series):
                    s = col_data
                    if s.name != str(col_name):
                        s.name = str(col_name)
                else:
                    s = Series(col_data, name=str(col_name), device=self._device)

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
    def empty(self):
        """Indicator whether DataFrame is empty."""
        return self._tbl.num_rows == 0 or self._tbl.num_columns == 0

    def __len__(self):
        return self._tbl.num_rows

    def __getitem__(self, key):
        # 1. Boolean mask filtering: df[df['col'] > 10]
        if isinstance(key, Series):
            filtered_tbl = self._tbl.filter(key._col)
            return DataFrame(filtered_tbl)

        # 2. Single column access: df['a']
        if isinstance(key, str):
            col = self._tbl.get_column(key)
            return Series(col, name=key)

        # 3. Multi-column projection: df[['a', 'b']]
        if isinstance(key, (list, tuple)):
            str_keys = [str(k) for k in key]
            sub_tbl = self._tbl.select(str_keys)
            return DataFrame(sub_tbl)

        raise TypeError(f"Invalid key type for DataFrame indexing: {type(key)}")

    def __setitem__(self, key, value):
        col_name = str(key)
        n_rows = self._tbl.num_rows

        if isinstance(value, Series):
            if n_rows > 0 and len(value) != n_rows:
                raise ValueError(f"Length mismatch: DataFrame has {n_rows} rows, new column has {len(value)} rows")
            value.name = col_name
            self._tbl.set_column(col_name, value._col)

        elif isinstance(value, (int, float)):
            # Broadcast scalar to full column
            if n_rows == 0:
                raise ValueError("Cannot broadcast scalar to empty DataFrame")
            arr = np.full(n_rows, value, dtype=np.float32)
            s = Series(arr, name=col_name, device=self._device)
            self._tbl.set_column(col_name, s._col)

        elif isinstance(value, (list, tuple, np.ndarray)):
            s = Series(value, name=col_name, device=self._device)
            if n_rows > 0 and len(s) != n_rows:
                raise ValueError(f"Length mismatch: DataFrame has {n_rows} rows, new column has {len(s)} rows")
            self._tbl.set_column(col_name, s._col)

        else:
            raise TypeError(f"Cannot assign value of type {type(value)} to DataFrame column")

    def sum(self, device="auto"):
        """Calculate column-wise sum, accelerated via Metal or CPU."""
        results = {}
        for name in self.columns:
            results[name] = self[name].sum(device=device)
        return results

    def mean(self, device="auto"):
        """Calculate column-wise mean."""
        results = {}
        for name in self.columns:
            results[name] = self[name].mean(device=device)
        return results

    def head(self, n=5):
        """Return the first n rows."""
        n = min(n, len(self))
        sub_data = {}
        for name in self.columns:
            sub_data[name] = self[name].to_numpy()[:n]
        return DataFrame(sub_data)

    def tail(self, n=5):
        """Return the last n rows."""
        n = min(n, len(self))
        start = len(self) - n
        sub_data = {}
        for name in self.columns:
            sub_data[name] = self[name].to_numpy()[start:]
        return DataFrame(sub_data)

    def to_dict(self):
        """Convert the DataFrame to a dictionary of NumPy arrays."""
        return {name: self[name].to_numpy() for name in self.columns}

    def to_numpy(self):
        """Convert DataFrame numeric columns to a 2D NumPy array."""
        if self.empty:
            return np.empty((0, 0))
        cols = [self[name].to_numpy() for name in self.columns]
        return np.column_stack(cols)

    def __repr__(self):
        return self._tbl.to_string(10)

    def _repr_html_(self):
        """Render a clean HTML table representation in Jupyter Notebooks."""
        if self.empty:
            return "<em>Empty DataFrame</em>"

        show_rows = min(len(self), 10)
        html = [
            "<div style='overflow-x:auto; font-family: -apple-system, BlinkMacSystemFont, Segoe UI, Roboto, Helvetica, Arial, sans-serif;'>",
            "<table style='border-collapse: collapse; width: 100%; border: 1px solid #ddd; font-size: 13px;'>",
            "<thead><tr style='background-color: #f2f2f2; text-align: left;'>"
        ]
        html.append("<th style='padding: 8px; border: 1px solid #ddd;'>Index</th>")
        for col in self.columns:
            html.append(f"<th style='padding: 8px; border: 1px solid #ddd;'>{col}</th>")
        html.append("</tr></thead><tbody>")

        for r in range(show_rows):
            bg = "#ffffff" if r % 2 == 0 else "#f9f9f9"
            html.append(f"<tr style='background-color: {bg};'>")
            html.append(f"<td style='padding: 8px; border: 1px solid #ddd; font-weight: bold;'>{r}</td>")
            for col in self.columns:
                val = self[col].to_numpy()[r]
                html.append(f"<td style='padding: 8px; border: 1px solid #ddd;'>{val}</td>")
            html.append("</tr>")

        html.append("</tbody></table>")
        if len(self) > show_rows:
            html.append(f"<p style='color: #666; font-size: 12px; margin-top: 4px;'>... showing {show_rows} of {len(self)} rows</p>")
        html.append(f"<p style='color: #888; font-size: 11px;'>[{len(self)} rows x {len(self.columns)} columns | OpenKL]</p>")
        html.append("</div>")
        return "".join(html)
