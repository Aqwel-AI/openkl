import numpy as np
from typing import Any, Union, List, Tuple

class _ILocIndexer:
    """
    Pure integer-location based indexing for OpenKL DataFrame and Series (.iloc).
    Supports single integers, lists of integers, integer slices, and 2D coordinates.
    """
    def __init__(self, obj):
        self._obj = obj

    def __getitem__(self, key):
        from .dataframe import DataFrame
        from .series import Series

        if isinstance(self._obj, Series):
            n = len(self._obj)
            if isinstance(key, (int, np.integer)):
                idx = int(key)
                if idx < 0:
                    idx += n
                if idx < 0 or idx >= n:
                    raise IndexError(f"index {key} is out of bounds for Series with size {n}")
                if hasattr(self._obj, "_list_col") and self._obj._list_col is not None:
                    return self._obj._list_col.get_as_strings(idx)
                arr = self._obj.to_numpy()
                return arr[idx]
            elif isinstance(key, slice):
                sliced = self._obj.to_numpy()[key]
                return Series(sliced, name=self._obj.name, device=self._obj.device)
            elif isinstance(key, (list, tuple, np.ndarray)):
                indices = np.asarray(key, dtype=np.int64)
                indices = np.where(indices < 0, indices + n, indices)
                if np.any((indices < 0) | (indices >= n)):
                    raise IndexError("Index out of bounds in iloc")
                sliced = self._obj.to_numpy()[indices]
                return Series(sliced, name=self._obj.name, device=self._obj.device)
            raise TypeError(f"Cannot index Series with type {type(key)}")

        # DataFrame case
        df = self._obj
        n_rows, n_cols = df.shape
        col_names = df.columns

        row_idx = key
        col_idx = None
        if isinstance(key, tuple):
            if len(key) == 2:
                row_idx, col_idx = key
            elif len(key) == 1:
                row_idx = key[0]
            else:
                raise IndexError("Too many indexers for DataFrame.iloc")

        # Normalize column selection
        selected_cols = None
        single_col = False
        if col_idx is not None:
            if isinstance(col_idx, (int, np.integer)):
                c = int(col_idx)
                if c < 0:
                    c += n_cols
                if c < 0 or c >= n_cols:
                    raise IndexError(f"Column index {col_idx} is out of bounds (0 to {n_cols-1})")
                selected_cols = [col_names[c]]
                single_col = True
            elif isinstance(col_idx, slice):
                start, stop, step = col_idx.indices(n_cols)
                selected_cols = [col_names[i] for i in range(start, stop, step)]
            elif isinstance(col_idx, (list, tuple, np.ndarray)):
                c_indices = np.asarray(col_idx, dtype=np.int64)
                c_indices = np.where(c_indices < 0, c_indices + n_cols, c_indices)
                selected_cols = [col_names[i] for i in c_indices]
            else:
                raise TypeError(f"Invalid column indexer type in iloc: {type(col_idx)}")
        else:
            selected_cols = list(col_names)

        # Normalize row selection
        if isinstance(row_idx, (int, np.integer)):
            r = int(row_idx)
            if r < 0:
                r += n_rows
            if r < 0 or r >= n_rows:
                raise IndexError(f"Row index {row_idx} is out of bounds (0 to {n_rows-1})")
            
            if single_col:
                col_name = selected_cols[0]
                return df[col_name].to_numpy()[r]
            else:
                # Return single row as a Series where index/names are column names
                row_vals = [df[c].to_numpy()[r] for c in selected_cols]
                # Try float array if numeric, otherwise list
                try:
                    return Series(np.array(row_vals, dtype=np.float32), name=str(r))
                except Exception:
                    return Series([str(x) for x in row_vals], name=str(r))

        elif isinstance(row_idx, slice):
            start, stop, step = row_idx.indices(n_rows)
            r_indices = np.arange(start, stop, step, dtype=np.uint64)
            sub_df = df.take(r_indices) if len(r_indices) > 0 else DataFrame({c: [] for c in df.columns})
            if single_col:
                return sub_df[selected_cols[0]]
            return sub_df[selected_cols]

        elif isinstance(row_idx, (list, tuple, np.ndarray)):
            r_indices = np.asarray(row_idx, dtype=np.int64)
            r_indices = np.where(r_indices < 0, r_indices + n_rows, r_indices)
            if np.any((r_indices < 0) | (r_indices >= n_rows)):
                raise IndexError("Row index out of bounds in iloc")
            sub_df = df.take(r_indices.astype(np.uint64))
            if single_col:
                return sub_df[selected_cols[0]]
            return sub_df[selected_cols]

        raise TypeError(f"Invalid row indexer type in iloc: {type(row_idx)}")

    def __setitem__(self, key, value):
        from .dataframe import DataFrame
        from .series import Series

        if isinstance(self._obj, Series):
            arr = self._obj.to_numpy().copy()
            arr[key] = value
            self._obj._col = Series(arr, name=self._obj.name, device=self._obj.device)._col
            return

        df = self._obj
        if isinstance(key, tuple) and len(key) == 2:
            row_idx, col_idx = key
            n_rows, n_cols = df.shape
            col_names = df.columns
            if isinstance(col_idx, (int, np.integer)):
                c = int(col_idx)
                if c < 0:
                    c += n_cols
                col_name = col_names[c]
                col_s = df[col_name]
                arr = col_s.to_numpy().copy()
                arr[row_idx] = value
                df[col_name] = arr
                return
        raise NotImplementedError("Assignment via complex iloc slice not fully supported yet.")


class _LocIndexer:
    """
    Label & boolean-based indexing for OpenKL DataFrame and Series (.loc).
    Supports column names, boolean Series filters, slices, and 2D coordinates.
    """
    def __init__(self, obj):
        self._obj = obj

    def __getitem__(self, key):
        from .dataframe import DataFrame
        from .series import Series

        if isinstance(self._obj, Series):
            if isinstance(key, Series):
                return self._obj.filter(key)
            elif isinstance(key, (list, tuple, np.ndarray)) and len(key) > 0 and isinstance(key[0], (bool, np.bool_)):
                mask = Series(np.asarray(key, dtype=bool))
                return self._obj.filter(mask)
            elif isinstance(key, (int, np.integer, slice)):
                return self._obj.iloc[key]
            raise TypeError(f"Invalid key type for Series.loc: {type(key)}")

        df = self._obj
        col_names = df.columns

        row_idx = key
        col_idx = None
        if isinstance(key, tuple):
            if len(key) == 2:
                row_idx, col_idx = key
            elif len(key) == 1:
                row_idx = key[0]
            else:
                raise IndexError("Too many indexers for DataFrame.loc")

        # 1. Resolve columns
        selected_cols = None
        single_col = False
        if col_idx is not None:
            if isinstance(col_idx, str):
                if col_idx not in col_names:
                    raise KeyError(f"Column '{col_idx}' not found in DataFrame")
                selected_cols = [col_idx]
                single_col = True
            elif isinstance(col_idx, (list, tuple)):
                selected_cols = [str(c) for c in col_idx]
                for c in selected_cols:
                    if c not in col_names:
                        raise KeyError(f"Column '{c}' not found in DataFrame")
            elif isinstance(col_idx, slice):
                # Slice of column names 'a':'c'
                all_cols = list(col_names)
                start_c = col_idx.start
                stop_c = col_idx.stop
                idx_start = all_cols.index(start_c) if start_c is not None else 0
                idx_stop = all_cols.index(stop_c) + 1 if stop_c is not None else len(all_cols)
                selected_cols = all_cols[idx_start:idx_stop]
            else:
                raise TypeError(f"Invalid column indexer for loc: {type(col_idx)}")
        else:
            selected_cols = list(col_names)

        # 2. Resolve rows
        if isinstance(row_idx, Series):
            sub_df = df.filter(row_idx)
            if single_col:
                return sub_df[selected_cols[0]]
            return sub_df[selected_cols]
        elif isinstance(row_idx, (list, tuple, np.ndarray)) and len(row_idx) > 0 and isinstance(row_idx[0], (bool, np.bool_)):
            mask = Series(np.asarray(row_idx, dtype=bool))
            sub_df = df.filter(mask)
            if single_col:
                return sub_df[selected_cols[0]]
            return sub_df[selected_cols]
        elif isinstance(row_idx, (int, np.integer, slice, list, tuple, np.ndarray)):
            # Fall back to iloc-style integer label index
            res = df.iloc[row_idx, [col_names.index(c) for c in selected_cols]]
            if single_col and isinstance(res, DataFrame):
                return res[selected_cols[0]]
            return res

        raise TypeError(f"Invalid row indexer for loc: {type(row_idx)}")

    def __setitem__(self, key, value):
        from .dataframe import DataFrame
        from .series import Series

        df = self._obj
        if isinstance(key, tuple) and len(key) == 2:
            row_idx, col_idx = key
            if isinstance(col_idx, str):
                col_name = col_idx
                if col_name not in df.columns:
                    # Create new column
                    if isinstance(row_idx, slice) and row_idx == slice(None):
                        df[col_name] = value
                        return
                arr = df[col_name].to_numpy().copy()
                if isinstance(row_idx, Series):
                    mask = row_idx.to_numpy().astype(bool)
                    arr[mask] = value
                else:
                    arr[row_idx] = value
                df[col_name] = arr
                return
        elif isinstance(key, str):
            self._obj[key] = value
            return
        raise NotImplementedError("Assignment via complex loc slice not fully supported yet.")
