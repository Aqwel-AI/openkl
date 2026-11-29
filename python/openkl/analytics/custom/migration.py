"""Compare outputs during an incremental migration from pandas."""

from ._utils import positive_int, real
from .reports import WorkflowReport


class MigrationFunctions:
    def compare_pandas(self, reference, *, keys=None, rtol=1e-7, atol=0.0, max_examples=10):
        """Compare this output with a pandas DataFrame.

        By default compare row and column order. Specify unique non-null
        keys to compare by row identity regardless of order. The pandas
        index is ignored because the comparison uses rows or explicit keys.
        Dtype differences are reported separately from value differences.
        """
        import pandas as pd

        positive_int(max_examples, "max_examples", zero=True)
        rtol = real(rtol, "rtol", low=0)
        atol = real(atol, "atol", low=0)
        if not isinstance(reference, pd.DataFrame):
            raise TypeError("reference must be a pandas DataFrame")
        actual = self._frame.to_pandas()
        if reference.columns.has_duplicates:
            raise ValueError("Reference column labels must be unique")

        expected_columns, actual_columns = list(reference.columns), list(actual.columns)
        absent = [name for name in expected_columns if name not in actual.columns]
        extra = [name for name in actual_columns if name not in reference.columns]
        shared = [name for name in expected_columns if name in actual.columns]
        dtypes = [{"column": name, "expected": str(reference[name].dtype), "actual": str(actual[name].dtype)}
                  for name in shared if reference[name].dtype != actual[name].dtype]
        same_column_order = expected_columns == actual_columns
        expected_rows, actual_rows = len(reference), len(actual)
        missing_keys = extra_keys = 0

        if keys is not None:
            keys = [keys] if isinstance(keys, str) else list(keys)
            if not keys or len(set(keys)) != len(keys) or not set(keys) <= set(shared):
                raise ValueError("Choose distinct key columns present in both outputs")
            if reference[keys].isna().to_numpy().any() or actual[keys].isna().to_numpy().any():
                raise ValueError("Comparison keys must be non-null")
            ref_rows = reference.set_index(keys)
            result_rows = actual.set_index(keys)
            if not ref_rows.index.is_unique or not result_rows.index.is_unique:
                raise ValueError("Comparison keys must be unique")
            common_keys = ref_rows.index.intersection(result_rows.index, sort=False)
            missing_keys = len(ref_rows) - len(common_keys)
            extra_keys = len(result_rows) - len(common_keys)
            reference, actual = ref_rows.loc[common_keys], result_rows.loc[common_keys]
            shared = [name for name in shared if name not in keys]
        else:
            count = min(expected_rows, actual_rows)
            reference = reference.iloc[:count].reset_index(drop=True)
            actual = actual.iloc[:count].reset_index(drop=True)

        mismatches = []
        value_mismatch = False
        for name in shared:
            a, b = actual[name], reference[name]
            exact = pd.api.types.is_integer_dtype(a.dtype) and pd.api.types.is_integer_dtype(b.dtype)
            try:
                pd.testing.assert_series_equal(a, b, check_dtype=False, check_names=False,
                                               check_categorical=False, check_exact=exact,
                                               rtol=rtol, atol=atol)
            except AssertionError as error:
                value_mismatch = True
                if len(mismatches) < max_examples:
                    detail = str(error).splitlines()
                    mismatches.append({"column": name, "detail": "\n".join(detail[-3:])[:1500]})
                else:
                    break
        return WorkflowReport({"passed": not (absent or extra or dtypes or not same_column_order
                                              or expected_rows != actual_rows or missing_keys or extra_keys
                                              or value_mismatch),
                               "expected_rows": expected_rows, "actual_rows": actual_rows,
                               "missing_columns": absent, "extra_columns": extra,
                               "same_column_order": same_column_order, "dtype_differences": dtypes,
                               "missing_keys": missing_keys, "extra_keys": extra_keys,
                               "value_mismatch": value_mismatch, "value_examples": mismatches},
                              name="pandas_migration")
