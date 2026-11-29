"""Assertions for small OpenKL DataFrame fixtures."""

import numpy as np

from .analytics.custom._utils import (check_frame, columns, column_view, paired_equal,
                                      positive_int, real, value_at)


def assert_frame_equal(actual, expected, *, keys=None, check_dtype=True, rtol=0.0, atol=0.0):
    """Compare shape, column order, dtypes, nulls and scalar values.

    Rows are compared in order unless unique, non-null keys are supplied.
    Integer comparisons are exact at the default tolerances. Supports scalar
    columns. A failure identifies a concrete column and mismatched row.
    """
    actual, expected = check_frame(actual), check_frame(expected)
    if not isinstance(check_dtype, bool):
        raise TypeError("check_dtype must be bool")
    rtol, atol = real(rtol, "rtol", low=0), real(atol, "atol", low=0)
    if actual.columns != expected.columns:
        raise AssertionError(f"Column names/order differ: {actual.columns!r} != {expected.columns!r}")
    if len(actual) != len(expected):
        raise AssertionError(f"Row counts differ: {len(actual)} != {len(expected)}")
    if check_dtype:
        diff = actual.custom.schema_diff(expected)["changed"]
        if diff:
            raise AssertionError(f"Column dtype differences: {diff!r}")
    if keys is not None:
        keys = columns(actual, keys)
        if any(actual[name].dtype != expected[name].dtype for name in keys):
            raise AssertionError("Comparison key dtypes differ")
        result = actual.custom.compare_rows(expected, keys, rtol=rtol, atol=atol)
        for label in ("inserted", "deleted", "changed"):
            if result[label]:
                raise AssertionError(f"{label}: {result[label][0]!r}")
        return
    positions = np.arange(len(actual), dtype=np.int64)
    for name in actual.columns:
        a, b = column_view(actual, name), column_view(expected, name)
        unequal = np.flatnonzero(~paired_equal(a, b, positions, positions, rtol, atol))
        if unequal.size:
            i = int(unequal[0])
            raise AssertionError(f"Column {name!r}, row {i}: {value_at(a, i)!r} != {value_at(b, i)!r}")


def make_data_fixture(rows, *, seed=0, null_fraction=0.05, duplicate_fraction=0.02,
                      groups=10, skew=1.0, schema_change=None):
    """Generate paired datasets with controlled nulls and duplicated ID keys.

    A larger skew concentrates rows in the first groups. schema_change can
    be "add_source" or "drop_group" on the candidate snapshot.
    """
    from .analytics.custom.features import _seed
    from .core.dataframe import DataFrame
    from .core.series import Series

    rows = positive_int(rows, "rows")
    groups = positive_int(groups, "groups")
    null_fraction = real(null_fraction, "null_fraction", low=0, high=1)
    duplicate_fraction = real(duplicate_fraction, "duplicate_fraction", low=0, high=1)
    skew = real(skew, "skew", low=0)
    if schema_change not in {None, "add_source", "drop_group"}:
        raise ValueError("Unknown schema_change")
    seed = _seed(seed)
    rng = np.random.default_rng(seed % (1 << 64))
    ids = np.arange(rows, dtype=np.int64)
    null_count = int(rows * null_fraction)
    duplicated = min(rows - 1, int(rows * duplicate_fraction))
    if duplicated:
        positions = rng.choice(np.arange(1, rows), size=duplicated, replace=False)
        ids[positions] = 0
    populations = np.arange(1, groups + 1, dtype=np.float64) ** -skew
    group_labels = np.asarray([f"group_{i}" for i in range(groups)])
    labels = rng.choice(group_labels, size=rows, p=populations / populations.sum())
    values = rng.normal(100, 10, size=rows)
    null_positions = rng.choice(rows, size=null_count, replace=False)
    values[null_positions] = np.nan
    reference = DataFrame({"id": ids, "group": labels, "value": Series(values)})
    candidate_data = {"id": ids.copy(), "group": labels.copy(), "value": Series(values + 1)}
    if schema_change == "add_source":
        candidate_data["source"] = ["fixture"] * rows
    elif schema_change == "drop_group":
        del candidate_data["group"]
    return {"reference": reference, "candidate": DataFrame(candidate_data),
            "specification": {"rows": rows, "seed": seed, "null_values": null_count,
                              "duplicate_id_rows": duplicated, "groups": groups,
                              "skew": skew, "schema_change": schema_change}}
