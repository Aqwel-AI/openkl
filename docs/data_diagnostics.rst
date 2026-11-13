Data diagnostics and event sessions
===================================

These DataFrame methods run on the CPU using OpenKL columns and the existing
NumPy dependency. They do not require pandas, Polars, SciPy, scikit-learn, or
PyArrow. They materialize selected columns in host memory; they are not streaming
or GPU kernels. Inputs are not modified.

Event sessions
--------------

``sessionize(on, gap, by=None, name="session_id")`` returns an int64 Series
aligned to the original rows. Events are processed in chronological order,
with stable ordering for equal times. A new session begins when the gap since
the previous event for that group is strictly greater than ``gap``. IDs are
globally unique and start at zero in chronological order.

.. code-block:: python

   import openkl as okl

   events = okl.DataFrame({
       "user": ["a", "a", "b", "a"],
       "seconds": [20, 0, 3, 5],
       "amount": [100, 10, 12, 11],
   })
   events["session"] = events.sessionize("seconds", gap=5, by="user")
   print(events["session"].to_list())  # [2, 0, 1, 0]

Time values must be numeric and finite, and ``gap`` must be nonnegative and
finite in the same units. Convert datetime values to numeric units explicitly.
``by`` accepts a column name or a list of column names. Missing/nonfinite keys
are rejected. Integer times retain their precision, including int64 values.

Distribution drift
------------------

``current.drift_report(reference, columns=None)`` returns a dictionary keyed by
column name. Each entry contains ``current_count``, ``reference_count``,
``current_invalid_rate``, ``reference_invalid_rate`` and ``ks_distance``.
Counts include only finite, non-null observations; invalid rates include nulls,
NaNs and infinities. Empty columns have a NaN invalid rate.

The distance is the maximum absolute difference between the two empirical
cumulative distribution functions. Zero means identical empirical distributions;
one means completely separated distributions. No significance test or automatic
drift threshold is applied. If either side has no valid observations, the
distance is NaN. Different row counts are supported.

.. code-block:: python

   baseline = okl.DataFrame({"amount": [10, 11, 12]})
   report = events.drift_report(baseline, columns="amount")
   print(report["amount"]["ks_distance"])  # 0.25

Robust outlier scores
---------------------

``outlier_scores(columns=None)`` returns a DataFrame with an absolute modified
z-score for each selected column: ``0.6744897501960817 * abs(x - median) / MAD``.
MAD is the median absolute deviation. Scores are computed in float64; very large
integers can lose precision when converted for this calculation.

Nulls, NaNs and infinities receive NaN scores and do not influence the median.
If MAD is zero, observations equal to the median score zero, while other finite
observations score infinity. All-invalid columns return only NaN scores.
Choose the detection threshold to suit your data.

.. code-block:: python

   scores = events.outlier_scores(columns="amount")
   unusual = events[scores["amount"] > 3.5]

For drift and outlier methods, omitting ``columns`` selects all columns. Pass
numeric columns explicitly for mixed tables. Unknown columns raise KeyError;
nonnumeric or vector columns raise TypeError; duplicate selections raise
ValueError. These methods use sorting or median selection and require memory
proportional to the selected data.
