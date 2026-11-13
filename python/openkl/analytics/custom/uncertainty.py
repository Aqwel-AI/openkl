"""Explicit IID uncertainty estimates; no SciPy dependency or automatic decisions."""

import math
from statistics import NormalDist

import numpy as np

from ._utils import check_frame, numeric, positive_int, real, scalar_values
from .features import _seed
from .reports import WorkflowReport


def _confidence(value):
    value = real(value, "confidence", low=0, high=1)
    if value in (0, 1) or (1 + value) / 2 == 1:
        raise ValueError("confidence must be strictly between 0 and 1 at float64 precision")
    return value


def _options(confidence, resamples, seed, max_draws, batch_size):
    confidence = _confidence(confidence)
    resamples = positive_int(resamples, "resamples")
    if resamples < 2:
        raise ValueError("resamples must be at least two")
    return (confidence, resamples, _seed(seed), positive_int(max_draws, "max_draws"),
            positive_int(batch_size, "batch_size"))


def _bootstrap_means(values, resamples, rng, batch_size):
    values = np.asarray(values, dtype=np.float64)
    scale = float(np.max(np.abs(values))) or 1.0
    normalized = values / scale
    chunk = min(batch_size, max(1, 1000000 // len(values)))
    means = np.empty(resamples, dtype=np.float64)
    for offset in range(0, resamples, chunk):
        size = min(chunk, resamples - offset)
        indices = rng.integers(0, len(values), size=(size, len(values)))
        means[offset:offset + size] = normalized[indices].mean(axis=1) * scale
    return means


def _interval(values, confidence):
    scale = float(np.max(np.abs(values))) or 1.0
    alpha = (1 - confidence) / 2
    result = np.quantile(values / scale, [alpha, 1 - alpha]) * scale
    return [float(value) for value in result]


def _mean(values):
    return math.fsum(float(value) / len(values) for value in values)


class UncertaintyFunctions:
    def proportion_interval(self, column, *, confidence=0.95):
        """Wilson score interval for a binary/boolean column, excluding nulls.

        Assumes independent Bernoulli observations. Non-null values must be
        numeric 0/1 or booleans. Empty effective samples raise ValueError.
        """
        confidence = _confidence(confidence)
        raw = scalar_values(self._frame, column)
        values = [v for v in raw if v is not None]
        if not values:
            raise ValueError("At least one non-null observation is required")
        if any(not isinstance(v, (bool, int, float)) or v not in (0, 1) for v in values):
            raise ValueError("Proportion observations must be binary 0/1")
        n, successes = len(values), sum(values)
        p = successes / n
        z = NormalDist().inv_cdf((1 + confidence) / 2)
        denominator = 1 + z * z / n
        center = (p + z * z / (2 * n)) / denominator
        half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denominator
        return WorkflowReport({"estimate": p, "interval": [max(0., center - half), min(1., center + half)],
                               "confidence": confidence, "count": n, "successes": int(successes),
                               "excluded_count": len(raw) - n, "method": "wilson_score",
                               "assumptions": "Independent Bernoulli observations; no cluster correction."}, name="proportion_interval")

    def mean_interval(self, column, *, confidence=0.95, resamples=500, seed=0,
                      max_draws=10000000, batch_size=64):
        """Seeded percentile bootstrap interval of a finite numeric sample's mean.

        Nulls and infinities are excluded. Assumes IID observations; dependent
        event series require a different resampling scheme. Bound n*resamples
        by max_draws before allocating, and bound each resampling chunk.
        """
        confidence, resamples, seed, max_draws, batch_size = _options(confidence, resamples, seed, max_draws, batch_size)
        values, valid = numeric(self._frame, column)
        clean = values[valid].astype(np.float64)
        if not clean.size:
            raise ValueError("At least one finite observation is required")
        if len(clean) * resamples > max_draws:
            raise ValueError("Bootstrap exceeds max_draws; lower resamples or select a smaller sample")
        means = _bootstrap_means(clean, resamples, np.random.default_rng(seed), batch_size)
        return WorkflowReport({"estimate": _mean(clean), "interval": _interval(means, confidence),
                               "confidence": confidence, "count": len(clean), "excluded_count": len(values) - len(clean),
                               "method": "percentile_bootstrap", "parameters": {"resamples": resamples, "seed": seed,
                               "max_draws": max_draws, "batch_size": batch_size},
                               "assumptions": "IID observations; finite-sample percentile intervals have no guaranteed coverage."}, name="mean_interval")

    def mean_difference_interval(self, other, column, other_column=None, *, paired=False,
                                 confidence=0.95, resamples=500, seed=0,
                                 max_draws=10000000, batch_size=64):
        """Percentile bootstrap of current-minus-other mean; optional positional pairing.

        Paired inputs must have equal row counts; exclude a pair when either
        value is nonfinite/null and resample complete pairs. Independent mode
        drops invalid values separately and resamples each group independently.
        """
        other = check_frame(other)
        if not isinstance(paired, bool):
            raise TypeError("paired must be bool")
        confidence, resamples, seed, max_draws, batch_size = _options(confidence, resamples, seed, max_draws, batch_size)
        a, av = numeric(self._frame, column)
        b, bv = numeric(other, column if other_column is None else other_column)
        if paired:
            if len(a) != len(b):
                raise ValueError("Paired inputs must have equal row counts")
            valid = av & bv
            x, y = a[valid].astype(np.float64), b[valid].astype(np.float64)
        else:
            x, y = a[av].astype(np.float64), b[bv].astype(np.float64)
        if not len(x) or not len(y):
            raise ValueError("Each group needs at least one finite observation")
        draws = resamples * (len(x) if paired else len(x) + len(y))
        if draws > max_draws:
            raise ValueError("Bootstrap exceeds max_draws")
        rng = np.random.default_rng(seed)
        with np.errstate(over="raise", invalid="raise"):
            try:
                if paired:
                    difference = x - y
                    estimates = _bootstrap_means(difference, resamples, rng, batch_size)
                    estimate = _mean(difference)
                else:
                    estimates = (_bootstrap_means(x, resamples, rng, batch_size)
                                 - _bootstrap_means(y, resamples, rng, batch_size))
                    estimate = _mean(x) - _mean(y)
            except FloatingPointError as error:
                raise OverflowError("Mean differences exceed float64 range") from error
        if not math.isfinite(estimate):
            raise OverflowError("Mean difference exceeds float64 range")
        return WorkflowReport({"estimate": estimate, "interval": _interval(estimates, confidence),
                               "confidence": confidence, "current_count": len(x), "other_count": len(y),
                               "method": "paired_percentile_bootstrap" if paired else "independent_percentile_bootstrap",
                               "parameters": {"resamples": resamples, "seed": seed, "paired": paired,
                                              "max_draws": max_draws, "batch_size": batch_size},
                               "assumptions": "IID pairs in paired mode; independent IID groups otherwise."}, name="mean_difference_interval")
