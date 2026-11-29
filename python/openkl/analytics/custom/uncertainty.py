"""Explicit IID uncertainty estimates; no SciPy dependency or automatic decisions."""

import math
from statistics import NormalDist

import numpy as np

from ._utils import check_frame, groups, key_rows, numeric, positive_int, real, scalar_values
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


def _wilson(successes, n, z):
    p = successes / n
    denominator = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denominator
    half = z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n) / denominator
    return [max(0., center - half), min(1., center + half)]


class UncertaintyFunctions:
    def analyze_binary_experiment(self, variant, outcome, *, control, treatment,
                                  confidence=0.95, expected_treatment_fraction=0.5, unit=None):
        """Compare independent binary A/B results with a Wilson-based difference interval.

        Missing outcomes are excluded from conversion rates but included in
        the allocation check. The allocation p-value uses the approximate
        Pearson test and is omitted for expected counts below five.
        """
        if control is None or treatment is None or control == treatment:
            raise ValueError("Choose two distinct non-null variant labels")
        confidence = _confidence(confidence)
        fraction = real(expected_treatment_fraction, "expected_treatment_fraction", low=0, high=1)
        if not 0 < fraction < 1:
            raise ValueError("expected_treatment_fraction must be strictly between zero and one")
        if unit is not None and not self._frame.custom.validate_unique(unit)["passed"]:
            raise ValueError("Experiment units must be unique and non-null")

        assigned = [0, 0]
        observed = [0, 0]
        successes = [0, 0]
        variants = scalar_values(self._frame, variant)
        values = scalar_values(self._frame, outcome)
        for label, value in zip(variants, values):
            if label is None or label not in (control, treatment):
                raise ValueError("Every row must belong to the control or treatment variant")
            index = int(label == treatment)
            assigned[index] += 1
            if value is not None:
                if not isinstance(value, (bool, int, float)) or value not in (0, 1):
                    raise ValueError("Experiment outcomes must be binary or null")
                observed[index] += 1
                successes[index] += int(value)
        if not all(observed):
            raise ValueError("Each variant needs at least one observed outcome")

        z = NormalDist().inv_cdf((1 + confidence) / 2)
        rates = [success / n for success, n in zip(successes, observed)]
        bounds = [_wilson(success, n, z) for success, n in zip(successes, observed)]
        delta = rates[1] - rates[0]
        lower = delta - math.hypot(rates[1] - bounds[1][0], bounds[0][1] - rates[0])
        upper = delta + math.hypot(bounds[1][1] - rates[1], rates[0] - bounds[0][0])
        total = sum(assigned)
        expected = [total * (1 - fraction), total * fraction]
        statistic = sum((actual - target) ** 2 / target for actual, target in zip(assigned, expected))
        p_value = math.erfc(math.sqrt(statistic / 2)) if min(expected) >= 5 else None
        arms = [{"label": label, "assigned": assigned[i], "observed": observed[i],
                 "successes": successes[i], "rate": rates[i], "interval": bounds[i]}
                for i, label in enumerate((control, treatment))]
        return WorkflowReport({"variants": arms, "difference": delta, "interval": [max(-1., lower), min(1., upper)],
                               "relative_lift": delta / rates[0] if rates[0] else None, "confidence": confidence,
                               "allocation": {"expected_treatment_fraction": fraction, "expected_counts": expected,
                                              "p_value": p_value, "method": "pearson_chi_square"},
                               "method": "newcombe_wilson_difference"}, name="binary_experiment")

    def bootstrap_interval(self, column, statistic, *, by=None, confidence=0.95,
                           resamples=500, seed=0, max_draws=10_000_000):
        """Compute seeded IID percentile intervals for a callable scalar statistic.

        The statistic is called with a NumPy array of non-null finite values.
        If by is given, bootstrap each group separately. This does not perform
        block or cluster resampling.
        """
        if not callable(statistic):
            raise TypeError("statistic must be callable")
        confidence, resamples, seed, max_draws, _ = _options(confidence, resamples, seed, max_draws, 1)
        values, valid = numeric(self._frame, column)
        if not valid.any():
            raise ValueError("At least one finite observation is required")
        if np.count_nonzero(valid) * resamples > max_draws:
            raise ValueError("Bootstrap exceeds max_draws")
        positions = groups(key_rows(self._frame, by)) if by is not None else {(): np.arange(len(values))}
        random = np.random.default_rng(seed % (1 << 64))
        summaries = []
        for key, rows in positions.items():
            selected = values[rows][valid[rows]]
            if not selected.size:
                summaries.append({"group": key, "estimate": None, "interval": None, "count": 0})
                continue
            estimate = real(statistic(selected.copy()), "statistic output")
            draws = np.empty(resamples, dtype=np.float64)
            for index in range(resamples):
                sample = selected[random.integers(0, len(selected), size=len(selected))]
                draws[index] = real(statistic(sample), "bootstrap output")
            summaries.append({"group": key, "estimate": estimate, "interval": _interval(draws, confidence),
                              "count": len(selected)})
        return WorkflowReport({"groups": summaries, "confidence": confidence, "resamples": resamples,
                               "seed": seed, "method": "iid_percentile_bootstrap"}, name="bootstrap_interval")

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
        return WorkflowReport({"estimate": p, "interval": _wilson(successes, n, z),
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
