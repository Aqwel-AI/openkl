import numpy as np
import pytest
import openkl as okl


def test_wilson_interval_reference_and_binary_validation():
    df = okl.DataFrame({"x": [True] * 5 + [False] * 5})
    report = df.custom.proportion_interval("x")
    assert report["estimate"] ==.5 and report["count"] == 10
    assert report["interval"] == pytest.approx([.236593090512564,.763406909487436])
    assert okl.DataFrame({"x": [1, 1, 1]}).custom.proportion_interval("x")["interval"][1] == 1
    with pytest.raises(ValueError):
        okl.DataFrame({"x": [2]}).custom.proportion_interval("x")


def test_bootstrap_reference_seed_and_constant_sample():
    values = np.array([1., 2., 5.])
    df = okl.DataFrame({"x": values})
    rng = np.random.default_rng(42)
    expected_means = values[rng.integers(0, 3, size=(40, 3))].mean(axis=1)
    report = df.custom.mean_interval("x", resamples=40, seed=42)
    assert report["interval"] == pytest.approx(np.quantile(expected_means, [.025,.975]))
    assert report["estimate"] == pytest.approx(8 / 3)
    assert report["interval"] == df.custom.mean_interval("x", resamples=40, seed=42, batch_size=3)["interval"]
    assert okl.DataFrame({"x": [3, 3, 3]}).custom.mean_interval("x", resamples=20)["interval"] == [3, 3]


def test_paired_difference_preserves_pairing_and_excludes_invalid_pairs():
    a = okl.DataFrame({"x": [3., 4., 5., np.nan]})
    b = okl.DataFrame({"y": [1., 2., 3., 100.]})
    paired = a.custom.mean_difference_interval(b, "x", "y", paired=True, resamples=40)
    assert paired["interval"] == [2, 2]
    assert paired["current_count"] == paired["other_count"] == 3
    unpaired = a.custom.mean_difference_interval(b, "x", "y", resamples=40)
    assert unpaired["estimate"] == pytest.approx(4 - 106 / 4)
    assert unpaired["other_count"] == 4


def test_uncertainty_guards_and_empty_data():
    df = okl.DataFrame({"x": [1, 2, 3]})
    with pytest.raises(ValueError, match="max_draws"):
        df.custom.mean_interval("x", resamples=100, max_draws=10)
    with pytest.raises(ValueError):
        df.custom.mean_interval("x", confidence=1)
    with pytest.raises(ValueError):
        df.custom.mean_difference_interval(okl.DataFrame({"x": [1]}), "x", paired=True)
    with pytest.raises(ValueError):
        okl.DataFrame({"x": [np.nan]}).custom.mean_interval("x")
