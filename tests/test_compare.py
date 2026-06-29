"""Paired comparison tests, including a false-positive-rate simulation."""
import numpy as np
import pytest

from evalci.compare import compare, paired_bootstrap


def test_clear_improvement_is_detected():
    rng = np.random.default_rng(0)
    # B is reliably better on the same items
    a = rng.binomial(1, 0.5, size=400).astype(float)
    b = np.clip(a + rng.binomial(1, 0.3, size=400), 0, 1).astype(float)
    cmp = compare(a, b, rng=np.random.default_rng(1))
    assert cmp.verdict == "IMPROVEMENT"
    assert cmp.ci_low > 0


def test_clear_regression_is_detected():
    rng = np.random.default_rng(0)
    b = rng.binomial(1, 0.5, size=400).astype(float)
    a = np.clip(b + rng.binomial(1, 0.3, size=400), 0, 1).astype(float)
    cmp = compare(a, b, rng=np.random.default_rng(1))
    assert cmp.verdict == "REGRESSION"
    assert cmp.ci_high < 0


def test_identical_runs_are_not_significant():
    rng = np.random.default_rng(5)
    a = rng.binomial(1, 0.6, size=300).astype(float)
    b = a.copy()
    cmp = compare(a, b)
    assert cmp.verdict == "NO SIGNIFICANT DIFFERENCE"
    assert cmp.mean_diff == 0.0


def test_false_positive_rate_is_controlled():
    """When A and B are drawn from the SAME distribution, we should call a
    significant difference at roughly the alpha rate (~5%), not more."""
    rng = np.random.default_rng(11)
    n, trials = 150, 400
    false_positives = 0
    for _ in range(trials):
        a = rng.binomial(1, 0.5, size=n).astype(float)
        b = rng.binomial(1, 0.5, size=n).astype(float)
        cmp = compare(a, b, n_resamples=1500, rng=rng)
        if cmp.verdict != "NO SIGNIFICANT DIFFERENCE":
            false_positives += 1
    fpr = false_positives / trials
    # 95% CI -> expect ~5% false positives; allow generous Monte-Carlo slack
    assert fpr <= 0.12, f"false-positive rate too high: {fpr}"


def test_paired_bootstrap_pvalue_small_for_large_effect():
    a = np.zeros(200)
    b = np.ones(200)
    lo, hi, p = paired_bootstrap(a, b, rng=np.random.default_rng(2))
    assert lo > 0 and hi > 0
    assert p < 0.01


def test_unequal_length_raises():
    with pytest.raises(ValueError):
        compare([1, 0, 1], [1, 0])
