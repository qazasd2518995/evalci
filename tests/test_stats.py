"""Statistical correctness tests, including simulation-based coverage checks.

The coverage tests are the strongest evidence the intervals are implemented
correctly: we generate many datasets from a known distribution and verify that a
95% CI actually contains the true mean ~95% of the time.
"""
import numpy as np
import pytest

from evalci.stats import clt_summary, bootstrap_ci, clustered_se, summarize


def test_clt_matches_closed_form():
    # Known data: mean and SEM are computable by hand.
    x = np.array([0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0])
    s = clt_summary(x, ci_level=0.95)
    assert s.n == 10
    assert abs(s.mean - 0.6) < 1e-12
    # sample sd with ddof=1
    expected_sem = x.std(ddof=1) / np.sqrt(10)
    assert abs(s.sem - expected_sem) < 1e-12
    assert s.ci_low < s.mean < s.ci_high


def test_bootstrap_mean_is_unbiased():
    rng = np.random.default_rng(42)
    x = rng.binomial(1, 0.7, size=500).astype(float)
    s = bootstrap_ci(x, n_resamples=2000, rng=np.random.default_rng(1))
    # bootstrap mean equals the sample mean exactly
    assert abs(s.mean - x.mean()) < 1e-12
    assert s.ci_low < s.mean < s.ci_high


def test_clt_coverage_is_about_95_percent():
    """Simulation: a 95% CLT CI should cover the true mean ~95% of the time."""
    rng = np.random.default_rng(7)
    true_p = 0.6
    n, trials = 200, 1000
    covered = 0
    for _ in range(trials):
        x = rng.binomial(1, true_p, size=n).astype(float)
        s = clt_summary(x, ci_level=0.95)
        if s.ci_low <= true_p <= s.ci_high:
            covered += 1
    rate = covered / trials
    # allow Monte-Carlo slack around 0.95
    assert 0.92 <= rate <= 0.975, f"coverage was {rate}"


def test_clustered_se_is_larger_when_clustered():
    """When data is positively correlated within clusters, the clustered SE
    should exceed the naive iid SE (the whole reason to use it)."""
    rng = np.random.default_rng(3)
    # 20 clusters, each internally highly correlated (all 0 or all 1)
    clusters, scores = [], []
    for g in range(20):
        val = float(rng.binomial(1, 0.5))
        for _ in range(10):  # 10 identical items per cluster
            clusters.append(f"c{g}")
            scores.append(val)
    scores = np.array(scores)
    naive = clt_summary(scores)
    clustered = clustered_se(scores, clusters)
    assert clustered.sem > naive.sem, "clustered SE should be larger under within-cluster correlation"


def test_clustered_falls_back_with_single_cluster():
    x = np.array([1.0, 0.0, 1.0])
    s = clustered_se(x, ["a", "a", "a"])
    assert s.method in ("clt", "clustered")


def test_empty_raises():
    with pytest.raises(ValueError):
        clt_summary([])
