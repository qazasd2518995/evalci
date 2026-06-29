"""Core statistics: means, standard errors, confidence intervals.

The point of this module is to report uncertainty honestly. A single eval number
without an interval hides whether a difference is real or noise. We provide:

  * CLT-based standard error and normal-approximation CI (fast, the default);
  * a non-parametric bootstrap CI (no distributional assumptions);
  * a CLUSTERED standard error for the non-iid case, where samples are grouped
    (e.g. multiple questions drawn from the same document) and the naive iid SE
    understates the true uncertainty.

All functions take a 1-D array of per-sample scores (typically 0/1 for pass/fail,
but any real-valued metric works).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats as sps


@dataclass
class Summary:
    n: int
    mean: float
    sem: float            # standard error of the mean
    ci_low: float
    ci_high: float
    ci_level: float
    method: str           # "clt" | "bootstrap" | "clustered"

    def __str__(self) -> str:
        pct = int(self.ci_level * 100)
        return (f"mean={self.mean:.4f}  {pct}% CI=[{self.ci_low:.4f}, {self.ci_high:.4f}]  "
                f"SEM={self.sem:.4f}  n={self.n}  ({self.method})")


def _as_array(scores) -> np.ndarray:
    a = np.asarray(scores, dtype=np.float64).ravel()
    if a.size == 0:
        raise ValueError("scores is empty")
    return a


def clt_summary(scores, ci_level: float = 0.95) -> Summary:
    """Mean with a CLT (normal-approximation) confidence interval."""
    a = _as_array(scores)
    n = a.size
    mean = float(a.mean())
    # ddof=1 sample standard deviation; SEM = s / sqrt(n)
    sem = float(a.std(ddof=1) / np.sqrt(n)) if n > 1 else 0.0
    z = float(sps.norm.ppf(0.5 + ci_level / 2))
    return Summary(n=n, mean=mean, sem=sem,
                   ci_low=mean - z * sem, ci_high=mean + z * sem,
                   ci_level=ci_level, method="clt")


def bootstrap_ci(scores, ci_level: float = 0.95, n_resamples: int = 10_000,
                 rng: np.random.Generator | None = None) -> Summary:
    """Mean with a percentile bootstrap confidence interval.

    Resamples the data with replacement ``n_resamples`` times and takes the
    empirical percentiles of the resampled means. Makes no normality assumption,
    which matters for small n or skewed metrics.
    """
    a = _as_array(scores)
    n = a.size
    rng = rng or np.random.default_rng(0)
    # vectorised resampling: (n_resamples, n) index matrix
    idx = rng.integers(0, n, size=(n_resamples, n))
    means = a[idx].mean(axis=1)
    alpha = 1 - ci_level
    lo, hi = np.percentile(means, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return Summary(n=n, mean=float(a.mean()), sem=float(means.std(ddof=1)),
                   ci_low=float(lo), ci_high=float(hi),
                   ci_level=ci_level, method="bootstrap")


def clustered_se(scores, clusters, ci_level: float = 0.95) -> Summary:
    """Mean with a CLUSTERED standard error.

    When samples are not independent but grouped into clusters (e.g. several
    questions per source document), the iid SE is too small. We use the standard
    cluster-robust estimator: the variance of the mean is estimated from the
    between-cluster variation of cluster sums.

    ``clusters`` is an array of cluster labels, parallel to ``scores``.
    """
    a = _as_array(scores)
    c = np.asarray(clusters).ravel()
    if c.size != a.size:
        raise ValueError("scores and clusters must have the same length")

    n = a.size
    mean = float(a.mean())
    labels = np.unique(c)
    G = labels.size
    if G < 2:
        # fall back to CLT if there's only one cluster
        return clt_summary(a, ci_level)

    # Cluster-robust variance of the mean (residuals = score - mean).
    resid = a - mean
    cluster_sums = np.array([resid[c == g].sum() for g in labels])
    # Var(mean) ~ (G/(G-1)) * sum(cluster_sum^2) / n^2  (small-sample correction)
    var_mean = (G / (G - 1)) * np.sum(cluster_sums**2) / (n**2)
    sem = float(np.sqrt(var_mean))
    # use a t distribution with G-1 dof (clusters are the effective sample size)
    t = float(sps.t.ppf(0.5 + ci_level / 2, df=G - 1))
    return Summary(n=n, mean=mean, sem=sem,
                   ci_low=mean - t * sem, ci_high=mean + t * sem,
                   ci_level=ci_level, method="clustered")


def summarize(scores, *, clusters=None, method: str = "clt", ci_level: float = 0.95,
              n_resamples: int = 10_000, rng=None) -> Summary:
    """Convenience dispatcher over the three estimators."""
    if clusters is not None:
        return clustered_se(scores, clusters, ci_level)
    if method == "bootstrap":
        return bootstrap_ci(scores, ci_level, n_resamples, rng)
    if method == "clt":
        return clt_summary(scores, ci_level)
    raise ValueError(f"unknown method: {method!r}")
