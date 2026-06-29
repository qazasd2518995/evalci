"""Paired A-vs-B comparison: is the difference real, or is the eval underpowered?

For two runs scored on the SAME items, the right analysis is paired: we look at
the per-item difference ``d_i = score_B_i - score_A_i`` and ask whether its mean
is distinguishable from zero. Pairing removes per-item difficulty as a source of
variance, so it is far more powerful than comparing two independent means.

We run BOTH:
  * a paired CLT / t-test on the differences, and
  * a non-parametric paired bootstrap of the mean difference,
report the CI and p-value from each, and flag when they disagree (a sign the
normal approximation is shaky, usually at small n).

The verdict is one of:
  REGRESSION                  -- B is significantly worse than A
  IMPROVEMENT                 -- B is significantly better than A
  NO SIGNIFICANT DIFFERENCE   -- the CI includes 0 (possibly underpowered)
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats as sps


@dataclass
class Comparison:
    n: int
    mean_a: float
    mean_b: float
    mean_diff: float          # B - A
    ci_low: float
    ci_high: float
    ci_level: float
    p_value: float
    verdict: str
    method_agreement: bool    # do CLT and bootstrap agree on significance?
    bootstrap_ci: tuple[float, float]
    clt_ci: tuple[float, float]

    def explain(self) -> str:
        sign = "+" if self.mean_diff >= 0 else ""
        pct = int(self.ci_level * 100)
        lines = [
            f"A mean: {self.mean_a:.4f}",
            f"B mean: {self.mean_b:.4f}",
            f"difference (B - A): {sign}{self.mean_diff:.4f}",
            f"{pct}% CI (bootstrap): [{self.bootstrap_ci[0]:.4f}, {self.bootstrap_ci[1]:.4f}]",
            f"{pct}% CI (paired CLT): [{self.clt_ci[0]:.4f}, {self.clt_ci[1]:.4f}]",
            f"p-value (paired): {self.p_value:.4g}",
            f"verdict: {self.verdict}",
        ]
        if not self.method_agreement:
            lines.append("note: bootstrap and CLT disagree on significance "
                         "(normal approximation may be unreliable at this n)")
        return "\n".join(lines)


def _pair(a, b) -> tuple[np.ndarray, np.ndarray]:
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    if a.size != b.size:
        raise ValueError("paired comparison needs equal-length score arrays")
    if a.size == 0:
        raise ValueError("empty scores")
    return a, b


def paired_bootstrap(a, b, ci_level: float = 0.95, n_resamples: int = 10_000,
                     rng: np.random.Generator | None = None) -> tuple[float, float, float]:
    """Bootstrap the mean paired difference. Returns (ci_low, ci_high, p_value).

    The two-sided bootstrap p-value is 2 * min(P(diff*<=0), P(diff*>=0)),
    estimated from the resampled differences.
    """
    a, b = _pair(a, b)
    d = b - a
    n = d.size
    rng = rng or np.random.default_rng(0)
    idx = rng.integers(0, n, size=(n_resamples, n))
    boot_means = d[idx].mean(axis=1)
    alpha = 1 - ci_level
    lo, hi = np.percentile(boot_means, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    # bootstrap two-sided p-value for H0: mean diff == 0
    p_le = np.mean(boot_means <= 0)
    p_ge = np.mean(boot_means >= 0)
    p = float(min(1.0, 2 * min(p_le, p_ge)))
    return float(lo), float(hi), p


def compare(a, b, *, ci_level: float = 0.95, n_resamples: int = 10_000,
            rng: np.random.Generator | None = None) -> Comparison:
    """Full paired A-vs-B comparison with CLT and bootstrap."""
    a, b = _pair(a, b)
    d = b - a
    n = d.size
    mean_diff = float(d.mean())

    # paired t-test (CLT)
    if n > 1 and d.std(ddof=1) > 0:
        t_stat, p_clt = sps.ttest_rel(b, a)
        sem = float(d.std(ddof=1) / np.sqrt(n))
        t_crit = float(sps.t.ppf(0.5 + ci_level / 2, df=n - 1))
        clt_lo, clt_hi = mean_diff - t_crit * sem, mean_diff + t_crit * sem
        p_clt = float(p_clt)
    else:
        clt_lo = clt_hi = mean_diff
        p_clt = 1.0 if mean_diff == 0 else 0.0

    boot_lo, boot_hi, p_boot = paired_bootstrap(a, b, ci_level, n_resamples, rng)

    # verdict from the bootstrap CI (no normality assumption)
    if boot_lo > 0:
        verdict = "IMPROVEMENT"
    elif boot_hi < 0:
        verdict = "REGRESSION"
    else:
        verdict = "NO SIGNIFICANT DIFFERENCE"

    # agreement: do both CIs exclude (or both include) zero?
    clt_sig = clt_lo > 0 or clt_hi < 0
    boot_sig = boot_lo > 0 or boot_hi < 0
    agreement = clt_sig == boot_sig

    return Comparison(
        n=n, mean_a=float(a.mean()), mean_b=float(b.mean()), mean_diff=mean_diff,
        ci_low=boot_lo, ci_high=boot_hi, ci_level=ci_level,
        p_value=p_boot, verdict=verdict, method_agreement=agreement,
        bootstrap_ci=(boot_lo, boot_hi), clt_ci=(clt_lo, clt_hi),
    )
