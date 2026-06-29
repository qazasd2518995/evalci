"""Power analysis: how many samples do you need to detect a given effect?

When a comparison comes back NO SIGNIFICANT DIFFERENCE, the honest follow-up is
"was the effect zero, or was my eval underpowered?" These functions answer the
quantitative version: the minimum detectable effect at a given n, and the n
required to detect a target effect at a given power.

We use the standard normal-approximation formulas for a paired/one-sample test,
parameterised by the standard deviation of the per-item differences.
"""
from __future__ import annotations

import numpy as np
from scipy import stats as sps


def min_detectable_effect(sd_diff: float, n: int, *, alpha: float = 0.05,
                          power: float = 0.80) -> float:
    """Smallest mean difference detectable at given n, alpha, and power.

    MDE = (z_{1-alpha/2} + z_{power}) * sd_diff / sqrt(n)
    """
    if n < 2:
        return float("inf")
    z_alpha = sps.norm.ppf(1 - alpha / 2)
    z_power = sps.norm.ppf(power)
    return float((z_alpha + z_power) * sd_diff / np.sqrt(n))


def sample_size_for(effect: float, sd_diff: float, *, alpha: float = 0.05,
                    power: float = 0.80) -> int:
    """Samples needed to detect ``effect`` at given power.

    n = ((z_{1-alpha/2} + z_{power}) * sd_diff / effect)^2
    """
    if effect <= 0:
        raise ValueError("effect must be positive")
    z_alpha = sps.norm.ppf(1 - alpha / 2)
    z_power = sps.norm.ppf(power)
    n = ((z_alpha + z_power) * sd_diff / effect) ** 2
    return int(np.ceil(n))
