"""evalci -- statistically rigorous LLM evaluation.

Stop shipping a single accuracy number with no confidence interval. evalci takes
per-sample eval scores and reports means with confidence intervals (CLT and
bootstrap), handles the non-iid case with clustered standard errors, compares two
runs with a paired analysis, computes the sample size needed to detect an effect,
and corrects for a noisy LLM judge.

Public API:
    from evalci import (
        summarize, compare, paired_bootstrap, clustered_se,
        min_detectable_effect, sample_size_for, correct_for_judge_noise,
    )
"""
from .stats import (
    Summary,
    summarize,
    bootstrap_ci,
    clustered_se,
)
from .compare import (
    Comparison,
    compare,
    paired_bootstrap,
)
from .power import min_detectable_effect, sample_size_for
from .judge import correct_for_judge_noise
from .io import load_samples, EvalRun

__all__ = [
    "Summary",
    "summarize",
    "bootstrap_ci",
    "clustered_se",
    "Comparison",
    "compare",
    "paired_bootstrap",
    "min_detectable_effect",
    "sample_size_for",
    "correct_for_judge_noise",
    "load_samples",
    "EvalRun",
]
__version__ = "0.1.0"
