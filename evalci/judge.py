"""Noisy-judge correction.

When an LLM judge labels pass/fail, its own error rate biases the measured pass
rate. If the judge has true-positive rate (sensitivity) ``tpr`` and false-positive
rate ``fpr``, the observed pass rate ``p_obs`` relates to the true pass rate
``p_true`` by:

    p_obs = tpr * p_true + fpr * (1 - p_true)

Solving for p_true (Rogan-Gladen estimator):

    p_true = (p_obs - fpr) / (tpr - fpr)

You estimate ``tpr``/``fpr`` by running the judge against a small human-labeled
gold set. This de-biases the headline number so a judge that is, say, 90%
accurate doesn't silently shift your reported pass rate.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class JudgeCalibration:
    tpr: float  # P(judge says pass | truly pass)
    fpr: float  # P(judge says pass | truly fail)

    def is_informative(self) -> bool:
        return self.tpr > self.fpr


def calibrate_judge(gold_labels: list[int], judge_labels: list[int]) -> JudgeCalibration:
    """Estimate TPR/FPR from a gold set (1 = pass, 0 = fail)."""
    if len(gold_labels) != len(judge_labels):
        raise ValueError("gold and judge label lists must match in length")
    tp = fp = pos = neg = 0
    for g, j in zip(gold_labels, judge_labels):
        if g == 1:
            pos += 1
            tp += j == 1
        else:
            neg += 1
            fp += j == 1
    tpr = tp / pos if pos else 1.0
    fpr = fp / neg if neg else 0.0
    return JudgeCalibration(tpr=tpr, fpr=fpr)


def correct_for_judge_noise(observed_rate: float, cal: JudgeCalibration) -> float:
    """Rogan-Gladen de-biased pass rate, clamped to [0, 1]."""
    if not cal.is_informative():
        raise ValueError("judge is uninformative (tpr <= fpr); cannot correct")
    corrected = (observed_rate - cal.fpr) / (cal.tpr - cal.fpr)
    return max(0.0, min(1.0, corrected))
