"""Power analysis and judge-correction tests."""
import numpy as np
import pytest

from evalci.power import min_detectable_effect, sample_size_for
from evalci.judge import calibrate_judge, correct_for_judge_noise, JudgeCalibration


def test_mde_shrinks_with_more_samples():
    sd = 0.5
    mde_100 = min_detectable_effect(sd, 100)
    mde_400 = min_detectable_effect(sd, 400)
    # 4x the samples -> half the MDE (1/sqrt(n) scaling)
    assert mde_400 < mde_100
    assert abs(mde_400 - mde_100 / 2) < 1e-6


def test_sample_size_roundtrips_with_mde():
    sd = 0.5
    # the n needed to detect e should make e the MDE at that n
    e = 0.05
    n = sample_size_for(e, sd)
    mde = min_detectable_effect(sd, n)
    assert mde <= e + 1e-3  # n is rounded up, so MDE is at or below the target


def test_sample_size_rejects_nonpositive_effect():
    with pytest.raises(ValueError):
        sample_size_for(0.0, 0.5)


def test_calibrate_judge_recovers_rates():
    # 100 truly-pass, judge gets 90 right; 100 truly-fail, judge wrongly passes 10
    gold = [1] * 100 + [0] * 100
    judge = [1] * 90 + [0] * 10 + [1] * 10 + [0] * 90
    cal = calibrate_judge(gold, judge)
    assert abs(cal.tpr - 0.9) < 1e-9
    assert abs(cal.fpr - 0.1) < 1e-9


def test_judge_correction_debiases():
    cal = JudgeCalibration(tpr=0.9, fpr=0.1)
    # observed 50% pass rate -> Rogan-Gladen corrects to 0.5 here (symmetric)
    assert abs(correct_for_judge_noise(0.5, cal) - 0.5) < 1e-9
    # an observed rate near fpr corrects down toward 0
    assert correct_for_judge_noise(0.15, cal) < 0.15


def test_uninformative_judge_raises():
    cal = JudgeCalibration(tpr=0.5, fpr=0.5)
    with pytest.raises(ValueError):
        correct_for_judge_noise(0.4, cal)
