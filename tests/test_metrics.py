import math

import pytest

from llmeval.metrics import clopper_pearson, confusion, mcnemar_exact, rule_of_three, summarize, wilson_interval


def test_confusion_counts():
    cm = confusion([1, 1, 0, 0, 1], [1, 0, 0, 1, 1])
    assert cm == {"tp": 2, "fn": 1, "fp": 1, "tn": 1}


def test_summary_rates():
    s = summarize({"tp": 8, "fn": 2, "fp": 1, "tn": 9})
    assert s["precision"]["value"] == pytest.approx(8 / 9)
    assert s["recall"]["value"] == pytest.approx(0.8)
    assert s["specificity"]["value"] == pytest.approx(0.9)
    assert s["accuracy"]["value"] == pytest.approx(17 / 20)


@pytest.mark.parametrize("n, rule, exact", [(20, 0.150, 0.168), (45, 0.067, 0.079), (100, 0.030, 0.036), (300, 0.010, 0.012)])
def test_zero_errors_upper_bounds(n, rule, exact):
    """0 errors in n trials: the error rate is bounded, not zero."""
    assert rule_of_three(n) == pytest.approx(rule, abs=0.001)
    assert clopper_pearson(0, n)[1] == pytest.approx(exact, abs=0.001)


def test_wilson_contains_estimate_and_is_bounded():
    lo, hi = wilson_interval(45, 45)
    assert 0.9 < lo < 1.0 and hi == pytest.approx(1.0)
    lo, hi = wilson_interval(50, 100)
    assert lo < 0.5 < hi


def test_empty_denominator_is_nan_not_crash():
    assert math.isnan(wilson_interval(0, 0)[0])


def test_mcnemar_counts_discordant_pairs_only():
    y = [1, 1, 1, 1, 0, 0]
    a = [1, 1, 1, 1, 0, 0]  # all right
    b = [1, 0, 0, 1, 0, 1]  # wrong on 3
    r = mcnemar_exact(y, a, b)
    assert (r["only_a_correct"], r["only_b_correct"]) == (3, 0)
    assert r["p_value"] == pytest.approx(0.25)
