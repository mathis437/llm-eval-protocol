"""Confusion matrix, rates with confidence intervals, paired test."""
from __future__ import annotations

import numpy as np
from scipy import stats


def confusion(y_true, y_pred) -> dict[str, int]:
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    return {
        "tp": int(((y_true == 1) & (y_pred == 1)).sum()),
        "fn": int(((y_true == 1) & (y_pred == 0)).sum()),
        "fp": int(((y_true == 0) & (y_pred == 1)).sum()),
        "tn": int(((y_true == 0) & (y_pred == 0)).sum()),
    }


def wilson_interval(k: int, n: int, conf: float = 0.95) -> tuple[float, float]:
    """Wilson score interval for a proportion k/n."""
    if n == 0:
        return (float("nan"), float("nan"))
    z = stats.norm.ppf(1 - (1 - conf) / 2)
    p = k / n
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def clopper_pearson(k: int, n: int, conf: float = 0.95) -> tuple[float, float]:
    """Exact (Clopper-Pearson) interval for a proportion k/n."""
    if n == 0:
        return (float("nan"), float("nan"))
    alpha = 1 - conf
    lo = 0.0 if k == 0 else float(stats.beta.ppf(alpha / 2, k, n - k + 1))
    hi = 1.0 if k == n else float(stats.beta.ppf(1 - alpha / 2, k + 1, n - k))
    return (lo, hi)


def rule_of_three(n: int) -> float:
    """Approximate 95% upper bound on a rate when 0 events are seen in n trials."""
    return 3.0 / n


def _rate(k: int, n: int) -> dict[str, float | int]:
    lo, hi = wilson_interval(k, n)
    return {"value": (k / n) if n else float("nan"), "ci_low": lo, "ci_high": hi, "k": k, "n": n}


def summarize(cm: dict[str, int]) -> dict[str, dict]:
    tp, fn, fp, tn = cm["tp"], cm["fn"], cm["fp"], cm["tn"]
    total = tp + fn + fp + tn
    out = {
        "precision": _rate(tp, tp + fp),
        "recall": _rate(tp, tp + fn),
        "specificity": _rate(tn, tn + fp),
        "accuracy": _rate(tp + tn, total),
    }
    p, r = out["precision"]["value"], out["recall"]["value"]
    out["f1"] = {"value": (2 * p * r / (p + r)) if (p + r) else float("nan")}
    return out


def mcnemar_exact(y_true, pred_a, pred_b) -> dict[str, float | int]:
    """Exact McNemar test on paired predictions (same examples, two models)."""
    y_true = np.asarray(y_true).astype(int)
    a_ok = np.asarray(pred_a).astype(int) == y_true
    b_ok = np.asarray(pred_b).astype(int) == y_true
    only_a = int((a_ok & ~b_ok).sum())
    only_b = int((~a_ok & b_ok).sum())
    n = only_a + only_b
    p = 1.0 if n == 0 else float(stats.binomtest(min(only_a, only_b), n, 0.5).pvalue)
    return {"only_a_correct": only_a, "only_b_correct": only_b, "p_value": p}
