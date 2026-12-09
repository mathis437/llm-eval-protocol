"""Markdown report + confusion-matrix figure."""
from __future__ import annotations

import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"


def parse_criterion(text: str) -> dict[str, float]:
    """'precision>=0.9,recall>=0.9' -> {'precision': 0.9, 'recall': 0.9}"""
    out = {}
    for part in filter(None, (p.strip() for p in text.split(","))):
        metric, _, value = part.partition(">=")
        if not value:
            raise SystemExit(f"Bad criterion '{part}', expected metric>=value")
        out[metric.strip()] = float(value)
    return out


def check_criterion(summary: dict, criterion: dict[str, float]) -> dict[str, dict]:
    result = {}
    for metric, threshold in criterion.items():
        value = summary[metric]["value"]
        low = summary[metric].get("ci_low", float("nan"))
        result[metric] = {
            "threshold": threshold,
            "value": value,
            "ci_low": low,
            "point_ok": value >= threshold,
            "ci_ok": low >= threshold,
        }
    return result


def confusion_figure(cm: dict[str, int], title: str, path: pathlib.Path) -> None:
    grid = [[cm["tp"], cm["fn"]], [cm["fp"], cm["tn"]]]
    fig, ax = plt.subplots(figsize=(4.4, 3.4))
    ax.imshow(grid, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, grid[i][j], ha="center", va="center", fontsize=14,
                    color="white" if grid[i][j] > max(map(max, grid)) / 2 else "black")
    ax.set_xticks([0, 1], ["pred: booked", "pred: not booked"], fontsize=8)
    ax.set_yticks([0, 1], ["true: booked", "true: not booked"], fontsize=8)
    ax.set_title(title, fontsize=9)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)


def pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def metrics_table(summary: dict) -> str:
    rows = ["| Metric | Value | 95% CI (Wilson) | k / n |", "| --- | --- | --- | --- |"]
    for m in ("precision", "recall", "specificity", "accuracy"):
        s = summary[m]
        rows.append(f"| {m} | {pct(s['value'])} | {pct(s['ci_low'])} to {pct(s['ci_high'])} | {s['k']} / {s['n']} |")
    rows.append(f"| f1 | {pct(summary['f1']['value'])} | | |")
    return "\n".join(rows)


def confusion_table(cm: dict[str, int]) -> str:
    return (
        "| | Predicted booked | Predicted not booked |\n| --- | --- | --- |\n"
        f"| **True booked** | {cm['tp']} (TP) | {cm['fn']} (FN) |\n"
        f"| **True not booked** | {cm['fp']} (FP) | {cm['tn']} (TN) |"
    )
