# Frozen-set result: `file:claude_booking_v1`

- Scored on 256 dialogues never used during tuning (frozen set sha256 `3b287e8fbe8a`).
- Model config frozen at 2026-12-09T10:24:46+00:00 (hash `3cd4f60a02cb`); scored at 2026-12-09T10:25:43+00:00.
- Passes on the frozen set so far: **1** (single pass).

## Confusion matrix

| | Predicted booked | Predicted not booked |
| --- | --- | --- |
| **True booked** | 142 (TP) | 0 (FN) |
| **True not booked** | 3 (FP) | 111 (TN) |

![confusion matrix](confusion_file_claude_booking_v1.png)

## Metrics

| Metric | Value | 95% CI (Wilson) | k / n |
| --- | --- | --- | --- |
| precision | 97.9% | 94.1% to 99.3% | 142 / 145 |
| recall | 100.0% | 97.4% to 100.0% | 142 / 142 |
| specificity | 97.4% | 92.5% to 99.1% | 111 / 114 |
| accuracy | 98.8% | 96.6% to 99.6% | 253 / 256 |
| f1 | 99.0% | | |

## Acceptance criterion (written before the frozen run)

| Metric | Threshold | Observed | Lower CI bound | Point estimate passes | Lower bound passes |
| --- | --- | --- | --- | --- | --- |
| precision | 90.0% | 97.9% | 94.1% | yes | yes |
| recall | 90.0% | 100.0% | 97.4% | yes | yes |
