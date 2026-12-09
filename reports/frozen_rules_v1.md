# Frozen-set result: `rules_v1`

- Scored on 256 dialogues never used during tuning (frozen set sha256 `3b287e8fbe8a`).
- Model config frozen at 2026-12-09T09:58:17+00:00 (hash `1a75f6b32b8c`); scored at 2026-12-09T09:58:20+00:00.
- Passes on the frozen set so far: **1** (single pass).

## Confusion matrix

| | Predicted booked | Predicted not booked |
| --- | --- | --- |
| **True booked** | 141 (TP) | 1 (FN) |
| **True not booked** | 3 (FP) | 111 (TN) |

![confusion matrix](confusion_rules_v1.png)

## Metrics

| Metric | Value | 95% CI (Wilson) | k / n |
| --- | --- | --- | --- |
| precision | 97.9% | 94.1% to 99.3% | 141 / 144 |
| recall | 99.3% | 96.1% to 99.9% | 141 / 142 |
| specificity | 97.4% | 92.5% to 99.1% | 111 / 114 |
| accuracy | 98.4% | 96.1% to 99.4% | 252 / 256 |
| f1 | 98.6% | | |

## Acceptance criterion (written before the frozen run)

| Metric | Threshold | Observed | Lower CI bound | Point estimate passes | Lower bound passes |
| --- | --- | --- | --- | --- | --- |
| precision | 95.0% | 97.9% | 94.1% | yes | NO |
| recall | 95.0% | 99.3% | 96.1% | yes | yes |
