# Frozen-set result: `tfidf_lr`

- Scored on 256 dialogues never used during tuning (frozen set sha256 `3b287e8fbe8a`).
- Model config frozen at 2026-12-09T09:58:19+00:00 (hash `a889b350d422`); scored at 2026-12-09T09:58:21+00:00.
- Passes on the frozen set so far: **1** (single pass).

## Confusion matrix

| | Predicted booked | Predicted not booked |
| --- | --- | --- |
| **True booked** | 139 (TP) | 3 (FN) |
| **True not booked** | 42 (FP) | 72 (TN) |

![confusion matrix](confusion_tfidf_lr.png)

## Metrics

| Metric | Value | 95% CI (Wilson) | k / n |
| --- | --- | --- | --- |
| precision | 76.8% | 70.1% to 82.3% | 139 / 181 |
| recall | 97.9% | 94.0% to 99.3% | 139 / 142 |
| specificity | 63.2% | 54.0% to 71.4% | 72 / 114 |
| accuracy | 82.4% | 77.3% to 86.6% | 211 / 256 |
| f1 | 86.1% | | |

## Acceptance criterion (written before the frozen run)

| Metric | Threshold | Observed | Lower CI bound | Point estimate passes | Lower bound passes |
| --- | --- | --- | --- | --- | --- |
| precision | 95.0% | 76.8% | 70.1% | NO | NO |
| recall | 95.0% | 97.9% | 94.0% | yes | NO |
