# Evaluating a classifier on dialogue transcripts: tuning set, frozen set, confusion matrices

A small, reproducible harness that shows how to evaluate a text classifier (rule-based, classical ML, or an LLM) **without fooling yourself**: tune on one set, lock the model, score it **once** on a second set nobody has looked at, and report confusion matrices with confidence intervals.

Everything runs offline on public data. No API key is needed to reproduce the results below.

> **What is and isn't in the committed results.** The two models scored here are a hand-written rule set and a TF-IDF logistic regression. **No LLM was run for these numbers.** The harness is LLM-ready (`llm-run`, below) and applies the same lock to an LLM prompt, but running it needs your own API key.

## Task and data

- **Corpus:** MultiWOZ 2.2, 512 customer-service dialogues (first training shard), MIT licence. See `DATA_NOTICE.md`.
- **Input:** a full transcript (USER / SYSTEM turns).
- **Label:** `booking_confirmed = 1` if the system completed a booking, defined from the corpus' own dialogue-act annotations (`Booking-Book` or `Train-OfferBooked` on a SYSTEM turn). No manual labelling.
- **Prevalence:** 285 positives, 227 negatives. Hard cases are included on purpose: 52 dialogues contain a failed booking attempt, and 48 of them succeed on a retry.

## The protocol

1. **Split once.** Stratified 50 / 50 into a tuning set (256) and a frozen set (256). The frozen ids are fingerprinted (sha256) so any change is detectable.
2. **Iterate on the tuning set only.** Read every error, classify its cause, change the model.
3. **Freeze.** `freeze` records the model's config hash (source code and parameters; for an LLM: prompt hash, model name, temperature) and the **acceptance criterion**, written before the frozen run.
4. **Score once.** `evaluate-frozen` refuses if the model changed since the lock, if the frozen set changed, or if the model was already scored. A repeat can be forced, but it is logged and flagged as contaminated.
5. **Report** the confusion matrix, precision, recall, specificity and accuracy with 95% Wilson intervals, and whether the criterion holds on the point estimate **and** on the interval's lower bound.
6. **Compare models** on the same frozen examples with an exact McNemar test.

## Results

Candidate (`rules_v1`, chosen on the tuning set) and baseline (`tfidf_lr`, declared in advance) were each scored once on the 256 frozen dialogues. Criterion, fixed before the run: precision ≥ 95% and recall ≥ 95%.

| Frozen set | TP | FN | FP | TN | Precision (95% CI) | Recall (95% CI) | Accuracy (95% CI) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `rules_v1` | 141 | 1 | 3 | 111 | 97.9% (94.1–99.3) | 99.3% (96.1–99.9) | 98.4% (96.1–99.4) |
| `tfidf_lr` | 139 | 3 | 42 | 72 | 76.8% (70.1–82.3) | 97.9% (94.0–99.3) | 82.4% (77.3–86.6) |

<p>
  <img src="reports/confusion_rules_v1.png" alt="Confusion matrix of rules_v1 on the frozen set" width="360">
  <img src="reports/confusion_tfidf_lr.png" alt="Confusion matrix of tfidf_lr on the frozen set" width="360">
</p>

- **`rules_v1` meets the criterion on the point estimates, but not on precision's lower bound** (94.1% < 95%). With 256 examples the data cannot show, at 95% confidence, that precision clears 95%. That is reported as is, not rounded away.
- **The TF-IDF baseline looks fine on the tuning set and is not.** It scored 97.3% accuracy on the tuning set it was trained on, 80.1% in 5-fold cross-validation on that same set, and 82.4% on the frozen set. The in-sample number was never an estimate of performance; the frozen set is what exposed it.
- **Paired comparison:** `rules_v1` alone was right on 42 dialogues, `tfidf_lr` alone on 1 (exact McNemar, p ≈ 1e-11).

Full reports: `reports/frozen_rules_v1.md`, `reports/frozen_tfidf_lr.md`. The reasoning behind each design choice, and the next steps, are in [`docs/design_decisions.md`](docs/design_decisions.md).

## Tuning log (what actually happened)

| Step | Tuning-set result | What I learned |
| --- | --- | --- |
| `rules_v0`: "reference number" appears | accuracy 94.1% (precision 96.4%, recall 93.0%) | 15 errors read one by one. Misses: other wordings ("ref#", "Confirmation #", "I've booked"). False alarms: the phrase used inside a customer question. |
| `rules_v1`, first draft | recall fell to 51.7% | My own bug: I excluded utterances ending in "?", but confirmations often end with a follow-up question. Caught on the tuning set, fixed. |
| `rules_v1`, second draft | one miss left | "successfully booked" matched my failure cue "fully booked". Word boundary added. Taxi bookings (no reference, not in the label) excluded. |
| `rules_v1`, final | accuracy 98.8% (3 errors) | The 3 remaining errors look like annotation gaps, so I stopped: fitting them would be overfitting to label noise. |

The frozen-set accuracy (98.4%) is close to the tuning-set accuracy (98.8%), which is what a model tuned on a small, templated corpus without chasing noise should show.

## Limits to keep in mind

- **Labels come from annotations, not from a human re-read.** Of the 4 frozen errors of `rules_v1`, 3 appear to be annotation gaps (a confirmation code is visible in the text but the label says no booking), and 1 is a real rule miss (a reference code in an unusual format). I did not change the model after reading them.
- **MultiWOZ is templated, scripted dialogue.** A rule set scoring 98% here says little about real call transcripts. The point of the project is the evaluation protocol, not the score.
- **Before the split, I looked at corpus-level statistics and one example dialogue** to define the label. No frozen-set error was read before the single scored pass.
- **One corpus shard, one split, one seed.** Intervals reflect sampling noise on 256 examples only, not variation across splits.
- **Two models were scored on the frozen set** (a candidate and a baseline declared beforehand). Scoring more candidates would require a correction or a new frozen set.

## Reproduce

```bash
pip install -r requirements.txt
python -m pytest -q                       # 27 tests, offline
python scripts/build_dataset.py           # optional: rebuilds data/dialogues.csv (downloads ~70 MB)

python -m llmeval split                   # already committed; refuses to re-split without --force
python -m llmeval tune   --model rules_v0
python -m llmeval tune   --model rules_v1
python -m llmeval freeze --model rules_v1  --criterion "precision>=0.95,recall>=0.95"
python -m llmeval freeze --model tfidf_lr  --criterion "precision>=0.95,recall>=0.95"
python -m llmeval evaluate-frozen --model rules_v1
python -m llmeval evaluate-frozen --model tfidf_lr
python -m llmeval compare --a rules_v1 --b tfidf_lr
python -m llmeval figures                 # redraws the confusion figures from saved predictions, no re-scoring
```

The committed `splits/`, `frozen/` and `reports/` are the outputs of exactly these commands. A second `evaluate-frozen` on the same model is refused: to replay from scratch, delete `frozen/` and `reports/` first (the split itself is fixed by seed 42).

## Plugging in an LLM

```bash
pip install anthropic && export ANTHROPIC_API_KEY=...
python -m llmeval llm-run --tag booking_v1 --prompt prompts/booking_v1.txt --model <api-model-name> --split tuning
# read the errors, edit the prompt, repeat on the tuning split only
python -m llmeval freeze --model file:booking_v1 --criterion "precision>=0.95,recall>=0.95"
python -m llmeval llm-run --tag booking_v1 --prompt prompts/booking_v1.txt --model <api-model-name> --split frozen
python -m llmeval evaluate-frozen --model file:booking_v1
python -m llmeval compare --a file:booking_v1 --b rules_v1
```

`llm-run --split frozen` is refused unless the model was frozen and the prompt, model name and temperature still match the lock. The prompt's definition was written from the tuning-set observations (taxi bookings and retries). Output is strict JSON; anything unparseable raises instead of being guessed.

## Layout

```
llmeval/        split, metrics (Wilson, Clopper-Pearson, McNemar), models, LLM adapter, CLI, report
scripts/        dataset builder (public MultiWOZ 2.2)
prompts/        LLM prompt, versioned and hashed at freeze time
data/           dialogues.csv (512 rows)
splits/ frozen/ reports/   split ids + fingerprint, locks + access log, frozen-set reports
tests/          metrics, models, protocol guards (run in CI on Python 3.10 and 3.12)
docs/           design decisions and next steps
```
