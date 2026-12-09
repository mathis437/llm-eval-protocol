# llm-eval-protocol

**How to evaluate an LLM prompt (or any classifier) without fooling yourself.**

[![CI](https://github.com/mathis437/llm-eval-protocol/actions/workflows/ci.yml/badge.svg)](https://github.com/mathis437/llm-eval-protocol/actions/workflows/ci.yml)
![python](https://img.shields.io/badge/python-3.10%20%7C%203.12-blue)
![data](https://img.shields.io/badge/data-MultiWOZ%202.2%20(public)-lightgrey)

Task: read a customer-service dialogue and decide whether a booking was actually completed. Three very different models are tested on it (a hand-written rule set, a TF-IDF classifier, an LLM), but **the model is not the point. The measurement is.**

## In 30 seconds

- **The trap:** a model tuned on the data you look at will always look good. My TF-IDF baseline scored **97.3%** on its own tuning data and **82.4%** on data it had never seen.
- **The fix, built into the code:** split once, tune on one half, **lock** the model (hash of code, prompt and parameters) together with the pass/fail criterion, then score the other half **exactly once**. The code refuses if the model changed, the data changed, or the frozen set was already used.
- **The reporting:** confusion matrices, 95% confidence intervals, and a paired significance test between models. A result is "passed" only if the **lower bound of the interval** clears the bar, not just the point estimate.

<p align="center"><img src="docs/protocol.png" alt="Protocol: split once, tune, freeze, score once, report" width="900"></p>

> **In plain words:** it works like an exam. You can study (tune) with the practice questions, but the real exam questions stay sealed until you hand in your final answer, and you only get one attempt. Most evaluation mistakes with LLM prompts come from quietly grading the model on its own practice questions.

## What it found

<p align="center"><img src="docs/results.png" alt="Accuracy on the tuning set vs the frozen set for three models" width="900"></p>

| Frozen set (256 unseen dialogues) | Precision (95% CI) | Recall (95% CI) | Accuracy (95% CI) | Errors |
| --- | --- | --- | --- | --- |
| TF-IDF + logistic regression | 76.8% (70.1–82.3) | 97.9% (94.0–99.3) | 82.4% (77.3–86.6) | 45 |
| Rule set `rules_v1` | 97.9% (94.1–99.3) | 99.3% (96.1–99.9) | 98.4% (96.1–99.4) | 4 |
| LLM, in-session run (see caveats) | 97.9% (94.1–99.3) | 100.0% (97.4–100.0) | 98.8% (96.6–99.6) | 3 |

1. **The in-sample score was never an estimate.** TF-IDF: 97.3% on its training data, 80.1% in cross-validation, 82.4% on the frozen set. Only the frozen set told the truth.
2. **Rules and LLM are statistically tied** (exact McNemar: the LLM alone right on 1 dialogue, rules alone on 0, p = 1.0). Both beat TF-IDF clearly (p < 1e-10).
3. **Their remaining errors are shared.** The LLM and the rules make the *same* 3 false positives, and in two of them the transcript shows a confirmation code while the annotation says "no booking". That is label noise, not model weakness, and I deliberately did **not** tune to it.
4. **A pass is not always a proof.** `rules_v1` met its 95% criterion on point estimates, but not on precision's lower bound (94.1%). With 256 examples the data cannot demonstrate it. The report says so instead of rounding it away.

## Why I built it

I evaluate LLM prompts on call transcripts at work, and the failure mode is always the same: the prompt gets edited until it looks right on the cases someone read. This repo reproduces the method on **public data**, so it can be shown and reproduced by anyone: error-by-error reading on a tuning set, a frozen test with a pre-registered criterion, intervals instead of bare percentages, and an honest list of limits.

## Try it (offline, no API key)

```bash
git clone https://github.com/mathis437/llm-eval-protocol && cd llm-eval-protocol
pip install -r requirements.txt
python -m pytest -q                                   # 30 tests, ~2 s
python -m llmeval tune --model rules_v1               # iterate here, tuning set only
python -m llmeval evaluate-frozen --model rules_v1    # refused: already scored once, a second look is not allowed
```

The committed `frozen/` folder holds the locks and the access log of the real runs. To see the guards work from scratch, delete `frozen/` and `reports/`, freeze a model, edit its prompt or code, and try to score it: the CLI refuses and tells you why.

## Task and data

- **Corpus:** MultiWOZ 2.2, 512 customer-service dialogues (first training shard), MIT licence. See `DATA_NOTICE.md`.
- **Input:** a full transcript (USER / SYSTEM turns).
- **Label:** `booking_confirmed = 1` if the system completed a booking, defined from the corpus' own dialogue-act annotations (`Booking-Book` or `Train-OfferBooked` on a SYSTEM turn). No manual labelling.
- **Prevalence:** 285 positives, 227 negatives. Hard cases are included on purpose: 52 dialogues contain a failed booking attempt, and 48 of them succeed on a retry.

## The LLM run, and why it carries caveats

An LLM (Claude Sonnet 5.5) classified the dialogues from `prompts/booking_v1.txt`, the same prompt the API path uses. It went through the same protocol: transcripts exported **without labels** (`llm-export`: only `dialogue_id` and `transcript`), answers ingested (`llm-ingest`), the model frozen, then one scored pass on the frozen set. The criterion for this run was fixed at freeze time and is **looser than the one used for the two other models** (precision ≥ 90% and recall ≥ 90%, the CLI default, against 95% for the others). Do not compare pass/fail across rows; compare the intervals.

| Frozen set | TP | FN | FP | TN | Precision (95% CI) | Recall (95% CI) | Accuracy (95% CI) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| LLM, in-session (`file:claude_booking_v1`) | 142 | 0 | 3 | 111 | 97.9% (94.1–99.3) | 100.0% (97.4–100.0) | 98.8% (96.6–99.6) |

<p><img src="reports/confusion_file_claude_booking_v1.png" alt="Confusion matrix of the in-session LLM run on the frozen set" width="360"></p>

- **Tuning set** (256, same prompt, never edited after reading the errors): 253/256 correct, precision 97.9%, recall 100%.
- **Against `rules_v1`:** exact McNemar, the LLM alone right on 1 dialogue, `rules_v1` alone on 0 (p = 1.0). Statistically a tie. Against `tfidf_lr`: 42 vs 0 (p ≈ 5e-13).
- **The 3 frozen errors are all false positives, and `rules_v1` makes the same 3** (`PMUL1586`, `PMUL4468`, `SSNG0335`). In two of them the system turn states a confirmation code or a successful booking while the annotation says no booking; the third is an offer with a reference code the customer accepted. That points to label noise rather than a model weakness, but I did not re-label anything. The three tuning-set errors have the same shape.

**Why this is weaker evidence than the API path:**

1. **Not isolated.** The model that classified the data is the one that built this repository. It had read the README, the tuning log and the rules, and had seen the label definition. Its answers were produced without the label column, but isolation is by discipline, not by construction.
2. **No temperature or token control**, so the run is not reproducible by script. The meta file records `mode: in_session` and `replayable_by_script: false` and is part of the lock.
3. **Single run, one transcript at a time read in batches**, no repeat to measure run-to-run variation.
4. **The prompt reflects tuning-set observations** (taxi bookings, retries) and the corpus is templated, scripted dialogue, so a high score says little about real calls.

The result is useful as a demonstration that the protocol handles an LLM and as a plausible upper reference, not as a benchmark of the model. `llm-run` is the clean version: a fresh API call per dialogue, fixed temperature, replayable.

## Limits to keep in mind

- **Labels come from annotations, not from a human re-read.** Of the 4 frozen errors of `rules_v1`, 3 appear to be annotation gaps (a confirmation code is visible in the text but the label says no booking), and 1 is a real rule miss (a reference code in an unusual format). I did not change the model after reading them.
- **MultiWOZ is templated, scripted dialogue.** A rule set scoring 98% here says little about real call transcripts. The point of the project is the evaluation protocol, not the score.
- **Before the split, I looked at corpus-level statistics and one example dialogue** to define the label. No frozen-set error was read before the single scored pass.
- **One corpus shard, one split, one seed.** Intervals reflect sampling noise on 256 examples only, not variation across splits.
- **Three models were scored on the frozen set** (a candidate, a baseline declared beforehand, and an LLM run). Scoring many more candidates would require a multiple-comparison correction or a new frozen set.

## Go deeper

<details>
<summary><b>Protocol details and the full results write-up</b></summary>

1. **Split once.** Stratified 50 / 50 into a tuning set (256) and a frozen set (256). The frozen ids are fingerprinted (sha256) so any change is detectable.
2. **Iterate on the tuning set only.** Read every error, classify its cause, change the model.
3. **Freeze.** `freeze` records the model's config hash (source code and parameters; for an LLM: prompt hash, model name, temperature) and the **acceptance criterion**, written before the frozen run.
4. **Score once.** `evaluate-frozen` refuses if the model changed since the lock, if the frozen set changed, or if the model was already scored. A repeat can be forced, but it is logged and flagged as contaminated.
5. **Report** the confusion matrix, precision, recall, specificity and accuracy with 95% Wilson intervals, and whether the criterion holds on the point estimate **and** on the interval's lower bound.
6. **Compare models** on the same frozen examples with an exact McNemar test.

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

Full reports: `reports/frozen_rules_v1.md`, `reports/frozen_tfidf_lr.md`, `reports/frozen_file_claude_booking_v1.md`. The reasoning behind each design choice, and the next steps, are in [`docs/design_decisions.md`](docs/design_decisions.md).

</details>

<details>
<summary><b>Tuning log: what actually happened (including my own bug)</b></summary>

| Step | Tuning-set result | What I learned |
| --- | --- | --- |
| `rules_v0`: "reference number" appears | accuracy 94.1% (precision 96.4%, recall 93.0%) | 15 errors read one by one. Misses: other wordings ("ref#", "Confirmation #", "I've booked"). False alarms: the phrase used inside a customer question. |
| `rules_v1`, first draft | recall fell to 51.7% | My own bug: I excluded utterances ending in "?", but confirmations often end with a follow-up question. Caught on the tuning set, fixed. |
| `rules_v1`, second draft | one miss left | "successfully booked" matched my failure cue "fully booked". Word boundary added. Taxi bookings (no reference, not in the label) excluded. |
| `rules_v1`, final | accuracy 98.8% (3 errors) | The 3 remaining errors look like annotation gaps, so I stopped: fitting them would be overfitting to label noise. |

The frozen-set accuracy (98.4%) is close to the tuning-set accuracy (98.8%), which is what a model tuned on a small, templated corpus without chasing noise should show.

</details>

<details>
<summary><b>Reproduce every number</b></summary>

```bash
pip install -r requirements.txt
python -m pytest -q                       # 30 tests, offline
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

</details>

<details>
<summary><b>Plug in an LLM (API path or in-session path)</b></summary>

Replicable path, not run in this repository (needs your own API key):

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

In-session path (what produced the LLM row above), for a chat-based assistant instead of an API key:

```bash
python -m llmeval llm-export --tag claude_booking_v1 --split tuning --out tuning.txt   # no labels in the export
# the assistant answers {dialogue_id: 0|1} -> answers.json
python -m llmeval llm-ingest --tag claude_booking_v1 --prompt prompts/booking_v1.txt --model <name> --split tuning --answers answers.json
python -m llmeval tune --model file:claude_booking_v1
python -m llmeval freeze --model file:claude_booking_v1
python -m llmeval llm-export --tag claude_booking_v1 --split frozen --out frozen.txt     # refused without a lock
python -m llmeval llm-ingest ... --split frozen --answers frozen_answers.json
python -m llmeval evaluate-frozen --model file:claude_booking_v1
```

</details>

<details>
<summary><b>Repository layout</b></summary>

```
llmeval/        split, metrics (Wilson, Clopper-Pearson, McNemar), models, LLM adapter, CLI, report
scripts/        dataset builder (public MultiWOZ 2.2)
prompts/        LLM prompt, versioned and hashed at freeze time
data/           dialogues.csv (512 rows)
splits/ frozen/ reports/   split ids + fingerprint, locks + access log, frozen-set reports
tests/          metrics, models, protocol guards, in-session mode (run in CI on Python 3.10 and 3.12)
docs/           design decisions and next steps
```

</details>

Design rationale and next steps: [`docs/design_decisions.md`](docs/design_decisions.md). Figures above are drawn by `scripts/make_readme_figures.py`. Data: MultiWOZ 2.2, MIT licence (`DATA_NOTICE.md`).
