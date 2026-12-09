# Design decisions

Why the harness is built the way it is, and what each choice costs.

| Decision | Why | What it costs or what I rejected |
| --- | --- | --- |
| Two sets, split once, ids fingerprinted | A set you tune on stops measuring anything. Fingerprinting makes silent changes to the frozen set detectable. | Half the data is never used for development. With 512 dialogues that is a real price (see "Next steps"). |
| Freeze = hash of the model's source and parameters, plus the acceptance criterion | "I didn't change anything" becomes a check, not a promise. The criterion is fixed before the number exists, so it cannot drift toward the result. | A trivial edit (a comment) changes the hash for rule models. For an LLM the hash covers prompt file, model name and temperature, which is the right granularity. |
| One scored pass, repeats logged and flagged | A second look at the frozen set is tuning by another name. | It is a speed bump, not a vault: someone can delete the log. It protects against honest mistakes, not against cheating. |
| Wilson intervals for rates | Reliable when n is modest or the rate is near 0 or 1, unlike the normal approximation. Clopper-Pearson (exact) is kept for the "zero errors in n" case. | Wilson is slightly liberal compared with the exact interval; at n = 256 the difference is small. |
| Criterion checked on the point estimate and on the interval's lower bound | The point estimate alone rewards luck. Showing both makes "passes, but not demonstrated" visible. | Stricter, so a good model can look like it fails. That is the intended trade. |
| Exact McNemar for model comparison | Both models are scored on the same examples, so the comparison must be paired. Only the discordant cases carry information. | It ignores how many cases both models got right. That is correct for the question "is one better?", not for "how good is each?". |
| Labels from the corpus' dialogue-act annotations | No manual labelling, fully reproducible, public. | Annotation noise sets a ceiling on measured accuracy. 3 of the 4 frozen errors of `rules_v1` look like label gaps, and the LLM makes 3 of the same errors. |
| A rule-based candidate and a TF-IDF baseline as the offline core | The protocol is the subject, and it must run offline for anyone cloning the repo. | Rules on templated dialogue say little about real transcripts. |
| An in-session LLM run next to them, flagged as such | Shows the protocol handling an LLM without needing an API key: blinded export, same lock, one pass. The meta file (`mode: in_session`, `replayable_by_script: false`) is part of the config hash, so the caveat cannot be dropped silently. | Not isolated (the classifier built the repo), no temperature control, not replayable. Its 90% criterion is looser than the 95% used for the other two. It is a demonstration and a plausible reference, not a model benchmark. The API path (`llm-run`) is the clean version and has not been run here. |
| Tuning on rules, reading every error | Reading errors one by one is the step that finds bugs. It found one of mine (a rule that dropped confirmations ending in a question). | Rule-writing is not what an LLM prompt iteration looks like, but the loop (read errors, group causes, change, re-measure on the tuning set only) is the same. |
| Stop when the remaining errors look like noise | Chasing 3 label gaps would overfit the rules to the tuning set. | It leaves a few points on the table by design. |

## Next steps, in order of value

1. **Run the LLM through `llm-run` with an API key** (fixed temperature, one call per dialogue, replayable) and compare with the in-session numbers: the gap is the cost of the in-session shortcut.
2. **More data for the frozen set.** At the observed precision (97.9%), the interval's lower bound only just clears 95% from about 200 predicted-positive dialogues (144 here), and with a comfortable margin around 300.
3. **Re-label a sample by hand** (two annotators, report agreement) to put a number on the annotation noise instead of calling it "apparent".
4. **Repeat the split with several seeds** to show how much of the interval width is sampling and how much is the split.
