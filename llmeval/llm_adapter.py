"""Run an LLM over a split and write predictions the protocol can score as `file:<tag>`.

    python -m llmeval llm-run --tag booking_v1 --prompt prompts/booking_v1.txt \
        --model <api-model-name> --split tuning

Frozen-set guard: running on the frozen split is refused unless
    1. `python -m llmeval freeze --model file:<tag>` was run first, and
    2. the prompt, model name and temperature still match what was frozen.
So the prompt cannot be edited after the lock without producing a refusal.

The API call is injectable (`complete=`) so the pipeline is testable offline.

In-session mode (`export_blinded` / `ingest`, bottom of the file) covers the case where the
"LLM" is a chat assistant working inside a session instead of an API call. Same guards.
"""
from __future__ import annotations

import hashlib
import json
import pathlib
import re
import time
from typing import Callable

import pandas as pd

from .split import get_part

ROOT = pathlib.Path(__file__).resolve().parents[1]
PREDS_DIR = ROOT / "preds"


def build_meta(prompt_path: pathlib.Path, model: str, temperature: float | None, max_tokens: int | None,
               extra: dict | None = None) -> dict:
    meta = {
        "prompt_file": prompt_path.name,
        "prompt_sha256": hashlib.sha256(prompt_path.read_bytes()).hexdigest(),
        "model": model,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if extra:
        meta.update(extra)
    return meta


def _guard(tag: str, split: str, meta: dict) -> None:
    """Shared by `run` and `ingest`: tuning is free, frozen needs a lock whose meta still matches."""
    from . import cli  # local import: avoids a cycle

    if split not in ("tuning", "frozen"):
        raise SystemExit("split must be 'tuning' or 'frozen'")
    PREDS_DIR.mkdir(exist_ok=True)
    if split == "frozen":
        lp = cli.lock_path(f"file:{tag}")
        if not lp.exists():
            raise SystemExit(f"Refused: no lock for file:{tag}. Tune on the tuning split, then `freeze --model file:{tag}`.")
        if json.loads(lp.read_text())["config"]["meta"] != meta:
            raise SystemExit("Refused: prompt, model or settings changed since the freeze.")
        cli.append_log({"event": "llm_frozen_run", "model": f"file:{tag}", "at": cli.now()})
    else:
        # Prompt iteration happens here: the meta file simply follows the current prompt.
        (PREDS_DIR / f"{tag}.meta.json").write_text(json.dumps(meta, indent=1))


def _merge_write(tag: str, rows: list[dict]) -> pathlib.Path:
    out = PREDS_DIR / f"{tag}.csv"
    new = pd.DataFrame(rows)
    if out.exists():
        old = pd.read_csv(out, dtype={"dialogue_id": str})
        new = pd.concat([old[~old["dialogue_id"].isin(new["dialogue_id"])], new])
    new.to_csv(out, index=False)
    return out


def parse_answer(text: str) -> int:
    """Expect {"booking_confirmed": true|false}. Anything else raises: no silent guessing."""
    match = re.search(r"\{[^{}]*\}", text, re.S)
    if match:
        try:
            value = json.loads(match.group(0)).get("booking_confirmed")
        except json.JSONDecodeError:
            value = None
        if isinstance(value, bool):
            return int(value)
    raise ValueError(f"Unparseable answer: {text[:80]!r}")


def anthropic_complete(model: str, temperature: float, max_tokens: int) -> Callable[[str], str]:
    import anthropic  # pip install anthropic ; reads ANTHROPIC_API_KEY

    client = anthropic.Anthropic()

    def complete(prompt: str) -> str:
        resp = client.messages.create(
            model=model,
            max_tokens=max_tokens,
            temperature=temperature,
            messages=[{"role": "user", "content": prompt}],
        )
        return "".join(block.text for block in resp.content if block.type == "text")

    return complete


def run(
    tag: str,
    split: str,
    prompt_path: pathlib.Path,
    model: str,
    temperature: float = 0.0,
    max_tokens: int = 50,
    complete: Callable[[str], str] | None = None,
) -> pathlib.Path:
    meta = build_meta(prompt_path, model, temperature, max_tokens)
    _guard(tag, split, meta)

    template = prompt_path.read_text()
    complete = complete or anthropic_complete(model, temperature, max_tokens)
    df = get_part(split)
    rows = []
    for did, transcript in zip(df["dialogue_id"], df["transcript"]):
        prompt = template.replace("{transcript}", transcript)
        for attempt in range(3):
            try:
                rows.append({"dialogue_id": did, "pred": parse_answer(complete(prompt))})
                break
            except Exception:  # noqa: BLE001 - retry transient API or format errors
                if attempt == 2:
                    raise
                time.sleep(2**attempt)
    return _merge_write(tag, rows)


# --- In-session mode -------------------------------------------------------------------
# The caller supplies the answers. The meta records that the run was in-session: no
# temperature control, and a script cannot replay it. Everything else is guarded as in `run`.

IN_SESSION = {"mode": "in_session", "replayable_by_script": False}


def export_blinded(tag: str, split: str) -> pd.DataFrame:
    """Transcripts only: no label and no annotation-derived column. Frozen export needs the lock."""
    from . import cli

    if split == "frozen" and not cli.lock_path(f"file:{tag}").exists():
        raise SystemExit(f"Refused: no lock for file:{tag}. Freeze before exporting the frozen split.")
    return get_part(split)[["dialogue_id", "transcript"]]


def ingest(tag: str, split: str, prompt_path: pathlib.Path, model: str, answers: dict[str, int]) -> pathlib.Path:
    """Write predictions for `split` from answers {dialogue_id: 0|1}, with the protocol's guards."""
    expected = set(get_part(split)["dialogue_id"])
    if set(answers) != expected:
        raise SystemExit(
            f"Expected exactly {len(expected)} answers for the {split} split, got {len(answers)} "
            f"({len(expected - set(answers))} missing, {len(set(answers) - expected)} unexpected)."
        )
    if any(v not in (0, 1) for v in answers.values()):
        raise SystemExit("Answers must be 0 or 1.")
    _guard(tag, split, build_meta(prompt_path, model, None, None, extra=IN_SESSION))
    return _merge_write(tag, [{"dialogue_id": k, "pred": int(v)} for k, v in sorted(answers.items())])
