"""Tuning / frozen split, stratified on the label, with a fingerprint of the frozen ids."""
from __future__ import annotations

import hashlib
import json
import pathlib

import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = pathlib.Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "dialogues.csv"
SPLIT = ROOT / "splits" / "split.json"


def load_data() -> pd.DataFrame:
    return pd.read_csv(DATA, dtype={"dialogue_id": str})


def ids_fingerprint(ids) -> str:
    return hashlib.sha256("\n".join(sorted(map(str, ids))).encode()).hexdigest()


def make_split(seed: int = 42, frozen_frac: float = 0.5) -> dict:
    df = load_data()
    tuning, frozen = train_test_split(
        df["dialogue_id"], test_size=frozen_frac, random_state=seed, stratify=df["label"]
    )
    split = {
        "seed": seed,
        "frozen_frac": frozen_frac,
        "tuning_ids": sorted(tuning),
        "frozen_ids": sorted(frozen),
    }
    split["tuning_sha256"] = ids_fingerprint(split["tuning_ids"])
    split["frozen_sha256"] = ids_fingerprint(split["frozen_ids"])
    SPLIT.parent.mkdir(parents=True, exist_ok=True)
    SPLIT.write_text(json.dumps(split, indent=1))
    return split


def load_split() -> dict:
    if not SPLIT.exists():
        raise SystemExit("No split found. Run: python -m llmeval split")
    return json.loads(SPLIT.read_text())


def get_part(name: str) -> pd.DataFrame:
    """Return the 'tuning' or 'frozen' rows. Callers guard access to 'frozen'."""
    split = load_split()
    ids = set(split[f"{name}_ids"])
    df = load_data()
    return df[df["dialogue_id"].isin(ids)].reset_index(drop=True)
