"""Models under test.

Every model exposes:
    name        : registry key
    config()    : JSON-serialisable dict that fully identifies the model.
                  Its hash is what gets frozen: change anything -> new hash -> the
                  frozen set refuses to score it.
    predict(df) : numpy array of 0/1, one per row of df.

Rule-based models and a TF-IDF baseline are bundled so the whole protocol runs offline.
An LLM plugs in through `FileModel` (see llm_adapter.py): the LLM writes a predictions
file, the protocol scores it exactly like any other model.
"""
from __future__ import annotations

import hashlib
import inspect
import json
import pathlib
import re

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
PREDS_DIR = ROOT / "preds"


def system_utterances(transcript: str) -> list[str]:
    return [line[len("SYSTEM:"):].strip() for line in transcript.split("\n") if line.startswith("SYSTEM:")]


def source_hash(obj) -> str:
    return hashlib.sha256(inspect.getsource(obj).encode()).hexdigest()


class RulesV0:
    """First attempt: a booking is confirmed if the system quotes a reference number."""

    name = "rules_v0"

    def config(self) -> dict:
        return {"name": self.name, "source_sha256": source_hash(type(self))}

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        out = []
        for t in df["transcript"]:
            text = " ".join(system_utterances(t)).lower()
            out.append(int("reference number" in text))
        return np.array(out)


class RulesV1:
    """Second attempt, written after reading the tuning errors of v0.

    A SYSTEM utterance confirms a booking if it has no failure cue and either quotes a
    booking/reference code next to a booking keyword, or uses a completion phrase
    ("I've booked", "you're all set", ...) without being about a taxi (taxi bookings
    carry no reference and are not counted by the label).
    """

    name = "rules_v1"
    KEYWORD = re.compile(r"\b(ref(erence)?|confirmation|booking|reservation)\b", re.I)
    CODE = re.compile(r"\b(?=[A-Za-z0-9]*\d)[A-Za-z0-9]{8}\b|\b[A-Z]{8}\b")
    TAXI = re.compile(
        r"taxi|car type|contact number|\b(tesla|bmw|ford|toyota|honda|audi|volvo|skoda|lexus|volkswagen|mercedes)\b",
        re.I,
    )
    DONE = re.compile(
        r"\b(i('ve| have)? (successfully )?booked"
        r"|i('ve| have)? made (a |the |your )?(reservation|booking)s?"
        r"|booking (was|is|has been) successful"
        r"|you('re| are) (all set|booked)"
        r"|(room|table|reservation|ticket|seat)s? (is|are|has been|have been) (booked|reserved|made))\b",
        re.I,
    )
    FAIL = re.compile(r"unsuccessful|unable|can't|cannot|couldn't|could not|not able|\bfully booked|not available|failed", re.I)

    def config(self) -> dict:
        return {"name": self.name, "source_sha256": source_hash(type(self))}

    def confirms(self, utterance: str) -> bool:
        u = utterance.strip()
        if self.FAIL.search(u):
            return False
        has_code = bool(self.KEYWORD.search(u)) and bool(self.CODE.search(u))
        return has_code or (bool(self.DONE.search(u)) and not self.TAXI.search(u))

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        return np.array([int(any(self.confirms(u) for u in system_utterances(t))) for t in df["transcript"]])


class TfidfLR:
    """Bag-of-words baseline on SYSTEM utterances, trained on the TUNING set only."""

    name = "tfidf_lr"
    PARAMS = {"ngram_range": [1, 2], "min_df": 2, "C": 1.0, "seed": 0}

    def __init__(self, tuning_df: pd.DataFrame):
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline

        self._train_ids = sorted(tuning_df["dialogue_id"].astype(str))
        self.pipe = make_pipeline(
            TfidfVectorizer(ngram_range=tuple(self.PARAMS["ngram_range"]), min_df=self.PARAMS["min_df"]),
            LogisticRegression(C=self.PARAMS["C"], max_iter=1000, random_state=self.PARAMS["seed"]),
        )
        texts = [" ".join(system_utterances(t)) for t in tuning_df["transcript"]]
        self.pipe.fit(texts, tuning_df["label"])

    def config(self) -> dict:
        return {
            "name": self.name,
            "params": self.PARAMS,
            "source_sha256": source_hash(type(self)),
            "train_ids_sha256": hashlib.sha256("\n".join(self._train_ids).encode()).hexdigest(),
        }

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        return self.pipe.predict([" ".join(system_utterances(t)) for t in df["transcript"]]).astype(int)


class FileModel:
    """Scores predictions produced elsewhere (e.g. by an LLM) as `file:<tag>`.

    Reads preds/<tag>.csv (columns: dialogue_id, pred) and preds/<tag>.meta.json, which
    records the prompt hash, model name and temperature. The meta file is what gets frozen.
    """

    def __init__(self, tag: str):
        self.tag = tag
        self.name = f"file:{tag}"
        meta_path = PREDS_DIR / f"{tag}.meta.json"
        pred_path = PREDS_DIR / f"{tag}.csv"
        if not meta_path.exists() or not pred_path.exists():
            raise SystemExit(f"Missing {meta_path.name} or {pred_path.name} in preds/")
        self.meta = json.loads(meta_path.read_text())
        self.preds = pd.read_csv(pred_path, dtype={"dialogue_id": str}).set_index("dialogue_id")["pred"]

    def config(self) -> dict:
        return {"name": self.name, "meta": self.meta}

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        missing = set(df["dialogue_id"]) - set(self.preds.index)
        if missing:
            raise SystemExit(f"{len(missing)} dialogues have no prediction in preds/{self.tag}.csv")
        return self.preds.loc[df["dialogue_id"]].astype(int).to_numpy()


def get_model(name: str, tuning_df: pd.DataFrame | None = None):
    if name == "rules_v0":
        return RulesV0()
    if name == "rules_v1":
        return RulesV1()
    if name == "tfidf_lr":
        if tuning_df is None:
            raise SystemExit("tfidf_lr needs the tuning set to train on")
        return TfidfLR(tuning_df)
    if name.startswith("file:"):
        return FileModel(name.split(":", 1)[1])
    raise SystemExit(f"Unknown model: {name}")
