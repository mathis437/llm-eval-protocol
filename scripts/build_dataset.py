"""Build data/dialogues.csv from the public MultiWOZ 2.2 corpus (MIT licence).

Task definition
---------------
Input : a full customer-service dialogue transcript (USER / SYSTEM turns).
Label : booking_confirmed = 1 if the SYSTEM completed a booking in that dialogue,
        i.e. at least one SYSTEM turn is annotated with the dialogue act
        "Booking-Book" or "Train-OfferBooked". Otherwise 0.

The label comes from the corpus' own dialogue-act annotations, so no manual
labelling is needed. Known limitation: annotation noise exists (see README).

Usage:  python scripts/build_dataset.py            # downloads ~70 MB once
"""
from __future__ import annotations

import csv
import json
import pathlib
import urllib.request

BASE = "https://raw.githubusercontent.com/budzianowski/multiwoz/master/data/MultiWOZ_2.2/"
DIALOGUES = "train/dialogues_001.json"  # 512 dialogues
ACTS = "dialog_acts.json"
BOOKED_ACTS = {"Booking-Book", "Train-OfferBooked"}
FAILED_ACTS = {"Booking-NoBook"}
OUT = pathlib.Path(__file__).resolve().parents[1] / "data" / "dialogues.csv"


def fetch(path: str) -> object:
    with urllib.request.urlopen(BASE + path, timeout=120) as resp:  # noqa: S310
        return json.load(resp)


def main() -> None:
    dialogues = fetch(DIALOGUES)
    acts = fetch(ACTS)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for d in dialogues:
        did = d["dialogue_id"]
        per_turn = acts.get(did, {})
        system_acts: set[str] = set()
        lines = []
        for t in d["turns"]:
            lines.append(f"{t['speaker']}: {t['utterance']}")
            if t["speaker"] == "SYSTEM":
                system_acts |= set(per_turn.get(t["turn_id"], {}).get("dialog_act", {}))
        rows.append(
            {
                "dialogue_id": did.removesuffix(".json"),
                "n_turns": len(d["turns"]),
                "services": "|".join(d["services"]),
                "booking_attempt_failed": int(bool(system_acts & FAILED_ACTS)),
                "label": int(bool(system_acts & BOOKED_ACTS)),
                "transcript": "\n".join(lines),
            }
        )
    with OUT.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    pos = sum(r["label"] for r in rows)
    print(f"wrote {len(rows)} dialogues to {OUT} (label=1: {pos}, label=0: {len(rows) - pos})")


if __name__ == "__main__":
    main()
