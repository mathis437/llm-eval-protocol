"""Command line entry point:  python -m llmeval <command>

split            create the tuning / frozen split (once)
tune             score a model on the TUNING set (free to repeat); dumps its errors
freeze           lock a model's config hash + acceptance criterion BEFORE touching the frozen set
evaluate-frozen  score the locked model on the FROZEN set, once
llm-run          run an LLM over a split and write predictions (frozen split is lock-guarded)
llm-export       in-session mode: write the split's transcripts WITHOUT labels (frozen needs the lock)
llm-ingest       in-session mode: read {dialogue_id: 0|1} answers and write predictions (same guards)
figures          redraw confusion figures from saved frozen predictions (no re-scoring)
compare          paired McNemar test between two models already scored on the frozen set
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
from datetime import datetime, timezone

import pandas as pd

from . import report as rp
from .metrics import confusion, mcnemar_exact, summarize
from .models import get_model
from .split import get_part, load_split, make_split

ROOT = pathlib.Path(__file__).resolve().parents[1]
FROZEN_DIR = ROOT / "frozen"
LOG = FROZEN_DIR / "access_log.jsonl"
DEFAULT_CRITERION = "precision>=0.90,recall>=0.90"


def config_hash(model) -> str:
    return hashlib.sha256(json.dumps(model.config(), sort_keys=True).encode()).hexdigest()


def lock_path(model_name: str) -> pathlib.Path:
    return FROZEN_DIR / f"lock_{model_name.replace(':', '_').replace('/', '_')}.json"


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def read_log() -> list[dict]:
    if not LOG.exists():
        return []
    return [json.loads(line) for line in LOG.read_text().splitlines() if line.strip()]


def append_log(entry: dict) -> None:
    FROZEN_DIR.mkdir(exist_ok=True)
    with LOG.open("a") as fh:
        fh.write(json.dumps(entry) + "\n")


def cmd_split(args) -> None:
    if (ROOT / "splits" / "split.json").exists() and not args.force:
        raise SystemExit("Split already exists. Re-splitting invalidates every frozen result; use --force if intended.")
    s = make_split(seed=args.seed)
    print(f"tuning={len(s['tuning_ids'])} frozen={len(s['frozen_ids'])} frozen_sha256={s['frozen_sha256'][:12]}")


def cmd_tune(args) -> None:
    tuning = get_part("tuning")
    model = get_model(args.model, tuning_df=tuning)
    pred = model.predict(tuning)
    cm = confusion(tuning["label"], pred)
    summary = summarize(cm)
    print(f"[tuning] model={args.model} n={len(tuning)}")
    print(rp.confusion_table(cm))
    print()
    print(rp.metrics_table(summary))
    errors = tuning.assign(pred=pred)
    errors = errors[errors["pred"] != errors["label"]]
    out = ROOT / "reports" / f"tuning_errors_{args.model.replace(':', '_')}.csv"
    out.parent.mkdir(exist_ok=True)
    errors[["dialogue_id", "label", "pred", "transcript"]].to_csv(out, index=False)
    print(f"\n{len(errors)} errors written to {out.relative_to(ROOT)} (read them one by one)")


def cmd_freeze(args) -> None:
    tuning = get_part("tuning")
    model = get_model(args.model, tuning_df=tuning)
    criterion = rp.parse_criterion(args.criterion)
    split = load_split()
    lock = {
        "model": args.model,
        "config_hash": config_hash(model),
        "config": model.config(),
        "criterion": criterion,
        "criterion_written_before_frozen_eval": True,
        "frozen_sha256": split["frozen_sha256"],
        "frozen_at": now(),
    }
    FROZEN_DIR.mkdir(exist_ok=True)
    lock_path(args.model).write_text(json.dumps(lock, indent=1))
    print(f"locked {args.model} config={lock['config_hash'][:12]} criterion={criterion}")


def cmd_evaluate_frozen(args) -> None:
    lp = lock_path(args.model)
    if not lp.exists():
        raise SystemExit(f"Refused: no lock for '{args.model}'. Run `freeze` first.")
    lock = json.loads(lp.read_text())
    split = load_split()
    if lock["frozen_sha256"] != split["frozen_sha256"]:
        raise SystemExit("Refused: the frozen set changed since the lock was written.")
    tuning = get_part("tuning")
    model = get_model(args.model, tuning_df=tuning)
    if config_hash(model) != lock["config_hash"]:
        raise SystemExit("Refused: the model changed since it was frozen. Re-tune, then freeze a new version.")
    previous = [e for e in read_log() if e["model"] == args.model and e["event"] in ("evaluated", "repeat")]
    if previous and not args.allow_repeat:
        raise SystemExit(
            f"Refused: {args.model} already scored on the frozen set at {previous[0]['at']}. "
            "A second look turns the frozen set into a tuning set. Use --allow-repeat to record a repeat."
        )
    frozen = get_part("frozen")
    pred = model.predict(frozen)
    cm = confusion(frozen["label"], pred)
    summary = summarize(cm)
    verdict = rp.check_criterion(summary, lock["criterion"])
    event = "repeat" if previous else "evaluated"
    append_log({"event": event, "model": args.model, "config_hash": lock["config_hash"], "at": now(), "n": len(frozen)})

    slug = args.model.replace(":", "_")
    (ROOT / "reports").mkdir(exist_ok=True)
    pd.DataFrame({"dialogue_id": frozen["dialogue_id"], "label": frozen["label"], "pred": pred}).to_csv(
        ROOT / "reports" / f"frozen_preds_{slug}.csv", index=False
    )
    rp.confusion_figure(cm, f"{args.model} on frozen set (n={len(frozen)})", ROOT / "reports" / f"confusion_{slug}.png")
    lines = [
        f"# Frozen-set result: `{args.model}`",
        "",
        f"- Scored on {len(frozen)} dialogues never used during tuning (frozen set sha256 `{split['frozen_sha256'][:12]}`).",
        f"- Model config frozen at {lock['frozen_at']} (hash `{lock['config_hash'][:12]}`); scored at {now()}.",
        f"- Passes on the frozen set so far: **{len(previous) + 1}**" + (" (repeat, results are contaminated)" if previous else " (single pass)") + ".",
        "",
        "## Confusion matrix",
        "",
        rp.confusion_table(cm),
        "",
        f"![confusion matrix](confusion_{slug}.png)",
        "",
        "## Metrics",
        "",
        rp.metrics_table(summary),
        "",
        "## Acceptance criterion (written before the frozen run)",
        "",
        "| Metric | Threshold | Observed | Lower CI bound | Point estimate passes | Lower bound passes |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for metric, v in verdict.items():
        lines.append(
            f"| {metric} | {rp.pct(v['threshold'])} | {rp.pct(v['value'])} | {rp.pct(v['ci_low'])} | "
            f"{'yes' if v['point_ok'] else 'NO'} | {'yes' if v['ci_ok'] else 'NO'} |"
        )
    out = ROOT / "reports" / f"frozen_{slug}.md"
    out.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def cmd_figures(args) -> None:
    """Redraw confusion-matrix figures from the saved frozen predictions. Never re-scores anything."""
    for path in sorted((ROOT / "reports").glob("frozen_preds_*.csv")):
        model = path.stem.removeprefix("frozen_preds_")
        preds = pd.read_csv(path)
        cm = confusion(preds["label"], preds["pred"])
        rp.confusion_figure(cm, f"{model} on frozen set (n={len(preds)})", ROOT / "reports" / f"confusion_{model}.png")
        print(f"redrew reports/confusion_{model}.png")


def cmd_llm_run(args) -> None:
    from .llm_adapter import run

    out = run(args.tag, args.split, ROOT / args.prompt, args.model, temperature=args.temperature)
    print(f"predictions for the {args.split} split written to {out.relative_to(ROOT)}")


def cmd_llm_export(args) -> None:
    from .llm_adapter import export_blinded

    df = export_blinded(args.tag, args.split)
    pathlib.Path(args.out).write_text(
        "\n".join(f"### {i}\n{t}\n" for i, t in zip(df["dialogue_id"], df["transcript"]))
    )
    print(f"{len(df)} blinded transcripts written to {args.out}")


def cmd_llm_ingest(args) -> None:
    from .llm_adapter import ingest

    answers = {str(k): int(v) for k, v in json.loads(pathlib.Path(args.answers).read_text()).items()}
    out = ingest(args.tag, args.split, ROOT / args.prompt, args.model, answers)
    print(f"{len(answers)} in-session answers for the {args.split} split written to {out.relative_to(ROOT)}")


def cmd_compare(args) -> None:
    a = pd.read_csv(ROOT / "reports" / f"frozen_preds_{args.a.replace(':', '_')}.csv")
    b = pd.read_csv(ROOT / "reports" / f"frozen_preds_{args.b.replace(':', '_')}.csv")
    m = a.merge(b, on=["dialogue_id", "label"], suffixes=("_a", "_b"))
    res = mcnemar_exact(m["label"], m["pred_a"], m["pred_b"])
    print(f"McNemar exact, {args.a} vs {args.b}, n={len(m)}: {res}")


def main(argv=None) -> None:
    p = argparse.ArgumentParser(prog="llmeval", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("split")
    s.add_argument("--seed", type=int, default=42)
    s.add_argument("--force", action="store_true")
    s.set_defaults(fn=cmd_split)
    t = sub.add_parser("tune")
    t.add_argument("--model", required=True)
    t.set_defaults(fn=cmd_tune)
    f = sub.add_parser("freeze")
    f.add_argument("--model", required=True)
    f.add_argument("--criterion", default=DEFAULT_CRITERION, help="e.g. 'precision>=0.90,recall>=0.90'")
    f.set_defaults(fn=cmd_freeze)
    e = sub.add_parser("evaluate-frozen")
    e.add_argument("--model", required=True)
    e.add_argument("--allow-repeat", action="store_true")
    e.set_defaults(fn=cmd_evaluate_frozen)
    r = sub.add_parser("llm-run", help="run an LLM over a split (needs `pip install anthropic` and ANTHROPIC_API_KEY)")
    r.add_argument("--tag", required=True)
    r.add_argument("--prompt", required=True, help="path relative to the project root")
    r.add_argument("--model", required=True, help="API model name")
    r.add_argument("--split", choices=["tuning", "frozen"], required=True)
    r.add_argument("--temperature", type=float, default=0.0)
    r.set_defaults(fn=cmd_llm_run)
    x = sub.add_parser("llm-export", help="in-session mode: transcripts without labels")
    x.add_argument("--tag", required=True)
    x.add_argument("--split", choices=["tuning", "frozen"], required=True)
    x.add_argument("--out", required=True)
    x.set_defaults(fn=cmd_llm_export)
    i = sub.add_parser("llm-ingest", help="in-session mode: answers JSON -> predictions")
    i.add_argument("--tag", required=True)
    i.add_argument("--prompt", required=True, help="path relative to the project root")
    i.add_argument("--model", required=True, help="model name recorded in the meta file")
    i.add_argument("--split", choices=["tuning", "frozen"], required=True)
    i.add_argument("--answers", required=True, help="JSON file {dialogue_id: 0|1}")
    i.set_defaults(fn=cmd_llm_ingest)
    sub.add_parser("figures", help="redraw confusion figures from saved frozen predictions").set_defaults(fn=cmd_figures)
    c = sub.add_parser("compare")
    c.add_argument("--a", required=True)
    c.add_argument("--b", required=True)
    c.set_defaults(fn=cmd_compare)
    args = p.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main()
