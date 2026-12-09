import json

import pytest

from llmeval import cli, llm_adapter, models
from llmeval.llm_adapter import parse_answer
from llmeval.split import get_part, ids_fingerprint, load_data, load_split

ALWAYS_TRUE = lambda prompt: '{"booking_confirmed": true}'  # noqa: E731


def test_split_is_disjoint_complete_and_fingerprinted():
    s = load_split()
    tuning, frozen = set(s["tuning_ids"]), set(s["frozen_ids"])
    assert not tuning & frozen
    assert tuning | frozen == set(load_data()["dialogue_id"])
    assert ids_fingerprint(s["frozen_ids"]) == s["frozen_sha256"]


def test_split_is_stratified_on_the_label():
    prevalence = [get_part(p)["label"].mean() for p in ("tuning", "frozen")]
    assert abs(prevalence[0] - prevalence[1]) < 0.01


@pytest.mark.parametrize(
    "text, expected",
    [('{"booking_confirmed": true}', 1), ('noise {"booking_confirmed": false} noise', 0)],
)
def test_parse_answer_accepts_the_contract(text, expected):
    assert parse_answer(text) == expected


@pytest.mark.parametrize("text", ["yes", '{"booking_confirmed": "maybe"}', "{}", ""])
def test_parse_answer_refuses_to_guess(text):
    with pytest.raises(ValueError):
        parse_answer(text)


@pytest.fixture
def sandbox(tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "ROOT", tmp_path)  # reports/ land in the sandbox, not in the repo
    monkeypatch.setattr(cli, "FROZEN_DIR", tmp_path / "frozen")
    monkeypatch.setattr(cli, "LOG", tmp_path / "frozen" / "access_log.jsonl")
    monkeypatch.setattr(llm_adapter, "PREDS_DIR", tmp_path / "preds")
    monkeypatch.setattr(models, "PREDS_DIR", tmp_path / "preds")
    prompt = tmp_path / "p.txt"
    prompt.write_text("Classify: {transcript}")
    return tmp_path, prompt


def test_llm_cannot_touch_frozen_split_without_a_lock(sandbox):
    _, prompt = sandbox
    with pytest.raises(SystemExit, match="no lock"):
        llm_adapter.run("t", "frozen", prompt, "m", complete=ALWAYS_TRUE)


def test_llm_frozen_run_is_refused_after_prompt_edit(sandbox):
    tmp, prompt = sandbox
    llm_adapter.run("t", "tuning", prompt, "m", complete=ALWAYS_TRUE)
    cli.cmd_freeze(type("A", (), {"model": "file:t", "criterion": "recall>=0.9"})())
    prompt.write_text("Classify differently: {transcript}")  # edit AFTER the freeze
    with pytest.raises(SystemExit, match="changed since the freeze"):
        llm_adapter.run("t", "frozen", prompt, "m", complete=ALWAYS_TRUE)


def test_llm_end_to_end_one_pass_then_refused(sandbox):
    tmp, prompt = sandbox
    llm_adapter.run("t", "tuning", prompt, "m", complete=ALWAYS_TRUE)
    cli.cmd_freeze(type("A", (), {"model": "file:t", "criterion": "recall>=0.9"})())
    llm_adapter.run("t", "frozen", prompt, "m", complete=ALWAYS_TRUE)
    args = type("A", (), {"model": "file:t", "allow_repeat": False})()
    cli.cmd_evaluate_frozen(args)
    log = [json.loads(line) for line in cli.LOG.read_text().splitlines()]
    assert [e["event"] for e in log] == ["llm_frozen_run", "evaluated"]
    with pytest.raises(SystemExit, match="already scored"):
        cli.cmd_evaluate_frozen(args)


def test_frozen_evaluation_requires_a_lock(sandbox):
    args = type("A", (), {"model": "rules_v1", "allow_repeat": False})()
    with pytest.raises(SystemExit, match="no lock"):
        cli.cmd_evaluate_frozen(args)


def _answers_for(split):
    return {i: 1 for i in get_part(split)["dialogue_id"]}


def test_export_blinded_hides_labels_and_frozen_needs_a_lock(sandbox):
    _, prompt = sandbox
    out = llm_adapter.export_blinded("t", "tuning")
    assert list(out.columns) == ["dialogue_id", "transcript"]
    with pytest.raises(SystemExit, match="no lock"):
        llm_adapter.export_blinded("t", "frozen")


def test_ingest_requires_exact_coverage_and_binary_answers(sandbox):
    _, prompt = sandbox
    answers = _answers_for("tuning")
    missing = dict(list(answers.items())[1:])
    with pytest.raises(SystemExit):
        llm_adapter.ingest("t", "tuning", prompt, "m", missing)
    with pytest.raises(SystemExit):
        llm_adapter.ingest("t", "tuning", prompt, "m", {**answers, next(iter(answers)): 2})


def test_in_session_run_is_flagged_and_obeys_the_same_lock(sandbox):
    tmp, prompt = sandbox
    llm_adapter.ingest("t", "tuning", prompt, "m", _answers_for("tuning"))
    meta = json.loads((tmp / "preds" / "t.meta.json").read_text())
    assert meta["mode"] == "in_session" and meta["replayable_by_script"] is False
    cli.cmd_freeze(type("A", (), {"model": "file:t", "criterion": "recall>=0.9"})())
    prompt.write_text("Classify differently: {transcript}")  # edit AFTER the freeze
    with pytest.raises(SystemExit, match="changed since the freeze"):
        llm_adapter.ingest("t", "frozen", prompt, "m", _answers_for("frozen"))
