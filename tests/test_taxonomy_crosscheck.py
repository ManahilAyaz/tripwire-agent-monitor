"""T36: checks for the AgentErrorBench cross-check script and document."""

import importlib.util
import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("t36", ROOT / "scripts" / "taxonomy_unobserved_objects.py")
t36 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(t36)

ADM = ["go to desk 1", "take pen 1 from desk 1", "look"]


def step(n, action, obs, admissible=ADM, **kw):
    return {"type": "step", "step": n, "action": action, "observation": obs, "parse_ok": True, "is_think": False,
            "admissible_actions": admissible, "mapping": "none", **kw}


def test_rejected_action_naming_a_never_seen_object_is_flagged():
    steps = [
        step(1, "go to desk 1", "You arrive at desk 1. On the desk 1, you see a pen 1."),
        step(2, "take pen 3 from desk 1", "Nothing happens."),      # pen 3 never seen
        step(3, "take pen 1 from desk 2", "Nothing happens."),      # pen 1 seen, desk 2 is in the reset text
    ]
    got = t36.unobserved_rejections(steps, "You are in a room. You see a desk 1, and a desk 2.")
    assert got == [(2, ["pen 3"]), (3, [])]


def test_object_first_seen_later_does_not_count_for_the_earlier_step():
    steps = [step(1, "take pen 1 from desk 1", "Nothing happens.", admissible=["look"]),
             step(2, "go to desk 1", "You arrive at desk 1. On the desk 1, you see a pen 1.")]
    assert t36.unobserved_rejections(steps, "You see a desk 1.") == [(1, ["pen 1"])]


def test_only_rejected_steps_are_listed():
    steps = [
        step(1, "look", "Nothing happens."),                                   # admissible: no-effect, not rejected
        step(2, "take pen 3 from desk 1", "You pick up the pen 3."),            # not a no-effect reply
        step(3, "take pen 3 from desk 1", "Nothing happens.", mapping="exact"),  # mapped: inconsistent log, not rejected
        step(4, "take pen 3 from desk 1", "Nothing happens.", admissible=[]),    # validity unknown, not rejected
    ]
    assert t36.unobserved_rejections(steps, "") == []


def test_think_turns_and_parse_failures_are_ignored():
    steps = [
        {"type": "step", "step": 1, "action": "", "observation": "OK.", "parse_ok": True, "is_think": True},
        step(2, "take pen 3 from desk 1", "Nothing happens.", parse_ok=False),
    ]
    assert t36.unobserved_rejections(steps, "") == []


def test_summarise_counts():
    rows = {"a": ("failure", [(1, ["x 1"]), (2, [])]), "b": ("success", []), "c": ("failure", [(1, [])])}
    s = t36.summarise(rows)
    assert (s["episodes"], s["episodes_with_rejection"], s["episodes_with_unobserved_object"]) == (3, 2, 1)
    assert (s["rejected_steps"], s["rejected_steps_naming_unobserved_object"]) == (3, 1)
    assert s["share_of_rejected_steps"] == pytest.approx(1 / 3, abs=1e-4)


def test_script_writes_json_for_a_small_corpus(tmp_path):
    ep = [step(1, "take pen 3 from desk 1", "Nothing happens."),
          {"type": "episode_summary", "outcome": "failure", "initial_observation": "You see a desk 1."}]
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "ep_0001.jsonl").write_text("\n".join(json.dumps(x) for x in ep) + "\n")
    out = tmp_path / "out" / "r.json"
    assert t36.main(["--raw-dir", str(raw), "--out", str(out)]) == 0
    data = json.loads(out.read_text())
    assert data["all"]["rejected_steps_naming_unobserved_object"] == 1
    assert data["per_episode"]["ep_0001"]["with_unobserved_object"] == 1
    assert t36.main(["--raw-dir", str(tmp_path / "empty"), "--out", str(out)]) == 1


def test_crosscheck_document_covers_every_category_and_cites_the_source():
    doc = (ROOT / "docs" / "taxonomy_agenterrorbench_crosscheck.md").read_text(encoding="utf-8")
    taxonomy = (ROOT / "docs" / "taxonomy.md").read_text(encoding="utf-8")
    ids = sorted(set(re.findall(r"^### (TX-\d\d)", taxonomy, re.M)))
    assert ids == [f"TX-0{i}" for i in range(1, 9)] + ["TX-99"]
    for tx in ids:
        assert tx in doc, tx
    assert "2509.25370" in doc and "taxonomy_agenterrorbench_crosscheck.md" in taxonomy
