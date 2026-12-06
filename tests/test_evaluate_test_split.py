import json
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
from evaluate_test_split import first_alarm_step, load_full_corpus_ground_truth  # noqa: E402

from tripwire.eval.calibration_common import CalibrationError


def step(n, action="go to a", obs="ok", **kw):
    return {"type": "step", "step": n, "action": action, "observation": obs, "thought": "", "parse_ok": True,
            "is_think": False, "mapping": "exact", "raw_action": action, **kw}


def repeated(n):
    return [step(i) for i in range(1, n + 1)]


def write_episode(tmp_path, episode_id, steps, outcome="failure", task_input="t", initial_observation="o"):
    lines = [json.dumps(s) for s in steps]
    lines.append(json.dumps({"type": "episode_summary", "episode_id": episode_id, "outcome": outcome,
                              "task_input": task_input, "initial_observation": initial_observation,
                              "num_steps": len(steps)}))
    (tmp_path / f"{episode_id}.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_annotation(path, episode_id, annotator, label, fdfp=None, recovered=False):
    rec = {"record_type": "episode_annotation", "guideline_version": "1.1", "episode_id": episode_id,
          "annotator": annotator, "raw_outcome": label, "episode_label": label,
          "termination_reason": "environment_end", "all_steps_reviewed": True,
          "patterns": ([{"pattern_id": "p1", "category_id": "TX-03", "secondary_category_ids": [],
                        "first_suspicious_step": 1, "first_defensible_failure_point": fdfp,
                        "last_step": 10, "recovered": recovered, "recovery_step": None}] if fdfp else []),
          "notes": ""}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rec) + "\n", encoding="utf-8")


def test_first_alarm_step_rule_only_needs_no_verdict_log(tmp_path):
    steps = repeated(12)  # enough identical actions to trip a Layer 1 rule
    write_episode(tmp_path, "ep_a", steps)
    alarm, outcome = first_alarm_step("rule_only", "ep_a", tmp_path, {})
    assert outcome == "failure"
    assert alarm is not None and alarm >= 1


def test_first_alarm_step_raises_on_a_call_count_mismatch(tmp_path):
    # hybrid will try to call Layer 2; an empty verdict log for a flagged episode is a mismatch
    steps = repeated(12)
    write_episode(tmp_path, "ep_b", steps)
    with pytest.raises(CalibrationError):
        first_alarm_step("hybrid", "ep_b", tmp_path, {})


def test_load_full_corpus_ground_truth_only_reads_the_full_subdir(tmp_path):
    # a pilot and a full annotation sharing an episode_id are NOT the same episode (different corpora,
    # reused numbering) - only */full/*.jsonl must be read, so this must not raise a duplicate error
    write_annotation(tmp_path / "kashmala" / "pilot" / "ep_0008.jsonl", "ep_0008", "kashmala", "success")
    write_annotation(tmp_path / "kashmala" / "full" / "ep_0008.jsonl", "ep_0008", "kashmala", "failure", fdfp=5)
    truth = load_full_corpus_ground_truth(tmp_path)
    assert truth["ep_0008"].is_failure is True and truth["ep_0008"].fdfp == 5


def test_load_full_corpus_ground_truth_still_raises_on_a_real_duplicate(tmp_path):
    write_annotation(tmp_path / "aqsa" / "full" / "ep_0009.jsonl", "ep_0009", "aqsa", "failure", fdfp=3)
    write_annotation(tmp_path / "kashmala" / "full" / "ep_0009.jsonl", "ep_0009", "kashmala", "failure", fdfp=4)
    with pytest.raises(ValueError, match="duplicate"):
        load_full_corpus_ground_truth(tmp_path)
