"""Tests for scripts/validate_logs.py (T28)."""

import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
from validate_logs import main, validate_file  # noqa: E402

STEP = {
    "type": "step", "episode_id": "ep_test", "step": 1, "timestamp": "2026-11-22T10:00:00.000Z",
    "thought": "", "action": "look", "observation": "You see nothing.", "parse_ok": True,
    "retry_count": 0, "raw_action": "look", "mapping": "exact", "normalized_action": "look",
    "similarity": 1.0, "is_think": False, "admissible_actions": ["look"],
}
THINK = {**STEP, "step": 1, "is_think": True, "action": "", "thought": "I should look around."}
SUMMARY = {
    "type": "episode_summary", "schema_version": "1.5", "episode_id": "ep_test",
    "task_id": "t", "task_input": "x", "initial_observation": "y", "num_steps": 1,
    "outcome": "success", "model": "llama3.1:8b", "max_steps": 50,
    "start_timestamp": "2026-11-22T10:00:00.000Z", "end_timestamp": "2026-11-22T10:00:01.000Z",
    "task_type": "put", "prompt_version": "react_v3.1",
}


def _write(tmp_path, episode_id, lines):
    path = tmp_path / f"{episode_id}.jsonl"
    path.write_text("\n".join(json.dumps(line) for line in lines) + "\n", encoding="utf-8")
    return path


def test_valid_episode_has_no_problems_and_reports_its_outcome(tmp_path):
    path = _write(tmp_path, "ep_test", [STEP, SUMMARY])
    errors, outcome = validate_file(path)
    assert errors == []
    assert outcome == "success"


def test_missing_summary_line_is_unfinished_not_invalid(tmp_path):
    path = _write(tmp_path, "ep_test", [STEP])
    errors, outcome = validate_file(path)
    assert outcome is None
    assert any("unfinished" in e for e in errors)


def test_think_turns_are_step_lines_but_excluded_from_num_steps(tmp_path):
    real_step = {**STEP, "step": 2}
    summary = {**SUMMARY, "num_steps": 1}
    path = _write(tmp_path, "ep_test", [THINK, real_step, summary])
    errors, outcome = validate_file(path)
    assert errors == []
    assert outcome == "success"


def test_step_gap_is_flagged(tmp_path):
    skipped = {**STEP, "step": 3}
    path = _write(tmp_path, "ep_test", [STEP, skipped, SUMMARY])
    errors, _ = validate_file(path)
    assert any("gap" in e for e in errors)


def test_duplicate_step_number_is_flagged(tmp_path):
    path = _write(tmp_path, "ep_test", [STEP, STEP, {**SUMMARY, "num_steps": 2}])
    errors, _ = validate_file(path)
    assert any("more than once" in e for e in errors)


def test_num_steps_mismatch_is_flagged(tmp_path):
    path = _write(tmp_path, "ep_test", [STEP, {**SUMMARY, "num_steps": 5}])
    errors, _ = validate_file(path)
    assert any("num_steps" in e for e in errors)


def test_missing_step_key_is_flagged(tmp_path):
    bad_step = dict(STEP)
    del bad_step["retry_count"]
    path = _write(tmp_path, "ep_test", [bad_step, SUMMARY])
    errors, _ = validate_file(path)
    assert any("keys differ" in e for e in errors)


def test_episode_id_mismatch_with_file_name_is_flagged(tmp_path):
    path = _write(tmp_path, "ep_other", [STEP, SUMMARY])
    errors, _ = validate_file(path)
    assert any("does not match the file name" in e for e in errors)


def test_unknown_outcome_is_flagged(tmp_path):
    path = _write(tmp_path, "ep_test", [STEP, {**SUMMARY, "outcome": "timeout"}])
    errors, outcome = validate_file(path)
    assert any("outcome" in e for e in errors)
    assert outcome is None


def test_main_reports_the_split_and_excludes_error_from_the_corpus(tmp_path, capsys):
    _write(tmp_path, "ep_0001", [{**STEP, "episode_id": "ep_0001"},
                                  {**SUMMARY, "episode_id": "ep_0001"}])
    _write(tmp_path, "ep_0002", [{**STEP, "episode_id": "ep_0002"},
                                  {**SUMMARY, "episode_id": "ep_0002", "outcome": "failure"}])
    _write(tmp_path, "ep_0003", [{**STEP, "episode_id": "ep_0003"},
                                  {**SUMMARY, "episode_id": "ep_0003", "outcome": "error"}])

    exit_code = main(["--corpus-dir", str(tmp_path)])
    out = capsys.readouterr().out

    assert exit_code == 0
    assert "success=1 failure=1 max_steps=0 error=1" in out
    assert "success rate: 1/2" in out


def test_main_returns_nonzero_when_a_file_is_unfinished(tmp_path):
    _write(tmp_path, "ep_0001", [STEP])
    assert main(["--corpus-dir", str(tmp_path)]) == 1
