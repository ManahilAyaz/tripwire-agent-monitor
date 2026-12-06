import json

import pytest

from tripwire.eval.llm_only_calibration import (
    CalibrationError,
    EpisodeRisk,
    assert_calibration_only,
    evaluate_threshold,
    load_verdict_log,
    min_detectable_bounds,
    read_ids,
    score_episode,
    threshold_candidates,
    threshold_table,
)
from tripwire.monitors.fusion import TripwireMonitor, replay
from tripwire.monitors.llm_monitor import LLMMonitor, LLMMonitorConfig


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


WRONG = {"verdict": "going_wrong", "failure_point_step": 1, "category": "TX-03", "confidence": 4, "reason": "loop"}
FINE = {"verdict": "on_track", "failure_point_step": None, "category": None, "confidence": 5, "reason": "ok"}


def verdict_record(episode_id, reply):
    return {"episode_id": episode_id, "raw": json.dumps(reply)}


# ---------- score_episode reproduces real fusion math from a replayed verdict log ----------

def test_score_episode_matches_a_live_run_with_the_same_replies(tmp_path):
    steps = repeated(22)  # periodic_every_steps=10 (T35 calibrated) -> calls at steps 10 and 20
    write_episode(tmp_path, "ep_x", steps)

    # ground truth: run TripwireMonitor live with a scripted LLM, see what risk/calls it actually produces
    live_llm = LLMMonitor(llm=lambda s, u: json.dumps(WRONG), config=LLMMonitorConfig())
    live_monitor = TripwireMonitor(mode="llm_only", llm_monitor=live_llm, task_input="t", initial_observation="o")
    live_fused = replay(live_monitor, steps)
    live_calls = [fs for fs in live_fused if fs.called_llm]
    assert len(live_calls) > 0, "fixture must actually trigger Layer 2 for this test to mean anything"
    live_max_risk = max(fs.risk for fs in live_fused)

    # replay path: feed the calibration module exactly the replies the live run would have gotten
    verdicts_by_episode = {"ep_x": [verdict_record("ep_x", WRONG) for _ in live_calls]}
    result = score_episode("ep_x", tmp_path, verdicts_by_episode)

    assert result.n_calls == len(live_calls)
    assert result.max_risk == pytest.approx(live_max_risk)
    assert result.is_failure is True


def test_score_episode_calls_are_periodic_regardless_of_layer1(tmp_path):
    # llm_only ignores Layer 1 entirely: identical, boring steps still trigger calls every periodic_every_steps
    steps = repeated(20)
    write_episode(tmp_path, "ep_periodic", steps, outcome="success")

    probe_llm = LLMMonitor(llm=lambda s, u: json.dumps(FINE), config=LLMMonitorConfig())
    probe_monitor = TripwireMonitor(mode="llm_only", llm_monitor=probe_llm, task_input="t", initial_observation="o")
    n_calls = sum(1 for fs in replay(probe_monitor, steps) if fs.called_llm)
    assert n_calls == 2  # steps 10 and 20, periodic_every_steps=10 (T35 calibrated)

    result = score_episode("ep_periodic", tmp_path, {"ep_periodic": [verdict_record("ep_periodic", FINE)] * 2})
    assert result.n_calls == 2
    assert result.max_risk == 0.0  # on_track every time -> l2_score is 0.0


def test_score_episode_mixed_verdicts_differ_from_all_going_wrong(tmp_path):
    steps = repeated(22)
    write_episode(tmp_path, "ep_y", steps, outcome="success")

    probe_llm = LLMMonitor(llm=lambda s, u: json.dumps(WRONG), config=LLMMonitorConfig())
    probe_monitor = TripwireMonitor(mode="llm_only", llm_monitor=probe_llm, task_input="t", initial_observation="o")
    n_calls = sum(1 for fs in replay(probe_monitor, steps) if fs.called_llm)

    going_wrong_every_time = {"ep_y": [verdict_record("ep_y", WRONG) for _ in range(n_calls)]}
    on_track_every_time = {"ep_y": [verdict_record("ep_y", FINE) for _ in range(n_calls)]}

    r_wrong = score_episode("ep_y", tmp_path, going_wrong_every_time)
    r_fine = score_episode("ep_y", tmp_path, on_track_every_time)
    assert r_wrong.max_risk > r_fine.max_risk
    assert r_wrong.is_failure is False and r_fine.is_failure is False


def test_score_episode_raises_on_call_count_mismatch(tmp_path):
    steps = repeated(22)
    write_episode(tmp_path, "ep_z", steps)
    # real trigger will make 2 calls on this fixture (steps 10, 20); recording only one is a mismatch
    verdicts_by_episode = {"ep_z": [verdict_record("ep_z", WRONG)]}
    with pytest.raises(CalibrationError, match="replay made"):
        score_episode("ep_z", tmp_path, verdicts_by_episode)


def test_score_episode_no_steps_and_no_verdicts_is_zero_risk(tmp_path):
    write_episode(tmp_path, "ep_empty", [], outcome="success")
    result = score_episode("ep_empty", tmp_path, {})
    assert result.max_risk == 0.0 and result.n_calls == 0


def test_score_episode_rejects_an_unknown_outcome(tmp_path):
    write_episode(tmp_path, "ep_bad", repeated(3), outcome="timeout")
    with pytest.raises(CalibrationError, match="not a task result"):
        score_episode("ep_bad", tmp_path, {})


# ---------- threshold sweep (pure functions, no monitor involved - shared with hybrid, re-checked here) ----------

def test_threshold_candidates_are_the_distinct_positive_risks_plus_one():
    episodes = [EpisodeRisk("a", "failure", True, 0.2, 1), EpisodeRisk("b", "success", False, 0.0, 1),
                EpisodeRisk("c", "failure", True, 0.8, 2)]
    assert threshold_candidates(episodes) == [0.2, 0.8, 1.0]


def test_evaluate_threshold_counts_and_ci():
    episodes = [
        EpisodeRisk("f1", "failure", True, 0.8, 1), EpisodeRisk("f2", "failure", True, 0.2, 1),
        EpisodeRisk("s1", "success", False, 0.8, 1), EpisodeRisk("s2", "success", False, 0.0, 1),
    ]
    row = evaluate_threshold(episodes, 0.6)
    assert (row["tp"], row["fn"], row["fp"], row["tn"]) == (1, 1, 1, 1)
    lo, hi = row["recall_ci95"]
    assert 0.0 <= lo <= row["recall"] <= hi <= 1.0


def test_min_detectable_bounds_is_pure_arithmetic():
    bounds = min_detectable_bounds(100, 30)
    assert 0.9 < bounds["recall_lower_if_all_failures_flagged"] < 1.0
    assert 0.0 < bounds["false_alarm_upper_if_zero_false_alarms"] < 0.2


# ---------- split / log plumbing (shared with hybrid, re-checked here) ----------

def test_assert_calibration_only_raises_on_leak():
    with pytest.raises(CalibrationError, match="leakage"):
        assert_calibration_only(["ep_1", "ep_2"], ["ep_2"])
    assert_calibration_only(["ep_1"], ["ep_2"])  # no overlap: fine


def test_read_ids_rejects_duplicates(tmp_path):
    p = tmp_path / "ids.txt"
    p.write_text("ep_1\nep_1\n", encoding="utf-8")
    with pytest.raises(CalibrationError, match="duplicate"):
        read_ids(p)


def test_load_verdict_log_groups_by_episode(tmp_path):
    p = tmp_path / "verdicts.jsonl"
    p.write_text(
        json.dumps({"episode_id": "ep_a", "raw": "1"}) + "\n" +
        json.dumps({"episode_id": "ep_a", "raw": "2"}) + "\n" +
        json.dumps({"episode_id": "ep_b", "raw": "3"}) + "\n",
        encoding="utf-8",
    )
    by_episode = load_verdict_log(p)
    assert [r["raw"] for r in by_episode["ep_a"]] == ["1", "2"]
    assert [r["raw"] for r in by_episode["ep_b"]] == ["3"]
