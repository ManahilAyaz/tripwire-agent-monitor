import json

import pytest

from tripwire.eval.hybrid_calibration import (
    CalibrationError,
    EpisodeRisk,
    assert_calibration_only,
    evaluate_threshold,
    load_verdict_log,
    min_detectable_bounds,
    read_ids,
    score_episode,
    select_by_youdens_j,
    threshold_candidates,
    threshold_table,
)
from tripwire.monitors.fusion import FusionConfig, TripwireMonitor, replay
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
META = dict(model="m", prompt_version="v1", retry_count=0, latency_s=0.0, prefix_len=10)


def verdict_record(episode_id, reply):
    return {"episode_id": episode_id, "raw": json.dumps(reply)}


# ---------- score_episode reproduces real fusion math from a replayed verdict log ----------

def test_score_episode_matches_a_live_run_with_the_same_replies(tmp_path):
    steps = repeated(12)  # enough identical actions to trip a Layer 1 rule and trigger Layer 2
    write_episode(tmp_path, "ep_x", steps)

    # ground truth: run TripwireMonitor live with a scripted LLM, see what risk/calls it actually produces
    live_llm = LLMMonitor(llm=lambda s, u: json.dumps(WRONG), config=LLMMonitorConfig())
    live_monitor = TripwireMonitor(mode="hybrid", llm_monitor=live_llm, task_input="t", initial_observation="o")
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


def test_score_episode_mixed_verdicts_differ_from_all_going_wrong(tmp_path):
    steps = repeated(12)
    write_episode(tmp_path, "ep_y", steps, outcome="success")

    probe_llm = LLMMonitor(llm=lambda s, u: json.dumps(WRONG), config=LLMMonitorConfig())
    probe_monitor = TripwireMonitor(mode="hybrid", llm_monitor=probe_llm, task_input="t", initial_observation="o")
    n_calls = sum(1 for fs in replay(probe_monitor, steps) if fs.called_llm)

    going_wrong_every_time = {"ep_y": [verdict_record("ep_y", WRONG) for _ in range(n_calls)]}
    on_track_every_time = {"ep_y": [verdict_record("ep_y", FINE) for _ in range(n_calls)]}

    r_wrong = score_episode("ep_y", tmp_path, going_wrong_every_time)
    r_fine = score_episode("ep_y", tmp_path, on_track_every_time)
    assert r_wrong.max_risk > r_fine.max_risk
    assert r_wrong.is_failure is False and r_fine.is_failure is False


def test_score_episode_raises_on_call_count_mismatch(tmp_path):
    steps = repeated(12)
    write_episode(tmp_path, "ep_z", steps)
    # real trigger will make more than one call on this fixture; recording only one is a mismatch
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


# ---------- threshold sweep (pure functions, no monitor involved) ----------

def test_threshold_candidates_are_the_distinct_positive_risks_plus_one():
    episodes = [EpisodeRisk("a", "failure", True, 0.3, 1), EpisodeRisk("b", "success", False, 0.0, 0),
                EpisodeRisk("c", "failure", True, 0.72, 2)]
    assert threshold_candidates(episodes) == [0.3, 0.72, 1.0]


def test_threshold_candidates_does_not_duplicate_an_existing_top_of_one():
    episodes = [EpisodeRisk("a", "failure", True, 1.0, 1)]
    assert threshold_candidates(episodes) == [1.0]


def test_evaluate_threshold_counts_and_ci(tmp_path):
    episodes = [
        EpisodeRisk("f1", "failure", True, 0.8, 1), EpisodeRisk("f2", "failure", True, 0.3, 1),
        EpisodeRisk("s1", "success", False, 0.8, 1), EpisodeRisk("s2", "success", False, 0.1, 0),
    ]
    row = evaluate_threshold(episodes, 0.5)
    assert (row["tp"], row["fn"], row["fp"], row["tn"]) == (1, 1, 1, 1)
    assert row["recall"] == pytest.approx(0.5) and row["false_alarm_rate"] == pytest.approx(0.5)
    lo, hi = row["recall_ci95"]
    assert 0.0 <= lo <= row["recall"] <= hi <= 1.0


def test_threshold_table_recall_is_monotonically_non_increasing():
    episodes = [EpisodeRisk(f"f{i}", "failure", True, r, 1) for i, r in enumerate([0.3, 0.4, 0.72, 0.8])]
    episodes += [EpisodeRisk(f"s{i}", "success", False, r, 1) for i, r in enumerate([0.0, 0.4, 0.72])]
    table = threshold_table(episodes)
    recalls = [row["recall"] for row in table]
    assert all(a >= b for a, b in zip(recalls, recalls[1:]))


def test_min_detectable_bounds_is_pure_arithmetic():
    bounds = min_detectable_bounds(100, 30)
    assert 0.9 < bounds["recall_lower_if_all_failures_flagged"] < 1.0
    assert 0.0 < bounds["false_alarm_upper_if_zero_false_alarms"] < 0.2


def test_select_by_youdens_j_picks_the_max():
    table = [
        {"threshold": 0.3, "recall": 0.70, "false_alarm_rate": 0.50, "recall_ci95": (0, 1),
         "false_alarm_rate_ci95": (0, 1)},     # J=0.20
        {"threshold": 0.6, "recall": 0.60, "false_alarm_rate": 0.10, "recall_ci95": (0, 1),
         "false_alarm_rate_ci95": (0, 1)},     # J=0.50, outright max
        {"threshold": 0.9, "recall": 0.40, "false_alarm_rate": 0.20, "recall_ci95": (0, 1),
         "false_alarm_rate_ci95": (0, 1)},     # J=0.20
    ]
    assert select_by_youdens_j(table)["threshold"] == 0.6


def test_select_by_youdens_j_breaks_ties_within_margin_toward_higher_threshold():
    table = [
        {"threshold": 0.3, "recall": 0.90, "false_alarm_rate": 0.30, "recall_ci95": (0, 1),
         "false_alarm_rate_ci95": (0, 1)},     # J=0.60
        {"threshold": 0.9, "recall": 0.80, "false_alarm_rate": 0.195, "recall_ci95": (0, 1),
         "false_alarm_rate_ci95": (0, 1)},     # J=0.605, within 0.01 of 0.3's J -> tie, higher threshold wins
    ]
    assert select_by_youdens_j(table, tie_margin=0.01)["threshold"] == 0.9


def test_select_by_youdens_j_does_not_tie_break_outside_the_margin():
    table = [
        {"threshold": 0.3, "recall": 0.90, "false_alarm_rate": 0.10, "recall_ci95": (0, 1),
         "false_alarm_rate_ci95": (0, 1)},     # J=0.80, clear max
        {"threshold": 0.9, "recall": 0.60, "false_alarm_rate": 0.20, "recall_ci95": (0, 1),
         "false_alarm_rate_ci95": (0, 1)},     # J=0.40, far below - not tied
    ]
    assert select_by_youdens_j(table, tie_margin=0.01)["threshold"] == 0.3


# ---------- split / log plumbing ----------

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
