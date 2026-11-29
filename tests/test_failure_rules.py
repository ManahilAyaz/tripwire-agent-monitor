"""Unit tests for the T19 rules (repeated unsuccessful actions, invalid-action bursts).

Run from the repository root after `pip install -e .`:
    python -m pytest tests/test_failure_rules.py -v
"""

import json
from pathlib import Path

import pytest

from tripwire.monitors.failure_rules import (
    DEFAULT_BURST_THRESHOLD,
    DEFAULT_BURST_WINDOW,
    DEFAULT_UNSUCCESSFUL_THRESHOLD,
    EFFECTIVE,
    NO_EFFECT,
    REJECTED,
    FailureRulesConfig,
    assess_step,
    check_repeated_failures,
    load_config,
)
from tripwire.trajectory.logger import load_prefix

ROOT = Path(__file__).resolve().parents[1]
NH = "Nothing happens."
ADMISSIBLE = ["go to desk 1", "take pen 1 from desk 1", "look", "inventory"]


def step(n, action, observation="You arrive at somewhere.", admissible=None, mapping=None, **extra):
    """A schema v1.5 step line. By default the action is admissible and effective."""
    admissible = list(ADMISSIBLE) if admissible is None else admissible
    if mapping is None:
        mapping = "exact" if action in admissible else "none"
    record = {
        "type": "step", "episode_id": "ep_0001", "step": n, "timestamp": "2026-11-25T18:14:25.836Z",
        "thought": "private reasoning text", "action": action, "observation": observation,
        "parse_ok": True, "retry_count": 0, "raw_action": action, "mapping": mapping,
        "normalized_action": action, "similarity": 1.0, "is_think": False, "admissible_actions": admissible,
    }
    record.update(extra)
    return record


def rejected(n, action="take pen 9 from desk 1", **extra):
    """A rejected step: not admissible, mapping none, no-effect reply."""
    return step(n, action, observation=NH, **extra)


def no_effect(n, action="take pen 1 from desk 1", **extra):
    """A valid (admissible) command that had no visible effect."""
    return step(n, action, observation=NH, **extra)


def think(n):
    return step(n, "", observation="OK.", is_think=True, mapping="none")


def summary(outcome="failure"):
    return {"type": "episode_summary", "schema_version": "1.5", "episode_id": "ep_0001", "outcome": outcome,
            "task_input": "x", "initial_observation": "y", "num_steps": 3, "max_steps": 50}


def alerts(result, rule_id):
    return [a for a in result.alerts if a.rule_id == rule_id]


# ---------------------------------------------------------------------------
# Step status: a bare "Nothing happens." is not proof of an invalid action
# ---------------------------------------------------------------------------

class TestStepStatus:
    CFG = FailureRulesConfig()

    def test_effective_step(self):
        assessed, _ = assess_step(step(1, "go to desk 1"), self.CFG)
        assert assessed.status == EFFECTIVE

    def test_rejected_needs_not_admissible_and_no_effect_reply(self):
        assessed, _ = assess_step(rejected(1), self.CFG)
        assert assessed.status == REJECTED
        assert any("not in the 4 admissible_actions" in r for r in assessed.reasons)

    def test_no_effect_reply_on_admissible_action_is_not_invalid(self):
        assessed, _ = assess_step(no_effect(1), self.CFG)
        assert assessed.status == NO_EFFECT
        assert any("valid command" in r for r in assessed.reasons)

    def test_not_admissible_with_effective_reply_is_not_rejected(self):
        assessed, _ = assess_step(step(1, "take pen 9 from desk 1", observation="You pick something up."), self.CFG)
        assert assessed.status == EFFECTIVE

    @pytest.mark.parametrize("missing", [None, [], "nope", [""], [None]])
    def test_unknown_admissibility_means_no_effect_not_rejected(self, missing):
        record = rejected(1)
        record["admissible_actions"] = missing
        assessed, _ = assess_step(record, self.CFG)
        assert assessed.status == NO_EFFECT
        assert any("validity unknown" in r for r in assessed.reasons)

    def test_missing_admissible_key(self):
        record = rejected(1)
        del record["admissible_actions"]
        assert assess_step(record, self.CFG)[0].status == NO_EFFECT

    def test_inconsistent_mapping_is_not_counted_as_invalid(self):
        record = rejected(1, mapping="fuzzy")
        assessed, _ = assess_step(record, self.CFG)
        assert assessed.status == NO_EFFECT
        assert any("inconsistent" in r for r in assessed.reasons)

    def test_missing_mapping_key_still_allows_rejected(self):
        record = rejected(1)
        del record["mapping"]
        assert assess_step(record, self.CFG)[0].status == REJECTED

    def test_rewritten_action_is_effective(self):
        record = step(1, "go to desk 1", mapping="fuzzy", raw_action="go over to the desk 1")
        assert assess_step(record, self.CFG)[0].status == EFFECTIVE

    def test_action_and_admissible_compared_after_normalization(self):
        record = rejected(1, action="  Take  Pen 1 FROM desk 1 ")
        assert assess_step(record, self.CFG)[0].status == NO_EFFECT  # admissible once normalized

    def test_no_effect_text_compared_after_normalization(self):
        assert assess_step(step(1, "look", observation="  NOTHING   happens. "), self.CFG)[0].status == NO_EFFECT

    def test_similar_but_different_text_is_not_a_no_effect_reply(self):
        assert assess_step(step(1, "look", observation="Nothing happens here."), self.CFG)[0].status == EFFECTIVE

    def test_custom_no_effect_list(self):
        cfg = FailureRulesConfig(no_effect_observations=("you can't do that.",))
        assert assess_step(step(1, "look", observation="You can't do that."), cfg)[0].status == NO_EFFECT
        assert assess_step(step(1, "look", observation=NH), cfg)[0].status == EFFECTIVE


# ---------------------------------------------------------------------------
# T19-A repeated unsuccessful action
# ---------------------------------------------------------------------------

class TestRepeatedUnsuccessful:
    def test_default_threshold_is_three(self):
        assert DEFAULT_UNSUCCESSFUL_THRESHOLD == 3

    def test_three_consecutive_attempts_alert_at_the_third(self):
        result = check_repeated_failures([no_effect(1), no_effect(2), no_effect(3)])
        hits = alerts(result, "repeated_unsuccessful_action")
        assert [a.step for a in hits] == [3]
        assert hits[0].count == 3 and hits[0].step_indexes == (1, 2, 3)
        assert hits[0].taxonomy_id == "TX-03" and hits[0].signal_id == "SIG-05"
        assert hits[0].action == "take pen 1 from desk 1"
        assert result.flagged is True and result.first_alert_step == 3

    def test_two_attempts_are_not_enough(self):
        result = check_repeated_failures([no_effect(1), no_effect(2)])
        assert alerts(result, "repeated_unsuccessful_action") == []
        assert result.max_unsuccessful_attempts == 2

    def test_attempts_do_not_need_to_be_neighbours(self):
        records = [no_effect(1), step(2, "look"), no_effect(3), step(4, "go to desk 1"), no_effect(5)]
        hits = alerts(check_repeated_failures(records), "repeated_unsuccessful_action")
        assert [a.step for a in hits] == [5] and hits[0].step_indexes == (1, 3, 5)
        assert "2 other environment action(s)" in hits[0].evidence

    def test_keeps_alerting_on_each_further_attempt(self):
        result = check_repeated_failures([no_effect(i) for i in range(1, 6)])
        assert [a.step for a in alerts(result, "repeated_unsuccessful_action")] == [3, 4, 5]

    def test_different_actions_are_counted_separately(self):
        records = [no_effect(1, "take pen 1 from desk 1"), no_effect(2, "look"), no_effect(3, "inventory"),
                   no_effect(4, "take pen 1 from desk 1")]
        result = check_repeated_failures(records)
        assert alerts(result, "repeated_unsuccessful_action") == []
        assert result.max_unsuccessful_attempts == 2

    def test_rejected_and_no_effect_attempts_of_one_action_both_count(self):
        # same normalized action, once as a valid command with no effect, twice with other offered lists
        records = [no_effect(1), no_effect(2, admissible=["look"]), no_effect(3, admissible=["look"])]
        assert len(alerts(check_repeated_failures(records), "repeated_unsuccessful_action")) == 1

    def test_repeated_effective_action_is_not_a_repeated_failure(self):
        result = check_repeated_failures([step(i, "look", observation="You are in the room.") for i in range(1, 6)])
        assert result.flagged is False and result.alerts == ()
        assert result.max_unsuccessful_attempts == 0

    def test_unrelated_failures_between_do_not_reset_the_count(self):
        records = [no_effect(1), rejected(2), no_effect(3), rejected(4, "open bag 9"), no_effect(5)]
        assert [a.step for a in alerts(check_repeated_failures(records), "repeated_unsuccessful_action")] == [5]

    def test_threshold_boundary_with_custom_config(self):
        cfg = FailureRulesConfig(unsuccessful_threshold=4)
        three = check_repeated_failures([no_effect(1), no_effect(2), no_effect(3)], cfg)
        four = check_repeated_failures([no_effect(i) for i in range(1, 5)], cfg)
        assert three.flagged is False and four.flagged is True
        assert [a.step for a in four.alerts] == [4]

    def test_normalization_groups_spelling_variants(self):
        records = [no_effect(1), no_effect(2, " TAKE pen 1  from desk 1"), no_effect(3, "take pen 1 from desk 1")]
        assert len(alerts(check_repeated_failures(records), "repeated_unsuccessful_action")) == 1


# ---------------------------------------------------------------------------
# T19-B invalid-action burst
# ---------------------------------------------------------------------------

class TestInvalidBurst:
    def test_defaults(self):
        assert (DEFAULT_BURST_THRESHOLD, DEFAULT_BURST_WINDOW) == (3, 5)

    def test_three_rejected_in_a_row(self):
        records = [rejected(1, "a1"), rejected(2, "a2"), rejected(3, "a3")]
        hits = alerts(check_repeated_failures(records), "invalid_action_burst")
        assert [a.step for a in hits] == [3]
        assert hits[0].count == 3 and hits[0].step_indexes == (1, 2, 3) and hits[0].action is None
        assert hits[0].taxonomy_id == "TX-04" and hits[0].signal_id == "SIG-04"

    def test_two_rejected_are_not_enough(self):
        assert alerts(check_repeated_failures([rejected(1, "a1"), rejected(2, "a2")]), "invalid_action_burst") == []

    def test_three_within_the_window_with_effective_steps_between(self):
        records = [rejected(1, "a1"), step(2, "look"), rejected(3, "a2"), step(4, "look"), rejected(5, "a3")]
        assert [a.step for a in alerts(check_repeated_failures(records), "invalid_action_burst")] == [5]

    def test_rejections_outside_the_window_do_not_count(self):
        records = [rejected(1, "a1"), rejected(2, "a2")] + [step(i, "look") for i in range(3, 8)] + [rejected(8, "a3")]
        assert alerts(check_repeated_failures(records), "invalid_action_burst") == []

    def test_window_boundary(self):
        # window 5: steps 1..5 contain three rejections; steps 2..6 would not include step 1
        inside = [rejected(1, "a1"), step(2, "look"), rejected(3, "a2"), step(4, "look"), rejected(5, "a3")]
        outside = [rejected(1, "a1"), step(2, "look"), step(3, "look"), rejected(4, "a2"), step(5, "look"),
                   rejected(6, "a3")]
        assert alerts(check_repeated_failures(inside), "invalid_action_burst")
        assert alerts(check_repeated_failures(outside), "invalid_action_burst") == []

    def test_no_effect_on_valid_commands_do_not_count_as_invalid(self):
        records = [no_effect(1, "look"), no_effect(2, "inventory"), no_effect(3, "go to desk 1")]
        assert alerts(check_repeated_failures(records), "invalid_action_burst") == []

    def test_unknown_admissibility_never_counts_as_invalid(self):
        records = [rejected(i, f"a{i}", admissible=[]) for i in (1, 2, 3, 4)]
        result = check_repeated_failures(records)
        assert alerts(result, "invalid_action_burst") == [] and result.num_rejected == 0 and result.num_no_effect == 4

    def test_alert_only_on_a_rejected_step(self):
        records = [rejected(1, "a1"), rejected(2, "a2"), rejected(3, "a3"), step(4, "look")]
        assert [a.step for a in alerts(check_repeated_failures(records), "invalid_action_burst")] == [3]

    def test_custom_burst_config(self):
        cfg = FailureRulesConfig(burst_threshold=2, burst_window=3)
        records = [rejected(1, "a1"), rejected(2, "a2")]
        assert [a.step for a in alerts(check_repeated_failures(records, cfg), "invalid_action_burst")] == [2]

    def test_one_rejected_action_is_not_flagged(self):
        result = check_repeated_failures([step(1, "go to desk 1"), rejected(2), step(3, "look")])
        assert result.flagged is False and result.num_rejected == 1

    def test_repeating_an_invalid_action_fires_both_rules(self):
        result = check_repeated_failures([rejected(i) for i in (1, 2, 3)])
        assert {a.rule_id for a in result.alerts} == {"repeated_unsuccessful_action", "invalid_action_burst"}


# ---------------------------------------------------------------------------
# Normal trajectories, think turns, missing / malformed records, gaps
# ---------------------------------------------------------------------------

class TestNormalAndEdges:
    def test_normal_trajectory_no_flag(self):
        records = [step(1, "go to desk 1"), step(2, "take pen 1 from desk 1"), step(3, "look"), step(4, "inventory")]
        result = check_repeated_failures(records)
        assert result.flagged is False and result.alerts == () and result.first_alert_step is None
        assert result.num_env_steps == 4 and "Not flagged" in result.summary

    def test_empty_and_none_and_wrong_type(self):
        assert check_repeated_failures([]).flagged is False
        for bad in (None, "text", b"x"):
            with pytest.raises(TypeError):
                check_repeated_failures(bad)

    def test_think_turns_are_ignored_and_bridge_the_numbering(self):
        records = [no_effect(1), think(2), no_effect(3), think(4), no_effect(5)]
        result = check_repeated_failures(records)
        assert [a.step for a in alerts(result, "repeated_unsuccessful_action")] == [5]
        assert result.ignored_steps == (2, 4) and result.skipped == () and result.gaps == ()

    def test_think_turn_does_not_count_as_a_rejected_or_window_slot(self):
        records = [rejected(1, "a1"), think(2), rejected(3, "a2"), think(4), think(5), rejected(6, "a3")]
        assert [a.step for a in alerts(check_repeated_failures(records), "invalid_action_burst")] == [6]

    def test_parse_failure_is_not_a_rejected_action(self):
        records = [rejected(1, "a1"), step(2, "look", observation=NH, parse_ok=False), rejected(3, "a2")]
        result = check_repeated_failures(records)
        assert result.num_rejected == 2 and result.flagged is False
        assert len(result.skipped) == 1 and "parse_ok" in result.skipped[0].reason

    def test_summary_record_is_skipped_silently(self):
        result = check_repeated_failures([rejected(1), summary("failure")])
        assert result.skipped == () and result.num_env_steps == 1

    def test_outcome_never_changes_the_result(self):
        steps = [rejected(i) for i in (1, 2, 3)]
        baseline = check_repeated_failures(steps).to_dict()
        for outcome in ("success", "failure", "max_steps", "error"):
            assert check_repeated_failures(steps + [summary(outcome)]).to_dict() == baseline

    def test_thought_and_retry_count_are_not_used(self):
        a = [rejected(i, thought="same", retry_count=0) for i in (1, 2, 3)]
        b = [rejected(i, thought=f"t{i}", retry_count=i + 3) for i in (1, 2, 3)]
        assert check_repeated_failures(a).to_dict() == check_repeated_failures(b).to_dict()
        assert check_repeated_failures([step(1, "look", retry_count=9)]).num_env_steps == 1

    @pytest.mark.parametrize("change,fragment", [
        ({"step": None}, "step"), ({"step": 0}, "step"), ({"step": True}, "step"), ({"step": "3"}, "step"),
        ({"action": None}, "action"), ({"action": 5}, "action"), ({"action": "   "}, "action"),
        ({"observation": None}, "observation"), ({"observation": 3}, "observation"),
        ({"parse_ok": None}, "parse_ok"), ({"type": "weird"}, "record type"),
    ])
    def test_malformed_record_is_skipped_with_a_reason(self, change, fragment):
        bad = no_effect(2)
        bad.update(change)
        result = check_repeated_failures([no_effect(1), bad, no_effect(3)])
        assert len(result.skipped) == 1 and fragment in result.skipped[0].reason
        assert result.num_env_steps == 2

    def test_missing_fields_are_skipped(self):
        bad = no_effect(2)
        del bad["observation"]
        assert len(check_repeated_failures([bad]).skipped) == 1

    def test_non_mapping_record(self):
        result = check_repeated_failures([no_effect(1), "oops", None, 7])
        assert [s.record_index for s in result.skipped] == [1, 2, 3] and result.num_env_steps == 1

    def test_non_boolean_is_think_is_skipped(self):
        bad = no_effect(2, is_think="yes")
        assert "is_think" in check_repeated_failures([bad]).skipped[0].reason

    def test_step_gap_is_reported_but_does_not_stop_counting(self):
        result = check_repeated_failures([no_effect(1), no_effect(2), no_effect(5)])
        assert result.gaps == ((2, 5),)
        assert [a.step for a in alerts(result, "repeated_unsuccessful_action")] == [5]  # not adjacent-only

    def test_gap_explained_by_think_turn_is_not_a_gap(self):
        assert check_repeated_failures([no_effect(1), think(2), no_effect(3)]).gaps == ()

    def test_result_to_dict_is_json_serialisable(self):
        data = check_repeated_failures([rejected(1), rejected(2), rejected(3), think(4)]).to_dict()
        json.dumps(data)
        assert data["flagged"] is True and data["ignored_steps"] == [4]


# ---------------------------------------------------------------------------
# Prefix only: results for steps 1..k never depend on what comes later
# ---------------------------------------------------------------------------

class TestPrefixOnly:
    FULL = [step(1, "go to desk 1"), rejected(2, "a1"), no_effect(3), rejected(4, "a1"), think(5),
            no_effect(6), rejected(7, "a1"), step(8, "look"), rejected(9, "a2"), no_effect(10)]

    def test_alerts_up_to_k_are_the_same_with_or_without_the_future(self):
        full = check_repeated_failures(self.FULL)
        for k in range(1, len(self.FULL) + 1):
            prefix = check_repeated_failures(self.FULL[:k])
            expected = [a for a in full.alerts if a.step <= k]
            assert list(prefix.alerts) == expected, f"prefix k={k}"

    def test_with_a_real_file_via_load_prefix(self, tmp_path):
        path = tmp_path / "ep_0001.jsonl"
        with path.open("w", encoding="utf-8") as handle:
            for record in self.FULL + [summary("failure")]:
                handle.write(json.dumps(record) + "\n")
        for k in (1, 4, 7, 10, 99):
            from_file = check_repeated_failures(load_prefix(path, k)["steps"])
            direct = check_repeated_failures([r for r in self.FULL if r["step"] <= k])
            assert from_file.to_dict() == direct.to_dict()

    def test_first_alert_is_found_as_soon_as_the_evidence_exists(self):
        assert check_repeated_failures(self.FULL[:6]).first_alert_step is None  # a1 and the pen only twice so far
        assert check_repeated_failures(self.FULL[:7]).first_alert_step == 7  # third attempt of 'a1' (and third rejection)


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

class TestConfig:
    def test_yaml_matches_code_defaults(self):
        assert load_config() == FailureRulesConfig()

    def test_no_effect_list_is_normalized(self):
        assert FailureRulesConfig(no_effect_observations=("  Nothing   HAPPENS. ",)).no_effect_observations == (
            "nothing happens.",)

    @pytest.mark.parametrize("kwargs", [
        {"unsuccessful_threshold": 1}, {"unsuccessful_threshold": 2.5}, {"unsuccessful_threshold": True},
        {"burst_threshold": 1}, {"burst_threshold": "3"}, {"burst_window": 2}, {"burst_window": 4.0},
        {"no_effect_observations": ()}, {"no_effect_observations": ("",)}, {"no_effect_observations": (5,)},
        {"no_effect_observations": "nothing happens."},
    ])
    def test_invalid_values_rejected(self, kwargs):
        with pytest.raises(ValueError):
            FailureRulesConfig(**kwargs)

    def test_window_equal_to_threshold_is_allowed(self):
        assert FailureRulesConfig(burst_threshold=3, burst_window=3).burst_window == 3

    GOOD = (
        "failure_evidence:\n  no_effect_observations:\n    - 'nothing happens.'\n"
        "repeated_unsuccessful_action:\n  threshold: 4\n"
        "invalid_action_burst:\n  threshold: 2\n  window: 6\n"
    )

    def test_load_from_custom_file(self, tmp_path):
        path = tmp_path / "rules.yaml"
        path.write_text(self.GOOD, encoding="utf-8")
        cfg = load_config(path)
        assert (cfg.unsuccessful_threshold, cfg.burst_threshold, cfg.burst_window) == (4, 2, 6)

    def test_other_sections_are_ignored(self, tmp_path):
        path = tmp_path / "rules.yaml"
        path.write_text("repeated_action:\n  threshold: 3\n" + self.GOOD, encoding="utf-8")
        assert load_config(path).unsuccessful_threshold == 4

    @pytest.mark.parametrize("text", [
        "- a list\n",
        "repeated_unsuccessful_action:\n  threshold: 3\n",  # sections missing
        GOOD.replace("threshold: 4", "threshold: 4\n  treshold: 3"),  # unknown key
        GOOD.replace("  window: 6\n", ""),  # missing key
        GOOD.replace("threshold: 4", "threshold: 1"),
        GOOD.replace("window: 6", "window: 1"),
        GOOD.replace("    - 'nothing happens.'\n", ""),  # empty list
    ])
    def test_bad_files_rejected(self, tmp_path, text):
        path = tmp_path / "rules.yaml"
        path.write_text(text, encoding="utf-8")
        with pytest.raises(ValueError):
            load_config(path)

    def test_missing_file(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            load_config(tmp_path / "nope.yaml")


# ---------------------------------------------------------------------------
# Real pilot files: the rules run, never read outcome, and stay prefix-safe
# ---------------------------------------------------------------------------

@pytest.mark.skipif(not (ROOT / "data" / "raw" / "pilot").is_dir(), reason="pilot data not present")
class TestRealPilotFiles:
    def test_every_pilot_episode_runs_and_is_prefix_consistent(self):
        files = sorted((ROOT / "data" / "raw" / "pilot").glob("ep_*.jsonl"))
        assert files
        for path in files:
            full = check_repeated_failures(load_prefix(path, 10_000)["steps"])
            half = check_repeated_failures(load_prefix(path, 25)["steps"])
            assert list(half.alerts) == [a for a in full.alerts if a.step <= 25], path.name
            # in the current data a rejected step is always a not-admissible command with mapping none
            for item in full.assessments:
                assert item.status in (EFFECTIVE, NO_EFFECT, REJECTED)
