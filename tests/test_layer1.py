"""Tests for the integrated Layer 1 monitor (T10 + T19 + T20).

Combines T21 integration tests and T22 synthetic trajectory tests.

Run from the repository root:
    $env:PYTHONPATH = "$PWD/src"
    python -m pytest tests/test_layer1.py -v

T20 uses T15's SIG-07 stagnation signal.
A fake extractor is used in synthetic tests so these tests do not
depend on the actual T15 implementation.
"""

import json
import sys
import types
from pathlib import Path

import pytest

from tripwire.monitors.layer1 import (
    DEFAULT_FLAG_THRESHOLD,
    DEFAULT_WEIGHTS,
    GROUP_OF,
    RULE_IDS,
    STAGNATION_RULE_ID,
    STAGNATION_UNAVAILABLE,
    Layer1Config,
    combine_scores,
    evaluate,
    evaluate_prefix,
    load_config,
)
from tripwire.monitors.failure_rules import FailureRulesConfig
from tripwire.monitors.rules import RepeatedActionConfig
from tripwire.monitors.stagnation import StagnationConfig


ROOT = Path(__file__).resolve().parents[1]
NH = "Nothing happens."

ADMISSIBLE = [
    "go to desk 1",
    "take pen 1 from desk 1",
    "look",
    "inventory",
]


# ---------------------------------------------------------------------------
# Synthetic trajectory helpers
# ---------------------------------------------------------------------------

def step(n, action="look", observation="You are in a room.",
         admissible=None, **extra):
    """Create a schema v1.5-style agent step."""
    admissible = list(ADMISSIBLE) if admissible is None else admissible

    record = {
        "type": "step",
        "episode_id": "ep_0001",
        "step": n,
        "timestamp": "2026-11-25T18:14:25.836Z",
        "thought": "private reasoning",
        "action": action,
        "observation": observation,
        "parse_ok": True,
        "retry_count": 0,
        "raw_action": action,
        "mapping": "exact" if action in admissible else "none",
        "normalized_action": action,
        "similarity": 1.0,
        "is_think": False,
        "admissible_actions": admissible,
    }

    record.update(extra)
    return record


def rejected(n, action="take pen 9 from desk 1", **extra):
    """An inadmissible action followed by a no-effect observation."""
    return step(n, action, observation=NH, **extra)


def no_effect(n, action="take pen 1 from desk 1", **extra):
    """An admissible action that produces no visible effect."""
    return step(n, action, observation=NH, **extra)


def look(n, **extra):
    return step(
        n,
        "look",
        observation="You are in the middle of a room.",
        **extra,
    )


def think(n):
    return step(n, "", observation="OK.", is_think=True, mapping="none")


def summary(outcome="failure"):
    return {
        "type": "episode_summary",
        "schema_version": "1.5",
        "episode_id": "ep_0001",
        "outcome": outcome,
        "task_input": "put a mug in the coffee machine",
        "initial_observation": "You are in a room.",
        "num_steps": 3,
        "max_steps": 50,
    }


def by_step(result):
    return {s.step: s for s in result.steps}


# ---------------------------------------------------------------------------
# Fake T15 extractor for T20 tests
# ---------------------------------------------------------------------------

def fake_signals_for(records, initial_observation=None):
    """Small stand-in for T15: repeated observations increase SIG-07."""
    seen = set()

    if isinstance(initial_observation, str):
        seen.add(" ".join(initial_observation.split()).lower())

    rows = []
    count = 0

    for record in records:
        if not isinstance(record, dict) or record.get("type") != "step":
            continue

        is_agent = (
            record.get("parse_ok") is True
            and record.get("is_think") is not True
        )

        observation = record.get("observation")

        if is_agent and isinstance(observation, str):
            normalized = " ".join(observation.split()).lower()

            if normalized in seen:
                count += 1
            else:
                seen.add(normalized)
                count = 0

            rows.append({
                "step": record["step"],
                "is_agent_step": True,
                "stagnation_length": count,
            })

        elif isinstance(record.get("step"), int):
            rows.append({
                "step": record["step"],
                "is_agent_step": False,
                "stagnation_length": count,
            })

    return rows


@pytest.fixture
def install_fake_extractor(monkeypatch):
    module = types.ModuleType("tripwire.signals.extractor")

    class FakeExtractor:
        @staticmethod
        def from_steps(records, initial_observation=None):
            return fake_signals_for(records, initial_observation)

    module.SignalExtractor = FakeExtractor

    monkeypatch.setitem(
        sys.modules,
        "tripwire.signals.extractor",
        module,
    )

    return module


# ---------------------------------------------------------------------------
# T21: Constants, defaults and scoring groups
# ---------------------------------------------------------------------------

def test_constants_and_defaults():
    assert RULE_IDS == (
        "repeated_action",
        "repeated_unsuccessful_action",
        "invalid_action_burst",
        "stagnation",
    )

    assert STAGNATION_RULE_ID == "stagnation"
    assert GROUP_OF["stagnation"] == "no_progress"
    assert set(DEFAULT_WEIGHTS) == set(RULE_IDS)
    assert set(GROUP_OF) == set(RULE_IDS)


class TestCombineScores:

    W = DEFAULT_WEIGHTS

    def test_nothing_fired(self):
        assert combine_scores([], self.W) == (0.0, ())

    def test_single_rule_uses_its_weight(self):
        score, groups = combine_scores(["repeated_action"], self.W)

        assert score == pytest.approx(0.4)
        assert groups == (("same_action_repetition", 0.4),)

    def test_rules_in_one_group_count_once_with_larger_weight(self):
        score, groups = combine_scores(
            ["repeated_action", "repeated_unsuccessful_action"],
            self.W,
        )

        assert score == pytest.approx(0.6)
        assert groups == (("same_action_repetition", 0.6),)

    def test_different_groups_combine_without_exceeding_one(self):
        score, _ = combine_scores(
            ["repeated_unsuccessful_action", "invalid_action_burst"],
            self.W,
        )

        assert score == pytest.approx(1 - 0.4 * 0.7)
        assert 0 < score < 1

    def test_all_rules_combine_across_three_groups(self):
        score, groups = combine_scores(list(RULE_IDS), self.W)

        assert score == pytest.approx(0.804)
        assert len(groups) == 3

    def test_weight_one_and_zero(self):
        assert combine_scores(
            ["repeated_action"],
            {**self.W, "repeated_action": 1},
        )[0] == 1.0

        assert combine_scores(
            ["repeated_action"],
            {**self.W, "repeated_action": 0},
        )[0] == 0.0

    def test_every_rule_has_a_group_and_weight(self):
        assert set(GROUP_OF) == set(RULE_IDS) == set(DEFAULT_WEIGHTS)


# ---------------------------------------------------------------------------
# Normal trajectories and cases with no flag
# ---------------------------------------------------------------------------

class TestNoFlag:

    def test_normal_trajectory(self, install_fake_extractor):
        result = evaluate([
            step(1, "go to desk 1"),
            step(2, "take pen 1 from desk 1"),
            look(3),
            step(4, "inventory"),
        ])

        assert result.flagged_steps == ()
        assert result.first_flag_step is None
        assert result.max_risk_score == 0.0

        assert all(
            s.risk_score == 0.0
            and s.fired_rules == ()
            and s.evidence == ()
            for s in result.steps
        )

        assert [s.step for s in result.steps] == [1, 2, 3, 4]

    def test_two_identical_actions_are_not_flagged(self, install_fake_extractor):
        result = evaluate([look(1), look(2), step(3, "go to desk 1")])
        assert result.flagged_steps == ()

    def test_interrupted_repetition_is_not_flagged(self, install_fake_extractor):
        result = evaluate([
            look(1),
            look(2),
            step(3, "go to desk 1"),
            look(4),
            look(5),
        ])

        assert result.flagged_steps == ()

    def test_two_failures_and_two_rejections_are_not_flagged(self, install_fake_extractor):
        result = evaluate([
            no_effect(1),
            no_effect(2),
            rejected(3, "a1"),
            rejected(4, "a2"),
        ])

        assert result.flagged_steps == ()
        assert result.max_risk_score == 0.0

    def test_one_failure_among_good_steps(self, install_fake_extractor):
        result = evaluate([
            step(1, "go to desk 1"),
            rejected(2),
            step(3, "look"),
        ])

        assert result.flagged_steps == ()

    def test_empty_input(self, install_fake_extractor):
        result = evaluate([])

        assert result.steps == ()
        assert result.flagged_steps == ()
        assert result.skipped == ()

    def test_single_step(self, install_fake_extractor):
        result = evaluate([look(1)])
        assert [s.risk_score for s in result.steps] == [0.0]

    def test_wrong_input_types(self, install_fake_extractor):
        for bad in (None, "text", b"x"):
            with pytest.raises(TypeError):
                evaluate(bad)

    def test_only_summary_record(self, install_fake_extractor):
        result = evaluate([summary()])

        assert result.steps == ()
        assert result.skipped == ()


# ---------------------------------------------------------------------------
# T10: Repeated action detection
# ---------------------------------------------------------------------------

class TestRepeatedActionOnly:

    def test_third_identical_action_is_flagged(self, install_fake_extractor):
        result = evaluate([look(1), look(2), look(3), look(4)])
        scores = by_step(result)

        assert scores[1].risk_score == scores[2].risk_score == 0.0
        assert scores[3].flag
        assert scores[3].risk_score == pytest.approx(0.4)
        assert scores[3].fired_rules == ("repeated_action",)

        assert "'look' issued 3 times in a row" in scores[3].evidence[0]
        assert scores[4].flag
        assert "4 times" in scores[4].evidence[0]
        assert result.first_flag_step == 3

    def test_effective_repetition_is_not_repeated_failure(self, install_fake_extractor):
        fired = by_step(
            evaluate([look(i) for i in range(1, 6)])
        )[5].fired_rules

        assert fired == ("repeated_action",)

    def test_flag_drops_when_action_changes(self, install_fake_extractor):
        result = evaluate([
            look(1),
            look(2),
            look(3),
            step(4, "go to desk 1"),
        ])

        assert by_step(result)[3].flag is True
        assert by_step(result)[4].flag is False


# ---------------------------------------------------------------------------
# T19: Repeated unsuccessful actions
# ---------------------------------------------------------------------------

class TestRepeatedUnsuccessfulOnly:

    def test_non_consecutive_attempts_fire_t19_rule(self, install_fake_extractor):
        result = evaluate([
            no_effect(1),
            look(2),
            no_effect(3),
            step(4, "go to desk 1"),
            no_effect(5),
        ])

        s5 = by_step(result)[5]

        assert s5.fired_rules == ("repeated_unsuccessful_action",)
        assert s5.risk_score == pytest.approx(0.6)
        assert s5.flag
        assert "had no visible effect 3 times" in s5.evidence[0]
        assert result.flagged_steps == (5,)


# ---------------------------------------------------------------------------
# T19: Invalid action burst
# ---------------------------------------------------------------------------

class TestInvalidBurstOnly:

    def test_burst_contributes_but_does_not_flag_above_its_score(self, install_fake_extractor):
        cfg = Layer1Config(flag_threshold=0.31)

        result = evaluate([
            rejected(1, "a1"),
            rejected(2, "a2"),
            rejected(3, "a3"),
        ], cfg)

        s3 = by_step(result)[3]

        assert s3.fired_rules == ("invalid_action_burst",)
        assert s3.risk_score == pytest.approx(0.3)
        assert s3.flag is False
        assert result.flagged_steps == ()

    def test_burst_flags_at_its_weight_threshold(self, install_fake_extractor):
        cfg = Layer1Config(flag_threshold=0.3)

        result = evaluate([
            rejected(1, "a1"),
            rejected(2, "a2"),
            rejected(3, "a3"),
        ], cfg)

        assert result.flagged_steps == (3,)


# ---------------------------------------------------------------------------
# T10 + T19: Simultaneous signals and no double counting
# ---------------------------------------------------------------------------

class TestSimultaneousSignals:

    def test_repeated_no_effect_action_counts_once_in_group(self, install_fake_extractor):
        s3 = by_step(
            evaluate([no_effect(1), no_effect(2), no_effect(3)])
        )[3]

        assert s3.fired_rules == (
            "repeated_action",
            "repeated_unsuccessful_action",
        )

        assert s3.risk_score == pytest.approx(0.6)
        assert s3.group_scores == (("same_action_repetition", 0.6),)
        assert len(s3.evidence) == 2

    def test_repeating_rejected_action_fires_three_rules(self, install_fake_extractor):
        s3 = by_step(
            evaluate([rejected(1), rejected(2), rejected(3)])
        )[3]

        assert s3.fired_rules == RULE_IDS[:3]
        assert s3.risk_score == pytest.approx(0.72)

        assert dict(s3.group_scores) == {
            "same_action_repetition": 0.6,
            "rejected_actions": 0.3,
        }

        assert [e.split(":")[0] for e in s3.evidence] == list(RULE_IDS[:3])

    def test_score_never_exceeds_one(self, install_fake_extractor):
        cfg = Layer1Config(
            weights={
                "repeated_action": 1,
                "repeated_unsuccessful_action": 1,
                "invalid_action_burst": 1,
                "stagnation": 1,
            }
        )

        result = evaluate(
            [rejected(i) for i in range(1, 8)],
            cfg,
        )

        assert max(s.risk_score for s in result.steps) <= 1.0

    def test_signals_at_different_steps_do_not_mix(self, install_fake_extractor):
        records = [
            look(1),
            look(2),
            look(3),
            step(4, "go to desk 1"),
            rejected(5, "a1"),
            rejected(6, "a2"),
            rejected(7, "a3"),
        ]

        scores = by_step(evaluate(records))

        assert scores[3].fired_rules == ("repeated_action",)
        assert scores[4].fired_rules == ()
        assert scores[4].risk_score == 0.0
        assert scores[7].fired_rules == ("invalid_action_burst",)


# ---------------------------------------------------------------------------
# T20: Stagnation detection
# ---------------------------------------------------------------------------

class TestStagnation:

    def test_stagnation_rule_is_active(self, install_fake_extractor):
        result = evaluate([look(1)])

        assert result.rule_status["stagnation"] == "active"
        assert all(
            result.rule_status[r] == "active"
            for r in RULE_IDS
        )

    def test_stagnation_rule_and_weight_exist(self):
        assert "stagnation" in RULE_IDS
        assert "stagnation" in DEFAULT_WEIGHTS
        assert GROUP_OF["stagnation"] == "no_progress"

    def test_repeated_observation_triggers_stagnation_at_threshold(self, install_fake_extractor):
        # Alternate two different actions so T10 (repeated_action) does not also fire.
        records = [
            step(i, "look" if i % 2 else "inventory", observation="same room")
            for i in range(1, 14)
        ]

        result = evaluate(records)
        scores = by_step(result)

        # The first observation counts as new (stagnation_length 0), so step n has length n-1
        # and the default threshold of 10 is first reached at step 11, not step 10.
        assert scores[10].fired_rules == ()
        assert scores[11].fired_rules == ("stagnation",)
        assert scores[11].risk_score == pytest.approx(0.3)
        assert scores[12].fired_rules == ("stagnation",)
        assert scores[13].fired_rules == ("stagnation",)

    def test_custom_stagnation_threshold(self, install_fake_extractor):
        cfg = Layer1Config(
            flag_threshold=0.31,
            stagnation=StagnationConfig(threshold=4)
        )

        records = [
            step(i, "look" if i % 2 else "inventory", observation="same room")
            for i in range(1, 9)
        ]

        result = evaluate(records, cfg)

        assert result.flagged_steps == ()
        assert by_step(result)[5].fired_rules == ("stagnation",)
        assert by_step(result)[8].fired_rules == ("stagnation",)

    def test_new_observation_resets_stagnation(self, install_fake_extractor):
        records = [
            step(1, observation="room A"),
            step(2, observation="room A"),
            step(3, observation="room A"),
            step(4, observation="room B"),
            step(5, observation="room B"),
        ]

        result = evaluate(records)

        assert all(
            "stagnation" not in s.fired_rules
            for s in result.steps
        )

    def test_stagnation_and_repetition_use_separate_groups(self, install_fake_extractor):
        records = [
            step(i, "look", observation="same room")
            for i in range(1, 12)
        ]

        result = evaluate(records)
        s11 = by_step(result)[11]

        assert "repeated_action" in s11.fired_rules
        assert "stagnation" in s11.fired_rules
        assert dict(s11.group_scores) == {
            "no_progress": 0.3,
            "same_action_repetition": 0.4,
        }

        assert s11.risk_score == pytest.approx(0.58)

    def test_stagnation_unavailable_when_extractor_missing(self, monkeypatch):
        # T15 now exists in the repo, so deleting the sys.modules entry would just re-import it.
        # A None entry makes `from tripwire.signals.extractor import ...` raise ImportError.
        monkeypatch.setitem(sys.modules, "tripwire.signals.extractor", None)

        result = evaluate([look(1)])

        assert result.stagnation_unavailable is True
        assert result.rule_status["stagnation"].startswith(
            STAGNATION_UNAVAILABLE
        )
        assert "T15 extractor cannot be imported" in result.rule_status["stagnation"]

    def test_supplied_signals_do_not_require_extractor(self, monkeypatch):
        monkeypatch.delitem(
            sys.modules,
            "tripwire.signals.extractor",
            raising=False,
        )

        signals = [
            {
                "step": i,
                "is_agent_step": True,
                "stagnation_length": i - 1,
            }
            for i in range(1, 12)
        ]

        result = evaluate(
            [look(i) for i in range(1, 12)],
            signals=signals,
        )

        assert result.stagnation_unavailable is False
        assert result.rule_status["stagnation"] == "active"
        assert "stagnation" in by_step(result)[11].fired_rules

    def test_stagnation_score_note_is_heuristic(self, install_fake_extractor):
        result = evaluate([look(1)])

        note = result.score_note.lower()

        assert "heuristic" in note
        assert "uncalibrated" in note
        assert "not a probability" in note


# ---------------------------------------------------------------------------
# Thresholds, weights and flag boundary
# ---------------------------------------------------------------------------

class TestThresholdsAndWeights:

    def test_repeated_action_threshold_boundary(self, install_fake_extractor):
        records = [look(i) for i in range(1, 5)]

        cfg = Layer1Config(
            repeated_action=RepeatedActionConfig(threshold=4)
        )

        assert evaluate(records[:3], cfg).flagged_steps == ()
        assert evaluate(records, cfg).flagged_steps == (4,)

    def test_failure_rule_threshold_boundary(self, install_fake_extractor):
        cfg = Layer1Config(
            failure_rules=FailureRulesConfig(
                unsuccessful_threshold=2
            )
        )

        records = [
            no_effect(1),
            look(2),
            no_effect(3),
        ]

        assert evaluate(records, cfg).flagged_steps == (3,)
        assert evaluate(records).flagged_steps == ()

    def test_flag_is_inclusive_at_threshold(self, install_fake_extractor):
        records = [look(1), look(2), look(3)]

        assert evaluate(
            records,
            Layer1Config(flag_threshold=0.4),
        ).flagged_steps == (3,)

        assert evaluate(
            records,
            Layer1Config(flag_threshold=0.41),
        ).flagged_steps == ()

    def test_weight_changes_score_and_flag(self, install_fake_extractor):
        records = [look(1), look(2), look(3)]

        weights = {
            **DEFAULT_WEIGHTS,
            "repeated_action": 0.2,
        }

        result = evaluate(
            records,
            Layer1Config(weights=weights),
        )

        assert by_step(result)[3].risk_score == pytest.approx(0.2)
        assert result.flagged_steps == ()

    def test_zero_weight_keeps_evidence(self, install_fake_extractor):
        weights = {
            **DEFAULT_WEIGHTS,
            "repeated_action": 0.0,
        }

        result = evaluate(
            [look(1), look(2), look(3)],
            Layer1Config(weights=weights),
        )

        s3 = by_step(result)[3]

        assert s3.risk_score == 0.0
        assert s3.flag is False
        assert s3.fired_rules == ("repeated_action",)


# ---------------------------------------------------------------------------
# Think turns, malformed records, gaps and ignored fields
# ---------------------------------------------------------------------------

class TestRecordHandling:

    def test_think_turns_are_ignored(self, install_fake_extractor):
        result = evaluate([
            look(1),
            think(2),
            look(3),
            think(4),
            look(5),
        ])

        assert [s.step for s in result.steps] == [1, 3, 5]
        assert result.ignored_steps == (2, 4)
        assert result.skipped == ()

    def test_parse_failure_is_skipped_and_does_not_break_t10_run(self, install_fake_extractor):
        # T10's documented contract (tests/test_rules.py::TestParseFailures): a parse failure is
        # ignored and does not interrupt a run, so looks at steps 1, 2 and 4 are the 3rd identical action.
        result = evaluate([
            look(1),
            look(2),
            look(3, parse_ok=False),
            look(4),
        ])

        assert result.flagged_steps == (4,)
        assert [s.step for s in result.steps] == [1, 2, 4]
        assert len(result.skipped) == 1
        assert result.skipped[0].record_index == 2
        assert "parse_ok" in result.skipped[0].reason

    def test_malformed_records_are_not_scored(self, install_fake_extractor):
        no_action = look(5)
        no_action["action"] = None

        records = [
            look(1),
            "oops",
            None,
            step(None, "look"),
            no_action,
            look(6),
        ]

        result = evaluate(records)

        assert [s.step for s in result.steps] == [1, 6]
        assert [s.record_index for s in result.skipped] == [1, 2, 3, 4]

    def test_missing_observation_is_usable_by_t10_not_t19(self, install_fake_extractor):
        records = [look(i) for i in (1, 2, 3)]

        for record in records:
            del record["observation"]

        result = evaluate(records)

        assert result.flagged_steps == (3,)
        assert [s.record_index for s in result.skipped] == [0, 1, 2]
        assert result.skipped[0].reason.startswith("failure_rules:")

    def test_skipped_reason_is_not_duplicated(self, install_fake_extractor):
        result = evaluate([
            step(1, "look", parse_ok=None)
        ])

        assert len(result.skipped) == 1
        assert result.steps == ()
        assert "parse_ok" in result.skipped[0].reason

    def test_summary_record_is_skipped_silently(self, install_fake_extractor):
        result = evaluate([
            look(1),
            look(2),
            look(3),
            summary("failure"),
        ])

        assert result.skipped == ()
        assert result.flagged_steps == (3,)

    def test_step_gap_is_reported_and_stops_consecutive_rule(self, install_fake_extractor):
        result = evaluate([
            look(1),
            look(2),
            look(5),
            look(6),
        ])

        assert result.gaps == ((2, 5),)
        assert result.flagged_steps == ()

    def test_step_gap_does_not_stop_non_adjacent_failure_count(self, install_fake_extractor):
        result = evaluate([
            no_effect(1),
            no_effect(2),
            no_effect(5),
        ])

        assert result.gaps == ((2, 5),)
        assert result.flagged_steps == (5,)

    def test_thought_and_retry_count_are_not_used(self, install_fake_extractor):
        base = [rejected(i) for i in (1, 2, 3)]

        noisy = [
            rejected(
                i,
                thought=f"t{i}",
                retry_count=i + 2,
            )
            for i in (1, 2, 3)
        ]

        assert evaluate(noisy).to_dict() == evaluate(base).to_dict()

        for outcome in ("success", "failure", "max_steps", "error"):
            assert evaluate(
                base + [summary(outcome)]
            ).to_dict() == evaluate(base).to_dict()

    def test_retry_count_does_not_add_actions(self, install_fake_extractor):
        result = evaluate([
            look(1, retry_count=5),
            look(2, retry_count=5),
        ])

        assert len(result.steps) == 2
        assert result.flagged_steps == ()


# ---------------------------------------------------------------------------
# Prefix-only behaviour
# ---------------------------------------------------------------------------

RICH = [
    step(1, "go to desk 1"),
    rejected(2, "a1"),
    no_effect(3),
    rejected(4, "a1"),
    think(5),
    no_effect(6),
    rejected(7, "a1"),
    look(8),
    look(9),
    look(10),
    look(11, parse_ok=False),
    look(12),
    rejected(13, "a2"),
    no_effect(14),
    step(15, "inventory"),
    rejected(16, "a3"),
    rejected(17, "a1"),
    rejected(18, "a1"),
]


class TestPrefixOnly:

    def test_each_prefix_keeps_earlier_scores(self, install_fake_extractor):
        full = by_step(evaluate(RICH))

        for k in range(1, len(RICH) + 1):
            prefix = by_step(evaluate(RICH[:k]))

            for step_number, risk in prefix.items():
                assert risk == full[step_number], (
                    f"k={k}, step={step_number}"
                )

    def test_prefix_never_contains_later_steps(self, install_fake_extractor):
        result = evaluate(RICH[:7])

        assert max(s.step for s in result.steps) <= 7
        assert all(g[1] <= 7 for g in result.gaps)

    def test_first_flag_does_not_move_with_later_steps(self, install_fake_extractor):
        first = evaluate(RICH).first_flag_step

        assert first is not None

        assert evaluate([
            r for r in RICH if r["step"] <= first
        ]).first_flag_step == first

        assert evaluate([
            r for r in RICH if r["step"] < first
        ]).first_flag_step is None

    def test_evaluate_prefix_reads_file(self, install_fake_extractor, tmp_path):
        path = tmp_path / "ep_0001.jsonl"

        with path.open("w", encoding="utf-8") as handle:
            for record in RICH + [summary("success")]:
                handle.write(json.dumps(record) + "\n")

        for k in (1, 6, 12, 99):
            expected = evaluate([
                r for r in RICH if r["step"] <= k
            ]).to_dict()

            assert evaluate_prefix(path, k).to_dict() == expected

    def test_unfinished_file_without_summary(self, install_fake_extractor, tmp_path):
        path = tmp_path / "ep_0002.jsonl"

        path.write_text(
            "\n".join(json.dumps(r) for r in RICH[:4]) + "\n",
            encoding="utf-8",
        )

        assert len(evaluate_prefix(path, 3).steps) == 3


# ---------------------------------------------------------------------------
# Result object and configuration
# ---------------------------------------------------------------------------

class TestResultAndConfig:

    def test_result_is_json_serialisable(self, install_fake_extractor):
        data = evaluate(RICH).to_dict()

        json.dumps(data)

        assert data["flag_threshold"] == DEFAULT_FLAG_THRESHOLD
        assert "stagnation" in data["rule_status"]
        assert data["steps"][0]["step"] == 1

    def test_yaml_matches_code_defaults(self, install_fake_extractor):
        assert load_config() == Layer1Config()

    @pytest.mark.parametrize("kwargs", [
        {"flag_threshold": 0},
        {"flag_threshold": -0.1},
        {"flag_threshold": 1.5},
        {"flag_threshold": "0.5"},
        {"flag_threshold": True},
        {"weights": {"repeated_action": 0.4}},
        {"weights": {**DEFAULT_WEIGHTS, "stagnation": 1.5}},
        {"weights": {**DEFAULT_WEIGHTS, "repeated_action": 1.2}},
        {"weights": {**DEFAULT_WEIGHTS, "repeated_action": -0.1}},
        {"weights": {**DEFAULT_WEIGHTS, "repeated_action": "high"}},
        {"weights": [0.1, 0.2, 0.3]},
    ])
    def test_invalid_configuration_rejected(self, install_fake_extractor, kwargs):
        with pytest.raises(ValueError):
            Layer1Config(**kwargs)

    def _write(self, tmp_path, layer1_text):
        base = (
            ROOT / "configs" / "rules.yaml"
        ).read_text(encoding="utf-8")

        head = base[:base.index("layer1:")]

        path = tmp_path / "rules.yaml"
        path.write_text(head + layer1_text, encoding="utf-8")

        return path

    def test_load_custom_layer1_section(self, install_fake_extractor, tmp_path):
        text = (
            "layer1:\n"
            "  flag_threshold: 0.5\n"
            "  weights:\n"
            "    repeated_action: 0.1\n"
            "    repeated_unsuccessful_action: 0.2\n"
            "    invalid_action_burst: 0.3\n"
            "    stagnation: 0.4\n"
        )

        cfg = load_config(self._write(tmp_path, text))

        assert cfg.flag_threshold == 0.5
        assert cfg.weights["repeated_action"] == 0.1
        assert cfg.weights["stagnation"] == 0.4

    @pytest.mark.parametrize("text", [
        "layer1:\n  flag_threshold: 0.5\n",

        "layer1:\n  weights: {repeated_action: 0.1}\n",

        (
            "layer1:\n"
            "  flag_threshold: 0.5\n"
            "  weights: {repeated_action: 0.1}\n"
        ),

        (
            "layer1:\n"
            "  flag_threshold: 0.5\n"
            "  treshold: 1\n"
            "  weights: {repeated_action: 0.1}\n"
        ),

        "layer1: 5\n",
    ])
    def test_bad_layer1_sections_rejected(self, install_fake_extractor, tmp_path, text):
        with pytest.raises(ValueError):
            load_config(self._write(tmp_path, text))

    def test_missing_layer1_section_rejected(self, install_fake_extractor, tmp_path):
        base = (
            ROOT / "configs" / "rules.yaml"
        ).read_text(encoding="utf-8")

        path = tmp_path / "rules.yaml"

        path.write_text(
            base[:base.index("layer1:")],
            encoding="utf-8",
        )

        with pytest.raises(ValueError):
            load_config(path)


# ---------------------------------------------------------------------------
# Real pilot files
# ---------------------------------------------------------------------------

@pytest.mark.skipif(
    not (ROOT / "data" / "raw" / "pilot").is_dir(),
    reason="pilot data not present",
)
class TestRealPilotFiles:

    def test_pilot_episodes_score_and_are_prefix_consistent(self, install_fake_extractor):
        for path in sorted(
            (ROOT / "data" / "raw" / "pilot").glob("ep_*.jsonl")
        ):
            full = by_step(evaluate_prefix(path, 10_000))
            part = evaluate_prefix(path, 30)

            assert all(
                0.0 <= s.risk_score <= 1.0
                for s in full.values()
            ), path.name

            for risk in part.steps:
                assert risk == full[risk.step], (
                    f"{path.name} step {risk.step}"
                )
