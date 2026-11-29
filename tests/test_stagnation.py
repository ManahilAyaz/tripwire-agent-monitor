"""Unit tests for the T20 stagnation rule (consumes T15's SIG-07 `stagnation_length`).

Run from the repository root after `pip install -e .`:
    python -m pytest tests/test_stagnation.py -v

Most tests use `FakeSignalExtractor`, a TEST DOUBLE that follows the documented SIG-07
calculation of src/tripwire/signals/extractor.py (T15). It exists only so these tests
do not depend on GRAPHECTORY/LANGUTORY. The last class runs the real extractor and is
skipped when the real T15 package is not installed.
"""

import json
import re
import sys
import types
from dataclasses import dataclass
from pathlib import Path

import pytest

from tripwire.monitors.stagnation import (
    DEFAULT_THRESHOLD,
    StagnationConfig,
    check_stagnation,
    detect_stagnation,
    load_config,
    signals_from_steps,
)
from tripwire.trajectory.logger import load_prefix

ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# Test double for T15 (SIG-07 only, as documented in extractor.py)
# ---------------------------------------------------------------------------

def _norm(text):
    return re.sub(r"\s+", " ", text.strip().lower())


@dataclass(frozen=True)
class FakeStepSignals:
    step: int
    is_agent_step: bool
    stagnation_length: int


class FakeSignalExtractor:
    """Agent step = parse_ok true and not is_think. Think turns / parse failures carry the value forward."""

    def __init__(self, initial_observation=None, window=5, **kw):
        self.initial_observation = initial_observation
        self._seen = {_norm(initial_observation)} if initial_observation is not None else set()
        self._stag = 0

    @classmethod
    def from_steps(cls, steps, initial_observation=None, window=5, **kw):
        extractor = cls(initial_observation, window, **kw)
        return [extractor.add_step(s) for s in steps]

    def add_step(self, step):
        if step.get("type") == "episode_summary":
            raise ValueError("a summary line is not a step")
        is_agent = step.get("parse_ok") is True and not step.get("is_think", False)
        if is_agent:
            obs = _norm(step["observation"])
            self._stag = self._stag + 1 if obs in self._seen else 0
            self._seen.add(obs)
        return FakeStepSignals(step["step"], is_agent, self._stag)


def install_fake_extractor(monkeypatch, extractor_class=FakeSignalExtractor):
    package = types.ModuleType("tripwire.signals")
    package.__path__ = []
    module = types.ModuleType("tripwire.signals.extractor")
    module.SignalExtractor = extractor_class
    monkeypatch.setitem(sys.modules, "tripwire.signals", package)
    monkeypatch.setitem(sys.modules, "tripwire.signals.extractor", module)


def step(n, action="go to desk 1", observation="You arrive at somewhere.", **extra):
    record = {"type": "step", "episode_id": "ep_0001", "step": n, "timestamp": "2026-11-25T18:14:25.836Z",
              "thought": "private reasoning", "action": action, "observation": observation, "parse_ok": True,
              "retry_count": 0, "raw_action": action, "mapping": "exact", "normalized_action": action,
              "similarity": 1.0, "is_think": False, "admissible_actions": [action]}
    record.update(extra)
    return record


def think(n):
    return step(n, "", observation="OK.", is_think=True, mapping="none")


def unparsed(n, observation="You are in the middle of a room."):
    return step(n, "look", observation=observation, parse_ok=False)


def row(n, value, agent=True):
    return FakeStepSignals(n, agent, value)


def run_rule(steps, initial_observation=None, config=None, monkeypatch=None):
    install_fake_extractor(monkeypatch)
    return check_stagnation(steps, initial_observation, config)


def same_obs_steps(count, start=1):
    """`count` agent steps that all return the same observation."""
    return [step(start + i, f"go to desk {i}", observation="Same place.") for i in range(count)]


# ---------------------------------------------------------------------------
# Threshold behaviour on rows (the rule itself)
# ---------------------------------------------------------------------------

class TestThreshold:
    def test_default_is_ten_and_provisional(self):
        assert DEFAULT_THRESHOLD == 10 and StagnationConfig().threshold == 10

    def test_below_threshold_no_alert(self):
        result = detect_stagnation([row(i, i) for i in range(1, 10)])  # values 1..9
        assert result.flagged is False and result.alerts == () and result.max_stagnation_length == 9
        assert result.first_alert_step is None and "Not flagged" in result.summary

    def test_alert_exactly_at_the_threshold(self):
        result = detect_stagnation([row(i, i) for i in range(1, 11)])
        assert [a.step for a in result.alerts] == [10]
        alert = result.alerts[0]
        assert (alert.measured, alert.threshold, alert.stretch_start_step) == (10, 10, 1)
        assert alert.rule_id == "stagnation" and alert.taxonomy_id == "TX-06" and alert.signal_id == "SIG-07"
        assert result.first_alert_step == 10

    def test_keeps_alerting_while_the_value_stays_at_or_above_threshold(self):
        result = detect_stagnation([row(i, i) for i in range(1, 14)])
        assert [a.step for a in result.alerts] == [10, 11, 12, 13]
        assert [a.measured for a in result.alerts] == [10, 11, 12, 13]

    def test_custom_threshold_boundary(self):
        cfg = StagnationConfig(threshold=3)
        assert detect_stagnation([row(1, 1), row(2, 2)], cfg).flagged is False
        assert [a.step for a in detect_stagnation([row(1, 1), row(2, 2), row(3, 3)], cfg).alerts] == [3]

    def test_value_above_threshold_on_first_row_alerts_without_a_start_step(self):
        alert = detect_stagnation([row(5, 12)]).alerts[0]
        assert alert.measured == 12 and alert.stretch_start_step is None

    @pytest.mark.parametrize("bad", [1, 0, -4, 2.5, "10", None, True])
    def test_invalid_threshold_rejected(self, bad):
        with pytest.raises(ValueError):
            StagnationConfig(threshold=bad)

    def test_empty_input(self):
        result = detect_stagnation([])
        assert result.flagged is False and result.max_stagnation_length is None and result.num_agent_steps == 0
        assert "Not evaluated" in result.summary

    def test_wrong_input_types(self):
        for bad in (None, "text", b"x"):
            with pytest.raises(TypeError):
                detect_stagnation(bad)


# ---------------------------------------------------------------------------
# Reset behaviour (the value itself comes from T15)
# ---------------------------------------------------------------------------

class TestReset:
    def test_a_new_observation_resets_the_stretch(self, monkeypatch):
        steps = same_obs_steps(6) + [step(7, "go to bed 1", observation="A brand new place.")] + \
            [step(8 + i, f"go to shelf {i}", observation="Same place.") for i in range(4)]
        result = run_rule(steps, monkeypatch=monkeypatch, config=StagnationConfig(threshold=5))
        assert [a.step for a in result.alerts] == [6]  # 'Same place.' is new at step 1, repeated 2..6 -> 5
        assert result.max_stagnation_length == 5  # 8..11 are 1..4 after the reset

    def test_initial_observation_counts_as_already_seen(self, monkeypatch):
        steps = same_obs_steps(3)
        with_initial = run_rule(steps, initial_observation="Same place.", monkeypatch=monkeypatch)
        without = run_rule(steps, monkeypatch=monkeypatch)
        assert with_initial.max_stagnation_length == 3 and without.max_stagnation_length == 2

    def test_observations_are_compared_after_normalization(self, monkeypatch):
        steps = [step(1, observation="Same place."), step(2, observation="  SAME   place. "),
                 step(3, observation="same place.")]
        assert run_rule(steps, monkeypatch=monkeypatch).max_stagnation_length == 2

    def test_nothing_happens_counts_as_seen_but_is_not_called_invalid(self, monkeypatch):
        steps = [step(i, f"bogus {i}", observation="Nothing happens.") for i in range(1, 13)]
        result = run_rule(steps, monkeypatch=monkeypatch)
        assert result.flagged is True
        text = " ".join(a.evidence for a in result.alerts).lower()
        assert "invalid" not in text and "rejected" not in text
        assert "not a measurement of task progress" in text


# ---------------------------------------------------------------------------
# Think turns and parse failures follow T15: ignored, no reset, no break
# ---------------------------------------------------------------------------

class TestThinkTurnsAndParseFailures:
    def test_non_agent_rows_are_ignored_and_listed(self):
        result = detect_stagnation([row(1, 4), row(2, 4, agent=False), row(3, 5), row(4, 5, agent=False)],
                                   StagnationConfig(threshold=5))
        assert result.ignored_steps == (2, 4)
        assert [a.step for a in result.alerts] == [3]
        assert result.num_agent_steps == 2 and result.unavailable == ()

    def test_a_non_agent_row_never_alerts_even_with_a_carried_value(self):
        result = detect_stagnation([row(1, 12), row(2, 12, agent=False)])
        assert [a.step for a in result.alerts] == [1]

    def test_think_turn_does_not_reset_the_stretch(self, monkeypatch):
        steps = same_obs_steps(3) + [think(4)] + same_obs_steps(2, start=5)  # agent steps 1,2,3,5,6
        result = run_rule(steps, monkeypatch=monkeypatch, config=StagnationConfig(threshold=4))
        # 'Same place.' is new at step 1 (0), then repeats at steps 2, 3, 5, 6 -> 1, 2, 3, 4 (the think turn adds nothing)
        assert [a.step for a in result.alerts] == [6] and result.max_stagnation_length == 4
        assert result.ignored_steps == (4,)

    def test_think_turn_between_two_equal_stretches_is_transparent(self, monkeypatch):
        plain = run_rule(same_obs_steps(6), monkeypatch=monkeypatch)
        with_think = run_rule(same_obs_steps(3) + [think(4)] + same_obs_steps(3, start=5), monkeypatch=monkeypatch)
        assert plain.max_stagnation_length == with_think.max_stagnation_length == 5

    def test_parse_failure_does_not_reset_even_if_its_observation_is_new(self, monkeypatch):
        steps = same_obs_steps(3) + [unparsed(4, observation="Something never seen.")] + same_obs_steps(2, start=5)
        result = run_rule(steps, monkeypatch=monkeypatch, config=StagnationConfig(threshold=4))
        assert result.ignored_steps == (4,)
        assert result.max_stagnation_length == 4  # steps 2,3,5,6 after the first 'Same place.'
        assert [a.step for a in result.alerts] == [6]

    def test_think_and_parse_failure_do_not_advance_the_counter(self, monkeypatch):
        steps = [step(1, observation="A."), think(2), unparsed(3, observation="A."), think(4)]
        result = run_rule(steps, monkeypatch=monkeypatch)
        assert result.max_stagnation_length == 0 and result.num_agent_steps == 1


# ---------------------------------------------------------------------------
# Missing or unavailable SIG-07 values are explicit, never zero
# ---------------------------------------------------------------------------

class TestUnavailable:
    @pytest.mark.parametrize("value", [None, -1, 2.5, "7", True, [3]])
    def test_unusable_values(self, value):
        result = detect_stagnation([{"step": 1, "is_agent_step": True, "stagnation_length": value}])
        assert len(result.unavailable) == 1 and "stagnation_length" in result.unavailable[0].reason
        assert result.max_stagnation_length is None and result.flagged is False and result.num_agent_steps == 0

    def test_missing_field_in_object_and_mapping(self):
        @dataclass
        class Partial:
            step: int
            is_agent_step: bool
        for bad in (Partial(1, True), {"step": 1, "is_agent_step": True}):
            result = detect_stagnation([bad])
            assert "missing" in result.unavailable[0].reason and result.max_stagnation_length is None

    def test_unavailable_is_not_read_as_zero(self):
        rows = [row(1, 9), {"step": 2, "is_agent_step": True, "stagnation_length": None}, row(3, 10)]
        result = detect_stagnation(rows)
        assert [a.step for a in result.alerts] == [3]
        assert [u.step for u in result.unavailable] == [2]
        assert result.max_stagnation_length == 10 and result.num_agent_steps == 2

    def test_unavailable_row_removes_the_start_step_but_not_the_alert(self):
        rows = [row(1, 1), {"step": 2, "is_agent_step": True, "stagnation_length": None}, row(3, 10)]
        assert detect_stagnation(rows).alerts[0].stretch_start_step is None

    def test_no_usable_value_gives_none_not_zero(self):
        result = detect_stagnation([{"step": 1, "is_agent_step": True, "stagnation_length": None}])
        assert result.max_stagnation_length is None and "Not evaluated" in result.summary

    @pytest.mark.parametrize("bad", [None, "yes", 1, 0])
    def test_is_agent_step_must_be_a_boolean(self, bad):
        result = detect_stagnation([{"step": 1, "is_agent_step": bad, "stagnation_length": 12}])
        assert "is_agent_step" in result.unavailable[0].reason and result.flagged is False

    def test_missing_is_agent_step(self):
        result = detect_stagnation([{"step": 1, "stagnation_length": 12}])
        assert len(result.unavailable) == 1 and result.flagged is False

    @pytest.mark.parametrize("bad", [None, 0, -2, True, "1", 1.0])
    def test_invalid_step_number(self, bad):
        result = detect_stagnation([{"step": bad, "is_agent_step": True, "stagnation_length": 12}])
        assert "'step'" in result.unavailable[0].reason and result.flagged is False

    def test_steps_must_increase(self):
        result = detect_stagnation([row(2, 1), row(2, 12), row(1, 12), row(3, 2)])
        assert [u.record_index for u in result.unavailable] == [1, 2]
        assert result.num_agent_steps == 2 and result.flagged is False

    def test_to_dict_lists_unavailable(self):
        data = detect_stagnation([{"step": 1, "is_agent_step": True, "stagnation_length": None}]).to_dict()
        json.dumps(data)
        assert data["max_stagnation_length"] is None and data["unavailable"][0]["step"] == 1

    def test_old_unavailable_row_does_not_hide_a_later_stretch_start(self):
        rows = [
            {"step": 1, "is_agent_step": True, "stagnation_length": None}
        ] + [
            row(i, i - 1) for i in range(2, 12)
        ]

        result = detect_stagnation(rows)

        assert result.flagged is True
        assert result.first_alert_step == 11
        assert result.alerts[0].stretch_start_step == 2
        assert result.alerts[0].measured == 10

    def test_unknown_agent_status_prevents_claiming_stretch_start(self):
        rows = [
            row(1, 1),
            {"step": 2, "stagnation_length": 2},
            row(3, 3),
        ]

        result = detect_stagnation(rows, StagnationConfig(threshold=3))

        assert result.flagged is True
        assert result.first_alert_step == 3
        assert result.alerts[0].stretch_start_step is None

# ---------------------------------------------------------------------------
# What the rule reads, and prefix safety
# ---------------------------------------------------------------------------

class StrictRow:
    """Only the three documented fields exist: touching `thought`, `outcome`... raises."""

    def __init__(self, step, is_agent_step, stagnation_length):
        self.step, self.is_agent_step, self.stagnation_length = step, is_agent_step, stagnation_length


class TestInputsAndPrefix:
    def test_only_three_fields_are_read(self):
        rows = [StrictRow(i, True, i) for i in range(1, 12)]
        result = detect_stagnation(rows)
        assert result.flagged is True and result.unavailable == ()

    def test_objects_and_mappings_give_the_same_result(self):
        as_objects = detect_stagnation([row(i, i) for i in range(1, 13)])
        as_mappings = detect_stagnation([{"step": i, "is_agent_step": True, "stagnation_length": i}
                                         for i in range(1, 13)])
        assert as_objects.to_dict() == as_mappings.to_dict()

    def test_extra_fields_on_rows_are_ignored(self):
        rows = [{"step": i, "is_agent_step": True, "stagnation_length": i, "thought": "x", "outcome": "success",
                 "cycle_length": 99} for i in range(1, 12)]
        assert detect_stagnation(rows).to_dict() == detect_stagnation(
            [{"step": i, "is_agent_step": True, "stagnation_length": i} for i in range(1, 12)]).to_dict()

    def test_outcome_and_thought_in_the_step_lines_change_nothing(self, monkeypatch):
        base = same_obs_steps(12)
        noisy = [dict(s, thought=f"t{i}", outcome="failure", retry_count=i) for i, s in enumerate(base)]
        assert run_rule(base, monkeypatch=monkeypatch).to_dict() == run_rule(noisy, monkeypatch=monkeypatch).to_dict()

    def test_alerts_for_steps_up_to_k_do_not_depend_on_later_steps(self, monkeypatch):
        steps = same_obs_steps(8) + [think(9), step(10, observation="New!"), unparsed(11)] + \
            [step(12 + i, f"go to bed {i}", observation="New!") for i in range(9)]
        cfg = StagnationConfig(threshold=4)
        full = run_rule(steps, config=cfg, monkeypatch=monkeypatch)
        for k in range(1, len(steps) + 1):
            prefix = run_rule(steps[:k], config=cfg, monkeypatch=monkeypatch)
            assert list(prefix.alerts) == [a for a in full.alerts if a.step <= k], f"k={k}"

    def test_first_alert_step_is_found_as_soon_as_the_evidence_exists(self, monkeypatch):
        steps = same_obs_steps(15)
        cfg = StagnationConfig(threshold=10)
        assert run_rule(steps[:10], config=cfg, monkeypatch=monkeypatch).first_alert_step is None
        assert run_rule(steps[:11], config=cfg, monkeypatch=monkeypatch).first_alert_step == 11
        assert run_rule(steps, config=cfg, monkeypatch=monkeypatch).first_alert_step == 11

    def test_load_prefix_gives_initial_observation_and_no_outcome(self, tmp_path, monkeypatch):
        path = tmp_path / "ep_0001.jsonl"
        summary = {"type": "episode_summary", "schema_version": "1.5", "episode_id": "ep_0001",
                   "outcome": "success", "task_input": "t", "initial_observation": "Same place.",
                   "num_steps": 3, "max_steps": 50}
        path.write_text("\n".join(json.dumps(r) for r in same_obs_steps(3) + [summary]) + "\n", encoding="utf-8")
        install_fake_extractor(monkeypatch)
        prefix = load_prefix(path, 3)
        result = check_stagnation(prefix["steps"], prefix["initial_observation"])
        assert result.max_stagnation_length == 3  # the initial observation counts as seen


# ---------------------------------------------------------------------------
# Extractor access and configuration
# ---------------------------------------------------------------------------

class TestExtractorAccess:
    def test_extractor_receives_steps_and_initial_observation(self, monkeypatch):
        seen = {}

        class Recording(FakeSignalExtractor):
            @classmethod
            def from_steps(cls, steps, initial_observation=None, window=5, **kw):
                seen["steps"], seen["initial"] = steps, initial_observation
                return super().from_steps(steps, initial_observation, window, **kw)

        install_fake_extractor(monkeypatch, Recording)
        steps = same_obs_steps(2)
        signals_from_steps(steps, "start")
        assert seen["steps"] == steps and seen["initial"] == "start"

    def test_missing_extractor_raises_import_error(self, monkeypatch):
        monkeypatch.setitem(sys.modules, "tripwire.signals.extractor", None)
        with pytest.raises(ImportError):
            check_stagnation(same_obs_steps(2))

    def test_extractor_errors_are_not_hidden(self, monkeypatch):
        install_fake_extractor(monkeypatch)
        summary = {"type": "episode_summary", "outcome": "failure"}
        with pytest.raises(ValueError):
            check_stagnation(same_obs_steps(2) + [summary])


class TestConfig:
    def test_yaml_matches_code_defaults(self):
        assert load_config() == StagnationConfig()

    def test_load_custom_file(self, tmp_path):
        path = tmp_path / "rules.yaml"
        path.write_text("stagnation:\n  threshold: 7\n", encoding="utf-8")
        assert load_config(path).threshold == 7

    @pytest.mark.parametrize("text", [
        "- list\n", "repeated_action:\n  threshold: 3\n", "stagnation: 5\n", "stagnation:\n  treshold: 7\n",
        "stagnation:\n  threshold: 7\n  extra: 1\n", "stagnation: {}\n", "stagnation:\n  threshold: 1\n",
        "stagnation:\n  threshold: 'ten'\n", "stagnation:\n  threshold: 9.5\n",
    ])
    def test_bad_files_rejected(self, tmp_path, text):
        path = tmp_path / "rules.yaml"
        path.write_text(text, encoding="utf-8")
        with pytest.raises(ValueError):
            load_config(path)

    def test_missing_file(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            load_config(tmp_path / "nope.yaml")
 
    def test_check_stagnation_uses_yaml_threshold(self, tmp_path, monkeypatch):
        path = tmp_path / "rules.yaml"
        path.write_text("stagnation:\n  threshold: 3\n", encoding="utf-8")

        from tripwire.monitors import stagnation

        monkeypatch.setattr(stagnation, "DEFAULT_CONFIG_PATH", path)

        steps = same_obs_steps(5)
        result = check_stagnation(steps)

        assert result.config.threshold == 3
        assert result.first_alert_step == 4
        assert result.alerts[0].threshold == 3



# ---------------------------------------------------------------------------
# Real T15 extractor (skipped when it is not installed)
# ---------------------------------------------------------------------------

class TestRealT15Extractor:
    def test_rule_consumes_the_real_feature_without_changing_it(self):
        pytest.importorskip("tripwire.signals.extractor")
        pilot = ROOT / "data" / "raw" / "pilot"
        if not pilot.is_dir():
            pytest.skip("pilot data not present")
        for path in sorted(pilot.glob("ep_*.jsonl"))[:10]:
            prefix = load_prefix(path, 10_000)
            rows = signals_from_steps(prefix["steps"], prefix["initial_observation"])
            result = detect_stagnation(rows)
            by_step = {r.step: r for r in rows}
            assert result.unavailable == (), path.name
            for alert in result.alerts:
                assert alert.measured == by_step[alert.step].stagnation_length
                assert by_step[alert.step].is_agent_step is True
            half = detect_stagnation(signals_from_steps(load_prefix(path, 25)["steps"], prefix["initial_observation"]))
            assert list(half.alerts) == [a for a in result.alerts if a.step <= 25], path.name
