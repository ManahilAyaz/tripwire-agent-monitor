import glob
import json
from pathlib import Path

import pytest

from tripwire.signals.extractor import SignalExtractor

PILOT = sorted(glob.glob(str(Path(__file__).parent.parent / "data" / "raw" / "pilot" / "*.jsonl")))
NH = "Nothing happens."


def S(n, action, obs="ok", **kw):
    return {"type": "step", "step": n, "action": action, "observation": obs, "thought": "", **kw}


def run(steps, **kw):
    return SignalExtractor.from_steps(steps, **kw)


def test_first_step_values():
    s = run([S(1, "go to a", "at a")])[0]
    assert s.is_agent_step and s.cycle_length is None and s.obs_run_length == 1
    assert s.no_effect is False and s.no_effect_run == 0 and s.stagnation_length == 0
    assert s.max_unsuccessful_repeats == 0 and s.action_diversity_window is None and s.phase == "N"


def test_cycle_length_comes_from_graphectory():
    sig = run([S(1, "go to a"), S(2, "go to b"), S(3, "go to a"), S(4, "go to a")])
    assert [s.cycle_length for s in sig] == [None, None, 2, 1]


def test_observation_run_length():
    sig = run([S(1, "a", "x"), S(2, "b", "x"), S(3, "c", "X "), S(4, "d", "y"), S(5, "e", "x")])
    assert [s.obs_run_length for s in sig] == [1, 2, 3, 1, 1]


def test_no_effect_run_and_window_share():
    sig = run([S(1, "a", NH), S(2, "b", NH), S(3, "c", "ok"), S(4, "d", NH)], window=3)
    assert [s.no_effect for s in sig] == [True, True, False, True]
    assert [s.no_effect_run for s in sig] == [1, 2, 0, 1]
    assert [s.no_effect_share_window for s in sig] == [None, None, pytest.approx(2 / 3), pytest.approx(2 / 3)]


def test_unsuccessful_repeats_count_non_neighbouring_attempts():
    sig = run([S(1, "a", NH), S(2, "b"), S(3, "a", NH), S(4, "c"), S(5, "a", NH)])
    assert [s.max_unsuccessful_repeats for s in sig] == [1, 1, 2, 2, 3]
    assert [s.unsuccessful_repeats_current for s in sig] == [1, 0, 2, 0, 3]


def test_action_diversity_window_slides():
    sig = run([S(1, "a"), S(2, "b"), S(3, "a"), S(4, "a"), S(5, "a")], window=3)
    assert [s.action_diversity_window for s in sig] == [None, None, pytest.approx(2 / 3),
                                                        pytest.approx(2 / 3), pytest.approx(1 / 3)]


def test_stagnation_counts_steps_since_new_observation_and_initial_counts_as_seen():
    obs = ["room", "x", "x", "x", "y"]
    sig = run([S(i, f"a{i}", o) for i, o in enumerate(obs, 1)], initial_observation="Room")
    assert [s.stagnation_length for s in sig] == [1, 0, 1, 2, 0]
    assert run([S(1, "a", "room")])[0].stagnation_length == 0          # no initial observation given


def test_think_and_parse_failure_steps_carry_values_forward_and_do_not_break_runs():
    steps = [S(1, "go to a", "x"), S(2, "", "OK.", is_think=True), S(3, "look", "x", parse_ok=False),
             S(4, "go to a", "x")]
    a, t, p, b = run(steps)
    assert not t.is_agent_step and not p.is_agent_step
    assert t.cycle_length is None and t.no_effect is None and t.unsuccessful_repeats_current is None
    assert t.obs_run_length == p.obs_run_length == 1 and t.phase == "T" and p.phase == "P"
    assert b.is_agent_step and b.cycle_length == 1 and b.obs_run_length == 2


def test_phase_fields():
    sig = run([S(1, "go to a"), S(2, "go to b"), S(3, "heat x with m", NH)])
    assert [s.phase for s in sig] == ["N", "N", "X"] and [s.phase_run_length for s in sig] == [1, 2, 1]


def test_each_prefix_gives_the_same_signals_online_or_batch():
    steps = [S(1, "a", "x"), S(2, "", "OK.", is_think=True), S(3, "b", NH), S(4, "a", "x"), S(5, "b", NH), S(6, "a", "x")]
    online = run(steps, initial_observation="x", window=3)
    for k in range(1, len(steps) + 1):
        assert run(steps[:k], initial_observation="x", window=3)[-1] == online[k - 1]


def test_bad_inputs_are_rejected():
    with pytest.raises(ValueError):
        SignalExtractor(window=0)
    with pytest.raises(ValueError):
        SignalExtractor().add_step({"type": "episode_summary", "outcome": "success"})
    with pytest.raises(ValueError):
        SignalExtractor().add_step(S(2, "a"))


def test_signals_do_not_read_thought():
    a = run([S(1, "a", "x", thought="one"), S(2, "a", "x", thought="two")])
    b = run([S(1, "a", "x", thought="zzz"), S(2, "a", "x", thought="yyy")])
    assert a == b


@pytest.mark.skipif(not PILOT, reason="pilot data not present")
def test_real_pilot_episodes_and_the_no_effect_finding():
    any_ne = False
    for f in PILOT:
        lines = [json.loads(x) for x in Path(f).read_text(encoding="utf-8").splitlines() if x.strip()]
        steps = [s for s in lines if s["type"] == "step"]
        sig = run(steps, initial_observation=lines[-1]["initial_observation"])
        assert len(sig) == len(steps)
        prev_max = 0
        for st, s in zip(steps, sig):
            assert s.max_unsuccessful_repeats >= prev_max
            prev_max = s.max_unsuccessful_repeats
            if s.is_agent_step:
                assert s.obs_run_length >= 1 and s.stagnation_length >= 0
                assert s.no_effect == (st["mapping"] == "none")      # pilot finding: rejected <=> "Nothing happens."
                any_ne |= s.no_effect
            if s.action_diversity_window is not None:
                assert 0 < s.action_diversity_window <= 1
    assert any_ne
