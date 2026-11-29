import glob
import json
from pathlib import Path

import pytest

from tripwire.representation.langutory import Langutory, action_phase

PILOT = sorted(glob.glob(str(Path(__file__).parent.parent / "data" / "raw" / "pilot" / "*.jsonl")))


def S(n, action, obs="ok", **kw):
    return {"type": "step", "step": n, "action": action, "observation": obs, "thought": "", **kw}


@pytest.mark.parametrize("action,phase", [
    ("go to fridge 1", "N"), ("open fridge 1", "I"), ("close drawer 2", "I"), ("examine desk 1", "I"),
    ("look", "I"), ("inventory", "I"), ("take potato 1 from fridge 1", "M"),
    ("move potato 1 to microwave 1", "M"), ("put a in b", "M"), ("heat potato 1 with microwave 1", "U"),
    ("cool x with fridge 1", "U"), ("clean x with sinkbasin 1", "U"), ("use desklamp 1", "U"),
    ("  Go To  Fridge 1 ", "N"), ("dance wildly", "?"),
])
def test_action_phase_by_verb(action, phase):
    assert action_phase(action, "You do it.") == phase


def test_environment_rejection_is_x_whatever_the_verb():
    assert action_phase("heat potato with stoveburner 1", "Nothing happens.") == "X"
    assert action_phase("go to nowhere", "  nothing happens. ") == "X"


def test_parse_failure_is_p_even_though_the_logged_action_is_look():
    assert action_phase("look", "ok", parse_ok=False) == "P"
    assert action_phase("look", "Nothing happens.", parse_ok=False) == "P"
    lang = Langutory.from_steps([S(1, "look", parse_ok=False), S(2, "look")])
    assert lang.sequence == "PI"


def test_think_turn_is_t():
    assert action_phase("", "OK.", is_think=True) == "T"


def test_sequence_and_counts():
    lang = Langutory.from_steps([S(1, "go to a"), S(2, "open a"), S(3, "take x from a"),
                                 S(4, "heat x with m", "Nothing happens."), S(5, "", "OK.", is_think=True)])
    assert lang.sequence == "NIMXT" and len(lang) == 5
    assert lang.counts() == {"N": 1, "I": 1, "M": 1, "T": 1, "X": 1}


def test_runs_detect_stagnation_and_repeated_failure():
    lang = Langutory.from_steps([S(i, f"go to t{i}") for i in range(1, 8)])
    assert lang.sequence == "NNNNNNN" and lang.current_run() == ("N", 7) and lang.longest_run() == 7
    bad = Langutory.from_steps([S(1, "look"), S(2, "x", "Nothing happens."), S(3, "y", "Nothing happens.")])
    assert bad.current_run() == ("X", 2) and bad.longest_run("X") == 2 and bad.longest_run("N") == 0


def test_empty():
    lang = Langutory()
    assert lang.sequence == "" and lang.current_run() is None and lang.longest_run() == 0


def test_out_of_order_and_summary_rejected():
    with pytest.raises(ValueError):
        Langutory().add_step(S(2, "look"))
    with pytest.raises(ValueError):
        Langutory().add_step({"type": "episode_summary", "outcome": "success"})


def test_online_equals_batch():
    steps = [S(1, "go to a"), S(2, "open a"), S(3, "x", "Nothing happens."), S(4, "go to b")]
    online = Langutory()
    for k, s in enumerate(steps, 1):
        online.add_step(s)
        assert online.sequence == Langutory.from_steps(steps[:k]).sequence


@pytest.mark.skipif(not PILOT, reason="pilot data not present")
def test_real_pilot_episodes():
    seen = set()
    for f in PILOT:
        steps = [json.loads(x) for x in Path(f).read_text(encoding="utf-8").splitlines() if x.strip()]
        steps = [s for s in steps if s["type"] == "step"]
        lang = Langutory.from_steps(steps)
        assert len(lang) == len(steps)
        seen |= set(lang.sequence)
    assert {"N", "I", "M", "X"} <= seen
