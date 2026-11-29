import glob
import json
import re
from pathlib import Path

import pytest

from tripwire.representation.graphectory import Graphectory, normalize_action

ROOT = Path(__file__).parent.parent
PILOT = sorted(glob.glob(str(ROOT / "data" / "raw" / "pilot" / "*.jsonl")))


def S(n, action, obs="ok", **kw):
    return {"type": "step", "step": n, "action": action, "observation": obs, "thought": "", **kw}


def build(actions, obs=None):
    return [S(i, a, (obs[i - 1] if obs else "ok")) for i, a in enumerate(actions, 1)]


def think(n):
    return S(n, "", "OK.", is_think=True)


def test_empty_graph():
    g = Graphectory()
    assert len(g) == 0 and g.num_actions == 0 and g.current_run_length() == 0 and g.back_edges() == []


def test_no_repeats_has_no_back_edges():
    g = Graphectory.from_steps(build(["go to a", "open b", "take c"]))
    assert g.graph.number_of_nodes() == 3 and g.graph.number_of_edges() == 2
    assert g.back_edges() == []


def test_self_loop_run():
    g = Graphectory.from_steps(build(["open fridge 1"] * 3))
    assert g.graph.number_of_nodes() == 1
    assert g.graph["open fridge 1"]["open fridge 1"]["count"] == 2
    i = g.step_info(3)
    assert i.is_self_loop and i.is_revisit and i.cycle_length == 1 and i.prev_visit_step == 2
    assert g.current_run_length() == 3 and g.visit_count("open fridge 1") == 3


def test_two_action_oscillation():
    g = Graphectory.from_steps(build(["go to a", "go to b", "go to a", "go to b"]))
    assert g.step_info(3).cycle_length == 2 and not g.step_info(3).is_self_loop
    assert g.graph["go to a"]["go to b"]["count"] == 2
    assert g.back_edges() == [(3, "go to b", "go to a"), (4, "go to a", "go to b")]


def test_same_observation_means_no_progress():
    g = Graphectory.from_steps(build(["look", "go to a", "look"], obs=["room", "at a", "room"]))
    assert g.step_info(3).same_obs_as_prev_visit is True and g.step_info(1).same_obs_as_prev_visit is None
    g2 = Graphectory.from_steps(build(["look", "go to a", "look"], obs=["room", "at a", "changed"]))
    assert g2.step_info(3).same_obs_as_prev_visit is False


def test_actions_are_normalised():
    assert normalize_action("  Go To   Fridge 1 ") == "go to fridge 1"
    g = Graphectory.from_steps(build(["Go to fridge 1", "go to  FRIDGE 1"]))
    assert g.graph.number_of_nodes() == 1 and g.step_info(2).is_revisit


def test_think_turn_is_not_an_action():
    g = Graphectory.from_steps([think(1), S(2, "go to a"), think(3), think(4), S(5, "go to a")])
    assert "" not in g.graph and g.graph.number_of_nodes() == 1
    assert len(g) == 5 and g.num_actions == 2
    assert g.step_info(1).is_think and not g.step_info(1).is_revisit
    assert not g.step_info(4).is_self_loop            # two think turns in a row are not a repeat


def test_think_turn_does_not_break_a_repeat_run_and_cycle_counts_actions():
    g = Graphectory.from_steps([S(1, "open x"), think(2), S(3, "open x")])
    assert g.current_run_length() == 2
    assert g.step_info(3).is_self_loop and g.step_info(3).cycle_length == 1
    assert g.step_info(3).prev_visit_step == 1


def test_mapping_and_raw_action_pass_through():
    g = Graphectory.from_steps([S(1, "go to a", mapping="fuzzy", raw_action="go to the a")])
    i = g.step_info(1)
    assert i.mapping == "fuzzy" and i.raw_action == "go to the a"
    assert Graphectory.from_steps([S(1, "look")]).step_info(1).mapping is None   # older logs


def test_repeated_invalid_action_is_a_self_loop():
    bad = dict(mapping="none", raw_action="heat potato with stoveburner 1")
    g = Graphectory.from_steps([S(i, "heat potato with stoveburner 1", "Nothing happens.", **bad) for i in (1, 2, 3)])
    assert g.current_run_length() == 3 and g.step_info(3).same_obs_as_prev_visit is True


def test_out_of_order_step_rejected():
    with pytest.raises(ValueError):
        Graphectory().add_step(S(2, "look"))


def test_summary_line_rejected_so_outcome_cannot_leak_in():
    with pytest.raises(ValueError):
        Graphectory().add_step({"type": "episode_summary", "outcome": "success"})


def test_parse_failure_is_not_an_action():
    g = Graphectory.from_steps([S(1, "look", parse_ok=False), S(2, "look"), S(3, "look", parse_ok=False), S(4, "look")])
    assert g.num_actions == 2 and g.visit_count("look") == 2
    assert not g.step_info(1).is_agent_step and g.step_info(2).is_agent_step
    assert g.step_info(1).parse_ok is False and not g.step_info(1).is_revisit
    assert g.step_info(4).cycle_length == 1 and g.current_run_length() == 2   # the substituted looks did not count


def test_is_agent_step_flags():
    g = Graphectory.from_steps([think(1), S(2, "go to a")])
    assert not g.step_info(1).is_agent_step and g.step_info(2).is_agent_step


def test_online_equals_batch_for_every_prefix():
    steps = build(["go to a", "open b", "go to a", "go to a", "take c", "go to a"])
    steps.insert(2, think(3))
    steps = [dict(s, step=i) for i, s in enumerate(steps, 1)]
    online = Graphectory()
    for k, s in enumerate(steps, 1):
        online.add_step(s)
        batch = Graphectory.from_steps(steps[:k])
        assert online._infos == batch._infos
        assert set(online.graph.edges(data="count")) == set(batch.graph.edges(data="count"))


def test_accepts_the_example_lines_in_the_schema_doc():
    doc = (ROOT / "docs" / "log_schema.md").read_text(encoding="utf-8")
    block = re.search(r"```jsonl-step\n(.*?)```", doc, re.S).group(1)
    g = Graphectory.from_steps([json.loads(x) for x in block.strip().splitlines()])
    assert len(g) >= 2 and "" not in g.graph


@pytest.mark.skipif(not PILOT, reason="pilot data not present")
def test_all_real_pilot_episodes_build():
    thinks = 0
    for f in PILOT:
        lines = [json.loads(x) for x in Path(f).read_text(encoding="utf-8").splitlines() if x.strip()]
        steps = [s for s in lines if s["type"] == "step"]
        g = Graphectory.from_steps(steps)
        assert len(g) == len(steps) and "" not in g.graph
        thinks += sum(s["is_think"] for s in steps)
        assert g.num_actions == len(steps) - sum(s["is_think"] for s in steps)
    assert thinks > 0
