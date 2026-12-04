import glob
import json
from pathlib import Path

import pytest

from tripwire.monitors.llm_monitor import (CATEGORIES, LLMMonitor, LLMMonitorConfig, build_prompts,
                                           load_llm_monitor_config, load_system_prompt, make_gemini_llm,
                                           parse_verdict)
from tripwire.trajectory.logger import load_prefix

ROOT = Path(__file__).parent.parent
PILOT = sorted(glob.glob(str(ROOT / "data" / "raw" / "pilot" / "*.jsonl")))
META = dict(model="m", prompt_version="v1", retry_count=0, latency_s=0.0, prefix_len=10)
CFG = LLMMonitorConfig()


def step(n, action="go to a", obs="ok", **kw):
    return {"type": "step", "step": n, "action": action, "observation": obs, "thought": "secret", "parse_ok": True,
            "is_think": False, **kw}


def prefix(k=3, **kw):
    return {"task_input": "heat a potato", "initial_observation": "You are in a kitchen.",
            "steps": [step(i, f"act {i}", f"obs {i}") for i in range(1, k + 1)], **kw}


def reply(**kw):
    d = {"verdict": "going_wrong", "failure_point_step": 4, "category": "TX-03", "confidence": 4, "reason": "loops"}
    return json.dumps({**d, **kw})


# ---------- config and prompt file ----------
def test_real_config_loads():
    c = load_llm_monitor_config()
    assert c.prompt_version == "v1" and c.temperature == 0.0 and c.include_thought is False and c.max_retries >= 0


def test_bad_configs_rejected(tmp_path):
    for text in ["model: x\nbogus: 1\n", "model: x\nmax_output_tokens: 0\n", "model: x\ntemperature: 9\n"]:
        p = tmp_path / "c.yaml"
        p.write_text(text)
        with pytest.raises(ValueError):
            load_llm_monitor_config(p)


def test_system_prompt_lists_every_category_and_demands_json_only():
    s = load_system_prompt("v1")
    assert all(c in s for c in CATEGORIES) and "ONLY one JSON object" in s and "on_track" in s
    for bad in ["../x", "v1/../../x", ""]:
        with pytest.raises(ValueError):
            load_system_prompt(bad)


# ---------- prompt building ----------
def test_prompt_contains_prefix_evidence_and_nothing_else():
    system, user = build_prompts(prefix(3), ["same action 3 times"], CFG)
    assert "heat a potato" in user and "You are in a kitchen." in user
    assert "Step 1 | action: act 1 | result: obs 1" in user and "Step 3 | action: act 3 | result: obs 3" in user
    assert "Step 4" not in user and "steps 1 to 3" in user
    assert "- same action 3 times" in user and system == load_system_prompt("v1")
    assert "- none" in build_prompts(prefix(2), (), CFG)[1]


def test_thought_hidden_by_default_and_shown_only_when_enabled():
    assert "secret" not in build_prompts(prefix(2), (), CFG)[1]
    assert "thought: secret" in build_prompts(prefix(2), (), LLMMonitorConfig(include_thought=True))[1]


def test_think_turns_and_parse_failures_are_labelled_not_shown_as_actions():
    p = prefix(1)
    p["steps"] += [step(2, "", "OK.", is_think=True), step(3, "look", "ok", parse_ok=False)]
    u = build_prompts(p, (), CFG)[1]
    assert "Step 2 | think turn (no action)" in u and "Step 3 | not an agent action" in u
    assert "action: look" not in u


def test_missing_task_info_is_stated_not_invented():
    u = build_prompts({"task_input": None, "initial_observation": None, "steps": [step(1)]}, (), CFG)[1]
    assert u.count("(not available)") == 2


@pytest.mark.parametrize("bad", [
    {**prefix(2), "outcome": "failure"},
    {**prefix(2), "steps": prefix(2)["steps"] + [{"type": "episode_summary", "step": 3}]},
    {**prefix(2), "steps": []},
])
def test_leaky_or_empty_prefix_is_rejected_before_any_model_call(bad):
    calls = []
    mon = LLMMonitor(lambda s, u: calls.append(1) or reply(), CFG)
    with pytest.raises(ValueError):
        mon.assess(bad)
    assert calls == [] and mon.calls == 0


# ---------- reply validation ----------
def test_valid_going_wrong_and_on_track():
    v = parse_verdict(reply(), 10, META)
    assert v.valid and v.going_wrong and (v.failure_point_step, v.category, v.confidence) == (4, "TX-03", 4)
    t = parse_verdict(reply(verdict="on_track", failure_point_step=7, category="TX-01"), 10, META)
    assert t.valid and not t.going_wrong and t.failure_point_step is None and t.category is None


def test_fenced_json_and_chatter_around_json_are_accepted():
    assert parse_verdict("```json\n" + reply() + "\n```", 10, META).going_wrong
    assert parse_verdict("Sure! Here you go: " + reply() + " Hope that helps.", 10, META).going_wrong


@pytest.mark.parametrize("raw", [
    "not json", "[1, 2]", "", reply(verdict="maybe"), reply(confidence=0), reply(confidence=6),
    reply(confidence=True), reply(confidence="3"), reply(failure_point_step=0), reply(failure_point_step=11),
    reply(failure_point_step=True), reply(failure_point_step=None), reply(category="TX-42"), reply(category=None),
    reply(reason=5), json.dumps({"verdict": "going_wrong"}),
])
def test_bad_replies_are_invalid_and_never_an_alarm(raw):
    v = parse_verdict(raw, 10, META)
    assert not v.valid and not v.going_wrong and v.error and v.raw == raw


def test_step_must_not_be_beyond_the_prefix():
    assert parse_verdict(reply(failure_point_step=10), 10, META).going_wrong
    assert not parse_verdict(reply(failure_point_step=11), 10, META).valid


def test_long_reason_is_truncated():
    assert len(parse_verdict(reply(reason="x" * 1000), 10, META).reason) == 300


# ---------- the monitor ----------
def test_assess_end_to_end_with_fake_model():
    seen = {}
    def fake(system, user):
        seen.update(system=system, user=user)
        return reply(failure_point_step=2)
    mon = LLMMonitor(fake, CFG)
    v = mon.assess(prefix(5), ["no-effect 3 times in a row"])
    assert v.valid and v.going_wrong and v.failure_point_step == 2 and v.prefix_len == 5 and v.model == CFG.model
    assert "no-effect 3 times in a row" in seen["user"] and "ONLY one JSON object" in seen["system"]
    assert mon.calls == 1 and mon.failures == 0 and v.latency_s >= 0


def test_retries_are_counted_and_recovered():
    state = {"n": 0}
    def flaky(system, user):
        state["n"] += 1
        if state["n"] <= 2:
            raise RuntimeError("429 rate limit")
        return reply()
    mon = LLMMonitor(flaky, CFG, sleep=lambda s: None)
    v = mon.assess(prefix(5))
    assert v.valid and v.retry_count == 2 and mon.retries == 2 and mon.failures == 0


@pytest.mark.parametrize("message", ["429 rate limit", "400 bad request"])
def test_api_failure_is_a_safe_invalid_verdict_not_a_crash(message):
    def boom(system, user):
        raise RuntimeError(message)
    mon = LLMMonitor(boom, LLMMonitorConfig(max_retries=2), sleep=lambda s: None)
    v = mon.assess(prefix(5))
    assert not v.valid and not v.going_wrong and v.raw == "" and "API failure" in v.error
    assert mon.failures == 1 and mon.calls == 1


def test_programming_errors_are_not_swallowed():
    mon = LLMMonitor(lambda s, u: reply(), CFG)
    with pytest.raises(KeyError):
        mon.assess({"task_input": "t", "initial_observation": "o", "steps": [{"type": "step"}]})


# ---------- real pilot episodes ----------
@pytest.mark.skipif(not PILOT, reason="pilot data not present")
def test_real_prefix_never_shows_later_steps_or_the_outcome():
    checked = 0
    for f in PILOT:
        p = load_prefix(f, 10)
        assert "outcome" not in p
        later = load_prefix(f, 11)["steps"]
        if len(later) < 11:
            continue
        nxt = later[10]["observation"]
        _, user = build_prompts(p, (), CFG)
        shown = " ".join(s["observation"] for s in p["steps"]) + p["initial_observation"] + p["task_input"]
        if nxt not in shown:
            assert nxt not in user and "steps 1 to 10" in user
            checked += 1
    assert checked >= 5


@pytest.mark.skipif(not PILOT, reason="pilot data not present")
def test_prompts_build_for_every_real_episode_at_several_prefix_lengths():
    for f in PILOT:
        for k in (3, 20, 50):
            p = load_prefix(f, k)
            if p["steps"]:
                _, user = build_prompts(p, (), CFG)
                assert f"steps 1 to {p['steps'][-1]['step']}" in user and "outcome" not in user.lower()


# ---------- Gemini wrapper (no network) ----------
def test_gemini_wrapper_needs_a_key_and_never_calls_the_network_on_creation(monkeypatch):
    pytest.importorskip("google.genai")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(KeyError):
        make_gemini_llm(CFG)
    assert callable(make_gemini_llm(CFG, api_key="dummy"))
