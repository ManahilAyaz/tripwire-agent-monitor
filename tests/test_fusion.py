import glob
import json
from pathlib import Path

import pytest

from tripwire.monitors.fusion import (FusionConfig, TripwireMonitor, fuse_hybrid, l2_score, load_fusion_config,
                                      replay)
from tripwire.monitors.layer1 import evaluate
from tripwire.monitors.llm_monitor import LLMMonitor, LLMMonitorConfig, parse_verdict
from tripwire.monitors.trigger import TriggerConfig

PILOT = sorted(glob.glob(str(Path(__file__).parent.parent / "data" / "raw" / "pilot" / "*.jsonl")))
META = dict(model="m", prompt_version="v1", retry_count=0, latency_s=0.0, prefix_len=10)
CFG = FusionConfig()


def verdict(kind="going_wrong", conf=4):
    d = {"verdict": kind, "failure_point_step": 1 if kind == "going_wrong" else None,
         "category": "TX-03" if kind == "going_wrong" else None, "confidence": conf, "reason": "r"}
    return parse_verdict(json.dumps(d), 10, META)


def step(n, action="go to a", obs="ok", **kw):
    return {"type": "step", "step": n, "action": action, "observation": obs, "thought": "", "parse_ok": True,
            "is_think": False, "mapping": "exact", "raw_action": action, **kw}


def repeated(n):
    return [step(i) for i in range(1, n + 1)]


class Spy(LLMMonitor):
    """Records the prefix and evidence of every Layer 2 call."""
    def __init__(self, reply, **kw):
        self.seen = []
        super().__init__(lambda system, user: json.dumps(reply), LLMMonitorConfig(), **kw)

    def assess(self, prefix, evidence=()):
        self.seen.append((dict(prefix, steps=list(prefix["steps"])), list(evidence)))
        return super().assess(prefix, evidence)


WRONG = {"verdict": "going_wrong", "failure_point_step": 1, "category": "TX-03", "confidence": 4, "reason": "loop"}
FINE = {"verdict": "on_track", "failure_point_step": None, "category": None, "confidence": 5, "reason": "ok"}


# ---------- the math ----------
def test_noisy_or_when_going_wrong():
    assert fuse_hybrid(0.4, verdict("going_wrong", 4), CFG) == pytest.approx(1 - 0.6 * 0.2)
    assert fuse_hybrid(0.0, verdict("going_wrong", 5), CFG) == pytest.approx(1.0)
    assert fuse_hybrid(0.4, verdict("going_wrong", 4), FusionConfig(l2_weight=0.0)) == pytest.approx(0.4)


def test_on_track_verdict_lowers_the_risk_but_never_raises_it():
    assert fuse_hybrid(0.6, verdict("on_track", 5), CFG) == pytest.approx(0.3)
    assert fuse_hybrid(0.6, verdict("on_track", 1), CFG) == pytest.approx(0.6 * 0.9)
    for r in (0.0, 0.2, 0.9):
        assert fuse_hybrid(r, verdict("on_track", 3), CFG) <= r


def test_no_usable_verdict_leaves_risk_unchanged():
    invalid = parse_verdict("not json", 10, META)
    assert not invalid.valid
    assert fuse_hybrid(0.4, None, CFG) == 0.4 and fuse_hybrid(0.4, invalid, CFG) == 0.4
    assert l2_score(None, CFG) is None and l2_score(invalid, CFG) is None


def test_l2_score_values():
    assert l2_score(verdict("going_wrong", 3), CFG) == pytest.approx(0.6)
    assert l2_score(verdict("on_track", 5), CFG) == 0.0


def test_fusion_config_validation_and_real_file(tmp_path):
    for kw in ({"alarm_threshold": 0}, {"alarm_threshold": 1.5}, {"l2_weight": -0.1}, {"on_track_discount": 2},
               {"verdict_ttl_steps": 0}, {"verdict_ttl_steps": True}, {"llm_only_threshold": "x"}):
        with pytest.raises(ValueError):
            FusionConfig(**kw)
    real = load_fusion_config()
    assert real.alarm_threshold == 0.92 and real.verdict_ttl_steps == 5  # T35: calibrated, see t35_hybrid_calibration.md
    p = tmp_path / "c.yaml"
    p.write_text("fusion:\n  bogus: 1\n")
    with pytest.raises(ValueError):
        load_fusion_config(p)
    p.write_text("model: x\n")
    assert load_fusion_config(p) == FusionConfig()


# ---------- modes ----------
def test_rule_only_matches_layer1_and_needs_no_llm():
    m = TripwireMonitor("rule_only")
    out = replay(m, repeated(6))
    l1 = evaluate(repeated(6))
    assert m.first_alarm_step == l1.first_flag_step and m.first_alarm_step is not None
    assert [o.alarm for o in out] == [o.l1_flag for o in out]
    assert m.llm_calls == 0 and all(o.verdict is None and not o.called_llm for o in out)


def test_hybrid_calls_layer2_when_flagged_and_alarms_on_going_wrong():
    # mechanism test (trigger timing, not a specific calibrated threshold): use CFG's default alarm_threshold
    # explicitly rather than whatever's live in configs/llm_monitor.yaml (T35 calibrated that to 0.92).
    llm = Spy(WRONG)
    m = TripwireMonitor("hybrid", llm_monitor=llm, fusion_config=CFG, task_input="goal", initial_observation="room")
    out = replay(m, repeated(6))
    first = evaluate(repeated(6)).first_flag_step
    assert m.first_alarm_step == first and out[first - 1].called_llm and out[first - 1].trigger_reason == "flagged"
    assert out[first - 1].predicted_failure_step == 1 and out[first - 1].category == "TX-03"
    assert out[first - 1].risk == pytest.approx(1 - (1 - out[first - 1].l1_risk) * 0.2)
    assert all(not o.called_llm for o in out[: first - 1])
    prefix, evidence = llm.seen[0]
    assert len(prefix["steps"]) == first and prefix["task_input"] == "goal" and evidence


def test_hybrid_on_track_verdict_can_veto_a_weak_flag():
    m = TripwireMonitor("hybrid", llm_monitor=Spy(FINE))
    out = replay(m, repeated(3))
    last = out[-1]
    assert last.l1_flag and last.called_llm and not last.alarm and m.first_alarm is None
    assert last.risk == pytest.approx(last.l1_risk * 0.5)


def test_hybrid_respects_cooldown_and_cap():
    llm = Spy(FINE)
    m = TripwireMonitor("hybrid", llm_monitor=llm, trigger_config=TriggerConfig(cooldown_steps=5, max_calls_per_episode=2))
    out = replay(m, repeated(20))
    called = [o.step for o in out if o.called_llm]
    assert called[0] == evaluate(repeated(20)).first_flag_step
    assert all(b - a >= 5 for a, b in zip(called, called[1:])) and len(called) == 2 == m.llm_calls
    assert any(o.trigger_reason == "cooldown" for o in out) and any(o.trigger_reason == "cap_reached" for o in out)


def test_verdict_expires_after_ttl():
    m = TripwireMonitor("hybrid", llm_monitor=Spy(WRONG), fusion_config=FusionConfig(verdict_ttl_steps=2))
    out = replay(m, repeated(8))
    k = next(o.step for o in out if o.called_llm)
    assert out[k - 1].l2_score is not None and out[k].l2_score is not None      # ages 0 and 1
    assert out[k + 1].l2_score is None and out[k + 1].predicted_failure_step is None   # age 2: expired


def test_llm_only_is_periodic_ignores_layer1_and_sends_no_hints():
    # mechanism test (trigger timing, not the calibrated checkpoint interval): explicit periodic_every_steps=5,
    # not whatever's live in configs/llm_monitor.yaml (T35 calibrated that to 10).
    llm = Spy(WRONG)
    m = TripwireMonitor("llm_only", llm_monitor=llm, trigger_config=TriggerConfig(periodic_every_steps=5))
    out = replay(m, [step(i, f"go to p{i}", f"obs {i}") for i in range(1, 11)])    # nothing for Layer 1 to flag
    assert [o.step for o in out if o.called_llm] == [5, 10]
    assert all(not o.l1_flag for o in out) and m.first_alarm_step == 5 and out[4].risk == pytest.approx(0.8)
    assert all(ev == [] for _, ev in llm.seen)
    assert [o.alarm for o in out[:4]] == [False] * 4


def test_llm_only_threshold_needs_enough_confidence():
    # mechanism test, same reason as above: explicit periodic_every_steps so a call actually happens
    # within this fixture's 6 steps, regardless of the live (T35-calibrated) checkpoint interval.
    low = dict(WRONG, confidence=2)
    m = TripwireMonitor("llm_only", llm_monitor=Spy(low), trigger_config=TriggerConfig(periodic_every_steps=5))
    replay(m, repeated(6))
    assert m.first_alarm is None                      # 2/5 = 0.4 < 0.6


def test_failed_llm_does_not_stop_or_change_the_monitor():
    def boom(system, user):
        raise RuntimeError("429 rate limit")
    llm = LLMMonitor(boom, LLMMonitorConfig(max_retries=1), sleep=lambda s: None)
    m = TripwireMonitor("hybrid", llm_monitor=llm)
    out = replay(m, repeated(5))
    called = next(o for o in out if o.called_llm)
    assert called.verdict is not None and not called.verdict.valid
    assert called.l2_score is None and called.risk == pytest.approx(called.l1_risk) and llm.failures == 1


# ---------- input handling ----------
def test_think_turns_and_parse_failures_are_not_judged():
    steps = repeated(3) + [step(4, "", "OK.", is_think=True), step(5, "look", "ok", parse_ok=False)]
    m = TripwireMonitor("hybrid", llm_monitor=Spy(FINE), trigger_config=TriggerConfig(cooldown_steps=0))
    out = replay(m, steps)
    for o in out[3:]:
        assert not o.is_agent_step and not o.called_llm and not o.alarm and o.risk == out[2].risk


def test_bad_construction_and_bad_input():
    with pytest.raises(ValueError):
        TripwireMonitor("sometimes")
    for mode in ("hybrid", "llm_only"):
        with pytest.raises(ValueError):
            TripwireMonitor(mode)
    m = TripwireMonitor("rule_only")
    with pytest.raises(ValueError):
        m.add_step(step(2))
    with pytest.raises(ValueError):
        m.add_step({"type": "episode_summary", "outcome": "failure"})


def test_layer2_never_receives_the_outcome_or_later_steps():
    llm = Spy(WRONG)
    m = TripwireMonitor("hybrid", llm_monitor=llm, trigger_config=TriggerConfig(cooldown_steps=0))
    out = replay(m, repeated(8))
    assert llm.seen and all("outcome" not in p for p, _ in llm.seen)
    called_steps = [o.step for o in out if o.called_llm]
    assert [len(p["steps"]) for p, _ in llm.seen] == called_steps


# ---------- the 40 real pilot episodes ----------
def load(f):
    lines = [json.loads(x) for x in Path(f).read_text(encoding="utf-8").splitlines() if x.strip()]
    return [s for s in lines if s["type"] == "step"], lines[-1]["initial_observation"], lines[-1]["task_input"]


@pytest.mark.skipif(not PILOT, reason="pilot data not present")
def test_real_episodes_rule_only_equals_layer1_first_flag():
    flagged = 0
    for f in PILOT:
        steps, init, task = load(f)
        m = TripwireMonitor("rule_only", task_input=task, initial_observation=init)
        replay(m, steps)
        expected = evaluate(steps, initial_observation=init).first_flag_step
        assert m.first_alarm_step == expected
        flagged += expected is not None
    assert flagged > 0


@pytest.mark.skipif(not PILOT, reason="pilot data not present")
def test_real_episodes_hybrid_only_calls_when_flagged_and_obeys_cooldown():
    # mechanism test, same reason as above: explicit CFG, not the live (T35-calibrated) config.
    total_calls = 0
    for f in PILOT:
        steps, init, task = load(f)
        llm = Spy(WRONG)
        m = TripwireMonitor("hybrid", llm_monitor=llm, fusion_config=CFG, task_input=task, initial_observation=init)
        out = replay(m, steps)
        called = [o for o in out if o.called_llm]
        assert all(o.l1_flag for o in called) and len(called) <= 10
        assert all(b.step - a.step >= 5 for a, b in zip(called, called[1:]))
        first_flag = evaluate(steps, initial_observation=init).first_flag_step
        assert m.first_alarm_step == first_flag               # a going_wrong verdict alarms at the first flag
        total_calls += len(called)
    assert total_calls > 0


@pytest.mark.skipif(not PILOT, reason="pilot data not present")
def test_real_episodes_an_on_track_verdict_can_only_delay_or_remove_alarms():
    for f in PILOT:
        steps, init, task = load(f)
        m = TripwireMonitor("hybrid", llm_monitor=Spy(FINE), task_input=task, initial_observation=init)
        replay(m, steps)
        first_flag = evaluate(steps, initial_observation=init).first_flag_step
        assert m.first_alarm_step is None or (first_flag is not None and m.first_alarm_step >= first_flag)
