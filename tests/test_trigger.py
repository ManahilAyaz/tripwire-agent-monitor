import pytest

from tripwire.monitors.llm_monitor import load_llm_monitor_config
from tripwire.monitors.trigger import LLMTrigger, TriggerConfig, load_trigger_config


def call(t, step, flagged):
    d = t.decide(step, flagged)
    if d.call:
        t.record_call(step)
    return d


def test_on_flag_calls_only_when_layer1_flags():
    t = LLMTrigger("on_flag")
    assert (call(t, 1, False).call, call(t, 1, False).reason) == (False, "not_flagged")
    d = call(t, 3, True)
    assert d.call and d.reason == "flagged" and t.calls == 1 and t.last_call_step == 3


def test_cooldown_blocks_calls_then_allows_them():
    t = LLMTrigger("on_flag", TriggerConfig(cooldown_steps=5))
    assert call(t, 3, True).call
    assert [call(t, s, True).reason for s in (4, 5, 6, 7)] == ["cooldown"] * 4
    assert call(t, 8, True).reason == "flagged"           # exactly cooldown_steps after the last call


def test_zero_cooldown_allows_back_to_back_calls():
    t = LLMTrigger("on_flag", TriggerConfig(cooldown_steps=0))
    assert call(t, 3, True).call and call(t, 4, True).call


def test_call_cap_stops_further_calls():
    t = LLMTrigger("on_flag", TriggerConfig(cooldown_steps=0, max_calls_per_episode=2))
    assert call(t, 1, True).call and call(t, 2, True).call
    d = call(t, 3, True)
    assert not d.call and d.reason == "cap_reached" and t.calls == 2


def test_never_mode_never_calls():
    t = LLMTrigger("never")
    assert [call(t, s, True).reason for s in (1, 2, 50)] == ["disabled"] * 3 and t.calls == 0


def test_periodic_mode_ignores_layer1_and_the_cap():
    t = LLMTrigger("periodic", TriggerConfig(periodic_every_steps=5, max_calls_per_episode=1))
    due = [s for s in range(1, 21) if call(t, s, False).call]
    assert due == [5, 10, 15, 20] and t.calls == 4
    assert call(LLMTrigger("periodic"), 3, True).reason == "off_cycle"


def test_decide_does_not_change_state():
    t = LLMTrigger("on_flag")
    assert t.decide(3, True) == t.decide(3, True) and t.calls == 0 and t.last_call_step is None


@pytest.mark.parametrize("step", [0, -1, 1.5, True, "3"])
def test_bad_step_rejected(step):
    with pytest.raises(ValueError):
        LLMTrigger().decide(step, True)


def test_steps_must_move_forward():
    t = LLMTrigger()
    t.record_call(5)
    with pytest.raises(ValueError):
        t.decide(5, True)
    with pytest.raises(ValueError):
        t.record_call(4)


def test_bad_mode_and_bad_config_rejected():
    with pytest.raises(ValueError):
        LLMTrigger("sometimes")
    for kw in ({"cooldown_steps": -1}, {"max_calls_per_episode": 0}, {"periodic_every_steps": 0},
               {"cooldown_steps": True}, {"max_calls_per_episode": 2.5}):
        with pytest.raises(ValueError):
            TriggerConfig(**kw)


def test_real_config_has_a_trigger_section_and_the_llm_loader_still_accepts_the_file():
    cfg = load_trigger_config()
    assert (cfg.cooldown_steps, cfg.max_calls_per_episode, cfg.periodic_every_steps) == (5, 10, 10)  # T35 calibrated
    assert load_llm_monitor_config().prompt_version == "v1"       # T16's loader ignores the trigger section


def test_config_file_problems(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("model: x\n")
    assert load_trigger_config(p) == TriggerConfig()                # no section: defaults
    p.write_text("trigger:\n  cooldown_steps: 2\n  bogus: 1\n")
    with pytest.raises(ValueError):
        load_trigger_config(p)
    p.write_text("trigger:\n  cooldown_steps: -3\n")
    with pytest.raises(ValueError):
        load_trigger_config(p)
