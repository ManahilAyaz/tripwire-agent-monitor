"""Tests for the T26 live Layer 1 hook (runner/live_hook.py)."""

from tripwire.runner.live_hook import LiveLayer1Hook


def _step(step, action, parse_ok=True, is_think=False):
    return {
        "type": "step", "episode_id": "ep_test", "step": step,
        "timestamp": "2026-11-22T10:00:00.000Z", "thought": "", "action": action,
        "observation": "Nothing happens.", "parse_ok": parse_ok, "retry_count": 0,
        "raw_action": action, "mapping": "exact", "normalized_action": action,
        "similarity": 1.0, "is_think": is_think, "admissible_actions": [action, "look"],
    }


def test_on_step_returns_none_before_any_rule_fires():
    hook = LiveLayer1Hook()
    risk = hook.on_step(_step(1, "go to cabinet 1"))
    assert risk is not None
    assert risk.flag is False
    assert hook.flagged is False


def test_three_repeats_in_a_row_flags_live_without_needing_the_episode_to_finish():
    hook = LiveLayer1Hook()
    hook.on_step(_step(1, "go to cabinet 1"))
    hook.on_step(_step(2, "go to cabinet 1"))
    risk = hook.on_step(_step(3, "go to cabinet 1"))

    assert risk.flag is True
    assert "repeated_action" in risk.fired_rules
    assert hook.flagged is True


def test_result_reflects_the_prefix_seen_so_far_not_a_full_episode():
    hook = LiveLayer1Hook()
    hook.on_step(_step(1, "go to cabinet 1"))
    hook.on_step(_step(2, "go to cabinet 1"))

    assert hook.result.flagged_steps == ()
    assert hook.flagged is False


def test_reset_clears_state_for_a_new_episode_on_the_same_hook():
    hook = LiveLayer1Hook()
    hook.on_step(_step(1, "go to cabinet 1"))
    hook.on_step(_step(2, "go to cabinet 1"))
    hook.on_step(_step(3, "go to cabinet 1"))
    assert hook.flagged is True

    hook.reset()

    assert hook.flagged is False
    assert hook.result.steps == ()


def test_on_step_never_needs_disk_or_an_outcome_field():
    hook = LiveLayer1Hook(initial_observation="You are in a room.")
    record = _step(1, "look")
    assert "outcome" not in record  # the hook only ever gets a live step dict, never a summary
    risk = hook.on_step(record)
    assert risk.step == 1
