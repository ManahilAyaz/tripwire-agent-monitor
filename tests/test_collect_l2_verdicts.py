import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
from collect_l2_verdicts import (MAX_RATE_LIMIT_RETRIES, QuotaExhausted, _CheckpointLLM,  # noqa: E402
                                 _is_daily_quota_exhausted, _retry_delay_seconds)

from tripwire.monitors.llm_monitor import load_llm_monitor_config

RATE_LIMIT_429 = ("429 RESOURCE_EXHAUSTED. {'error': {'code': 429, 'message': 'Quota exceeded for metric: "
                 "generativelanguage.googleapis.com/generate_content_free_tier_requests, limit: 15, "
                 "model: gemini-3.5-flash-lite, description: Generate content requests per minute limit "
                 "exceeded on Free Tier. Please retry in 32.679359653s.', 'status': 'RESOURCE_EXHAUSTED', "
                 "'details': [{'@type': 'type.googleapis.com/google.rpc.RetryInfo', 'retryDelay': '32s'}]}}")
DAILY_429_NO_DELAY = "429 RESOURCE_EXHAUSTED. {'error': {'code': 429, 'message': 'quota exceeded'}}"
DAILY_429_LONG_DELAY = RATE_LIMIT_429.replace("'retryDelay': '32s'", "'retryDelay': '21600s'")


def test_retry_delay_seconds_parses_the_google_error_shape():
    # the structured RetryInfo.retryDelay field ('32s'), not the free-text message's more precise number
    assert _retry_delay_seconds(RATE_LIMIT_429) == 32.0
    assert _retry_delay_seconds("no delay here") is None


def test_a_short_retry_delay_is_a_rate_limit_not_the_daily_quota():
    assert _is_daily_quota_exhausted(RATE_LIMIT_429) is False


def test_no_retry_delay_or_a_long_one_is_treated_as_the_daily_quota():
    assert _is_daily_quota_exhausted(DAILY_429_NO_DELAY) is True
    assert _is_daily_quota_exhausted(DAILY_429_LONG_DELAY) is True


def test_a_non_429_error_is_never_the_daily_quota():
    assert _is_daily_quota_exhausted("403 PERMISSION_DENIED") is False


def test_checkpoint_llm_waits_out_a_rate_limit_and_succeeds(tmp_path, monkeypatch):
    monkeypatch.setattr("collect_l2_verdicts.time.sleep", lambda s: None)
    calls = {"n": 0}

    def flaky_llm(system, user):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError(RATE_LIMIT_429)
        return '{"verdict": "on_track", "confidence": 3}'

    llm = _CheckpointLLM("ep_x", {}, {}, load_llm_monitor_config(), flaky_llm,
                         tmp_path / "valid.jsonl", tmp_path / "errors.jsonl")
    prefix = {"steps": [{"step": 1, "action": "go to a", "observation": "ok", "parse_ok": True,
                        "is_think": False}]}
    verdict = llm.assess(prefix)
    assert calls["n"] == 2
    assert verdict.valid is True
    assert llm.n_new_valid == 1


def test_checkpoint_llm_raises_quota_exhausted_on_a_true_daily_429(tmp_path):
    def dead_llm(system, user):
        raise RuntimeError(DAILY_429_NO_DELAY)

    llm = _CheckpointLLM("ep_x", {}, {}, load_llm_monitor_config(), dead_llm,
                         tmp_path / "valid.jsonl", tmp_path / "errors.jsonl")
    prefix = {"steps": [{"step": 1, "action": "go to a", "observation": "ok", "parse_ok": True,
                        "is_think": False}]}
    with pytest.raises(QuotaExhausted):
        llm.assess(prefix)
    assert not (tmp_path / "errors.jsonl").exists()  # nothing written for a daily-quota stop


def test_checkpoint_llm_gives_up_after_max_rate_limit_retries(tmp_path, monkeypatch):
    monkeypatch.setattr("collect_l2_verdicts.time.sleep", lambda s: None)

    def always_rate_limited(system, user):
        raise RuntimeError(RATE_LIMIT_429)

    llm = _CheckpointLLM("ep_x", {}, {}, load_llm_monitor_config(), always_rate_limited,
                         tmp_path / "valid.jsonl", tmp_path / "errors.jsonl")
    prefix = {"steps": [{"step": 1, "action": "go to a", "observation": "ok", "parse_ok": True,
                        "is_think": False}]}
    verdict = llm.assess(prefix)
    assert verdict.valid is False
    assert "rate-limited" in verdict.error
