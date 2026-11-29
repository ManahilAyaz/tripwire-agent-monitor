"""Tests for the integrated Layer 1 monitor (T10 + T19 + T20).

Run from the repository root:
    $env:PYTHONPATH = "$PWD/src"       # PowerShell, if the package is not installed
    python -m pytest tests/test_layer1.py -v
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


def step(n, action="look", observation="You are in a room.", **extra):
    row = {
        "type": "step",
        "step": n,
        "action": action,
        "observation": observation,
        "parse_ok": True,
        "is_think": False,
        "admissible_actions": ["look", "go to cabinet 1"],
        "mapping": "exact",
    }
    row.update(extra)
    return row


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
        is_agent = record.get("parse_ok") is True and record.get("is_think") is not True
        observation = record.get("observation")
        if is_agent and isinstance(observation, str):
            normalized = " ".join(observation.split()).lower()
            if normalized in seen:
                count += 1
            else:
                seen.add(normalized)
                count = 0
            rows.append({"step": record["step"], "is_agent_step": True, "stagnation_length": count})
        elif isinstance(record.get("step"), int):
            rows.append({"step": record["step"], "is_agent_step": False, "stagnation_length": count})
    return rows


@pytest.fixture
def install_fake_extractor(monkeypatch):
    module = types.ModuleType("tripwire.signals.extractor")

    class FakeExtractor:
        @staticmethod
        def from_steps(records, initial_observation=None):
            return fake_signals_for(records, initial_observation)

    module.SignalExtractor = FakeExtractor
    monkeypatch.setitem(sys.modules, "tripwire.signals.extractor", module)
    return module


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
