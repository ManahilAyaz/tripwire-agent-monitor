"""Layer 1 rule: stagnation / no measurable progress (T20), built on T15's SIG-07 feature.

Scope
-----
FYP-I, detection only. The rule flags a *suspicious pattern*, never a confirmed
episode failure. The threshold is PROVISIONAL and UNCALIBRATED (configs/rules.yaml,
section ``stagnation``). Nothing here corrects or steers the agent.

What the feature is (src/tripwire/signals/extractor.py, T15, SIG-07)
--------------------------------------------------------------------
``StepSignals.stagnation_length`` is the number of consecutive AGENT steps since
the observation was last new. An observation is new if its normalised text
(trimmed, lowercased, spaces collapsed) has not been seen earlier in the prefix;
the ``initial_observation`` counts as already seen. For an agent step whose
observation was seen before the counter goes up by one, otherwise it becomes 0.
The current step is included: 3 means the last 3 agent steps all returned an
already-seen observation. It is an observation-novelty PROXY, not a measurement of
task progress, and a repeated "Nothing happens." counts as "seen before" too.

Agent step = ``parse_ok`` true and not a think turn. Think turns and parse failures
update nothing in T15: they do not reset or advance the counter, and their row
carries the previous value forward with ``is_agent_step = False``.

How this rule uses it
---------------------
This module does NOT recompute novelty. It reads exactly three fields of each
StepSignals row (an object or a mapping): ``step``, ``is_agent_step`` and
``stagnation_length``. It never reads ``thought``, ``outcome`` or anything else.

* Row with ``is_agent_step`` false (think turn, parse failure): ignored. It cannot
  alert, it does not reset anything, it is listed in ``ignored_steps``.
* Agent row with ``stagnation_length >= threshold``: ALERT at that step (and at
  every following agent step while the value stays at or above the threshold).
  The alert gives the step, the measured value, the threshold and an evidence text.
* Agent row whose value cannot be used (missing field, None, not an integer,
  negative, boolean) or whose step is missing or not increasing: listed in
  ``unavailable`` with a reason. It is NEVER read as 0, never alerts and is not part
  of ``max_stagnation_length``. Later usable rows are judged on their own value.
  If no row is usable, ``max_stagnation_length`` is None.

Prefix only
-----------
Rows are read left to right and each decision uses only that row, so the alerts for
steps 1..k are the same with or without later steps. Feed the extractor with
``load_prefix(path, k)``; ``outcome`` is not in the prefix.

Example
-------
    from tripwire.monitors.stagnation import check_stagnation
    prefix = load_prefix("data/raw/pilot/ep_0015.jsonl", 30)
    result = check_stagnation(prefix["steps"], prefix["initial_observation"])
    for alert in result.alerts:
        print(alert.step, alert.measured, alert.evidence)
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional

from tripwire.monitors.rules import DEFAULT_CONFIG_PATH

RULE_ID = "stagnation"
TAXONOMY_ID = "TX-06"
SIGNAL_ID = "SIG-07"

# PROVISIONAL, uncalibrated. Must equal configs/rules.yaml; a test checks it.
# Ten agent steps in a row without a new observation, the value used as the worked
# example in docs/candidate_signals.md (SIG-07). No data supports it yet.
DEFAULT_THRESHOLD = 10
MIN_THRESHOLD = 2


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class StagnationConfig:
    threshold: int = DEFAULT_THRESHOLD  # alert when stagnation_length >= threshold

    def __post_init__(self) -> None:
        if not _is_int(self.threshold) or self.threshold < MIN_THRESHOLD:
            raise ValueError(f"threshold must be an integer >= {MIN_THRESHOLD}, got {self.threshold!r}")


def load_config(path: Optional[Path] = None) -> StagnationConfig:
    """Read the ``stagnation`` section of configs/rules.yaml (strict)."""
    try:
        import yaml
    except ImportError as exc:  # pragma: no cover - depends on the machine
        raise ImportError("PyYAML is needed to read rules.yaml: pip install pyyaml") from exc

    config_path = Path(path) if path is not None else DEFAULT_CONFIG_PATH
    with open(config_path, "r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if not isinstance(data, Mapping):
        raise ValueError(f"{config_path}: top level must be a mapping")
    section = data.get("stagnation")
    if not isinstance(section, Mapping):
        raise ValueError(f"{config_path}: missing or invalid 'stagnation' section")
    unknown = set(section) - {"threshold"}
    if unknown:
        raise ValueError(f"Unknown keys in 'stagnation' config: {sorted(unknown)}")
    if "threshold" not in section:
        raise ValueError("Missing key 'threshold' in 'stagnation' config")
    return StagnationConfig(threshold=section["threshold"])


# ---------------------------------------------------------------------------
# Output types
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class StagnationAlert:
    """The rule firing at one agent step (uses only rows up to this step)."""

    step: int
    measured: int  # the T15 stagnation_length at this step
    threshold: int
    stretch_start_step: Optional[int]  # first agent step of the stretch, None if it cannot be told
    evidence: str
    rule_id: str = RULE_ID
    taxonomy_id: str = TAXONOMY_ID
    signal_id: str = SIGNAL_ID


@dataclass(frozen=True)
class UnavailableSignal:
    """A row whose SIG-07 value could not be used. It is never treated as 0."""

    record_index: int  # 0-based position in the rows that were passed in
    step: Optional[int]
    reason: str


@dataclass(frozen=True)
class StagnationResult:
    flagged: bool
    config: StagnationConfig
    alerts: tuple = ()
    max_stagnation_length: Optional[int] = None  # over usable agent rows; None if there were none
    num_agent_steps: int = 0  # usable agent rows
    ignored_steps: tuple = ()  # steps of non-agent rows (think turns, parse failures)
    unavailable: tuple = ()

    @property
    def first_alert_step(self) -> Optional[int]:
        return self.alerts[0].step if self.alerts else None

    @property
    def summary(self) -> str:
        if self.flagged:
            return (
                "FLAGGED (suspicious pattern, not a confirmed failure): no new observation for "
                f"{self.alerts[0].threshold}+ agent steps, first at step {self.first_alert_step}."
            )
        if self.max_stagnation_length is None:
            return f"Not evaluated: no usable SIG-07 value ({len(self.unavailable)} unavailable row(s))."
        note = f" ({len(self.unavailable)} row(s) unavailable)" if self.unavailable else ""
        return (f"Not flagged: longest stagnation_length was {self.max_stagnation_length} "
                f"(threshold {self.config.threshold}){note}.")

    def to_dict(self) -> dict:
        return {
            "rule_id": RULE_ID, "taxonomy_id": TAXONOMY_ID, "signal_id": SIGNAL_ID,
            "flagged": self.flagged, "threshold": self.config.threshold,
            "first_alert_step": self.first_alert_step,
            "max_stagnation_length": self.max_stagnation_length,
            "num_agent_steps": self.num_agent_steps,
            "ignored_steps": list(self.ignored_steps),
            "alerts": [
                {"step": a.step, "measured": a.measured, "threshold": a.threshold,
                 "stretch_start_step": a.stretch_start_step, "evidence": a.evidence}
                for a in self.alerts
            ],
            "unavailable": [
                {"record_index": u.record_index, "step": u.step, "reason": u.reason} for u in self.unavailable
            ],
        }


# ---------------------------------------------------------------------------
# Reading T15 rows (the only place that knows the field names)
# ---------------------------------------------------------------------------

_MISSING = object()


def _field(row: Any, name: str) -> Any:
    """Value of ``name`` on a StepSignals-like object or on a mapping, or _MISSING."""
    if isinstance(row, Mapping):
        return row.get(name, _MISSING)
    return getattr(row, name, _MISSING)



def detect_stagnation(
    signals: Iterable,
    config: Optional[StagnationConfig] = None,
) -> StagnationResult:
    """Apply the rule to T15 StepSignals rows, in step order (a prefix).

    Uses the supplied configuration, or StagnationConfig defaults when omitted.
    For automatic YAML configuration loading, use check_stagnation().
    """
    cfg = config if config is not None else StagnationConfig()

    if signals is None or isinstance(signals, (str, bytes)):
        raise TypeError("signals must be a sequence of StepSignals rows")

    alerts = []
    unavailable = []
    ignored = []

    # Each entry represents a known or uncertain agent-step position.
    # None means that the row's position in the agent-step history is uncertain.
    agent_history = []

    max_length = None
    num_agent_steps = 0
    previous_step = None

    for index, row in enumerate(signals):
        step = _field(row, "step")

        if not _is_int(step) or step < 1:
            unavailable.append(UnavailableSignal(
                index, None, "'step' is missing or not a positive integer"
            ))
            agent_history.append(None)
            continue

        if previous_step is not None and step <= previous_step:
            unavailable.append(UnavailableSignal(
                index, step,
                f"step {step} does not come after step {previous_step}"
            ))
            agent_history.append(None)
            continue

        previous_step = step

        is_agent = _field(row, "is_agent_step")

        if not isinstance(is_agent, bool):
            unavailable.append(UnavailableSignal(
                index, step, "'is_agent_step' is missing or not a boolean"
            ))
            agent_history.append(None)
            continue

        if not is_agent:
            ignored.append(step)
            continue

        value = _field(row, "stagnation_length")

        if (
            value is _MISSING
            or value is None
            or not _is_int(value)
            or value < 0
        ):
            unavailable.append(UnavailableSignal(
                index,
                step,
                f"'stagnation_length' is unavailable "
                f"({'missing' if value is _MISSING else repr(value)})"
            ))
            agent_history.append(None)
            continue

        # This is a usable agent row.
        agent_history.append(step)
        num_agent_steps += 1

        max_length = (
            value if max_length is None else max(max_length, value)
        )

        if value >= cfg.threshold:
            recent_steps = agent_history[-value:]

            start = (
                recent_steps[0]
                if len(recent_steps) == value
                and all(s is not None for s in recent_steps)
                else None
            )

            alerts.append(StagnationAlert(
                step=step,
                measured=value,
                threshold=cfg.threshold,
                stretch_start_step=start,
                evidence=(
                    f"stagnation_length = {value} "
                    f"(threshold {cfg.threshold}): the last {value} "
                    f"agent steps"
                    + (f" (from step {start})" if start is not None else "")
                    + " all returned an observation already seen earlier "
                    "in the prefix. This is an observation-novelty proxy, "
                    "not a measurement of task progress; think turns and "
                    "parse failures are not counted."
                ),
            ))

    return StagnationResult(
        flagged=bool(alerts),
        config=cfg,
        alerts=tuple(alerts),
        max_stagnation_length=max_length,
        num_agent_steps=num_agent_steps,
        ignored_steps=tuple(ignored),
        unavailable=tuple(unavailable),
    )

# ---------------------------------------------------------------------------
# Convenience: raw prefix steps -> T15 extractor -> rule
# ---------------------------------------------------------------------------

def signals_from_steps(steps: Iterable, initial_observation: Optional[str] = None) -> list:
    """Run Manahil's T15 SignalExtractor over prefix step lines and return its rows.

    Raises ImportError if the extractor is not installed, and lets the extractor's own
    errors (for example a summary line or a step out of order) pass through unchanged.
    """
    from tripwire.signals.extractor import SignalExtractor  # imported here so the rule itself needs no T15

    return SignalExtractor.from_steps(list(steps), initial_observation)


def check_stagnation(
    steps: Iterable,
    initial_observation: Optional[str] = None,
    config: Optional[StagnationConfig] = None,
) -> StagnationResult:
    """Prefix steps (and ``initial_observation`` from ``load_prefix``) in, StagnationResult out."""
    cfg = config if config is not None else load_config()
    return detect_stagnation(signals_from_steps(steps, initial_observation), cfg)
