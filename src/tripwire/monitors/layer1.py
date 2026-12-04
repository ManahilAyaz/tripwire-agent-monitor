"""Layer 1 integration: T10 repeated actions, T19 failure rules, and T20 stagnation.

Layer 1 is a deterministic, prefix-only monitor. A flag means suspicious
behaviour, not a confirmed episode failure. This module does not steer the
agent and does not inspect episode outcomes or future trajectory steps.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional

import yaml

from tripwire.monitors.rules import (
    RepeatedActionConfig,
    check_repeated_actions,
)
from tripwire.monitors.failure_rules import (
    FailureRulesConfig,
    check_repeated_failures,
)
from tripwire.monitors.stagnation import (
    StagnationConfig,
    detect_stagnation,
    signals_from_steps,
)

RULE_IDS = (
    "repeated_action",
    "repeated_unsuccessful_action",
    "invalid_action_burst",
    "stagnation",
)
STAGNATION_RULE_ID = "stagnation"
STAGNATION_UNAVAILABLE = "unavailable"

DEFAULT_FLAG_THRESHOLD = 0.35
DEFAULT_WEIGHTS = {
    "repeated_action": 0.4,
    "repeated_unsuccessful_action": 0.6,
    "invalid_action_burst": 0.3,
    "stagnation": 0.3,
}
GROUP_OF = {
    "repeated_action": "same_action_repetition",
    "repeated_unsuccessful_action": "same_action_repetition",
    "invalid_action_burst": "rejected_actions",
    "stagnation": "no_progress",
}
DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[3] / "configs" / "rules.yaml"


def _valid_positive_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 1


def _validate_weights(weights: Mapping) -> dict:
    if not isinstance(weights, Mapping):
        raise ValueError("weights must be a mapping")
    if set(weights) != set(RULE_IDS):
        missing = set(RULE_IDS) - set(weights)
        extra = set(weights) - set(RULE_IDS)
        raise ValueError(f"weights must contain exactly {RULE_IDS}; missing={sorted(missing)}, extra={sorted(extra)}")
    cleaned = {}
    for rule_id in RULE_IDS:
        value = weights[rule_id]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= value <= 1:
            raise ValueError(f"weight for {rule_id!r} must be a number between 0 and 1")
        cleaned[rule_id] = float(value)
    return cleaned


@dataclass(frozen=True)
class Layer1Config:
    flag_threshold: float = DEFAULT_FLAG_THRESHOLD
    weights: Mapping[str, float] = field(default_factory=lambda: dict(DEFAULT_WEIGHTS))
    repeated_action: RepeatedActionConfig = field(default_factory=RepeatedActionConfig)
    failure_rules: FailureRulesConfig = field(default_factory=FailureRulesConfig)
    stagnation: StagnationConfig = field(default_factory=StagnationConfig)

    def __post_init__(self) -> None:
        if (
            isinstance(self.flag_threshold, bool)
            or not isinstance(self.flag_threshold, (int, float))
            or not 0 < self.flag_threshold <= 1
        ):
            raise ValueError("flag_threshold must be a number in (0, 1]; 0 would flag every step")
        object.__setattr__(self, "flag_threshold", float(self.flag_threshold))
        object.__setattr__(self, "weights", _validate_weights(self.weights))
        if not isinstance(self.repeated_action, RepeatedActionConfig):
            raise ValueError("repeated_action must be a RepeatedActionConfig")
        if not isinstance(self.failure_rules, FailureRulesConfig):
            raise ValueError("failure_rules must be a FailureRulesConfig")
        if not isinstance(self.stagnation, StagnationConfig):
            raise ValueError("stagnation must be a StagnationConfig")


def load_config(path: Optional[Path] = None) -> Layer1Config:
    """Load all Layer 1 settings from configs/rules.yaml."""
    config_path = Path(path) if path is not None else DEFAULT_CONFIG_PATH
    with config_path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if not isinstance(data, Mapping):
        raise ValueError(f"{config_path}: top level must be a mapping")

    section = data.get("layer1")
    if not isinstance(section, Mapping):
        raise ValueError(f"{config_path}: missing or invalid 'layer1' section")
    allowed = {"flag_threshold", "weights"}
    unknown = set(section) - allowed
    missing = allowed - set(section)
    if unknown or missing:
        raise ValueError(f"Invalid layer1 section: missing={sorted(missing)}, unknown={sorted(unknown)}")

    weights = section["weights"]
    if not isinstance(weights, Mapping):
        raise ValueError("'layer1.weights' must be a mapping")
    return Layer1Config(
        flag_threshold=section["flag_threshold"],
        weights=weights,
        repeated_action=RepeatedActionConfig(**{"threshold": _required_section(data, "repeated_action", {"threshold"})["threshold"]}),
        failure_rules=_failure_config_from_data(data, config_path),
        stagnation=StagnationConfig(**{"threshold": _required_section(data, "stagnation", {"threshold"})["threshold"]}),
    )


def _required_section(data: Mapping, name: str, keys: set) -> Mapping:
    value = data.get(name)
    if not isinstance(value, Mapping):
        raise ValueError(f"Missing or invalid '{name}' section")
    missing = keys - set(value)
    unknown = set(value) - keys
    if missing or unknown:
        raise ValueError(f"Invalid '{name}' section: missing={sorted(missing)}, unknown={sorted(unknown)}")
    return value


def _failure_config_from_data(data: Mapping, config_path: Path) -> FailureRulesConfig:
    evidence = _required_section(data, "failure_evidence", {"no_effect_observations"})
    unsuccessful = _required_section(data, "repeated_unsuccessful_action", {"threshold"})
    burst = _required_section(data, "invalid_action_burst", {"threshold", "window"})
    return FailureRulesConfig(
        unsuccessful_threshold=unsuccessful["threshold"],
        burst_threshold=burst["threshold"],
        burst_window=burst["window"],
        no_effect_observations=tuple(evidence["no_effect_observations"] or ()),
    )


def combine_scores(fired_rules: Iterable[str], weights: Mapping[str, float]):
    """Combine rule weights by group, then combine independent groups by noisy-OR.

    Rules in the same group are not double-counted: the group's score is the
    largest weight among its fired rules.
    """
    fired = set(fired_rules)
    unknown = fired - set(RULE_IDS)
    if unknown:
        raise ValueError(f"Unknown rule IDs: {sorted(unknown)}")
    validated = _validate_weights(weights)
    group_scores = {}
    for rule_id in RULE_IDS:
        if rule_id in fired:
            group = GROUP_OF[rule_id]
            group_scores[group] = max(group_scores.get(group, 0.0), validated[rule_id])
    score = 1.0
    for group_score in group_scores.values():
        score *= 1.0 - group_score
    return 1.0 - score, tuple(sorted(group_scores.items()))


@dataclass(frozen=True)
class StepRisk:
    step: int
    risk_score: float
    fired_rules: tuple = ()
    evidence: tuple = ()
    group_scores: tuple = ()
    flag: bool = False
    record_index: Optional[int] = None

    def to_dict(self) -> dict:
        return {
            "step": self.step,
            "risk_score": self.risk_score,
            "fired_rules": list(self.fired_rules),
            "evidence": list(self.evidence),
            "group_scores": [{"group": name, "score": score} for name, score in self.group_scores],
            "flag": self.flag,
            "record_index": self.record_index,
        }


@dataclass(frozen=True)
class Layer1SkippedRecord:
    record_index: int
    step: Optional[int]
    reason: str


@dataclass(frozen=True)
class Layer1Result:
    steps: tuple
    config: Layer1Config
    skipped: tuple = ()
    ignored_steps: tuple = ()
    gaps: tuple = ()
    rule_status: Mapping[str, str] = field(default_factory=dict)
    stagnation_unavailable_rows: tuple = ()
    score_note: str = (
        "Heuristic, uncalibrated score (not a probability of failure): rules in the same group use "
        "the maximum weight; independent groups are combined using noisy-OR."
    )

    @property
    def stagnation_unavailable(self) -> bool:
        """True when the stagnation rule could not run at all (see ``rule_status``)."""
        return str(self.rule_status.get(STAGNATION_RULE_ID, "")).startswith(STAGNATION_UNAVAILABLE)

    @property
    def flagged_risks(self) -> tuple:
        """The StepRisk objects whose flag is True."""
        return tuple(item for item in self.steps if item.flag)

    @property
    def flagged_steps(self) -> tuple:
        """Step numbers (ints) of flagged steps, ascending. Matches ``to_dict()['flagged_steps']``."""
        return tuple(item.step for item in self.flagged_risks)

    @property
    def first_flag_step(self) -> Optional[int]:
        return min(self.flagged_steps, default=None)

    @property
    def max_risk_score(self) -> float:
        return max((item.risk_score for item in self.steps), default=0.0)

    @property
    def summary(self) -> str:
        if self.flagged_steps:
            return (
                f"FLAGGED at {len(self.flagged_steps)} step(s); first flag at step "
                f"{self.first_flag_step}. This is a suspicious pattern, not a confirmed failure."
            )
        return "Not flagged: no step reached the Layer 1 risk threshold."

    def to_dict(self) -> dict:
        return {
            "summary": self.summary,
            "flag_threshold": self.config.flag_threshold,
            "max_risk_score": self.max_risk_score,
            "first_flag_step": self.first_flag_step,
            "steps": [item.to_dict() for item in self.steps],
            "flagged_steps": list(self.flagged_steps),
            "skipped": [
                {"record_index": item.record_index, "step": item.step, "reason": item.reason}
                for item in self.skipped
            ],
            "ignored_steps": list(self.ignored_steps),
            "gaps": [list(pair) for pair in self.gaps],
            "rule_status": dict(self.rule_status),
            "stagnation_unavailable": self.stagnation_unavailable,
            "stagnation_unavailable_rows": [
                {
                    "record_index": item.record_index,
                    "step": item.step,
                    "reason": item.reason,
                }
                for item in self.stagnation_unavailable_rows
            ],
            "score_note": self.score_note,
        }

    def to_json(self, **kwargs) -> str:
        return json.dumps(self.to_dict(), **kwargs)


def _is_step_record(record: Any) -> bool:
    return isinstance(record, Mapping) and record.get("type") == "step"


def _valid_agent_step_records(records: Iterable) -> list:
    """Return usable agent-step records for the per-step Layer 1 output."""
    result = []
    for record in records:
        if not _is_step_record(record):
            continue
        step = record.get("step")
        if not _valid_positive_int(step):
            continue
        if record.get("parse_ok") is not True or record.get("is_think") is True:
            continue
        if "is_think" in record and not isinstance(record["is_think"], bool):
            continue
        action = record.get("action")
        if not isinstance(action, str) or not action.strip():
            continue  # T10/T19 skip blank or missing actions, so they are not scored here either
        result.append(record)
    return result


def _merge_skipped(t10_skipped, t19_skipped) -> tuple:
    """Merge T10/T19 skipped records without duplicating a record index."""
    merged = {}
    for item in t10_skipped:
        merged[item.record_index] = Layer1SkippedRecord(
            item.record_index, item.step, f"repeated_action: {item.reason}"
        )
    for item in t19_skipped:
        # Prefer T19's explanation when both monitors reject the same record.
        merged[item.record_index] = Layer1SkippedRecord(
            item.record_index, item.step, f"failure_rules: {item.reason}"
        )
    return tuple(merged[index] for index in sorted(merged))


def evaluate(
    records: Iterable,
    config: Optional[Layer1Config] = None,
    signals: Optional[Iterable] = None,
    initial_observation: Optional[str] = None,
) -> Layer1Result:
    """Evaluate one trajectory prefix using T10, T19, and T20.

    ``signals`` may contain precomputed T15 signal rows. When supplied, the
    T15 extractor is not imported or called. Otherwise T20 asks the T15
    extractor to derive SIG-07 from the step records and initial observation.
    """
    if records is None or isinstance(records, (str, bytes)):
        raise TypeError("records must be a sequence of trajectory records")
    records = list(records)
    cfg = config if config is not None else Layer1Config()

    t10 = check_repeated_actions(records, config=cfg.repeated_action)
    t19 = check_repeated_failures(records, config=cfg.failure_rules)

    step_records = [record for record in records if _is_step_record(record)]
    status = {
        "repeated_action": "active",
        "repeated_unsuccessful_action": "active",
        "invalid_action_burst": "active",
    }
    stagnation_result = None
    stagnation_error = None

    if signals is None:
        try:
            signal_rows = signals_from_steps(step_records, initial_observation)
        except ImportError as exc:
            signal_rows = None
            stagnation_error = f"T15 extractor cannot be imported: {exc}"
        except Exception as exc:
            signal_rows = None
            stagnation_error = f"T15 extractor rejected the prefix: {type(exc).__name__}: {exc}"
    else:
        signal_rows = list(signals)

    if signal_rows is not None:
        try:
            stagnation_result = detect_stagnation(signal_rows, config=cfg.stagnation)
        except Exception as exc:
            stagnation_error = f"T15 signal rows were rejected: {type(exc).__name__}: {exc}"

    stagnation_unavailable = tuple(
        getattr(stagnation_result, "unavailable", ()) if stagnation_result is not None else ()
    )
    if stagnation_result is None:
        status[STAGNATION_RULE_ID] = f"{STAGNATION_UNAVAILABLE}: {stagnation_error or 'T15 signals unavailable'}"
    elif stagnation_result.num_agent_steps == 0:
        detail = "no usable stagnation_length"
        if stagnation_unavailable:
            detail += f" ({len(stagnation_unavailable)} row(s) unavailable)"
        status[STAGNATION_RULE_ID] = f"{STAGNATION_UNAVAILABLE}: {detail}"
    elif stagnation_unavailable:
        status[STAGNATION_RULE_ID] = f"active ({len(stagnation_unavailable)} row(s) unavailable)"
    else:
        status[STAGNATION_RULE_ID] = "active"

    # Collect per-step evidence from all four rules.
    fired_at = {}
    evidence_at = {}

    def add_alert(step_number: int, rule_id: str, evidence: str) -> None:
        fired_at.setdefault(step_number, set()).add(rule_id)
        evidence_at.setdefault(step_number, {}).setdefault(rule_id, []).append(str(evidence))

    # T10 stores one run per repeated-action sequence. An alert is active from
    # the threshold-reaching occurrence through the end of that run.
    for run in t10.runs:
        indexes = tuple(run.step_indexes)
        threshold_index = max(0, t10.threshold - 1)
        for position in range(threshold_index, len(indexes)):
            step_number = indexes[position]
            count = position + 1
            add_alert(
                step_number,
                "repeated_action",
                f"{run.action!r} issued {count} times in a row (threshold {t10.threshold}).",
            )

    # T19 emits an alert at each step where one of its two rules fires.
    for alert in t19.alerts:
        add_alert(alert.step, alert.rule_id, alert.evidence)

    # T20 emits an alert at every agent row whose stagnation_length reaches K.
    if stagnation_result is not None:
        for alert in stagnation_result.alerts:
            add_alert(alert.step, STAGNATION_RULE_ID, alert.evidence)

    valid_records = _valid_agent_step_records(records)
    record_index_by_step = {}
    for index, record in enumerate(records):
        if _is_step_record(record) and _valid_positive_int(record.get("step")):
            record_index_by_step.setdefault(record["step"], index)

    output_steps = []
    for record in valid_records:
        step_number = record["step"]
        fired = tuple(rule_id for rule_id in RULE_IDS if rule_id in fired_at.get(step_number, set()))
        score, group_scores = combine_scores(fired, cfg.weights)
        output_steps.append(
            StepRisk(
                step=step_number,
                risk_score=score,
                fired_rules=fired,
                evidence=tuple(
                    f"{rule_id}: {message}"
                    for rule_id in RULE_IDS
                    for message in evidence_at.get(step_number, {}).get(rule_id, ())
                ),
                group_scores=group_scores,
                flag=score >= cfg.flag_threshold,
                record_index=record_index_by_step.get(step_number),
            )
        )

    output_steps.sort(key=lambda item: item.step)
    ignored = set(getattr(t10, "ignored_steps", ()))
    ignored.update(getattr(t19, "ignored_steps", ()))
    gaps = tuple(getattr(t19, "gaps", ()))

    return Layer1Result(
        steps=tuple(output_steps),
        config=cfg,
        skipped=_merge_skipped(getattr(t10, "skipped", ()), getattr(t19, "skipped", ())),
        ignored_steps=tuple(sorted(ignored)),
        gaps=gaps,
        rule_status=status,
        stagnation_unavailable_rows=stagnation_unavailable,
    )


def evaluate_prefix(
    path: Path,
    k: int,
    config: Optional[Layer1Config] = None,
) -> Layer1Result:
    """Load and evaluate only steps 1..k using the project's trajectory logger."""
    from tripwire.trajectory.logger import load_prefix

    prefix = load_prefix(path, k)
    if not isinstance(prefix, Mapping):
        raise ValueError("load_prefix must return a mapping")
    steps = prefix.get("steps")
    if steps is None:
        raise ValueError("load_prefix result does not contain 'steps'")
    return evaluate(
        steps,
        config=config,
        initial_observation=prefix.get("initial_observation"),
    )
