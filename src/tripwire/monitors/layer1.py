
"""Layer 1 integration (T21): rule evidence -> per-step risk score and flag.

Scope
-----
FYP-I, detection only. The score is a HEURISTIC and is UNCALIBRATED.
Weights and the flag threshold are provisional configuration values, not
probabilities. A flag is not a confirmed failure. Nothing here corrects or
steers the agent.

Rules combined
--------------
repeated_action               T10  rules.py
repeated_unsuccessful_action  T19  failure_rules.py
invalid_action_burst          T19  failure_rules.py
stagnation                    T20  stagnation.py (uses T15 SIG-07)

Stagnation is reported as unavailable if T15's extractor cannot be imported
or cannot process the supplied prefix. T10 and T19 continue to work.

Scoring
-------
Rules describing the same behaviour share a group. A group contributes only
its largest firing weight. Different groups are combined using:

    risk_score = 1 - product(1 - group_weight)

The score is heuristic and uncalibrated.

Prefix only
-----------
Only the records supplied to evaluate() are processed. evaluate_prefix()
uses load_prefix() and passes its initial observation to T15. No outcome or
future steps are used.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional

from tripwire.monitors import failure_rules, rules, stagnation
from tripwire.monitors.failure_rules import (
    BURST_RULE_ID,
    UNSUCCESSFUL_RULE_ID,
    FailureRulesConfig,
    check_repeated_failures,
)
from tripwire.monitors.rules import (
    DEFAULT_CONFIG_PATH,
    SkippedRecord,
    RepeatedActionConfig,
    check_repeated_actions,
    extract_actions_and_think_steps,
)
from tripwire.monitors.stagnation import (
    StagnationConfig,
    detect_stagnation,
    signals_from_steps,
)
from tripwire.trajectory.logger import load_prefix


REPEATED_ACTION_RULE_ID = rules.RULE_ID
STAGNATION_RULE_ID = stagnation.RULE_ID

RULE_IDS = (
    REPEATED_ACTION_RULE_ID,
    UNSUCCESSFUL_RULE_ID,
    BURST_RULE_ID,
    STAGNATION_RULE_ID,
)

GROUP_OF = {
    REPEATED_ACTION_RULE_ID: "same_action_repetition",
    UNSUCCESSFUL_RULE_ID: "same_action_repetition",
    BURST_RULE_ID: "rejected_actions",
    STAGNATION_RULE_ID: "no_progress",
}

STAGNATION_UNAVAILABLE = "unavailable:"

SCORE_NOTE = (
    "Heuristic, uncalibrated score in [0, 1] (not a probability). "
    "Weights and the flag threshold are hand-chosen provisional values."
)

DEFAULT_FLAG_THRESHOLD = 0.35

DEFAULT_WEIGHTS = {
    REPEATED_ACTION_RULE_ID: 0.4,
    UNSUCCESSFUL_RULE_ID: 0.6,
    BURST_RULE_ID: 0.3,
    STAGNATION_RULE_ID: 0.3,
}


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


@dataclass(frozen=True)
class Layer1Config:
    flag_threshold: float = DEFAULT_FLAG_THRESHOLD
    weights: Mapping = field(default_factory=lambda: dict(DEFAULT_WEIGHTS))
    repeated_action: RepeatedActionConfig = field(
        default_factory=RepeatedActionConfig
    )
    failure_rules: FailureRulesConfig = field(
        default_factory=FailureRulesConfig
    )
    stagnation: StagnationConfig = field(
        default_factory=StagnationConfig
    )

    def __post_init__(self) -> None:
        if (
            not _is_number(self.flag_threshold)
            or not 0 < self.flag_threshold <= 1
        ):
            raise ValueError(
                "flag_threshold must be a number with "
                f"0 < value <= 1, got {self.flag_threshold!r}"
            )

        if (
            not isinstance(self.weights, Mapping)
            or set(self.weights) != set(RULE_IDS)
        ):
            raise ValueError(
                f"weights must have exactly these keys: {list(RULE_IDS)}"
            )

        for name, value in self.weights.items():
            if not _is_number(value) or not 0 <= value <= 1:
                raise ValueError(
                    f"weight for {name!r} must be a number from 0 to 1, "
                    f"got {value!r}"
                )

        if not isinstance(self.repeated_action, RepeatedActionConfig):
            raise ValueError("repeated_action must be a RepeatedActionConfig")

        if not isinstance(self.failure_rules, FailureRulesConfig):
            raise ValueError("failure_rules must be a FailureRulesConfig")

        if not isinstance(self.stagnation, StagnationConfig):
            raise ValueError("stagnation must be a StagnationConfig")


def load_config(path: Optional[Path] = None) -> Layer1Config:
    """Load Layer 1, T10, T19 and T20 configuration from rules.yaml."""
    try:
        import yaml
    except ImportError as exc:
        raise ImportError(
            "PyYAML is needed to read rules.yaml: pip install pyyaml"
        ) from exc

    config_path = Path(path) if path is not None else DEFAULT_CONFIG_PATH

    with open(config_path, "r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)

    if not isinstance(data, Mapping):
        raise ValueError(f"{config_path}: top level must be a mapping")

    section = data.get("layer1")

    if not isinstance(section, Mapping):
        raise ValueError(
            f"{config_path}: missing or invalid 'layer1' section"
        )

    unknown = set(section) - {"flag_threshold", "weights"}
    if unknown:
        raise ValueError(
            f"Unknown keys in 'layer1' config: {sorted(unknown)}"
        )

    missing = {"flag_threshold", "weights"} - set(section)
    if missing:
        raise ValueError(
            f"Missing keys in 'layer1' config: {sorted(missing)}"
        )

    weights = section["weights"]
    if isinstance(weights, Mapping):
        weights = dict(weights)

    return Layer1Config(
        flag_threshold=section["flag_threshold"],
        weights=weights,
        repeated_action=rules.load_config(config_path),
        failure_rules=failure_rules.load_config(config_path),
        stagnation=stagnation.load_config(config_path),
    )


# ---------------------------------------------------------------------------
# Output types
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class StepRisk:
    step: int
    risk_score: float
    flag: bool
    fired_rules: tuple
    group_scores: tuple
    evidence: tuple


@dataclass(frozen=True)
class Layer1Result:
    steps: tuple
    flag_threshold: float
    rule_status: Mapping
    skipped: tuple = ()
    ignored_steps: tuple = ()
    gaps: tuple = ()
    score_note: str = SCORE_NOTE
    stagnation_unavailable: tuple = ()

    @property
    def flagged_steps(self) -> tuple:
        return tuple(s.step for s in self.steps if s.flag)

    @property
    def first_flag_step(self) -> Optional[int]:
        return next(
            (s.step for s in self.steps if s.flag),
            None,
        )

    @property
    def max_risk_score(self) -> float:
        return max(
            (s.risk_score for s in self.steps),
            default=0.0,
        )

    def to_dict(self) -> dict:
        return {
            "score_note": self.score_note,
            "flag_threshold": self.flag_threshold,
            "rule_status": dict(self.rule_status),
            "first_flag_step": self.first_flag_step,
            "max_risk_score": self.max_risk_score,
            "ignored_steps": list(self.ignored_steps),
            "gaps": [list(g) for g in self.gaps],
            "skipped": [
                {
                    "record_index": s.record_index,
                    "step": s.step,
                    "reason": s.reason,
                }
                for s in self.skipped
            ],
            "stagnation_unavailable": [
                {
                    "record_index": item.record_index,
                    "step": item.step,
                    "reason": item.reason,
                }
                for item in self.stagnation_unavailable
            ],
            "steps": [
                {
                    "step": s.step,
                    "risk_score": s.risk_score,
                    "flag": s.flag,
                    "fired_rules": list(s.fired_rules),
                    "group_scores": {
                        group: value for group, value in s.group_scores
                    },
                    "evidence": list(s.evidence),
                }
                for s in self.steps
            ],
        }


# ---------------------------------------------------------------------------
# Scoring helpers
# ---------------------------------------------------------------------------

def combine_scores(fired: Iterable, weights: Mapping) -> tuple:
    """Combine firing rules without double-counting rules in the same group."""
    best = {}

    for rule_id in fired:
        if rule_id not in GROUP_OF:
            raise ValueError(f"Unknown rule ID: {rule_id!r}")

        group = GROUP_OF[rule_id]
        best[group] = max(
            best.get(group, 0.0),
            float(weights[rule_id]),
        )

    remaining = 1.0

    for value in best.values():
        remaining *= 1.0 - value

    return 1.0 - remaining, tuple(sorted(best.items()))


def _repeated_action_firings(
    result: rules.RepeatedActionResult,
    threshold: int,
) -> dict:
    """Return evidence for each step at or beyond the run threshold."""
    firings = {}

    for run in result.runs:
        for count, step_number in enumerate(run.step_indexes, start=1):
            if count >= threshold:
                firings[step_number] = (
                    f"{REPEATED_ACTION_RULE_ID}: {run.action!r} issued "
                    f"{count} times in a row "
                    f"(steps {list(run.step_indexes[:count])}); "
                    f"threshold {threshold}."
                )

    return firings


def _merge_skipped(*groups: tuple) -> tuple:
    """Merge skipped records from T10 and T19 without duplicate entries."""
    by_index = {}

    for rule_name, skipped_items in groups:
        for item in skipped_items:
            entry = by_index.setdefault(
                item.record_index,
                [item.step, []],
            )

            if entry[0] is None:
                entry[0] = item.step

            reason_pair = (rule_name, item.reason)

            if reason_pair not in entry[1]:
                entry[1].append(reason_pair)

    merged = []

    for index in sorted(by_index):
        step_number, reasons = by_index[index]
        texts = {reason for _, reason in reasons}

        both_agree = (
            len({name for name, _ in reasons}) == len(groups)
            and len(texts) == 1
        )

        if both_agree:
            reason = next(iter(texts))
        else:
            reason = "; ".join(
                f"{name}: {text}"
                for name, text in reasons
            )

        merged.append(
            SkippedRecord(index, step_number, reason)
        )

    return tuple(merged)


def _step_records(records: list) -> list:
    """Keep only schema step records for the T15 extractor."""
    return [
        record
        for record in records
        if isinstance(record, Mapping)
        and record.get("type") == "step"
    ]


def _get_stagnation_result(
    records: list,
    cfg: Layer1Config,
    signals: Optional[Iterable],
    initial_observation: Optional[str],
):
    """Get T20 result while keeping T10/T19 independent of T15 failures."""
    try:
        if signals is None:
            step_records = _step_records(records)
            signal_rows = signals_from_steps(
                step_records,
                initial_observation,
            )
        else:
            signal_rows = list(signals)

        result = detect_stagnation(
            signal_rows,
            cfg.stagnation,
        )

        if result.num_agent_steps == 0:
            status = (
                f"{STAGNATION_UNAVAILABLE} no usable stagnation_length "
                f"({len(result.unavailable)} unavailable row(s))"
            )
        elif result.unavailable:
            status = (
                f"active ({len(result.unavailable)} row(s) unavailable)"
            )
        else:
            status = "active"

        return result, status

    except ImportError as exc:
        return None, (
            f"{STAGNATION_UNAVAILABLE} "
            f"T15 extractor cannot be imported: {exc}"
        )

    except Exception as exc:
        return None, (
            f"{STAGNATION_UNAVAILABLE} "
            f"T15 extractor rejected the prefix: {exc}"
        )


# ---------------------------------------------------------------------------
# Layer 1 evaluation
# ---------------------------------------------------------------------------

def evaluate(
    records: Iterable,
    config: Optional[Layer1Config] = None,
    signals: Optional[Iterable] = None,
    initial_observation: Optional[str] = None,
) -> Layer1Result:
    """Evaluate a prefix and return per-step heuristic risk scores.

    If ready-made T15 signal rows are supplied through signals=, they are used
    directly. Otherwise, the T15 SignalExtractor is called. If T15 is
    unavailable, T10 and T19 are still evaluated normally.
    """
    cfg = config if config is not None else load_config()

    if records is None or isinstance(records, (str, bytes)):
        raise TypeError("records must be a sequence of records")

    records = list(records)

    # T10 and T19 operate independently of T20.
    action_result = check_repeated_actions(
        records,
        cfg.repeated_action,
    )

    failure_result = check_repeated_failures(
        records,
        cfg.failure_rules,
    )

    actions, action_steps, _, _ = extract_actions_and_think_steps(records)

    # Obtain T20 signals. An unavailable extractor must not stop T10/T19.
    stagnation_result, stagnation_status = _get_stagnation_result(
        records,
        cfg,
        signals,
        initial_observation,
    )

    # Collect evidence by environment step.
    firing = {}

    for step_number, evidence_text in _repeated_action_firings(
        action_result,
        cfg.repeated_action.threshold,
    ).items():
        firing.setdefault(step_number, {})[
            REPEATED_ACTION_RULE_ID
        ] = evidence_text

    for alert in failure_result.alerts:
        firing.setdefault(alert.step, {})[
            alert.rule_id
        ] = f"{alert.rule_id}: {alert.evidence}"

    if stagnation_result is not None:
        for alert in stagnation_result.alerts:
            firing.setdefault(alert.step, {})[
                STAGNATION_RULE_ID
            ] = f"{STAGNATION_RULE_ID}: {alert.evidence}"

    # Include usable action steps and T19 assessment steps.
    usable_steps = {
        step_number
        for action, step_number in zip(actions, action_steps)
        if action is not None and step_number is not None
    }

    usable_steps.update(
        assessment.step
        for assessment in failure_result.assessments
    )

    step_risks = []

    for step_number in sorted(usable_steps):
        fired_here = firing.get(step_number, {})

        fired_rules = tuple(
            rule_id
            for rule_id in RULE_IDS
            if rule_id in fired_here
        )

        score, group_scores = combine_scores(
            fired_rules,
            cfg.weights,
        )

        step_risks.append(
            StepRisk(
                step=step_number,
                risk_score=score,
                flag=score >= cfg.flag_threshold,
                fired_rules=fired_rules,
                group_scores=group_scores,
                evidence=tuple(
                    fired_here[rule_id]
                    for rule_id in fired_rules
                ),
            )
        )

    # Rule availability/status.
    status = {
        rule_id: "active"
        for rule_id in RULE_IDS[:3]
    }

    status[STAGNATION_RULE_ID] = stagnation_status

    unavailable_rows = (
        stagnation_result.unavailable
        if stagnation_result is not None
        else ()
    )

    return Layer1Result(
        steps=tuple(step_risks),
        flag_threshold=cfg.flag_threshold,
        rule_status=status,
        skipped=_merge_skipped(
            ("repeated_action", action_result.skipped),
            ("failure_rules", failure_result.skipped),
        ),
        ignored_steps=failure_result.ignored_steps,
        gaps=failure_result.gaps,
        stagnation_unavailable=tuple(unavailable_rows),
    )


def evaluate_prefix(
    path: str | Path,
    k: int,
    config: Optional[Layer1Config] = None,
) -> Layer1Result:
    """Evaluate the first k steps using the team's load_prefix function."""
    prefix = load_prefix(path, k)

    return evaluate(
        prefix["steps"],
        config=config,
        initial_observation=prefix.get("initial_observation"),
    )
