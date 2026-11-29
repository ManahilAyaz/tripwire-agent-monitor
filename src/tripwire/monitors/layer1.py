"""Layer 1 integration (T21): rule evidence -> per-step risk score and flag.

Scope
-----
FYP-I, detection only. The score is a HEURISTIC and is UNCALIBRATED: weights and
the flag threshold are hand-chosen (configs/rules.yaml, section ``layer1``) and
are not fitted to data. It is not a probability and a flag is not a confirmed
failure. Nothing here corrects or steers the agent.

Rules combined
--------------
repeated_action               T10  rules.py          TX-01 / SIG-01
repeated_unsuccessful_action  T19  failure_rules.py  TX-03 / SIG-05
invalid_action_burst          T19  failure_rules.py  TX-04 / SIG-04
stagnation                    T20  NOT AVAILABLE: it needs Manahil's T15 signal
                              extractor. It is reported as "pending" in
                              ``rule_status`` and contributes nothing.

How a step score is made
------------------------
1. A rule "fires" at step t if its condition holds using steps <= t only
   (T10: step t belongs to a run that has reached the threshold; T19: see
   failure_rules.py).
2. Rules that describe the same behaviour share a group, and a group counts once
   with the LARGEST weight among its firing rules (no double counting):
       same_action_repetition : repeated_action, repeated_unsuccessful_action
       rejected_actions       : invalid_action_burst
   The two groups still overlap a little (repeating an invalid action fires both),
   which is why the weights are modest.
3. risk_score = 1 - product over firing groups of (1 - group_weight). It is 0
   when nothing fires and stays below 1.
4. flag = risk_score >= flag_threshold.
Each StepRisk lists the firing rules and a sentence of evidence for each.

Prefix only
-----------
``evaluate`` looks only at the records it is given, left to right, and never at
``outcome``. Use ``evaluate_prefix(path, k)`` (it calls the team's
``load_prefix``) or pass ``load_prefix(path, k)["steps"]``. The StepRisk for step t is the same
with or without later steps (tests check this for every k).

Missing or unusable records
---------------------------
Records that no rule can use (not a mapping, wrong type, bad step, parse_ok not
true, blank action, ...) get no StepRisk and are listed in ``skipped`` with the
reasons. Think turns (``is_think``) are ignored and listed in ``ignored_steps``.
Missing step numbers are listed in ``gaps``.

Example
-------
    from tripwire.monitors.layer1 import evaluate_prefix
    result = evaluate_prefix("data/raw/pilot/ep_0015.jsonl", k=20)
    for s in result.steps:
        if s.flag:
            print(s.step, round(s.risk_score, 2), s.fired_rules)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional

from tripwire.monitors import failure_rules, rules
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
from tripwire.trajectory.logger import load_prefix

REPEATED_ACTION_RULE_ID = rules.RULE_ID
RULE_IDS = (REPEATED_ACTION_RULE_ID, UNSUCCESSFUL_RULE_ID, BURST_RULE_ID)

# Rules that describe the same behaviour share a group; a group counts once.
GROUP_OF = {
    REPEATED_ACTION_RULE_ID: "same_action_repetition",
    UNSUCCESSFUL_RULE_ID: "same_action_repetition",
    BURST_RULE_ID: "rejected_actions",
}

STAGNATION_STATUS = "pending: needs Manahil's T15 signal extractor (T20 is not implemented)"
SCORE_NOTE = (
    "Heuristic, uncalibrated score in [0, 1] (not a probability). Weights and the flag "
    "threshold are hand-chosen provisional values."
)

# Provisional, uncalibrated. Must equal configs/rules.yaml; a test checks it.
DEFAULT_FLAG_THRESHOLD = 0.35
DEFAULT_WEIGHTS = {
    REPEATED_ACTION_RULE_ID: 0.4,
    UNSUCCESSFUL_RULE_ID: 0.6,
    BURST_RULE_ID: 0.3,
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
    repeated_action: RepeatedActionConfig = field(default_factory=RepeatedActionConfig)
    failure_rules: FailureRulesConfig = field(default_factory=FailureRulesConfig)

    def __post_init__(self) -> None:
        if not _is_number(self.flag_threshold) or not 0 < self.flag_threshold <= 1:
            raise ValueError(f"flag_threshold must be a number with 0 < value <= 1, got {self.flag_threshold!r}")
        if not isinstance(self.weights, Mapping) or set(self.weights) != set(RULE_IDS):
            raise ValueError(f"weights must have exactly these keys: {list(RULE_IDS)}")
        for name, value in self.weights.items():
            if not _is_number(value) or not 0 <= value <= 1:
                raise ValueError(f"weight for {name!r} must be a number from 0 to 1, got {value!r}")


def load_config(path: Optional[Path] = None) -> Layer1Config:
    """Read the whole Layer 1 configuration from configs/rules.yaml (strict).

    Combines the ``layer1`` section (flag_threshold, weights) with the T10 and T19
    sections, read by their own loaders.
    """
    try:
        import yaml
    except ImportError as exc:  # pragma: no cover - depends on the machine
        raise ImportError("PyYAML is needed to read rules.yaml: pip install pyyaml") from exc

    config_path = Path(path) if path is not None else DEFAULT_CONFIG_PATH
    with open(config_path, "r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if not isinstance(data, Mapping):
        raise ValueError(f"{config_path}: top level must be a mapping")
    section = data.get("layer1")
    if not isinstance(section, Mapping):
        raise ValueError(f"{config_path}: missing or invalid 'layer1' section")
    unknown = set(section) - {"flag_threshold", "weights"}
    if unknown:
        raise ValueError(f"Unknown keys in 'layer1' config: {sorted(unknown)}")
    missing = {"flag_threshold", "weights"} - set(section)
    if missing:
        raise ValueError(f"Missing keys in 'layer1' config: {sorted(missing)}")
    return Layer1Config(
        flag_threshold=section["flag_threshold"],
        weights=dict(section["weights"]) if isinstance(section["weights"], Mapping) else section["weights"],
        repeated_action=rules.load_config(config_path),
        failure_rules=failure_rules.load_config(config_path),
    )


# ---------------------------------------------------------------------------
# Output types
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class StepRisk:
    step: int
    risk_score: float  # heuristic, uncalibrated, 0 to 1
    flag: bool  # risk_score >= flag_threshold
    fired_rules: tuple  # rule ids that fired at this step
    group_scores: tuple  # ((group, score), ...) for firing groups
    evidence: tuple  # one sentence per firing rule


@dataclass(frozen=True)
class Layer1Result:
    steps: tuple  # StepRisk for every usable environment action, in order
    flag_threshold: float
    rule_status: Mapping
    skipped: tuple = ()
    ignored_steps: tuple = ()  # think turns
    gaps: tuple = ()  # (previous_step, next_step) with missing numbers between
    score_note: str = SCORE_NOTE

    @property
    def flagged_steps(self) -> tuple:
        return tuple(s.step for s in self.steps if s.flag)

    @property
    def first_flag_step(self) -> Optional[int]:
        return next((s.step for s in self.steps if s.flag), None)

    @property
    def max_risk_score(self) -> float:
        return max((s.risk_score for s in self.steps), default=0.0)

    def to_dict(self) -> dict:
        return {
            "score_note": self.score_note,
            "flag_threshold": self.flag_threshold,
            "rule_status": dict(self.rule_status),
            "first_flag_step": self.first_flag_step,
            "max_risk_score": self.max_risk_score,
            "ignored_steps": list(self.ignored_steps),
            "gaps": [list(g) for g in self.gaps],
            "skipped": [{"record_index": s.record_index, "step": s.step, "reason": s.reason} for s in self.skipped],
            "steps": [
                {"step": s.step, "risk_score": s.risk_score, "flag": s.flag, "fired_rules": list(s.fired_rules),
                 "group_scores": {g: v for g, v in s.group_scores}, "evidence": list(s.evidence)}
                for s in self.steps
            ],
        }


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------

def combine_scores(fired: Iterable, weights: Mapping) -> tuple:
    """Return (risk_score, group_scores) for the rule ids that fired at one step.

    Each group counts once with its largest weight; groups are combined with
    1 - product(1 - weight) so the result stays between 0 and 1.
    """
    best: dict = {}
    for rule_id in fired:
        group = GROUP_OF[rule_id]
        best[group] = max(best.get(group, 0.0), float(weights[rule_id]))
    remaining = 1.0
    for value in best.values():
        remaining *= 1.0 - value
    return 1.0 - remaining, tuple(sorted(best.items()))


def _repeated_action_firings(result: rules.RepeatedActionResult, threshold: int) -> dict:
    """step -> evidence for every step that sits at or after the threshold inside a run."""
    firings: dict = {}
    for run in result.runs:
        for count, step in enumerate(run.step_indexes, start=1):
            if count >= threshold:
                firings[step] = (
                    f"{REPEATED_ACTION_RULE_ID}: {run.action!r} issued {count} times in a row "
                    f"(steps {list(run.step_indexes[:count])}); threshold {threshold}."
                )
    return firings


def _merge_skipped(*groups: tuple) -> tuple:
    """Combine skipped lists from different rules, one entry per record."""
    by_index: dict = {}
    for rule_name, skipped in groups:
        for item in skipped:
            entry = by_index.setdefault(item.record_index, [item.step, []])
            if entry[0] is None:
                entry[0] = item.step
            if (rule_name, item.reason) not in entry[1]:
                entry[1].append((rule_name, item.reason))
    merged = []
    for index in sorted(by_index):
        step, reasons = by_index[index]
        texts = {text for _, text in reasons}
        both_agree = len({name for name, _ in reasons}) == len(groups) and len(texts) == 1
        reason = next(iter(texts)) if both_agree else "; ".join(f"{name}: {text}" for name, text in reasons)
        merged.append(SkippedRecord(index, step, reason))
    return tuple(merged)


def evaluate(records: Iterable, config: Optional[Layer1Config] = None) -> Layer1Result:
    """Score a prefix of schema v1.5 records (steps 1..k, no summary needed)."""
    cfg = config or load_config()
    if records is None or isinstance(records, (str, bytes)):
        raise TypeError("records must be a sequence of records")
    records = list(records)

    action_result = check_repeated_actions(records, cfg.repeated_action)
    failure_result = check_repeated_failures(records, cfg.failure_rules)
    actions, steps, _skipped, _think = extract_actions_and_think_steps(records)

    firing: dict = {}  # step -> {rule_id: evidence}
    for step, text in _repeated_action_firings(action_result, cfg.repeated_action.threshold).items():
        firing.setdefault(step, {})[REPEATED_ACTION_RULE_ID] = text
    for alert in failure_result.alerts:
        firing.setdefault(alert.step, {})[alert.rule_id] = f"{alert.rule_id}: {alert.evidence}"

    usable_steps = sorted(
        {s for a, s in zip(actions, steps) if a is not None and s is not None}
        | {a.step for a in failure_result.assessments}
    )
    step_risks = []
    for step in usable_steps:
        fired_here = firing.get(step, {})
        fired_rules = tuple(r for r in RULE_IDS if r in fired_here)
        score, groups = combine_scores(fired_rules, cfg.weights)
        step_risks.append(StepRisk(
            step=step,
            risk_score=score,
            flag=score >= cfg.flag_threshold,
            fired_rules=fired_rules,
            group_scores=groups,
            evidence=tuple(fired_here[r] for r in fired_rules),
        ))

    status = {r: "active" for r in RULE_IDS}
    status["stagnation"] = STAGNATION_STATUS
    return Layer1Result(
        steps=tuple(step_risks),
        flag_threshold=cfg.flag_threshold,
        rule_status=status,
        skipped=_merge_skipped(("repeated_action", action_result.skipped), ("failure_rules", failure_result.skipped)),
        ignored_steps=failure_result.ignored_steps,
        gaps=failure_result.gaps,
    )


def evaluate_prefix(path: str | Path, k: int, config: Optional[Layer1Config] = None) -> Layer1Result:
    """Score steps 1..k of an episode file. Uses the team's ``load_prefix``, so
    ``outcome`` and later steps are never seen."""
    return evaluate(load_prefix(path, k)["steps"], config)
