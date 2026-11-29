"""Layer 1 rules: repeated unsuccessful actions and invalid-action bursts (T19).

Scope
-----
FYP-I, detection only. Both rules flag a *suspicious pattern*, never a confirmed
episode failure. Thresholds are PROVISIONAL (chosen by reasoning, not calibrated)
and live in configs/rules.yaml. This module derives its own step assessments
directly from schema v1.5 trajectory records. It does not currently consume
features produced by the GRAPHECTORY SignalExtractor. SIG-04 and SIG-05 are
conceptual cross-references to related signal definitions, not evidence that
this module reads those extracted features. Nothing here corrects or steers
the agent.

How this differs from T10 (rules.py)
------------------------------------
T10   : the same action several times IN A ROW, whatever the environment replied.
T19-A : the same action tried again and again WITHOUT VISIBLE EFFECT, not
        necessarily in a row. A repeated action that works is never counted here.
T19-B : several environment-REJECTED actions close together (not necessarily
        the same action).
A repeated action is not automatically invalid, and a failed action is not
automatically a repeated one.

What counts as an unsuccessful or rejected step (schema v1.5 fields)
--------------------------------------------------------------------
A step is examined only if it is a normal agent step: ``type == "step"``,
``is_think`` is not true, ``parse_ok`` is true, a valid 1-indexed ``step``,
a non-blank ``action`` and a string ``observation``. Everything else is listed in
``result.skipped`` (think turns are ignored silently, see ``ignored_steps``).

Each examined step gets one status:

``effective``   the observation is not a no-effect reply.
``no_effect``   the observation is a no-effect reply (default list: exactly
                "Nothing happens.") but we cannot show the action was invalid:
                either the sent action was in ``admissible_actions``, or that
                list is missing/empty, or the log is inconsistent.
``rejected``    the observation is a no-effect reply AND the sent ``action`` is
                NOT in the ``admissible_actions`` offered at that step AND
                ``mapping`` is "none" (or absent): the logger found no admissible
                command close to what the model wrote, so the text was sent
                unchanged and the environment ignored it.

A bare "Nothing happens." therefore never proves an invalid action. Invalid
needs the admissibility evidence as well. ``raw_action``/``mapping`` values of
"fuzzy" or "alias" mean the logger rewrote the model text into an admissible
command; those steps are effective and are not counted by these rules.
``retry_count`` (API retries) and ``thought`` are never read.

Rule T19-A  repeated_unsuccessful_action  (TX-03, SIG-05)
    For each normalized action, count its no_effect + rejected steps over the
    prefix (they need not be neighbours). Fires at every such step where the count
    is >= ``threshold`` (total attempts, the first included). Provisional 3.
    It does NOT check what changed between attempts, so it is only a candidate
    indicator; the alert lists how many other actions happened in between.

Rule T19-B  invalid_action_burst  (TX-04, SIG-04)
    Fires at a rejected step when at least ``threshold`` of the last ``window``
    environment actions (this step included) were rejected. Provisional 3 of 5.

Prefix only
-----------
The rules look only at the records given, left to right, and never at ``outcome``
or later steps. Get the records from ``load_prefix(path, k)["steps"]``. The alerts
for steps 1..k are identical whether or not later steps exist (a test checks
this).

Example
-------
    from tripwire.monitors.failure_rules import check_repeated_failures
    result = check_repeated_failures(prefix["steps"])
    for alert in result.alerts:
        print(alert.step, alert.rule_id, alert.evidence)
"""

from __future__ import annotations

import dataclasses
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional

from tripwire.monitors.rules import (
    DEFAULT_CONFIG_PATH,
    STEP_TYPE,
    SUMMARY_TYPE,
    SkippedRecord,
    normalize_action,
)

UNSUCCESSFUL_RULE_ID = "repeated_unsuccessful_action"
UNSUCCESSFUL_TAXONOMY_ID = "TX-03"
UNSUCCESSFUL_SIGNAL_ID = "SIG-05"
BURST_RULE_ID = "invalid_action_burst"
BURST_TAXONOMY_ID = "TX-04"
BURST_SIGNAL_ID = "SIG-04"

EFFECTIVE, NO_EFFECT, REJECTED = "effective", "no_effect", "rejected"

# Provisional defaults (not calibrated). Must equal configs/rules.yaml; a test checks it.
DEFAULT_UNSUCCESSFUL_THRESHOLD = 3
DEFAULT_BURST_THRESHOLD = 3
DEFAULT_BURST_WINDOW = 5
DEFAULT_NO_EFFECT_OBSERVATIONS = ("nothing happens.",)
MIN_THRESHOLD = 2


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


@dataclass(frozen=True)
class FailureRulesConfig:
    unsuccessful_threshold: int = DEFAULT_UNSUCCESSFUL_THRESHOLD
    burst_threshold: int = DEFAULT_BURST_THRESHOLD
    burst_window: int = DEFAULT_BURST_WINDOW
    no_effect_observations: tuple = DEFAULT_NO_EFFECT_OBSERVATIONS  # compared after normalize_action()

    def __post_init__(self) -> None:
        for name in ("unsuccessful_threshold", "burst_threshold"):
            value = getattr(self, name)
            if not _is_int(value) or value < MIN_THRESHOLD:
                raise ValueError(f"{name} must be an integer >= {MIN_THRESHOLD}, got {value!r}")
        if not _is_int(self.burst_window) or self.burst_window < self.burst_threshold:
            raise ValueError(
                f"burst_window must be an integer >= burst_threshold ({self.burst_threshold}), "
                f"got {self.burst_window!r}"
            )
        texts = self.no_effect_observations
        if not isinstance(texts, (tuple, list)) or not texts:
            raise ValueError("no_effect_observations must be a non-empty list of texts")
        normalized = tuple(normalize_action(t) for t in texts)
        if any(t is None for t in normalized):
            raise ValueError("no_effect_observations must contain only non-blank texts")
        object.__setattr__(self, "no_effect_observations", normalized)


def load_config(path: Optional[Path] = None) -> FailureRulesConfig:
    """Read the T19 sections of configs/rules.yaml (strict).

    Needed sections: ``failure_evidence`` (no_effect_observations),
    ``repeated_unsuccessful_action`` (threshold), ``invalid_action_burst``
    (threshold, window). Unknown keys or missing keys raise ValueError.
    Other sections (for example ``repeated_action``) are ignored.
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

    def section(name: str, keys: set) -> Mapping:
        value = data.get(name)
        if not isinstance(value, Mapping):
            raise ValueError(f"{config_path}: missing or invalid '{name}' section")
        unknown = set(value) - keys
        if unknown:
            raise ValueError(f"Unknown keys in '{name}' config: {sorted(unknown)}")
        missing = keys - set(value)
        if missing:
            raise ValueError(f"Missing keys in '{name}' config: {sorted(missing)}")
        return value

    evidence = section("failure_evidence", {"no_effect_observations"})
    unsuccessful = section(UNSUCCESSFUL_RULE_ID, {"threshold"})
    burst = section(BURST_RULE_ID, {"threshold", "window"})
    return FailureRulesConfig(
        unsuccessful_threshold=unsuccessful["threshold"],
        burst_threshold=burst["threshold"],
        burst_window=burst["window"],
        no_effect_observations=tuple(evidence["no_effect_observations"] or ()),
    )


# ---------------------------------------------------------------------------
# Output types
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class StepAssessment:
    """What the log shows about one environment action."""

    step: int
    action: str  # normalized
    status: str  # "effective", "no_effect" or "rejected"
    reasons: tuple  # short facts behind the status


@dataclass(frozen=True)
class FailureAlert:
    """One rule firing at one step (uses only steps up to and including `step`)."""

    rule_id: str
    taxonomy_id: str
    signal_id: str
    step: int
    count: int  # T19-A: attempts so far. T19-B: rejected actions in the window.
    step_indexes: tuple  # the steps counted
    action: Optional[str]  # T19-A: the repeated action. T19-B: None
    evidence: str


@dataclass(frozen=True)
class FailureRulesResult:
    flagged: bool
    config: FailureRulesConfig
    alerts: tuple = ()
    assessments: tuple = ()
    max_unsuccessful_attempts: int = 0  # most no-effect attempts of any one action
    num_env_steps: int = 0
    num_rejected: int = 0
    num_no_effect: int = 0
    skipped: tuple = ()
    ignored_steps: tuple = ()  # think turns
    gaps: tuple = ()  # (previous_step, next_step) pairs with missing numbers between them

    @property
    def first_alert_step(self) -> Optional[int]:
        return min((a.step for a in self.alerts), default=None)

    @property
    def summary(self) -> str:
        if self.flagged:
            return (
                "FLAGGED (suspicious pattern, not a confirmed failure): "
                f"{len(self.alerts)} alert(s), first at step {self.first_alert_step}."
            )
        return (
            f"Not flagged: {self.num_rejected} rejected and {self.num_no_effect} other no-effect "
            f"step(s) among {self.num_env_steps} environment action(s)."
        )

    def to_dict(self) -> dict:
        return {
            "flagged": self.flagged,
            "first_alert_step": self.first_alert_step,
            "unsuccessful_threshold": self.config.unsuccessful_threshold,
            "burst_threshold": self.config.burst_threshold,
            "burst_window": self.config.burst_window,
            "max_unsuccessful_attempts": self.max_unsuccessful_attempts,
            "num_env_steps": self.num_env_steps,
            "num_rejected": self.num_rejected,
            "num_no_effect": self.num_no_effect,
            "ignored_steps": list(self.ignored_steps),
            "gaps": [list(g) for g in self.gaps],
            "alerts": [
                {
                    "rule_id": a.rule_id, "taxonomy_id": a.taxonomy_id, "signal_id": a.signal_id,
                    "step": a.step, "count": a.count, "step_indexes": list(a.step_indexes),
                    "action": a.action, "evidence": a.evidence,
                }
                for a in self.alerts
            ],
            "assessments": [
                {"step": s.step, "action": s.action, "status": s.status, "reasons": list(s.reasons)}
                for s in self.assessments
            ],
            "skipped": [
                {"record_index": s.record_index, "step": s.step, "reason": s.reason} for s in self.skipped
            ],
        }


# ---------------------------------------------------------------------------
# Input adapter: one schema v1.5 step record -> StepAssessment (or a reason)
# ---------------------------------------------------------------------------

def _valid_step(value: Any) -> bool:
    return _is_int(value) and value >= 1


def assess_step(record: Mapping, config: FailureRulesConfig) -> tuple:
    """Return (StepAssessment, "") for a usable step, or (None, reason).

    The only place that reads schema field names for this rule.
    """
    step = record.get("step")
    if not _valid_step(step):
        return None, "'step' is missing or not a positive integer"
    if record.get("parse_ok") is not True:
        return None, "parse_ok is not true (not an agent action)"
    action = normalize_action(record.get("action"))
    if action is None:
        return None, "'action' is missing, not a string or blank"
    observation = record.get("observation")
    if not isinstance(observation, str):
        return None, "'observation' is missing or not a string"

    if normalize_action(observation) not in config.no_effect_observations:
        return StepAssessment(step, action, EFFECTIVE, ("observation is not a no-effect reply",)), ""

    admissible = record.get("admissible_actions")
    known = isinstance(admissible, list) and any(isinstance(a, str) and a.strip() for a in admissible)
    mapping = record.get("mapping")
    reply = f"reply {observation.strip()!r} is a no-effect reply"
    if not known:
        return StepAssessment(step, action, NO_EFFECT,
                              (reply, "admissible_actions missing or empty: validity unknown")), ""
    offered = {normalize_action(a) for a in admissible if isinstance(a, str)}
    if action in offered:
        return StepAssessment(step, action, NO_EFFECT,
                              (reply, "the action was in admissible_actions: valid command, no visible effect")), ""
    if mapping not in (None, "none"):
        return StepAssessment(step, action, NO_EFFECT,
                              (reply, f"action not in admissible_actions but mapping is {mapping!r}: "
                                      "inconsistent log, not counted as invalid")), ""
    return StepAssessment(step, action, REJECTED,
                          (reply, f"action not in the {len(offered)} admissible_actions offered at this step",
                           "mapping is 'none' or absent: sent unchanged")), ""


def _extract(records: Iterable, config: FailureRulesConfig) -> tuple:
    """Split records into (assessments, skipped, think_steps, gaps)."""
    if records is None or isinstance(records, (str, bytes)):
        raise TypeError("records must be a sequence of records")
    assessments: list = []
    skipped: list = []
    think_steps: list = []
    gaps: list = []
    previous_step: Optional[int] = None

    for record_index, record in enumerate(records):
        if not isinstance(record, Mapping):
            skipped.append(SkippedRecord(record_index, None, "record is not a mapping"))
            continue
        record_type = record.get("type")
        if record_type == SUMMARY_TYPE:
            continue  # never read
        step = record.get("step") if _valid_step(record.get("step")) else None
        if record_type != STEP_TYPE:
            skipped.append(SkippedRecord(record_index, step, f"unexpected record type {record_type!r}"))
            continue
        if step is not None:
            if previous_step is not None and step != previous_step + 1:
                gaps.append((previous_step, step))
            previous_step = step
        if "is_think" in record and not isinstance(record["is_think"], bool):
            skipped.append(SkippedRecord(record_index, step, "'is_think' is not a boolean"))
            continue
        if record.get("is_think") is True:
            if step is None:
                skipped.append(SkippedRecord(record_index, None, "think turn without a valid step number"))
            else:
                think_steps.append(step)
            continue
        assessment, reason = assess_step(record, config)
        if assessment is None:
            skipped.append(SkippedRecord(record_index, step, reason))
        else:
            assessments.append(assessment)
    return assessments, skipped, think_steps, gaps


# ---------------------------------------------------------------------------
# Detection (works on assessments only; left to right, so it is prefix-safe)
# ---------------------------------------------------------------------------

def detect_repeated_failures(assessments: Iterable, config: Optional[FailureRulesConfig] = None) -> tuple:
    """Run both rules over ordered StepAssessments. Returns (alerts, max_unsuccessful_attempts)."""
    cfg = config or FailureRulesConfig()
    attempts: dict = {}  # action -> [steps with no visible effect]
    seen_actions = 0
    position_of_step: dict = {}
    window: deque = deque(maxlen=cfg.burst_window)  # (step, status) of the last N environment actions
    alerts: list = []

    for item in assessments:
        seen_actions += 1
        position_of_step[item.step] = seen_actions
        window.append((item.step, item.status))
        if item.status == EFFECTIVE:
            continue

        steps_so_far = attempts.setdefault(item.action, [])
        steps_so_far.append(item.step)
        count = len(steps_so_far)
        if count >= cfg.unsuccessful_threshold:
            between = (seen_actions - position_of_step[steps_so_far[0]] + 1) - count
            alerts.append(FailureAlert(
                rule_id=UNSUCCESSFUL_RULE_ID, taxonomy_id=UNSUCCESSFUL_TAXONOMY_ID,
                signal_id=UNSUCCESSFUL_SIGNAL_ID, step=item.step, count=count,
                step_indexes=tuple(steps_so_far), action=item.action,
                evidence=(
                    f"Action {item.action!r} had no visible effect {count} times (steps "
                    f"{steps_so_far}); threshold {cfg.unsuccessful_threshold}. "
                    f"{between} other environment action(s) happened between the first and this attempt; "
                    "the rule does not check whether the situation changed."
                ),
            ))

        if item.status == REJECTED:
            rejected_steps = tuple(s for s, status in window if status == REJECTED)
            if len(rejected_steps) >= cfg.burst_threshold:
                alerts.append(FailureAlert(
                    rule_id=BURST_RULE_ID, taxonomy_id=BURST_TAXONOMY_ID, signal_id=BURST_SIGNAL_ID,
                    step=item.step, count=len(rejected_steps), step_indexes=rejected_steps, action=None,
                    evidence=(
                        f"{len(rejected_steps)} of the last {len(window)} environment actions were rejected "
                        f"(steps {list(rejected_steps)}): not in admissible_actions and answered with a "
                        f"no-effect reply; threshold {cfg.burst_threshold} within {cfg.burst_window}."
                    ),
                ))

    return tuple(alerts), max((len(v) for v in attempts.values()), default=0)


def check_repeated_failures(records: Iterable, config: Optional[FailureRulesConfig] = None) -> FailureRulesResult:
    """Run T19 on schema v1.5 records (a prefix from load_prefix)."""
    cfg = config or FailureRulesConfig()
    assessments, skipped, think_steps, gaps = _extract(records, cfg)
    alerts, max_attempts = detect_repeated_failures(assessments, cfg)
    return FailureRulesResult(
        flagged=bool(alerts),
        config=cfg,
        alerts=alerts,
        assessments=tuple(assessments),
        max_unsuccessful_attempts=max_attempts,
        num_env_steps=len(assessments),
        num_rejected=sum(1 for a in assessments if a.status == REJECTED),
        num_no_effect=sum(1 for a in assessments if a.status == NO_EFFECT),
        skipped=tuple(skipped),
        ignored_steps=tuple(sorted(think_steps)),
        gaps=tuple(gaps),
    )
