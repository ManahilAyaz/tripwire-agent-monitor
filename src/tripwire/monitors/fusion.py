"""Risk-score fusion and alarm (T30): the Tripwire monitor, live and prefix-only.

`TripwireMonitor.add_step(step)` takes one step line at a time (docs/log_schema.md). It never sees later steps or
the outcome. At each agent step it runs Layer 1 on the prefix, asks the trigger (T29) whether to call Layer 2 (T16),
and fuses the two into a risk score and an alarm. The first alarm step is what T17 evaluates.

Modes (ablations for T38):
  rule_only  risk = Layer 1 risk, alarm = Layer 1 flag. No LLM.
  llm_only   Layer 2 called every `periodic_every_steps` steps with no Layer 1 hints. risk = verdict score.
  hybrid     Layer 2 called only when Layer 1 flags (cooldown and cap apply). Fused risk:
               going_wrong:  1 - (1 - l1_risk) * (1 - l2_weight * confidence / 5)      (noisy-OR)
               on_track:     l1_risk * (1 - on_track_discount * confidence / 5)         (a confident veto lowers it)
               no usable verdict: l1_risk
             alarm when risk >= alarm_threshold.
A verdict stays in use for `verdict_ttl_steps` steps. An invalid verdict (API failure, unusable reply) is ignored.
Think turns and parse failures are not agent steps: they never trigger a call and never raise an alarm.
All fusion numbers are provisional until calibrated (T35/T38).
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import yaml

from tripwire.monitors.layer1 import evaluate
from tripwire.monitors.llm_monitor import LLMMonitor, MonitorVerdict
from tripwire.monitors.trigger import LLMTrigger, TriggerConfig, load_trigger_config

ROOT = Path(__file__).resolve().parents[3]
MODES = ("rule_only", "llm_only", "hybrid")
_TRIGGER_MODE = {"rule_only": "never", "llm_only": "periodic", "hybrid": "on_flag"}


def _num(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool)


@dataclass(frozen=True)
class FusionConfig:
    alarm_threshold: float = 0.5
    llm_only_threshold: float = 0.6
    l2_weight: float = 1.0
    on_track_discount: float = 0.5
    verdict_ttl_steps: int = 5

    def __post_init__(self) -> None:
        for name in ("alarm_threshold", "llm_only_threshold"):
            v = getattr(self, name)
            if not _num(v) or not 0 < v <= 1:
                raise ValueError(f"{name} must be a number in (0, 1], got {v!r}")
        for name in ("l2_weight", "on_track_discount"):
            v = getattr(self, name)
            if not _num(v) or not 0 <= v <= 1:
                raise ValueError(f"{name} must be a number in [0, 1], got {v!r}")
        if isinstance(self.verdict_ttl_steps, bool) or not isinstance(self.verdict_ttl_steps, int) \
                or self.verdict_ttl_steps < 1:
            raise ValueError(f"verdict_ttl_steps must be an integer >= 1, got {self.verdict_ttl_steps!r}")


def load_fusion_config(path: str | Path | None = None) -> FusionConfig:
    """Read the `fusion:` section of configs/llm_monitor.yaml (defaults if the section is absent)."""
    p = Path(path) if path else ROOT / "configs" / "llm_monitor.yaml"
    section = (yaml.safe_load(p.read_text(encoding="utf-8")) or {}).get("fusion") or {}
    unknown = set(section) - {f.name for f in dataclasses.fields(FusionConfig)}
    if unknown:
        raise ValueError(f"unknown keys in fusion section of {p.name}: {sorted(unknown)}")
    return FusionConfig(**section)


def l2_score(verdict: MonitorVerdict | None, cfg: FusionConfig) -> float | None:
    """Verdict as a 0..1 score. None if there is no usable verdict. on_track scores 0."""
    if verdict is None or not verdict.valid:
        return None
    return cfg.l2_weight * verdict.confidence / 5 if verdict.going_wrong else 0.0


def fuse_hybrid(l1_risk: float, verdict: MonitorVerdict | None, cfg: FusionConfig) -> float:
    if verdict is None or not verdict.valid:
        return l1_risk
    c = verdict.confidence / 5
    if verdict.going_wrong:
        return 1 - (1 - l1_risk) * (1 - cfg.l2_weight * c)
    return l1_risk * (1 - cfg.on_track_discount * c)


@dataclass(frozen=True)
class FusedStep:
    step: int
    is_agent_step: bool
    l1_risk: float
    l1_flag: bool
    called_llm: bool
    trigger_reason: str | None
    verdict: MonitorVerdict | None          # the verdict made at this step (None if Layer 2 was not called)
    l2_score: float | None                  # score of the verdict in use (None if none in use)
    risk: float
    alarm: bool
    predicted_failure_step: int | None      # from the verdict in use, if it says going_wrong
    category: str | None


class TripwireMonitor:
    def __init__(self, mode: str = "hybrid", *, llm_monitor: LLMMonitor | None = None, layer1_config=None,
                 trigger_config: TriggerConfig | None = None, fusion_config: FusionConfig | None = None,
                 task_input: str | None = None, initial_observation: str | None = None) -> None:
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
        if mode != "rule_only" and llm_monitor is None:
            raise ValueError(f"mode {mode!r} needs an llm_monitor")
        self.mode = mode
        self.llm = llm_monitor
        self.fusion = fusion_config or load_fusion_config()
        self.trigger = LLMTrigger(_TRIGGER_MODE[mode], trigger_config or load_trigger_config())
        self._l1_config = layer1_config
        self._task_input = task_input
        self._initial_observation = initial_observation
        self._steps: list[dict] = []
        self._verdict: MonitorVerdict | None = None
        self._verdict_step = 0
        self._last: FusedStep | None = None
        self.first_alarm: FusedStep | None = None

    @property
    def first_alarm_step(self) -> int | None:
        return self.first_alarm.step if self.first_alarm else None

    @property
    def llm_calls(self) -> int:
        return self.trigger.calls

    def add_step(self, step: dict) -> FusedStep:
        if step.get("type", "step") != "step":
            raise ValueError(f"expected a step line, got type={step.get('type')!r}")
        k = step["step"]
        if k != len(self._steps) + 1:
            raise ValueError(f"steps must arrive in order: expected {len(self._steps) + 1}, got {k}")
        self._steps.append(step)
        l1 = evaluate(self._steps, config=self._l1_config, initial_observation=self._initial_observation)
        sr = next((s for s in l1.steps if s.step == k), None)
        if sr is None:                                   # think turn or parse failure: nothing new to judge
            prev = self._last
            fused = FusedStep(k, False, prev.l1_risk if prev else 0.0, False, False, None, None,
                              prev.l2_score if prev else None, prev.risk if prev else 0.0, False,
                              prev.predicted_failure_step if prev else None, prev.category if prev else None)
            self._last = fused
            return fused

        decision = self.trigger.decide(k, sr.flag)
        verdict = None
        if decision.call:
            prefix = {"task_input": self._task_input, "initial_observation": self._initial_observation,
                      "steps": list(self._steps)}
            evidence: Sequence[str] = list(sr.evidence) if self.mode == "hybrid" else ()
            verdict = self.llm.assess(prefix, evidence)
            self.trigger.record_call(k)
            self._verdict, self._verdict_step = verdict, k
        active = self._verdict if self._verdict is not None and k - self._verdict_step < self.fusion.verdict_ttl_steps \
            else None
        score = l2_score(active, self.fusion)

        if self.mode == "rule_only":
            risk, alarm = sr.risk_score, sr.flag
        elif self.mode == "llm_only":
            risk = score or 0.0
            alarm = risk >= self.fusion.llm_only_threshold
        else:
            risk = fuse_hybrid(sr.risk_score, active, self.fusion)
            alarm = risk >= self.fusion.alarm_threshold
        wrong = active is not None and active.valid and active.going_wrong
        fused = FusedStep(k, True, sr.risk_score, sr.flag, decision.call, decision.reason, verdict, score, risk,
                          alarm, active.failure_point_step if wrong else None, active.category if wrong else None)
        self._last = fused
        if alarm and self.first_alarm is None:
            self.first_alarm = fused
        return fused


def replay(monitor: TripwireMonitor, steps: Sequence[dict]) -> list[FusedStep]:
    """Feed steps one at a time. Pass only step lines (e.g. load_prefix(...)['steps']), never the summary line."""
    return [monitor.add_step(s) for s in steps]
