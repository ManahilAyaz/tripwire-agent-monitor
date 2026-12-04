"""When to call Layer 2 (T29). Deterministic and prefix-only: it sees only the step number and whether Layer 1
flagged the latest step.

Modes (which experiment config uses which is decided by T38):
  on_flag   hybrid. Call Layer 2 only if Layer 1 flags the latest step, at most once per `cooldown_steps`,
            and at most `max_calls_per_episode` times.
  periodic  llm_only ablation. Call every `periodic_every_steps` steps, ignoring Layer 1 and the call cap.
  never     rule_only ablation. Never call.
Settings live in the `trigger:` section of configs/llm_monitor.yaml. Defaults are provisional, not validated.
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[3]
MODES = ("on_flag", "periodic", "never")


def _is_int(x) -> bool:
    return isinstance(x, int) and not isinstance(x, bool)


@dataclass(frozen=True)
class TriggerConfig:
    cooldown_steps: int = 5
    max_calls_per_episode: int = 10
    periodic_every_steps: int = 5

    def __post_init__(self) -> None:
        if not _is_int(self.cooldown_steps) or self.cooldown_steps < 0:
            raise ValueError(f"cooldown_steps must be an integer >= 0, got {self.cooldown_steps!r}")
        for name in ("max_calls_per_episode", "periodic_every_steps"):
            v = getattr(self, name)
            if not _is_int(v) or v < 1:
                raise ValueError(f"{name} must be an integer >= 1, got {v!r}")


def load_trigger_config(path: str | Path | None = None) -> TriggerConfig:
    """Read the `trigger:` section of configs/llm_monitor.yaml (defaults if the section is absent)."""
    p = Path(path) if path else ROOT / "configs" / "llm_monitor.yaml"
    section = (yaml.safe_load(p.read_text(encoding="utf-8")) or {}).get("trigger") or {}
    unknown = set(section) - {f.name for f in dataclasses.fields(TriggerConfig)}
    if unknown:
        raise ValueError(f"unknown keys in trigger section of {p.name}: {sorted(unknown)}")
    return TriggerConfig(**section)


@dataclass(frozen=True)
class TriggerDecision:
    call: bool
    reason: str       # flagged | not_flagged | cooldown | cap_reached | periodic | off_cycle | disabled


class LLMTrigger:
    def __init__(self, mode: str = "on_flag", config: TriggerConfig | None = None) -> None:
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
        self.mode = mode
        self.config = config or TriggerConfig()
        self.calls = 0
        self.last_call_step: int | None = None

    def decide(self, step: int, layer1_flagged: bool) -> TriggerDecision:
        """Should Layer 2 be called at this step? Does not change any state (call record_call after calling)."""
        if not _is_int(step) or step < 1:
            raise ValueError(f"step must be an integer >= 1, got {step!r}")
        if self.last_call_step is not None and step <= self.last_call_step:
            raise ValueError(f"step {step} is not after the last call at step {self.last_call_step}")
        if self.mode == "never":
            return TriggerDecision(False, "disabled")
        if self.mode == "periodic":
            due = step % self.config.periodic_every_steps == 0
            return TriggerDecision(due, "periodic" if due else "off_cycle")
        if not layer1_flagged:
            return TriggerDecision(False, "not_flagged")
        if self.calls >= self.config.max_calls_per_episode:
            return TriggerDecision(False, "cap_reached")
        if self.last_call_step is not None and step - self.last_call_step < self.config.cooldown_steps:
            return TriggerDecision(False, "cooldown")
        return TriggerDecision(True, "flagged")

    def record_call(self, step: int) -> None:
        if self.last_call_step is not None and step <= self.last_call_step:
            raise ValueError(f"step {step} is not after the last call at step {self.last_call_step}")
        self.calls += 1
        self.last_call_step = step
