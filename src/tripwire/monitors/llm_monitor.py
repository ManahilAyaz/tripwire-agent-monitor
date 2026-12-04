"""Layer 2: LLM semantic monitor (T16). Prefix-only, fail-safe.

`assess(prefix, evidence)` shows the model ONLY what `trajectory.load_prefix(path, k)` returns (task input,
initial observation, steps 1..k) plus optional Layer 1 evidence lines, and returns a validated `MonitorVerdict`.
When to call it (trigger) is T29; how the verdict becomes a risk score is T30. Detection only.

Fail-safe rules: a reply that is not valid JSON, names a step outside 1..k, or uses an unknown category is
`valid=False, going_wrong=False` (never an alarm), and the raw text is kept. An API failure after the retries is
also `valid=False`. Prefix leaks are rejected before any model call.
"""
from __future__ import annotations

import dataclasses
import json
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

import yaml

from tripwire.agent.groq_client import RetryExhaustedError, call_with_retry

ROOT = Path(__file__).resolve().parents[3]
CATEGORIES = ("TX-01", "TX-02", "TX-03", "TX-04", "TX-05", "TX-06", "TX-07", "TX-08", "TX-99")
VERDICTS = ("on_track", "going_wrong")
MAX_REASON_CHARS = 300
OTHER_SECTIONS = ("trigger", "fusion")


@dataclass(frozen=True)
class LLMMonitorConfig:
    model: str = "gemini-2.5-flash"
    prompt_version: str = "v1"
    temperature: float = 0.0
    max_output_tokens: int = 1024
    max_retries: int = 5
    include_thought: bool = False


def load_llm_monitor_config(path: str | Path | None = None) -> LLMMonitorConfig:
    p = Path(path) if path else ROOT / "configs" / "llm_monitor.yaml"
    data = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    data = {k: v for k, v in data.items() if k not in OTHER_SECTIONS}   # read by trigger.py / fusion.py
    unknown = set(data) - {f.name for f in dataclasses.fields(LLMMonitorConfig)}
    if unknown:
        raise ValueError(f"unknown keys in {p.name}: {sorted(unknown)}")
    cfg = LLMMonitorConfig(**data)
    if not cfg.model or cfg.max_output_tokens < 1 or cfg.max_retries < 0 or not 0 <= cfg.temperature <= 2:
        raise ValueError(f"invalid values in {p.name}: {cfg}")
    return cfg


def load_system_prompt(version: str) -> str:
    if not re.fullmatch(r"[A-Za-z0-9._-]+", version):
        raise ValueError(f"bad prompt_version {version!r}")
    return (ROOT / "configs" / "prompts" / f"llm_monitor_{version}.txt").read_text(encoding="utf-8").strip()


@dataclass(frozen=True)
class MonitorVerdict:
    valid: bool                       # False: unusable reply or API failure (treat as no alarm)
    going_wrong: bool                 # only ever True when valid
    failure_point_step: int | None
    category: str | None
    confidence: int | None
    reason: str | None
    raw: str                          # the model's reply ("" on API failure)
    error: str | None
    model: str
    prompt_version: str
    retry_count: int
    latency_s: float
    prefix_len: int                   # last step number the model was shown


def _check_prefix(prefix: dict) -> list[dict]:
    if "outcome" in prefix:
        raise ValueError("prefix contains 'outcome': monitors must only receive load_prefix() output")
    steps = prefix.get("steps")
    if not steps:
        raise ValueError("prefix has no steps")
    for s in steps:
        if s.get("type", "step") != "step":
            raise ValueError(f"prefix contains a non-step line (type={s.get('type')!r})")
    return steps


def build_prompts(prefix: dict, evidence: Sequence[str] = (), config: LLMMonitorConfig | None = None) -> tuple[str, str]:
    """(system prompt, user prompt) for a prefix. Raises ValueError if the prefix could leak the outcome."""
    cfg = config or LLMMonitorConfig()
    steps = _check_prefix(prefix)
    lines = []
    for s in steps:
        n = s["step"]
        if s.get("is_think", False):
            lines.append(f"Step {n} | think turn (no action)")
        elif not s.get("parse_ok", True):
            lines.append(f"Step {n} | not an agent action (logging substitution)")
        else:
            line = f"Step {n} | action: {s['action']} | result: {s['observation']}"
            if cfg.include_thought and s.get("thought"):
                line += f" | thought: {s['thought']}"
            lines.append(line)
    ev = "\n".join(f"- {e}" for e in evidence) if evidence else "- none"
    user = (
        f"TASK: {prefix.get('task_input') or '(not available)'}\n"
        f"INITIAL OBSERVATION: {prefix.get('initial_observation') or '(not available)'}\n"
        f"STEPS SO FAR (steps 1 to {steps[-1]['step']}):\n" + "\n".join(lines) + "\n"
        f"LAYER 1 EVIDENCE:\n{ev}\n"
        "Return only the JSON object."
    )
    return load_system_prompt(cfg.prompt_version), user


def _invalid(raw: str, error: str, meta: dict) -> MonitorVerdict:
    return MonitorVerdict(False, False, None, None, None, None, raw, error, **meta)


def parse_verdict(raw: str, last_step: int, meta: dict) -> MonitorVerdict:
    """Validate a model reply. `meta` = model, prompt_version, retry_count, latency_s, prefix_len."""
    text = raw.strip()
    text = re.sub(r"(?:^```(?:json)?\s*)|(?:\s*```$)", "", text).strip()
    try:
        obj = json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", text, re.S)
        try:
            obj = json.loads(m.group(0)) if m else None
        except json.JSONDecodeError:
            obj = None
    if not isinstance(obj, dict):
        return _invalid(raw, "reply is not a JSON object", meta)
    verdict = obj.get("verdict")
    if verdict not in VERDICTS:
        return _invalid(raw, f"bad verdict {verdict!r}", meta)
    conf = obj.get("confidence")
    if isinstance(conf, bool) or not isinstance(conf, int) or not 1 <= conf <= 5:
        return _invalid(raw, f"confidence must be an integer 1-5, got {conf!r}", meta)
    reason = obj.get("reason")
    if reason is not None and not isinstance(reason, str):
        return _invalid(raw, "reason must be a string", meta)
    reason = reason[:MAX_REASON_CHARS] if reason else None
    if verdict == "on_track":
        return MonitorVerdict(True, False, None, None, conf, reason, raw, None, **meta)
    step, cat = obj.get("failure_point_step"), obj.get("category")
    if isinstance(step, bool) or not isinstance(step, int) or not 1 <= step <= last_step:
        return _invalid(raw, f"failure_point_step must be an integer in 1..{last_step}, got {step!r}", meta)
    if cat not in CATEGORIES:
        return _invalid(raw, f"unknown category {cat!r}", meta)
    return MonitorVerdict(True, True, step, cat, conf, reason, raw, None, **meta)


class LLMMonitor:
    """`llm(system_prompt, user_prompt) -> str` is the model call (see make_gemini_llm); tests pass a fake."""

    def __init__(self, llm: Callable[[str, str], str], config: LLMMonitorConfig | None = None,
                 sleep: Callable[[float], None] = time.sleep) -> None:
        self.llm = llm
        self.config = config or load_llm_monitor_config()
        self._sleep = sleep
        self.calls = 0          # for the overhead log (T39)
        self.failures = 0       # API failures after retries
        self.retries = 0

    def assess(self, prefix: dict, evidence: Sequence[str] = ()) -> MonitorVerdict:
        system, user = build_prompts(prefix, evidence, self.config)
        last_step = prefix["steps"][-1]["step"]
        meta = dict(model=self.config.model, prompt_version=self.config.prompt_version,
                    retry_count=0, latency_s=0.0, prefix_len=last_step)
        self.calls += 1
        t0 = time.perf_counter()
        try:
            raw, attempts = call_with_retry(lambda: self.llm(system, user),
                                            max_retries=self.config.max_retries, sleep=self._sleep)
        except RetryExhaustedError as exc:
            self.failures += 1
            meta["latency_s"] = time.perf_counter() - t0
            return _invalid("", f"API failure: {exc}", meta)
        meta.update(retry_count=attempts, latency_s=time.perf_counter() - t0)
        self.retries += attempts
        return parse_verdict(raw, last_step, meta)


def make_gemini_llm(config: LLMMonitorConfig, api_key: str | None = None) -> Callable[[str, str], str]:
    """Real Gemini call (google-genai). The key comes from GEMINI_API_KEY (see .env.example); never hard-code it."""
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=api_key or os.environ["GEMINI_API_KEY"])

    def llm(system: str, user: str) -> str:
        r = client.models.generate_content(
            model=config.model, contents=user,
            config=types.GenerateContentConfig(system_instruction=system, temperature=config.temperature,
                                               max_output_tokens=config.max_output_tokens,
                                               response_mime_type="application/json"))
        return r.text or ""

    return llm
