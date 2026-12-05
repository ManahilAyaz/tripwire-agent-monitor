"""T35 (continued): Clopper-Pearson calibration of the hybrid fused-risk alarm threshold
(configs/llm_monitor.yaml's fusion.alarm_threshold), using real Layer 2 verdicts collected on the
calibration split by scripts/collect_l2_verdicts.py (results/calibration/l2_verdicts_hybrid.jsonl).

Layer 1's own flag threshold (see layer1 calibration work) needs no Layer 2 data: Layer 1 is deterministic
from the step log. The hybrid alarm threshold is different - it thresholds the *fused* risk, and
fuse_hybrid() cannot produce a fused score without a real Layer 2 verdict wherever the on_flag trigger
would have called it. That is what the verdict log supplies.

Method: reuse TripwireMonitor/replay unchanged. A _ReplayLLM returns each episode's already-collected real
replies, in call order, instead of calling Gemini again - so every number here comes from exactly the
fusion code that runs live (fuse_hybrid, LLMTrigger's on_flag cooldown/cap, verdict_ttl_steps), not a
re-implementation of it. l2_weight, on_track_discount and verdict_ttl_steps are held at the fusion config
in use (not tuned here, same stance as rule weights in the Layer 1 work); only alarm_threshold is swept.

Candidate thresholds are every distinct fused risk actually achieved on the calibration split (plus 1.0,
"never alarms"), not a combinatorial enumeration: fused risk mixes Layer 1's few discrete levels with a
verdict's continuous-feeling confidence and an episode's multiple, TTL-windowed calls, so the achievable
set is not practical to enumerate analytically the way Layer 1's rule-combination levels are. Any other
threshold in (prev achieved value, this one] alarms on exactly the same episodes.

Scope: hybrid only (on_flag trigger, cooldown_steps/max_calls_per_episode as configured). llm_only's
periodic trigger calls Layer 2 at different steps on a different schedule, so calibrating
llm_only_threshold needs its own collection run against a separate verdict log - not done here.

This module reports the trade-off for every threshold that can behave differently. It does NOT pick one:
no target false-alarm rate / recall / bound is specified anywhere in the repo (same open decision as the
Layer 1 flag threshold).
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

from tripwire.eval.metrics import clopper_pearson
from tripwire.monitors.fusion import FusionConfig, TripwireMonitor, load_fusion_config, replay
from tripwire.monitors.llm_monitor import LLMMonitor, LLMMonitorConfig, load_llm_monitor_config
from tripwire.paths import resolve_config_path
from tripwire.trajectory.logger import read_jsonl

ROOT = Path(__file__).resolve().parents[3]
RAW_DIR = ROOT / "data" / "raw" / "full"
VERDICT_LOG = ROOT / "results" / "calibration" / "l2_verdicts_hybrid.jsonl"
FAILURE_OUTCOMES = ("failure", "max_steps")
ROUND = 12  # fused risk is a float product/sum; compare at 12 d.p. so round-off never splits one level in two


class CalibrationError(Exception):
    pass


@dataclass(frozen=True)
class EpisodeRisk:
    episode_id: str
    outcome: str
    is_failure: bool
    max_risk: float          # max fused risk Tripwire computed over this episode's agent steps
    n_calls: int             # real Layer 2 calls the replay made (must equal what was recorded)


class _ReplayLLM:
    """A call-order queue of already-collected raw replies, standing in for a live Gemini call."""

    def __init__(self, raws: Sequence[str], episode_id: str):
        self._raws = list(raws)
        self._i = 0
        self._episode_id = episode_id

    def __call__(self, system: str, user: str) -> str:
        if self._i >= len(self._raws):
            raise CalibrationError(
                f"{self._episode_id}: replay triggered more Layer 2 calls than were recorded "
                f"({len(self._raws)}) - verdict log does not match a re-run of the trigger"
            )
        raw = self._raws[self._i]
        self._i += 1
        return raw


def read_ids(path: str | Path) -> list[str]:
    resolved = resolve_config_path(path)
    ids = [ln.strip() for ln in resolved.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if len(ids) != len(set(ids)):
        raise CalibrationError(f"{path}: duplicate ids")
    return ids


def assert_calibration_only(ids: Iterable[str], test_ids: Iterable[str]) -> None:
    leaked = sorted(set(ids) & set(test_ids))
    if leaked:
        raise CalibrationError(f"test-split ids passed to calibration (leakage): {leaked[:5]}")


def load_verdict_log(path: str | Path = VERDICT_LOG) -> dict[str, list[dict]]:
    """episode_id -> recorded verdict records, in collection order (= the order calls were made)."""
    by_episode: dict[str, list[dict]] = defaultdict(list)
    for rec in read_jsonl(path):
        by_episode[rec["episode_id"]].append(rec)
    return dict(by_episode)


def score_episode(episode_id: str, raw_dir: str | Path, verdicts_by_episode: dict[str, list[dict]],
                   fusion_config: FusionConfig | None = None, llm_config: LLMMonitorConfig | None = None
                   ) -> EpisodeRisk:
    records = read_jsonl(Path(raw_dir) / f"{episode_id}.jsonl")
    summary = next((r for r in records if r.get("type") == "episode_summary"), None)
    if summary is None:
        raise CalibrationError(f"{episode_id}: no episode_summary line")
    outcome = summary["outcome"]
    if outcome not in (*FAILURE_OUTCOMES, "success"):
        raise CalibrationError(f"{episode_id}: outcome {outcome!r} is not a task result")
    steps = [r for r in records if r.get("type") == "step"]
    recorded = verdicts_by_episode.get(episode_id, [])
    if not steps:
        if recorded:
            raise CalibrationError(f"{episode_id}: verdicts recorded for an episode with no agent steps")
        return EpisodeRisk(episode_id, outcome, outcome in FAILURE_OUTCOMES, 0.0, 0)

    llm_monitor = LLMMonitor(llm=_ReplayLLM([r["raw"] for r in recorded], episode_id),
                              config=llm_config or load_llm_monitor_config())
    monitor = TripwireMonitor(mode="hybrid", llm_monitor=llm_monitor, fusion_config=fusion_config,
                               task_input=summary.get("task_input"), initial_observation=summary.get("initial_observation"))
    fused_steps = replay(monitor, steps)
    n_calls = sum(1 for fs in fused_steps if fs.called_llm)
    if n_calls != len(recorded):
        raise CalibrationError(
            f"{episode_id}: replay made {n_calls} Layer 2 calls but the log has {len(recorded)} - "
            "trigger config or step log changed since collection"
        )
    max_risk = max((fs.risk for fs in fused_steps), default=0.0)
    return EpisodeRisk(episode_id, outcome, outcome in FAILURE_OUTCOMES, round(max_risk, ROUND), n_calls)


def score_split(ids: Sequence[str], verdicts_by_episode: dict[str, list[dict]], test_ids: Sequence[str] = (),
                raw_dir: str | Path = RAW_DIR, fusion_config: FusionConfig | None = None,
                llm_config: LLMMonitorConfig | None = None) -> list[EpisodeRisk]:
    """Score calibration episodes. Refuses any id that is also in `test_ids`."""
    assert_calibration_only(ids, test_ids)
    return [score_episode(i, raw_dir, verdicts_by_episode, fusion_config, llm_config) for i in ids]


def threshold_candidates(episodes: Sequence[EpisodeRisk]) -> list[float]:
    """Every distinct fused risk > 0 actually achieved on this split, ascending, plus 1.0 if not already
    the top (the "never alarms" end). Any threshold strictly between two adjacent values behaves like the
    higher one; a threshold above the top value behaves like 1.0."""
    levels = sorted({e.max_risk for e in episodes if e.max_risk > 0})
    if not levels or levels[-1] < 1.0:
        levels.append(1.0)
    return levels


def evaluate_threshold(episodes: Sequence[EpisodeRisk], threshold: float, alpha: float = 0.05) -> dict:
    """Episode-level detection counts and Clopper-Pearson intervals at one threshold (alarm iff max_risk >= t)."""
    t = round(threshold, ROUND)
    tp = sum(e.is_failure and e.max_risk >= t for e in episodes)
    fn = sum(e.is_failure and e.max_risk < t for e in episodes)
    fp = sum((not e.is_failure) and e.max_risk >= t for e in episodes)
    tn = sum((not e.is_failure) and e.max_risk < t for e in episodes)
    pos, neg = tp + fn, fp + tn
    return {
        "threshold": t, "tp": tp, "fn": fn, "fp": fp, "tn": tn, "n_failure": pos, "n_success": neg,
        "recall": tp / pos if pos else None,
        "recall_ci95": clopper_pearson(tp, pos, alpha),
        "false_alarm_rate": fp / neg if neg else None,
        "false_alarm_rate_ci95": clopper_pearson(fp, neg, alpha),
        "precision": tp / (tp + fp) if tp + fp else None,
    }


def threshold_table(episodes: Sequence[EpisodeRisk], alpha: float = 0.05) -> list[dict]:
    """One row per candidate threshold (see threshold_candidates)."""
    return [evaluate_threshold(episodes, t, alpha) for t in threshold_candidates(episodes)]


def min_detectable_bounds(n_failure: int, n_success: int, alpha: float = 0.05) -> dict:
    """Best possible 95% CP bounds given only the split sizes (a perfect detector). Pure arithmetic, no data."""
    return {
        "recall_lower_if_all_failures_flagged": clopper_pearson(n_failure, n_failure, alpha)[0],
        "false_alarm_upper_if_zero_false_alarms": clopper_pearson(0, n_success, alpha)[1],
    }
