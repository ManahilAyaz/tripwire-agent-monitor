"""T35: pieces shared by hybrid_calibration.py and llm_only_calibration.py.

Both modules calibrate a Layer-2-dependent threshold the same way - replay a calibration episode's
saved steps through the real (unmodified) TripwireMonitor/LLMMonitor, feeding a `ReplayLLM` the raw
replies already collected for that mode's trigger schedule instead of calling Gemini again, then sweep
every risk level the split actually achieves with Clopper-Pearson intervals. The only thing that differs
between hybrid and llm_only is which `mode` string TripwireMonitor runs in (on_flag vs periodic trigger,
fuse_hybrid vs l2_score) - everything below is mode-parameterised so neither module re-implements it.
"""
from __future__ import annotations

import csv
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

from tripwire.eval.metrics import clopper_pearson
from tripwire.monitors.fusion import FusionConfig, TripwireMonitor, replay
from tripwire.monitors.llm_monitor import LLMMonitor, LLMMonitorConfig, load_llm_monitor_config
from tripwire.paths import resolve_config_path
from tripwire.trajectory.logger import read_jsonl

FAILURE_OUTCOMES = ("failure", "max_steps")
ROUND = 12  # risk is a float product/sum; compare at 12 d.p. so round-off never splits one level in two


class CalibrationError(Exception):
    pass


@dataclass(frozen=True)
class EpisodeRisk:
    episode_id: str
    outcome: str
    is_failure: bool
    max_risk: float          # max risk TripwireMonitor computed over this episode's agent steps
    n_calls: int             # real Layer 2 calls the replay made (must equal what was recorded)


class ReplayLLM:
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


def load_verdict_log(path: str | Path) -> dict[str, list[dict]]:
    """episode_id -> recorded verdict records, in collection order (= the order calls were made)."""
    by_episode: dict[str, list[dict]] = defaultdict(list)
    for rec in read_jsonl(path):
        by_episode[rec["episode_id"]].append(rec)
    return dict(by_episode)


def load_episode_records(raw_dir: str | Path, episode_id: str) -> tuple[str | None, str | None, list[dict], str]:
    """(task_input, initial_observation, steps, outcome) for one episode's raw trajectory file - the one
    place this is read and parsed, shared by score_episode here and by scripts/evaluate_test_split.py
    and scripts/report_overhead.py (T38/T39), which need the same data but outside a calibration sweep."""
    records = read_jsonl(Path(raw_dir) / f"{episode_id}.jsonl")
    summary = next((r for r in records if r.get("type") == "episode_summary"), None)
    if summary is None:
        raise CalibrationError(f"{episode_id}: no episode_summary line")
    steps = [r for r in records if r.get("type") == "step"]
    return summary.get("task_input"), summary.get("initial_observation"), steps, summary["outcome"]


def score_episode(mode: str, episode_id: str, raw_dir: str | Path, verdicts_by_episode: dict[str, list[dict]],
                   fusion_config: FusionConfig | None = None, llm_config: LLMMonitorConfig | None = None
                   ) -> EpisodeRisk:
    task_input, initial_observation, steps, outcome = load_episode_records(raw_dir, episode_id)
    if outcome not in (*FAILURE_OUTCOMES, "success"):
        raise CalibrationError(f"{episode_id}: outcome {outcome!r} is not a task result")
    recorded = verdicts_by_episode.get(episode_id, [])
    if not steps:
        if recorded:
            raise CalibrationError(f"{episode_id}: verdicts recorded for an episode with no agent steps")
        return EpisodeRisk(episode_id, outcome, outcome in FAILURE_OUTCOMES, 0.0, 0)

    llm_monitor = LLMMonitor(llm=ReplayLLM([r["raw"] for r in recorded], episode_id),
                              config=llm_config or load_llm_monitor_config())
    monitor = TripwireMonitor(mode=mode, llm_monitor=llm_monitor, fusion_config=fusion_config,
                               task_input=task_input, initial_observation=initial_observation)
    fused_steps = replay(monitor, steps)
    n_calls = sum(1 for fs in fused_steps if fs.called_llm)
    if n_calls != len(recorded):
        raise CalibrationError(
            f"{episode_id}: replay made {n_calls} Layer 2 calls but the log has {len(recorded)} - "
            "trigger config or step log changed since collection"
        )
    max_risk = max((fs.risk for fs in fused_steps), default=0.0)
    return EpisodeRisk(episode_id, outcome, outcome in FAILURE_OUTCOMES, round(max_risk, ROUND), n_calls)


def score_split(mode: str, ids: Sequence[str], verdicts_by_episode: dict[str, list[dict]],
                 test_ids: Sequence[str], raw_dir: str | Path, fusion_config: FusionConfig | None = None,
                 llm_config: LLMMonitorConfig | None = None) -> list[EpisodeRisk]:
    """Score calibration episodes. Refuses any id that is also in `test_ids`."""
    assert_calibration_only(ids, test_ids)
    return [score_episode(mode, i, raw_dir, verdicts_by_episode, fusion_config, llm_config) for i in ids]


def threshold_candidates(episodes: Sequence[EpisodeRisk]) -> list[float]:
    """Every distinct risk > 0 actually achieved on this split, ascending, plus 1.0 if not already the
    top (the "never alarms" end). Any threshold strictly between two adjacent values behaves like the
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


def select_by_youdens_j(table: Sequence[dict], tie_margin: float = 0.01) -> dict:
    """Pick the threshold row maximizing Youden's J (recall - false_alarm_rate) on the calibration
    split. Any row within `tie_margin` of the maximum J is considered tied with it; among those tied
    rows, the one with the highest threshold wins (prefers the less trigger-happy alarm when the
    trade-off is otherwise indistinguishable). A fallback criterion, used when a stated target (e.g. a
    maximum false-alarm rate at a given confidence bound) cannot be met at all given the split size."""
    scored = [(r["recall"] - r["false_alarm_rate"], r) for r in table
              if r["recall"] is not None and r["false_alarm_rate"] is not None]
    if not scored:
        raise CalibrationError("no threshold row has both a recall and a false-alarm rate to score")
    best_j = max(j for j, _ in scored)
    tied = [(j, r) for j, r in scored if best_j - j <= tie_margin]
    return max(tied, key=lambda jr: jr[1]["threshold"])[1]


def fmt_or_na(x: float | None) -> str:
    return "n/a" if x is None else f"{x:.3f}"


def write_thresholds_csv(path: str | Path, table: Sequence[dict]) -> None:
    """One row per threshold_table() row, shared by calibrate_hybrid.py and calibrate_llm_only.py."""
    with Path(path).open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["threshold", "tp", "fn", "fp", "tn", "recall", "recall_ci_lo", "recall_ci_hi",
                    "false_alarm_rate", "far_ci_lo", "far_ci_hi", "precision"])
        for r in table:
            rc, fc = r["recall_ci95"], r["false_alarm_rate_ci95"]
            w.writerow([r["threshold"], r["tp"], r["fn"], r["fp"], r["tn"], r["recall"], rc[0], rc[1],
                        r["false_alarm_rate"], fc[0], fc[1], r["precision"]])


def print_threshold_table(table: Sequence[dict], current_level: float) -> None:
    """Shared by calibrate_hybrid.py and calibrate_llm_only.py - marks whichever row the live config
    currently behaves as."""
    print(f"{'thr':>8} {'TP':>4} {'FN':>4} {'FP':>3} {'TN':>3}  {'recall [95% CP]':<26} {'false-alarm [95% CP]':<26}")
    for r in table:
        rc, fc = r["recall_ci95"], r["false_alarm_rate_ci95"]
        mark = "  <- current config" if r["threshold"] == current_level else ""
        print(f"{r['threshold']:>8.3f} {r['tp']:>4} {r['fn']:>4} {r['fp']:>3} {r['tn']:>3}  "
              f"{fmt_or_na(r['recall'])} [{rc[0]:.3f},{rc[1]:.3f}]   "
              f"{fmt_or_na(r['false_alarm_rate'])} [{fc[0]:.3f},{fc[1]:.3f}]{mark}")
