"""T35: Clopper-Pearson calibration of the Layer 1 flag threshold on the calibration split.

Inputs are only what T35 depends on: T21 (Layer 1 risk score / per-step flag) and T28 (calibration/test split ids).
No Layer 2, no Gemini, no fusion. Only calibration-split episodes are ever opened.

Definitions (the same ones tripwire.eval.metrics uses):
  - episode positive  = outcome "failure" (or "max_steps"); negative = "success".
  - episode risk      = max Layer 1 risk_score over its agent steps (0.0 if it has none).
  - episode alarmed at threshold t  <=>  episode risk >= t  (Layer 1's own flag is `risk >= flag_threshold`,
    so this is identical to "Layer 1 flags at least one step").
  - recall            = alarmed failures / failures        (Clopper-Pearson 95% interval)
  - false-alarm rate  = alarmed successes / successes      (Clopper-Pearson 95% interval)
Layer 1 is prefix-causal, so ONE run over a whole episode gives the same per-step scores as re-running each prefix.

This module reports the trade-off for every threshold that can behave differently. It does NOT pick a threshold:
no target false-alarm rate / recall / bound is specified anywhere in the repo.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

from tripwire.eval.metrics import clopper_pearson
from tripwire.monitors.layer1 import RULE_IDS, Layer1Config, combine_scores, evaluate, load_config
from tripwire.trajectory.logger import read_jsonl

ROOT = Path(__file__).resolve().parents[3]
RAW_DIR = ROOT / "data" / "raw" / "full"
SPLIT_DIR = ROOT / "data" / "splits"
FAILURE_OUTCOMES = ("failure", "max_steps")
ROUND = 12  # risk scores are noisy-OR floats; compare at 12 d.p. so 0.58 == 1-(0.6*0.7) style round-off never matters


class CalibrationError(Exception):
    pass


@dataclass(frozen=True)
class EpisodeRisk:
    episode_id: str
    outcome: str
    is_failure: bool
    max_risk: float              # max Layer 1 risk over agent steps, 0.0 if none
    first_flag_step: int | None  # first step with the config's own flag (risk >= flag_threshold)
    n_agent_steps: int


def read_ids(path: str | Path) -> list[str]:
    ids = [ln.strip() for ln in Path(path).read_text(encoding="utf-8").splitlines() if ln.strip()]
    if len(ids) != len(set(ids)):
        raise CalibrationError(f"{path}: duplicate ids")
    return ids


def check_splits(calibration_ids: Sequence[str], test_ids: Sequence[str], raw_dir: str | Path = RAW_DIR) -> dict:
    """T28 split sanity: disjoint, every id has a raw file, together they cover every raw episode. Raises on failure.

    Only the one-line `episode_summary` of each file is read here for labels; no Layer 1 scoring and no test outcomes
    are used for anything but this count."""
    raw_dir = Path(raw_dir)
    cal, test = set(calibration_ids), set(test_ids)
    overlap = sorted(cal & test)
    if overlap:
        raise CalibrationError(f"calibration/test overlap: {overlap[:5]} ({len(overlap)} ids)")
    on_disk = {p.stem for p in raw_dir.glob("ep_*.jsonl")}
    missing = sorted((cal | test) - on_disk)
    if missing:
        raise CalibrationError(f"ids with no raw file: {missing[:5]}")
    unassigned = sorted(on_disk - (cal | test))
    if unassigned:
        raise CalibrationError(f"raw episodes in neither split: {unassigned[:5]}")
    return {"n_calibration": len(cal), "n_test": len(test), "n_raw": len(on_disk), "overlap": 0}


def assert_calibration_only(ids: Iterable[str], test_ids: Iterable[str]) -> None:
    leaked = sorted(set(ids) & set(test_ids))
    if leaked:
        raise CalibrationError(f"test-split ids passed to calibration (leakage): {leaked[:5]}")


def score_episode(episode_id: str, raw_dir: str | Path = RAW_DIR, config: Layer1Config | None = None) -> EpisodeRisk:
    records = read_jsonl(Path(raw_dir) / f"{episode_id}.jsonl")
    summary = next((r for r in records if r.get("type") == "episode_summary"), None)
    if summary is None:
        raise CalibrationError(f"{episode_id}: no episode_summary line")
    outcome = summary["outcome"]
    if outcome not in (*FAILURE_OUTCOMES, "success"):
        raise CalibrationError(f"{episode_id}: outcome {outcome!r} is not a task result")
    steps = [r for r in records if r.get("type") == "step"]
    res = evaluate(steps, config=config, initial_observation=summary.get("initial_observation"))
    return EpisodeRisk(episode_id, outcome, outcome in FAILURE_OUTCOMES,
                       round(res.max_risk_score, ROUND), res.first_flag_step, len(res.steps))


def score_split(ids: Sequence[str], test_ids: Sequence[str] = (), raw_dir: str | Path = RAW_DIR,
                config: Layer1Config | None = None) -> list[EpisodeRisk]:
    """Score calibration episodes. Refuses any id that is also in `test_ids`."""
    assert_calibration_only(ids, test_ids)
    cfg = config or load_config()
    return [score_episode(i, raw_dir, cfg) for i in ids]


def achievable_levels(weights: dict[str, float]) -> list[float]:
    """Every distinct per-step risk score Layer 1 can output (one per set of fired rules), ascending, incl. 0.0.
    Two thresholds between the same pair of adjacent levels behave identically."""
    levels = set()
    for r in range(len(RULE_IDS) + 1):
        for combo in itertools.combinations(RULE_IDS, r):
            levels.add(round(combine_scores(combo, weights)[0], ROUND))
    return sorted(levels)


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


def threshold_table(episodes: Sequence[EpisodeRisk], weights: dict[str, float], alpha: float = 0.05) -> list[dict]:
    """One row per candidate threshold. Candidates = every non-zero achievable score level (alarm iff episode risk
    reaches that level). Every other threshold in (0, 1] equals one of these rows, or the 'never alarms' row
    (threshold above the highest level). Threshold 0 is excluded: it would flag every step (Layer1Config forbids it)."""
    levels = [x for x in achievable_levels(weights) if x > 0]
    rows = [evaluate_threshold(episodes, t, alpha) for t in levels]
    top = max(levels)
    if top < 1.0:  # threshold 1.0 is above every achievable level here, so it shows the "never alarms" end
        rows.append(evaluate_threshold(episodes, 1.0, alpha) | {"note": "above highest level: never alarms"})
    return rows


def equivalent_interval(threshold: float, weights: dict[str, float]) -> tuple[float, float | None]:
    """(lower_exclusive, upper_inclusive) range of thresholds that behave identically to `threshold`.
    t in (prev_level, level] all give 'alarm iff risk >= level'. Returns upper=None above the top level."""
    levels = achievable_levels(weights)
    prev = max((x for x in levels if x < threshold - 1e-12), default=0.0)
    upper = min((x for x in levels if x >= threshold - 1e-12), default=None)
    return prev, upper


def min_detectable_bounds(n_failure: int, n_success: int, alpha: float = 0.05) -> dict:
    """Best possible 95% CP bounds given only the split sizes (a perfect detector). Pure arithmetic, no data."""
    return {
        "recall_lower_if_all_failures_flagged": clopper_pearson(n_failure, n_failure, alpha)[0],
        "false_alarm_upper_if_zero_false_alarms": clopper_pearson(0, n_success, alpha)[1],
    }
