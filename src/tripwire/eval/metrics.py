"""Evaluation metrics for Tripwire (T17).

Ground truth comes from the annotations (docs/annotation_guideline.md, section I). The monitor's output is the
log step at which it first raised an alarm (its decision after seeing steps 1..k). Everything uses the log's own
`step` numbers, the same numbers the annotators used for the first defensible failure point (FDFP).

Reported:
- detection (episode level): precision, recall, F1, false alarm rate, with Clopper-Pearson 95% intervals.
  Positive = episode_label "failure". An alarm anywhere in an episode counts as "predicted positive".
- localisation (failure episodes that have an FDFP): offset = first_alarm - FDFP.
  Negative = alarm before the FDFP (early), 0 = exact, positive = late. Reports exact/within-tolerance rates
  (a missed episode counts as wrong), mean absolute step shift and median offset over detected episodes.
Inconclusive episodes are left out. Failure episodes with no FDFP count in detection but not in localisation.
"""
from __future__ import annotations

import json
import statistics
from dataclasses import dataclass
from pathlib import Path

from scipy.stats import beta


@dataclass(frozen=True)
class GroundTruth:
    episode_id: str
    is_failure: bool
    fdfp: int | None                 # first defensible failure point (log step), None if there is none
    has_recovered_pattern: bool


@dataclass(frozen=True)
class EpisodeResult:
    episode_id: str
    is_failure: bool
    fdfp: int | None
    first_alarm: int | None          # log step of the first alarm, None if the monitor never alarmed
    has_recovered_pattern: bool


def clopper_pearson(k: int, n: int, alpha: float = 0.05) -> tuple[float, float] | None:
    """Exact two-sided (1 - alpha) interval for a proportion k/n. None if n == 0."""
    if n == 0:
        return None
    lo = 0.0 if k == 0 else float(beta.ppf(alpha / 2, k, n - k + 1))
    hi = 1.0 if k == n else float(beta.ppf(1 - alpha / 2, k + 1, n - k))
    return lo, hi


def ground_truth_from_records(records: list[dict]) -> dict[str, GroundTruth]:
    """Build ground truth from annotation records. Uses only `episode_annotation` records.

    The target FDFP is the earliest FDFP among patterns that were NOT recovered (guideline sections E, F).
    """
    truth: dict[str, GroundTruth] = {}
    seen: set[str] = set()
    for r in records:
        if r.get("record_type") != "episode_annotation":
            continue
        eid = r["episode_id"]
        if eid in seen:
            raise ValueError(f"duplicate episode annotation for {eid}; pass one annotator's (or adjudicated) set")
        seen.add(eid)
        label = r["episode_label"]
        if label == "inconclusive":
            continue
        if label not in ("success", "failure"):
            raise ValueError(f"unknown episode_label {label!r} for {eid}")
        patterns = r.get("patterns", [])
        fdfps = [p["first_defensible_failure_point"] for p in patterns
                 if not p.get("recovered") and p.get("first_defensible_failure_point") is not None]
        if label == "success" and fdfps:
            raise ValueError(f"{eid}: a success episode cannot have a failure point")
        truth[eid] = GroundTruth(eid, label == "failure", min(fdfps) if fdfps else None,
                                 any(p.get("recovered") for p in patterns))
    return truth


def load_ground_truth(path: str | Path) -> dict[str, GroundTruth]:
    """Read one annotation .jsonl file, or every .jsonl file in a folder (use the adjudicated folder)."""
    p = Path(path)
    files = sorted(p.glob("*.jsonl")) if p.is_dir() else [p]
    records = [json.loads(line) for f in files for line in f.read_text(encoding="utf-8").splitlines() if line.strip()]
    return ground_truth_from_records(records)


def build_results(truth: dict[str, GroundTruth], first_alarms: dict[str, int | None]) -> list[EpisodeResult]:
    """Join ground truth with the monitor's first alarm per episode. Every annotated episode needs an entry,
    so a partial monitor run cannot look better than it is."""
    missing = sorted(set(truth) - set(first_alarms))
    if missing:
        raise ValueError(f"no monitor output for annotated episodes: {missing[:5]}")
    out = []
    for eid, t in sorted(truth.items()):
        a = first_alarms[eid]
        if a is not None and a < 1:
            raise ValueError(f"{eid}: alarm step must be >= 1, got {a}")
        out.append(EpisodeResult(eid, t.is_failure, t.fdfp, a, t.has_recovered_pattern))
    return out


def _ratio(a: int, b: int) -> float | None:
    return a / b if b else None


def detection_metrics(results: list[EpisodeResult]) -> dict:
    tp = sum(r.is_failure and r.first_alarm is not None for r in results)
    fn = sum(r.is_failure and r.first_alarm is None for r in results)
    fp = sum(not r.is_failure and r.first_alarm is not None for r in results)
    tn = sum(not r.is_failure and r.first_alarm is None for r in results)
    rec = [r for r in results if not r.is_failure and r.has_recovered_pattern]
    return {
        "n_failure": tp + fn, "n_success": fp + tn, "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "precision": _ratio(tp, tp + fp),
        "recall": _ratio(tp, tp + fn),
        "f1": _ratio(2 * tp, 2 * tp + fp + fn),
        "false_alarm_rate": _ratio(fp, fp + tn),
        "recall_ci95": clopper_pearson(tp, tp + fn),
        "false_alarm_rate_ci95": clopper_pearson(fp, fp + tn),
        "n_success_with_recovered_pattern": len(rec),
        "alarms_on_recovered_success": sum(r.first_alarm is not None for r in rec),
    }


def localization_metrics(results: list[EpisodeResult], tolerances: tuple[int, ...] = (0, 1, 2)) -> dict:
    failures = [r for r in results if r.is_failure]
    targets = [r for r in failures if r.fdfp is not None]
    offsets = [r.first_alarm - r.fdfp for r in targets if r.first_alarm is not None]
    out = {
        "n_failure_without_fdfp": len(failures) - len(targets),
        "n_evaluated": len(targets),
        "n_detected": len(offsets),
        "n_early": sum(o < 0 for o in offsets),
        "n_exact": sum(o == 0 for o in offsets),
        "n_late": sum(o > 0 for o in offsets),
        "mean_abs_step_shift": statistics.mean(abs(o) for o in offsets) if offsets else None,
        "mean_offset": statistics.mean(offsets) if offsets else None,
        "median_offset": statistics.median(offsets) if offsets else None,
    }
    for t in tolerances:
        out[f"step_accuracy_within_{t}"] = _ratio(sum(abs(o) <= t for o in offsets), len(targets))
    return out


def evaluate(results: list[EpisodeResult], tolerances: tuple[int, ...] = (0, 1, 2)) -> dict:
    """All T17 metrics in one JSON-friendly dict."""
    return {"detection": detection_metrics(results), "localization": localization_metrics(results, tolerances)}
