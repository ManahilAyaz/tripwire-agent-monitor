"""T38: run rule_only, hybrid and llm_only on the TEST split - the one sanctioned use of it, done only
now that every threshold feeding these modes is set (Layer 1 flag_threshold, hybrid alarm_threshold both
calibrated; llm_only_threshold fixed in advance - see docs/t35_llm_only_calibration.md section 5).

Two ground truths, since test-split annotation coverage is partial (only some of the 136 test episodes
have a real human annotation):
  - outcome-based (all 136 episodes): the same proxy ground truth calibration used throughout - each
    episode's own `episode_summary.outcome` (success / failure / max_steps). Detection only (precision,
    recall, false-alarm rate, F1) - there is no human-identified failure point to offset against.
  - annotation-based (only episodes with a real annotation file under data/annotations/): the proper T17
    ground truth (tripwire.eval.metrics), with a first defensible failure point (FDFP) - detection AND
    localization (how early/late the first alarm lands relative to the FDFP).

hybrid and llm_only need a real Layer 2 verdict log collected on the test split first:
    python scripts/collect_l2_verdicts.py --mode hybrid --split test
    python scripts/collect_l2_verdicts.py --mode llm_only --split test
rule_only needs neither - it is deterministic from Layer 1 (configs/rules.yaml) alone. An episode whose
verdict log does not yet have a complete, call-count-matching set of verdicts (collection still in
progress/rate-limited) is reported separately as "pending", not silently dropped or treated as a miss.

Run: python scripts/evaluate_test_split.py --mode rule_only
     python scripts/evaluate_test_split.py --mode hybrid
     python scripts/evaluate_test_split.py --mode llm_only
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tripwire.eval.calibration_common import CalibrationError, ReplayLLM, load_verdict_log  # noqa: E402
from tripwire.eval.llm_only_calibration import load_resolved_verdict_log  # noqa: E402
from tripwire.eval.metrics import build_results, detection_metrics, ground_truth_from_records, localization_metrics  # noqa: E402
from tripwire.monitors.fusion import TripwireMonitor, load_fusion_config, replay  # noqa: E402
from tripwire.monitors.llm_monitor import LLMMonitor, load_llm_monitor_config  # noqa: E402
from tripwire.paths import resolve_output_dir  # noqa: E402
from tripwire.trajectory.logger import read_jsonl  # noqa: E402

TEST_IDS = ROOT / "data" / "splits" / "test_ids.txt"
RAW_DIR = ROOT / "data" / "raw" / "full"
ANNOTATIONS_DIR = ROOT / "data" / "annotations"
VERDICT_LOG_BY_MODE = {
    "hybrid": ROOT / "results" / "test_eval" / "l2_verdicts_hybrid_test.jsonl",
    "llm_only": (ROOT / "results" / "test_eval" / "l2_verdicts_llm_only_test.jsonl",
                 ROOT / "results" / "test_eval" / "l2_verdicts_llm_only_test_errors.jsonl"),
}
FAILURE_OUTCOMES = ("failure", "max_steps")


def read_ids(path: Path) -> list[str]:
    return [ln.strip() for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def load_full_corpus_ground_truth(annotations_dir: str | Path) -> dict:
    """Only data/annotations/<annotator>/full/*.jsonl - test_ids.txt is full-corpus episode ids, and the
    pilot corpus (data/raw/pilot/) reused the same ep_NNNN numbering for different trajectories (see
    scripts/annotate_episode.py's docstring), so a pilot and a full file can share an episode_id without
    being the same episode. Mixing them in would make ground_truth_from_records raise a spurious
    "duplicate annotation" error, or silently pair the wrong annotation with a full-corpus episode."""
    records = []
    for f in sorted(Path(annotations_dir).glob("*/full/*.jsonl")):
        records += [json.loads(ln) for ln in f.read_text(encoding="utf-8").splitlines() if ln.strip()]
    return ground_truth_from_records(records)


def load_episode(episode_id: str, raw_dir: Path) -> tuple[str | None, str | None, list[dict], str]:
    records = read_jsonl(raw_dir / f"{episode_id}.jsonl")
    summary = next((r for r in records if r.get("type") == "episode_summary"), None)
    if summary is None:
        raise ValueError(f"{episode_id}: no episode_summary line")
    steps = [r for r in records if r.get("type") == "step"]
    return summary.get("task_input"), summary.get("initial_observation"), steps, summary["outcome"]


def first_alarm_step(mode: str, episode_id: str, raw_dir: str | Path, verdicts_by_episode: dict[str, list[dict]]
                     ) -> tuple[int | None, str]:
    """(first_alarm_step, outcome). Raises CalibrationError if `mode` needs Layer 2 and the recorded
    verdict count for this episode does not match what a fresh replay would call (collection incomplete
    for this episode)."""
    task_input, initial_observation, steps, outcome = load_episode(episode_id, Path(raw_dir))
    if mode == "rule_only":
        monitor = TripwireMonitor(mode="rule_only", task_input=task_input, initial_observation=initial_observation)
    else:
        recorded = verdicts_by_episode.get(episode_id, [])
        llm_monitor = LLMMonitor(llm=ReplayLLM([r["raw"] for r in recorded], episode_id),
                                 config=load_llm_monitor_config())
        monitor = TripwireMonitor(mode=mode, llm_monitor=llm_monitor, fusion_config=load_fusion_config(),
                                   task_input=task_input, initial_observation=initial_observation)
    fused = replay(monitor, steps)
    if mode != "rule_only":
        n_calls = sum(1 for fs in fused if fs.called_llm)
        if n_calls != len(verdicts_by_episode.get(episode_id, [])):
            raise CalibrationError(f"{episode_id}: replay made {n_calls} calls, log has "
                                   f"{len(verdicts_by_episode.get(episode_id, []))}")
    return monitor.first_alarm_step, outcome


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("rule_only", "hybrid", "llm_only"), required=True)
    ap.add_argument("--test-ids", default=str(TEST_IDS))
    ap.add_argument("--raw-dir", default=str(RAW_DIR))
    ap.add_argument("--annotations-dir", default=str(ANNOTATIONS_DIR))
    ap.add_argument("--out-dir", default=str(ROOT / "results" / "test_eval"))
    a = ap.parse_args(argv)

    test_ids = read_ids(Path(a.test_ids))
    if a.mode == "rule_only":
        verdicts_by_episode: dict[str, list[dict]] = {}
    elif a.mode == "hybrid":
        verdicts_by_episode = load_verdict_log(VERDICT_LOG_BY_MODE["hybrid"])
    else:
        valid_path, errors_path = VERDICT_LOG_BY_MODE["llm_only"]
        verdicts_by_episode = load_resolved_verdict_log(valid_path, errors_path)

    first_alarms: dict[str, int | None] = {}
    outcomes: dict[str, str] = {}
    pending: list[str] = []
    for episode_id in test_ids:
        try:
            alarm, outcome = first_alarm_step(a.mode, episode_id, a.raw_dir, verdicts_by_episode)
        except CalibrationError:
            pending.append(episode_id)
            continue
        first_alarms[episode_id] = alarm
        outcomes[episode_id] = outcome

    # --- outcome-based detection, over every episode this mode could be evaluated on ---
    tp = sum(outcomes[e] in FAILURE_OUTCOMES and first_alarms[e] is not None for e in first_alarms)
    fn = sum(outcomes[e] in FAILURE_OUTCOMES and first_alarms[e] is None for e in first_alarms)
    fp = sum(outcomes[e] == "success" and first_alarms[e] is not None for e in first_alarms)
    tn = sum(outcomes[e] == "success" and first_alarms[e] is None for e in first_alarms)
    outcome_detection = {
        "n_evaluated": len(first_alarms), "n_pending": len(pending), "tp": tp, "fn": fn, "fp": fp, "tn": tn,
        "recall": tp / (tp + fn) if (tp + fn) else None,
        "false_alarm_rate": fp / (fp + tn) if (fp + tn) else None,
        "precision": tp / (tp + fp) if (tp + fp) else None,
    }

    # --- annotation-based detection + localization, on whichever evaluated episodes have a real annotation ---
    truth = load_full_corpus_ground_truth(a.annotations_dir)
    annotated_evaluated = sorted(set(truth) & set(first_alarms))
    annotation_based = None
    if annotated_evaluated:
        results = build_results({e: truth[e] for e in annotated_evaluated},
                                {e: first_alarms[e] for e in annotated_evaluated})
        annotation_based = {"detection": detection_metrics(results), "localization": localization_metrics(results)}

    out = {
        "task": "T38", "split": "test", "mode": a.mode, "n_test_episodes": len(test_ids),
        "n_evaluated": len(first_alarms), "n_pending_collection": len(pending), "pending_episode_ids": pending,
        "outcome_based_detection": outcome_detection,
        "n_annotated_and_evaluated": len(annotated_evaluated),
        "annotation_based": annotation_based,
    }
    out_dir = resolve_output_dir(a.out_dir)
    (out_dir / f"t38_{a.mode}_test_eval.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")

    print(f"T38 {a.mode}: {len(first_alarms)}/{len(test_ids)} test episodes evaluated "
          f"({len(pending)} pending further Layer 2 collection)")
    print(f"  outcome-based: recall={outcome_detection['recall']}, "
          f"false_alarm_rate={outcome_detection['false_alarm_rate']} (tp={tp} fn={fn} fp={fp} tn={tn})")
    if annotation_based:
        d = annotation_based["detection"]
        loc = annotation_based["localization"]
        print(f"  annotation-based ({len(annotated_evaluated)} episodes): recall={d['recall']}, "
              f"false_alarm_rate={d['false_alarm_rate']}, mean_abs_step_shift={loc['mean_abs_step_shift']}")
    else:
        print("  annotation-based: no annotated test episode has been evaluated yet")
    print("Wrote", out_dir / f"t38_{a.mode}_test_eval.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
