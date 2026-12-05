"""T35 (continued) calibration script: hybrid fused-risk alarm-threshold trade-off on the CALIBRATION
split, with Clopper-Pearson intervals, using the real Layer 2 verdict log collected by
scripts/collect_l2_verdicts.py.

    python scripts/collect_l2_verdicts.py              # once: real Gemini calls -> l2_verdicts_hybrid.jsonl
    python scripts/calibrate_hybrid.py                 # writes results/calibration/t35_hybrid_calibration.{json,csv}

Uses T21+T28 (Layer 1, the split) same as the Layer 1 calibration work, plus the real verdict log for Layer 2.
l2_weight, on_track_discount and verdict_ttl_steps are held at the configured fusion.yaml values (not swept);
only alarm_threshold is. Selects nothing: it reports every threshold choice, same stance as the Layer 1 work.
See docs/t35_hybrid_calibration.md.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

from tripwire.eval.hybrid_calibration import (RAW_DIR, ROOT, VERDICT_LOG, load_verdict_log, min_detectable_bounds,
                                              read_ids, score_split, threshold_candidates, threshold_table)
from tripwire.monitors.fusion import load_fusion_config
from tripwire.paths import resolve_output_dir


def _fmt(x):
    return "n/a" if x is None else f"{x:.3f}"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", default=str(RAW_DIR))
    ap.add_argument("--split-dir", default=str(ROOT / "data" / "splits"))
    ap.add_argument("--verdict-log", default=str(VERDICT_LOG))
    ap.add_argument("--out-dir", default=str(ROOT / "results" / "calibration"))
    a = ap.parse_args(argv)

    cal_ids = read_ids(Path(a.split_dir) / "calibration_ids.txt")
    test_ids = read_ids(Path(a.split_dir) / "test_ids.txt")
    verdicts_by_episode = load_verdict_log(a.verdict_log)
    n_recorded_calls = sum(len(v) for v in verdicts_by_episode.values())
    print(f"verdict log: {len(verdicts_by_episode)} episodes with at least one real Layer 2 call, "
          f"{n_recorded_calls} calls total")

    cfg = load_fusion_config()
    eps = score_split(cal_ids, verdicts_by_episode, test_ids, a.raw_dir, cfg)
    n_f = sum(e.is_failure for e in eps)
    n_s = len(eps) - n_f
    table = threshold_table(eps)
    levels = threshold_candidates(eps)
    # where the currently configured threshold sits among the achieved levels (same "equivalent level" idea
    # as the Layer 1 work: any threshold in (prev, this] behaves like `this`)
    current_level = next((lvl for lvl in levels if lvl >= cfg.alarm_threshold), levels[-1])
    current_row = next(r for r in table if r["threshold"] == current_level)

    out = {
        "task": "T35 (continued)", "split": "calibration", "n_episodes": len(eps), "n_failure": n_f,
        "n_success": n_s, "test_split_used": False,
        "layer": "hybrid fused risk (Layer 1 + real Layer 2 verdicts via fuse_hybrid)",
        "n_real_layer2_calls": n_recorded_calls,
        "fusion_config_held_fixed": {"l2_weight": cfg.l2_weight, "on_track_discount": cfg.on_track_discount,
                                      "verdict_ttl_steps": cfg.verdict_ttl_steps},
        "configured_alarm_threshold": cfg.alarm_threshold,
        "configured_threshold_behaves_as_level": current_level,
        "achieved_risk_levels": levels,
        "best_possible_bounds_given_split_size": min_detectable_bounds(n_f, n_s),
        "selected_threshold": None,
        "selection_note": "No target false-alarm rate, recall target or bound is specified in the repo, so no "
                          "threshold is selected. All choices are listed in `thresholds`.",
        "thresholds": table,
        "episodes": [{"episode_id": e.episode_id, "outcome": e.outcome, "max_risk": e.max_risk,
                      "n_layer2_calls": e.n_calls} for e in eps],
    }
    out_dir = resolve_output_dir(a.out_dir)
    (out_dir / "t35_hybrid_calibration.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    with (out_dir / "t35_hybrid_thresholds.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["threshold", "tp", "fn", "fp", "tn", "recall", "recall_ci_lo", "recall_ci_hi",
                    "false_alarm_rate", "far_ci_lo", "far_ci_hi", "precision"])
        for r in table:
            rc, fc = r["recall_ci95"], r["false_alarm_rate_ci95"]
            w.writerow([r["threshold"], r["tp"], r["fn"], r["fp"], r["tn"], r["recall"], rc[0], rc[1],
                        r["false_alarm_rate"], fc[0], fc[1], r["precision"]])

    print(f"calibration split: {len(eps)} episodes ({n_f} failure, {n_s} success); configured alarm_threshold "
          f"{cfg.alarm_threshold} behaves as the {current_level:.3f} level")
    print(f"{'thr':>8} {'TP':>4} {'FN':>4} {'FP':>3} {'TN':>3}  {'recall [95% CP]':<26} {'false-alarm [95% CP]':<26}")
    for r in table:
        rc, fc = r["recall_ci95"], r["false_alarm_rate_ci95"]
        mark = "  <- current config" if r["threshold"] == current_level else ""
        print(f"{r['threshold']:>8.3f} {r['tp']:>4} {r['fn']:>4} {r['fp']:>3} {r['tn']:>3}  "
              f"{_fmt(r['recall'])} [{rc[0]:.3f},{rc[1]:.3f}]   {_fmt(r['false_alarm_rate'])} [{fc[0]:.3f},{fc[1]:.3f}]{mark}")
    print("No threshold selected (no criterion specified). Wrote", out_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
