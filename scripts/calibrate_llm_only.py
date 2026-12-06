"""T35 (continued) calibration script: llm_only verdict-score alarm-threshold trade-off on the
CALIBRATION split, with Clopper-Pearson intervals, using the real Layer 2 verdict log collected by
scripts/collect_l2_verdicts.py --mode llm_only.

    python scripts/collect_l2_verdicts.py --mode llm_only   # once: real Gemini calls -> l2_verdicts_llm_only.jsonl
    python scripts/calibrate_llm_only.py                     # writes results/calibration/t35_llm_only_calibration.{json,csv}

Uses the calibration split (same ids as the Layer 1 and hybrid work), plus the real verdict log for
llm_only's periodic Layer 2 calls. l2_weight and verdict_ttl_steps are held at the configured
fusion.yaml values (not swept); only llm_only_threshold is. on_track_discount is unused in this mode
(fuse_hybrid is never called).

Selection (T35, see docs/t35_llm_only_calibration.md): same rule as the hybrid work - the proposal's
<=10% false-alarm target (95% CP) is checked for feasibility given this split's success count; if
infeasible, the fallback is to maximize Youden's J (recall - false_alarm_rate), ties within 0.01 broken
toward the higher threshold (calibration_common.select_by_youdens_j).
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

from tripwire.eval.llm_only_calibration import (ERRORS_LOG, RAW_DIR, ROOT, VERDICT_LOG, load_resolved_verdict_log,
                                                 min_detectable_bounds, read_ids, score_split, select_by_youdens_j,
                                                 threshold_candidates, threshold_table)
from tripwire.monitors.fusion import load_fusion_config
from tripwire.paths import resolve_output_dir


def _fmt(x):
    return "n/a" if x is None else f"{x:.3f}"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", default=str(RAW_DIR))
    ap.add_argument("--split-dir", default=str(ROOT / "data" / "splits"))
    ap.add_argument("--verdict-log", default=str(VERDICT_LOG))
    ap.add_argument("--errors-log", default=str(ERRORS_LOG))
    ap.add_argument("--out-dir", default=str(ROOT / "results" / "calibration"))
    a = ap.parse_args(argv)

    cal_ids = read_ids(Path(a.split_dir) / "calibration_ids.txt")
    test_ids = read_ids(Path(a.split_dir) / "test_ids.txt")
    verdicts_by_episode = load_resolved_verdict_log(a.verdict_log, a.errors_log)
    n_recorded_calls = sum(len(v) for v in verdicts_by_episode.values())
    n_valid_calls = sum(1 for v in verdicts_by_episode.values() for r in v if r.get("valid"))
    print(f"verdict log: {len(verdicts_by_episode)} episodes with at least one real Layer 2 call, "
          f"{n_recorded_calls} checkpoints total ({n_valid_calls} valid, {n_recorded_calls - n_valid_calls} "
          "resolved-but-invalid)")

    cfg = load_fusion_config()
    eps = score_split(cal_ids, verdicts_by_episode, test_ids, a.raw_dir, cfg)
    n_f = sum(e.is_failure for e in eps)
    n_s = len(eps) - n_f
    table = threshold_table(eps)
    levels = threshold_candidates(eps)
    # where the currently configured threshold sits among the achieved levels (same "equivalent level"
    # idea as the Layer 1 and hybrid work: any threshold in (prev, this] behaves like `this`)
    current_level = next((lvl for lvl in levels if lvl >= cfg.llm_only_threshold), levels[-1])
    current_row = next(r for r in table if r["threshold"] == current_level)
    bounds = min_detectable_bounds(n_f, n_s)
    selected_row = select_by_youdens_j(table, tie_margin=0.01)

    out = {
        "task": "T35 (continued)", "split": "calibration", "n_episodes": len(eps), "n_failure": n_f,
        "n_success": n_s, "test_split_used": False,
        "layer": "llm_only verdict score (l2_score via fusion.py, no Layer 1 risk mixed in)",
        "n_real_layer2_calls": n_recorded_calls,
        "fusion_config_held_fixed": {"l2_weight": cfg.l2_weight, "verdict_ttl_steps": cfg.verdict_ttl_steps},
        "configured_llm_only_threshold": cfg.llm_only_threshold,
        "configured_threshold_behaves_as_level": current_level,
        "achieved_risk_levels": levels,
        "best_possible_bounds_given_split_size": bounds,
        "proposal_target": {"metric": "false_alarm_rate", "max": 0.10, "confidence": "95% CP",
                            "feasible": bounds["false_alarm_upper_if_zero_false_alarms"] <= 0.10},
        "selection_criterion": {"metric": "Youden's J (recall - false_alarm_rate)",
                                "rule": "maximize; ties within 0.01 of the max broken toward the higher threshold",
                                "reason": "same rule as the hybrid alarm threshold (T35, see "
                                          "docs/t35_hybrid_calibration.md section 6)"},
        "selected_threshold": selected_row["threshold"],
        "selection_note": f"Selected threshold {selected_row['threshold']:.3f} by Youden's J "
                          f"(recall {selected_row['recall']:.3f} [CP {selected_row['recall_ci95'][0]:.3f}, "
                          f"{selected_row['recall_ci95'][1]:.3f}], false-alarm rate "
                          f"{selected_row['false_alarm_rate']:.3f} [CP {selected_row['false_alarm_rate_ci95'][0]:.3f}, "
                          f"{selected_row['false_alarm_rate_ci95'][1]:.3f}]). See "
                          "docs/t35_llm_only_calibration.md for the full reasoning.",
        "thresholds": table,
        "episodes": [{"episode_id": e.episode_id, "outcome": e.outcome, "max_risk": e.max_risk,
                      "n_layer2_calls": e.n_calls} for e in eps],
    }
    out_dir = resolve_output_dir(a.out_dir)
    (out_dir / "t35_llm_only_calibration.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    with (out_dir / "t35_llm_only_thresholds.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["threshold", "tp", "fn", "fp", "tn", "recall", "recall_ci_lo", "recall_ci_hi",
                    "false_alarm_rate", "far_ci_lo", "far_ci_hi", "precision"])
        for r in table:
            rc, fc = r["recall_ci95"], r["false_alarm_rate_ci95"]
            w.writerow([r["threshold"], r["tp"], r["fn"], r["fp"], r["tn"], r["recall"], rc[0], rc[1],
                        r["false_alarm_rate"], fc[0], fc[1], r["precision"]])

    print(f"calibration split: {len(eps)} episodes ({n_f} failure, {n_s} success); configured "
          f"llm_only_threshold {cfg.llm_only_threshold} behaves as the {current_level:.3f} level")
    print(f"{'thr':>8} {'TP':>4} {'FN':>4} {'FP':>3} {'TN':>3}  {'recall [95% CP]':<26} {'false-alarm [95% CP]':<26}")
    for r in table:
        rc, fc = r["recall_ci95"], r["false_alarm_rate_ci95"]
        mark = "  <- current config" if r["threshold"] == current_level else ""
        print(f"{r['threshold']:>8.3f} {r['tp']:>4} {r['fn']:>4} {r['fp']:>3} {r['tn']:>3}  "
              f"{_fmt(r['recall'])} [{rc[0]:.3f},{rc[1]:.3f}]   {_fmt(r['false_alarm_rate'])} [{fc[0]:.3f},{fc[1]:.3f}]{mark}")
    print(f"selected threshold {selected_row['threshold']:.3f} by Youden's J. Wrote", out_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
