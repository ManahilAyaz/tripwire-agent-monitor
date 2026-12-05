"""T35 calibration script: Layer 1 flag-threshold trade-off on the CALIBRATION split, with Clopper-Pearson intervals.

    python scripts/calibrate_layer1.py                 # writes results/calibration/t35_layer1_*.{json,csv}
    python scripts/calibrate_layer1.py --check-only    # only the T28 split checks

Uses T21 (Layer 1 scores, configs/rules.yaml) and T28 (data/splits). Opens calibration-split episode files only.
Selects the highest threshold whose 95% Clopper-Pearson recall lower bound
is at least 0.85. See docs/t35_layer1_calibration.md.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

from tripwire.eval.layer1_calibration import (RAW_DIR, SPLIT_DIR, ROOT, achievable_levels, check_splits,
                                              equivalent_interval, min_detectable_bounds, read_ids, score_split,
                                              threshold_table)
from tripwire.monitors.layer1 import load_config


def _fmt(x):
    return "n/a" if x is None else f"{x:.3f}"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", default=str(RAW_DIR))
    ap.add_argument("--split-dir", default=str(SPLIT_DIR))
    ap.add_argument("--out-dir", default=str(ROOT / "results" / "calibration"))
    ap.add_argument("--check-only", action="store_true")
    a = ap.parse_args(argv)

    cal_ids = read_ids(Path(a.split_dir) / "calibration_ids.txt")
    test_ids = read_ids(Path(a.split_dir) / "test_ids.txt")
    print("split check:", check_splits(cal_ids, test_ids, a.raw_dir))
    if a.check_only:
        return 0

    cfg = load_config()
    eps = score_split(cal_ids, test_ids, a.raw_dir, cfg)
    n_f = sum(e.is_failure for e in eps)
    n_s = len(eps) - n_f
    table = threshold_table(eps, cfg.weights)
    lo, hi = equivalent_interval(cfg.flag_threshold, cfg.weights)
    # T35 selection criterion: highest threshold with 95% CP recall lower bound >= 0.85
    min_recall_lower_bound = 0.85
    eligible = [
        r for r in table
        if r["recall_ci95"] is not None
        and r["recall_ci95"][0] >= min_recall_lower_bound
    ]
    selected = max(eligible, key=lambda r: r["threshold"]) if eligible else None

    # the configured threshold must reproduce Layer 1's own episode-level flag
    current = next(r for r in table if r["threshold"] == hi)
    own_flag = {e.episode_id: e.first_flag_step is not None for e in eps}
    assert all((e.max_risk >= hi) == own_flag[e.episode_id] for e in eps), "table disagrees with Layer 1 flags"

    out = {
        "task": "T35", "split": "calibration", "n_episodes": len(eps), "n_failure": n_f, "n_success": n_s,
        "test_split_used": False, "layer": "layer1 only (no Layer 2, no Gemini, no fusion)",
        "layer1_weights": dict(cfg.weights), "configured_flag_threshold": cfg.flag_threshold,
        "configured_threshold_equivalent_to_levels": {"above": lo, "up_to_and_including": hi},
        "achievable_risk_levels": achievable_levels(cfg.weights),
        "best_possible_bounds_given_split_size": min_detectable_bounds(n_f, n_s),
                "selection_criterion": {
            "metric": "95% Clopper-Pearson lower confidence bound on recall",
            "minimum": min_recall_lower_bound,
            "rule": "Select the highest qualifying threshold"
        },
        "selected_threshold": selected["threshold"] if selected else None,
        "selection_note": (
            f"Selected the highest threshold with a 95% CP recall lower bound >= "
            f"{min_recall_lower_bound}."
            if selected else
            f"No threshold has a 95% CP recall lower bound >= {min_recall_lower_bound}."
        ),
        "thresholds": table,
        "episodes": [{"episode_id": e.episode_id, "outcome": e.outcome, "max_risk": e.max_risk,
                      "first_flag_step_at_configured_threshold": e.first_flag_step} for e in eps],
    }
    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "t35_layer1_calibration.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    with (out_dir / "t35_layer1_thresholds.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["threshold", "tp", "fn", "fp", "tn", "recall", "recall_ci_lo", "recall_ci_hi",
                    "false_alarm_rate", "far_ci_lo", "far_ci_hi", "precision", "note"])
        for r in table:
            rc, fc = r["recall_ci95"], r["false_alarm_rate_ci95"]
            w.writerow([r["threshold"], r["tp"], r["fn"], r["fp"], r["tn"], r["recall"], rc[0], rc[1],
                        r["false_alarm_rate"], fc[0], fc[1], r["precision"], r.get("note", "")])

    print(f"calibration split: {len(eps)} episodes ({n_f} failure, {n_s} success); configured flag_threshold "
          f"{cfg.flag_threshold} behaves as the {hi} level")
    print(f"{'thr':>6} {'TP':>4} {'FN':>4} {'FP':>3} {'TN':>3}  {'recall [95% CP]':<26} {'false-alarm [95% CP]':<26}")
    for r in table:
        rc, fc = r["recall_ci95"], r["false_alarm_rate_ci95"]
        mark = "  <- current config" if r["threshold"] == hi else ""
        print(f"{r['threshold']:>6.3f} {r['tp']:>4} {r['fn']:>4} {r['fp']:>3} {r['tn']:>3}  "
              f"{_fmt(r['recall'])} [{rc[0]:.3f},{rc[1]:.3f}]   {_fmt(r['false_alarm_rate'])} [{fc[0]:.3f},{fc[1]:.3f}]{mark}")
    if selected:
        rc = selected["recall_ci95"]
        print(f"Selection criterion: 95% CP recall lower bound >= {min_recall_lower_bound:.2f}")
        print(f"Selected threshold: {selected['threshold']:.3f}")
        print(f"Recall: {selected['recall']:.3f} [{rc[0]:.3f}, {rc[1]:.3f}]")
        print(f"False-alarm rate: {selected['false_alarm_rate']:.3f}")
    else:
        print(f"No threshold satisfies the recall lower bound >= {min_recall_lower_bound:.2f}")

    print("Wrote", out_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
