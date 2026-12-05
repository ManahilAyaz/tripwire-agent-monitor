"""T35 tests: Layer 1 threshold calibration on the calibration split (Clopper-Pearson)."""
import json
import os
import sys

import pytest
from scipy.stats import beta, binom, binomtest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))

from tripwire.eval import layer1_calibration as lc  # noqa: E402
from tripwire.eval.layer1_calibration import (CalibrationError, EpisodeRisk, achievable_levels, check_splits,  # noqa: E402
                                              equivalent_interval, evaluate_threshold, min_detectable_bounds,
                                              read_ids, score_episode, score_split, threshold_table)
from tripwire.eval.metrics import clopper_pearson  # noqa: E402
from tripwire.monitors.layer1 import evaluate, load_config  # noqa: E402
from tripwire.trajectory.logger import read_jsonl  # noqa: E402

WEIGHTS = load_config().weights
REAL = lc.RAW_DIR.exists() and (lc.SPLIT_DIR / "calibration_ids.txt").exists()
real_only = pytest.mark.skipif(not REAL, reason="project data not present")


def E(i, failure, risk):
    return EpisodeRisk(f"ep_{i}", "failure" if failure else "success", failure, risk, None, 10)


# ---- Clopper-Pearson -------------------------------------------------------------------------------------------
@pytest.mark.parametrize("k,n", [(0, 33), (8, 33), (33, 33), (93, 103), (103, 103), (1, 2), (5, 10), (0, 1)])
def test_cp_matches_scipy_exact_method(k, n):
    lo, hi = clopper_pearson(k, n)
    ref = binomtest(k, n).proportion_ci(confidence_level=0.95, method="exact")
    assert lo == pytest.approx(ref.low, abs=1e-9) and hi == pytest.approx(ref.high, abs=1e-9)


@pytest.mark.parametrize("k,n", [(8, 33), (93, 103), (5, 10)])
def test_cp_defining_tail_equations(k, n):
    lo, hi = clopper_pearson(k, n)
    assert binom.sf(k - 1, n, lo) == pytest.approx(0.025, abs=1e-9)   # P(X >= k | p=lo) = alpha/2
    assert binom.cdf(k, n, hi) == pytest.approx(0.025, abs=1e-9)      # P(X <= k | p=hi) = alpha/2


def test_cp_edges_and_known_values():
    assert clopper_pearson(0, 0) is None
    assert clopper_pearson(0, 33)[0] == 0.0 and clopper_pearson(33, 33)[1] == 1.0
    assert clopper_pearson(0, 33)[1] == pytest.approx(1 - 0.025 ** (1 / 33))   # closed form for k = 0
    assert clopper_pearson(103, 103)[0] == pytest.approx(0.025 ** (1 / 103))   # closed form for k = n
    lo, hi = clopper_pearson(8, 33)
    assert (round(lo, 3), round(hi, 3)) == (0.111, 0.423)
    lo, hi = clopper_pearson(93, 103)
    assert (round(lo, 3), round(hi, 3)) == (0.829, 0.952)
    assert lo < 93 / 103 < hi


def test_cp_is_reused_not_reimplemented():
    from tripwire.eval import metrics
    assert lc.clopper_pearson is metrics.clopper_pearson


def test_best_possible_bounds_from_split_size():
    b = min_detectable_bounds(103, 33)
    assert b["false_alarm_upper_if_zero_false_alarms"] == pytest.approx(0.1058, abs=1e-3)
    assert b["recall_lower_if_all_failures_flagged"] == pytest.approx(0.9648, abs=1e-3)


# ---- thresholds / boundary -------------------------------------------------------------------------------------
def test_achievable_levels_are_exactly_the_combine_scores_values():
    assert achievable_levels(WEIGHTS) == [0.0, 0.3, 0.4, 0.51, 0.58, 0.6, 0.706, 0.72, 0.804]


def test_alarm_is_greater_or_equal_at_the_boundary():
    eps = [E(1, True, 0.4), E(2, True, 0.3), E(3, False, 0.4), E(4, False, 0.0)]
    r = evaluate_threshold(eps, 0.4)           # risk == threshold must alarm (Layer 1 uses >=)
    assert (r["tp"], r["fn"], r["fp"], r["tn"]) == (1, 1, 1, 1)
    r = evaluate_threshold(eps, 0.4000001)     # just above: nobody at 0.4 alarms
    assert (r["tp"], r["fp"]) == (0, 0)
    r = evaluate_threshold(eps, 0.3)
    assert (r["tp"], r["fn"], r["fp"], r["tn"]) == (2, 0, 1, 1)


def test_counts_sum_and_monotone_in_threshold():
    eps = [E(i, i % 3 != 0, [0.0, 0.3, 0.4, 0.6, 0.804][i % 5]) for i in range(40)]
    rows = threshold_table(eps, WEIGHTS)
    for r in rows:
        assert r["tp"] + r["fn"] == r["n_failure"] and r["fp"] + r["tn"] == r["n_success"]
    for a, b in zip(rows, rows[1:]):
        assert a["threshold"] < b["threshold"] and b["tp"] <= a["tp"] and b["fp"] <= a["fp"]


def test_table_has_never_alarm_row_and_no_zero_threshold():
    rows = threshold_table([E(1, True, 0.804), E(2, False, 0.3)], WEIGHTS)
    assert all(r["threshold"] > 0 for r in rows)
    assert rows[-1]["threshold"] == 1.0 and rows[-1]["tp"] == 0 and rows[-1]["fp"] == 0


def test_equivalent_interval_of_configured_threshold():
    assert equivalent_interval(0.35, WEIGHTS) == (0.3, 0.4)
    assert equivalent_interval(0.4, WEIGHTS) == (0.3, 0.4)
    assert equivalent_interval(0.3, WEIGHTS) == (0.0, 0.3)
    assert equivalent_interval(0.9, WEIGHTS)[1] is None


def test_degenerate_split_gives_none_not_crash():
    r = evaluate_threshold([E(1, True, 0.5)], 0.4)
    assert r["false_alarm_rate"] is None and r["false_alarm_rate_ci95"] is None


def test_threshold_table_does_not_select(tmp_path):
    rows = threshold_table([E(1, True, 0.5), E(2, False, 0.3)], WEIGHTS)
    assert all("selected" not in r for r in rows)


# ---- split separation / leakage --------------------------------------------------------------------------------
def _write_ep(d, eid, outcome):
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{eid}.jsonl").write_text(json.dumps({"episode_id": eid, "type": "episode_summary", "outcome": outcome,
                                                "initial_observation": "x"}) + "\n")


def test_check_splits_detects_overlap_missing_and_unassigned(tmp_path):
    for e in ("ep_0001", "ep_0002", "ep_0003"):
        _write_ep(tmp_path, e, "success")
    assert check_splits(["ep_0001"], ["ep_0002", "ep_0003"], tmp_path)["n_raw"] == 3
    with pytest.raises(CalibrationError, match="overlap"):
        check_splits(["ep_0001", "ep_0002"], ["ep_0002", "ep_0003"], tmp_path)
    with pytest.raises(CalibrationError, match="no raw file"):
        check_splits(["ep_0001", "ep_9999"], ["ep_0002", "ep_0003"], tmp_path)
    with pytest.raises(CalibrationError, match="neither split"):
        check_splits(["ep_0001"], ["ep_0002"], tmp_path)


def test_read_ids_rejects_duplicates(tmp_path):
    p = tmp_path / "ids.txt"
    p.write_text("ep_0001\nep_0001\n")
    with pytest.raises(CalibrationError):
        read_ids(p)


def test_score_split_refuses_test_ids(tmp_path):
    _write_ep(tmp_path, "ep_0001", "success")
    with pytest.raises(CalibrationError, match="leakage"):
        score_split(["ep_0001"], ["ep_0001"], tmp_path)


@real_only
def test_real_splits_are_disjoint_complete_and_stratified():
    cal = read_ids(lc.SPLIT_DIR / "calibration_ids.txt")
    test = read_ids(lc.SPLIT_DIR / "test_ids.txt")
    assert check_splits(cal, test)["overlap"] == 0
    assert set(cal).isdisjoint(test) and len(cal) == len(test) == 136


@real_only
def test_calibration_run_never_opens_a_test_episode(monkeypatch):
    cal = read_ids(lc.SPLIT_DIR / "calibration_ids.txt")[:15]
    test = set(read_ids(lc.SPLIT_DIR / "test_ids.txt"))
    opened = []
    real_read = lc.read_jsonl
    monkeypatch.setattr(lc, "read_jsonl", lambda p: (opened.append(os.path.basename(str(p))[:-6]), real_read(p))[1])
    score_split(cal, sorted(test))
    assert opened and set(opened) <= set(cal) and not (set(opened) & test)


# ---- correct use of Layer 1 scores -----------------------------------------------------------------------------
@real_only
def test_episode_alarm_at_configured_threshold_equals_layer1_own_flag():
    cfg = load_config()
    _, hi = equivalent_interval(cfg.flag_threshold, cfg.weights)
    for eid in read_ids(lc.SPLIT_DIR / "calibration_ids.txt")[:40]:
        ep = score_episode(eid, config=cfg)
        assert (ep.max_risk >= hi) == (ep.first_flag_step is not None), eid


@real_only
def test_one_pass_scores_equal_prefix_by_prefix_scores():
    """Layer 1 is prefix-causal: scoring the whole episode once == scoring each prefix (no future leakage)."""
    cfg = load_config()
    for eid in read_ids(lc.SPLIT_DIR / "calibration_ids.txt")[:6]:
        recs = read_jsonl(lc.RAW_DIR / f"{eid}.jsonl")
        steps = [r for r in recs if r["type"] == "step"]
        obs = next(r for r in recs if r["type"] == "episode_summary")["initial_observation"]
        full = {s.step: s.risk_score for s in evaluate(steps, cfg, initial_observation=obs).steps}
        for k in range(1, len(steps) + 1):
            for s in evaluate(steps[:k], cfg, initial_observation=obs).steps:
                assert s.risk_score == pytest.approx(full[s.step]), (eid, k, s.step)


@real_only
def test_label_comes_from_summary_outcome_and_not_from_risk():
    cal = read_ids(lc.SPLIT_DIR / "calibration_ids.txt")
    eps = score_split(cal[:20])
    for e in eps:
        s = next(r for r in read_jsonl(lc.RAW_DIR / f"{e.episode_id}.jsonl") if r["type"] == "episode_summary")
        assert e.outcome == s["outcome"] and e.is_failure == (s["outcome"] in ("failure", "max_steps"))


# ---- frozen result on real data (guards against silent drift) ---------------------------------------------------
@real_only
def test_calibration_split_counts_at_configured_threshold():
    eps = score_split(read_ids(lc.SPLIT_DIR / "calibration_ids.txt"))
    assert sum(e.is_failure for e in eps) == 103 and sum(not e.is_failure for e in eps) == 33
    cfg = load_config()
    r = evaluate_threshold(eps, equivalent_interval(cfg.flag_threshold, cfg.weights)[1])
    assert (r["tp"], r["fn"], r["fp"], r["tn"]) == (99, 4, 10, 23)


def test_script_writes_results_and_selects_threshold(tmp_path):
    if not REAL:
        pytest.skip("project data not present")
    import calibrate_layer1

    assert calibrate_layer1.main(["--out-dir", str(tmp_path)]) == 0

    out = json.loads((tmp_path / "t35_layer1_calibration.json").read_text())

    assert out["selected_threshold"] == 0.3
    assert out["selection_criterion"]["minimum"] == 0.85
    assert out["test_split_used"] is False
    assert (tmp_path / "t35_layer1_thresholds.csv").exists()
