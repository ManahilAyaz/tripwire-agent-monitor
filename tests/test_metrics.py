import json

import pytest

from tripwire.eval.metrics import (EpisodeResult, build_results, clopper_pearson, detection_metrics, evaluate,
                                   ground_truth_from_records, load_ground_truth, localization_metrics)


def R(eid, fail, fdfp=None, alarm=None, rec=False):
    return EpisodeResult(eid, fail, fdfp, alarm, rec)


def ep(eid, label, patterns=()):
    return {"record_type": "episode_annotation", "episode_id": eid, "episode_label": label, "patterns": list(patterns)}


def pat(fdfp, recovered=False):
    return {"pattern_id": "p", "category_id": "TX-03", "first_defensible_failure_point": fdfp, "recovered": recovered}


def test_detection_counts_and_rates():
    rs = [R("f1", True, 5, 5), R("f2", True, 6, 9), R("f3", True, 4, 3), R("f4", True, 8, None),
          R("s1", False, alarm=7), R("s2", False), R("s3", False), R("s4", False), R("s5", False)]
    d = detection_metrics(rs)
    assert (d["tp"], d["fn"], d["fp"], d["tn"]) == (3, 1, 1, 4)
    assert d["precision"] == d["recall"] == d["f1"] == 0.75
    assert d["false_alarm_rate"] == pytest.approx(0.2)
    assert d["n_failure"] == 4 and d["n_success"] == 5


def test_no_alarms_at_all():
    d = detection_metrics([R("f1", True, 5), R("s1", False)])
    assert d["precision"] is None and d["recall"] == 0.0 and d["f1"] == 0.0 and d["false_alarm_rate"] == 0.0


def test_empty_and_one_sided_sets_do_not_divide_by_zero():
    d = detection_metrics([])
    assert d["precision"] is None and d["recall"] is None and d["f1"] is None and d["recall_ci95"] is None
    only_success = detection_metrics([R("s1", False, alarm=2)])
    assert only_success["recall"] is None and only_success["false_alarm_rate"] == 1.0


def test_localization_offsets_and_tolerances():
    rs = [R("a", True, 5, 5), R("b", True, 6, 4), R("c", True, 4, 5), R("d", True, 8, None)]
    m = localization_metrics(rs)
    assert (m["n_evaluated"], m["n_detected"]) == (4, 3)
    assert (m["n_early"], m["n_exact"], m["n_late"]) == (1, 1, 1)
    assert m["step_accuracy_within_0"] == 0.25       # missed episode counts as wrong
    assert m["step_accuracy_within_1"] == 0.5
    assert m["step_accuracy_within_2"] == 0.75
    assert m["mean_abs_step_shift"] == pytest.approx(1.0)
    assert m["mean_offset"] == pytest.approx(-1 / 3) and m["median_offset"] == 0


def test_failure_without_fdfp_counts_in_detection_not_localisation():
    rs = [R("a", True, None, 5), R("b", True, 4, 4)]
    assert detection_metrics(rs)["tp"] == 2
    m = localization_metrics(rs)
    assert m["n_failure_without_fdfp"] == 1 and m["n_evaluated"] == 1


def test_no_failure_episodes_gives_none_not_crash():
    m = localization_metrics([R("s", False)])
    assert m["n_evaluated"] == 0 and m["step_accuracy_within_0"] is None and m["mean_offset"] is None


def test_false_alarms_on_recovered_successes_are_counted():
    d = detection_metrics([R("s1", False, alarm=3, rec=True), R("s2", False, rec=True), R("s3", False, alarm=2)])
    assert d["n_success_with_recovered_pattern"] == 2 and d["alarms_on_recovered_success"] == 1 and d["fp"] == 2


def test_clopper_pearson_known_values():
    assert clopper_pearson(0, 0) is None
    lo, hi = clopper_pearson(9, 9)
    assert lo == pytest.approx(0.025 ** (1 / 9), abs=1e-6) and hi == 1.0
    assert clopper_pearson(0, 9)[0] == 0.0
    lo, hi = clopper_pearson(5, 10)
    assert 0.18 < lo < 0.20 and 0.80 < hi < 0.82     # published exact interval for 5/10 is about (0.187, 0.813)


def test_ground_truth_uses_earliest_unrecovered_fdfp_and_ignores_recovered():
    gt = ground_truth_from_records([
        ep("e1", "failure", [pat(12, recovered=True), pat(30), pat(25)]),
        ep("e2", "success", [pat(None, recovered=True)]),
        ep("e3", "failure", []),
        ep("e4", "inconclusive"),
        {"record_type": "step_annotation", "episode_id": "e1", "step": 3},
    ])
    assert set(gt) == {"e1", "e2", "e3"}
    assert gt["e1"].fdfp == 25 and gt["e1"].is_failure and gt["e1"].has_recovered_pattern
    assert not gt["e2"].is_failure and gt["e2"].fdfp is None and gt["e2"].has_recovered_pattern
    assert gt["e3"].is_failure and gt["e3"].fdfp is None


@pytest.mark.parametrize("records", [
    [ep("e1", "failure"), ep("e1", "failure")],                      # duplicate
    [ep("e1", "inconclusive"), ep("e1", "inconclusive")],            # duplicate, even if skipped
    [ep("e1", "success", [pat(4)])],                                 # success with a failure point
    [ep("e1", "maybe")],                                             # unknown label
])
def test_bad_annotations_are_rejected(records):
    with pytest.raises(ValueError):
        ground_truth_from_records(records)


def test_build_results_requires_monitor_output_for_every_annotated_episode():
    gt = ground_truth_from_records([ep("e1", "failure", [pat(5)]), ep("e2", "success")])
    with pytest.raises(ValueError):
        build_results(gt, {"e1": 5})
    rs = build_results(gt, {"e1": 5, "e2": None, "extra": 3})        # extra, unannotated episodes are ignored
    assert [r.episode_id for r in rs] == ["e1", "e2"] and rs[0].first_alarm == 5
    with pytest.raises(ValueError):
        build_results(gt, {"e1": 0, "e2": None})


def test_load_ground_truth_from_file_and_folder(tmp_path):
    (tmp_path / "ep_0001.jsonl").write_text(json.dumps(ep("ep_0001", "failure", [pat(7)])) + "\n", encoding="utf-8")
    (tmp_path / "ep_0002.jsonl").write_text(json.dumps(ep("ep_0002", "success")) + "\n\n", encoding="utf-8")
    assert set(load_ground_truth(tmp_path)) == {"ep_0001", "ep_0002"}
    assert set(load_ground_truth(tmp_path / "ep_0001.jsonl")) == {"ep_0001"}


def test_evaluate_is_json_serialisable_and_end_to_end():
    gt = ground_truth_from_records([ep("e1", "failure", [pat(5)]), ep("e2", "failure", [pat(9)]), ep("e3", "success")])
    out = evaluate(build_results(gt, {"e1": 6, "e2": None, "e3": None}))
    assert json.loads(json.dumps(out))["detection"]["recall"] == 0.5
    assert out["localization"]["step_accuracy_within_1"] == 0.5
