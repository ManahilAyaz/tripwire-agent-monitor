import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
from make_annotation_sample import make_annotation_sample  # noqa: E402


def _summaries(success_ids, failure_ids):
    out = {}
    for episode_id in success_ids:
        out[episode_id] = {"episode_id": episode_id, "outcome": "success"}
    for episode_id in failure_ids:
        out[episode_id] = {"episode_id": episode_id, "outcome": "failure"}
    return out


def _test_ids(success_ids, failure_ids):
    return list(success_ids) + list(failure_ids)


def test_sample_covers_exactly_n_total_with_no_duplicates():
    success_ids = [f"ep_s{i:02d}" for i in range(33)]
    failure_ids = [f"ep_f{i:02d}" for i in range(103)]
    summaries = _summaries(success_ids, failure_ids)
    batches = make_annotation_sample(summaries, _test_ids(success_ids, failure_ids), seed=1)

    all_ids = [i for ids in batches.values() for i in ids]
    assert len(all_ids) == 80
    assert len(set(all_ids)) == 80


def test_sample_keeps_the_requested_failure_success_mix():
    success_ids = [f"ep_s{i:02d}" for i in range(33)]
    failure_ids = [f"ep_f{i:02d}" for i in range(103)]
    summaries = _summaries(success_ids, failure_ids)
    batches = make_annotation_sample(summaries, _test_ids(success_ids, failure_ids), seed=1)

    all_ids = [i for ids in batches.values() for i in ids]
    n_failure = sum(1 for i in all_ids if summaries[i]["outcome"] == "failure")
    n_success = sum(1 for i in all_ids if summaries[i]["outcome"] == "success")
    assert n_failure == 60
    assert n_success == 20


def test_sample_splits_evenly_across_annotators():
    success_ids = [f"ep_s{i:02d}" for i in range(33)]
    failure_ids = [f"ep_f{i:02d}" for i in range(103)]
    summaries = _summaries(success_ids, failure_ids)
    batches = make_annotation_sample(
        summaries, _test_ids(success_ids, failure_ids), annotators=("manahil", "aqsa", "kashmala"), seed=1
    )

    assert sorted(len(ids) for ids in batches.values()) == [26, 27, 27]
    for ids in batches.values():
        n_failure = sum(1 for i in ids if summaries[i]["outcome"] == "failure")
        assert n_failure == 20


def test_sample_is_deterministic_for_a_fixed_seed():
    success_ids = [f"ep_s{i:02d}" for i in range(33)]
    failure_ids = [f"ep_f{i:02d}" for i in range(103)]
    summaries = _summaries(success_ids, failure_ids)
    test_ids = _test_ids(success_ids, failure_ids)

    first = make_annotation_sample(summaries, test_ids, seed=42)
    second = make_annotation_sample(summaries, test_ids, seed=42)

    assert first == second


def test_sample_only_draws_from_the_given_test_ids():
    success_ids = [f"ep_s{i:02d}" for i in range(33)]
    failure_ids = [f"ep_f{i:02d}" for i in range(103)]
    summaries = _summaries(success_ids, failure_ids)
    summaries["ep_cal99"] = {"episode_id": "ep_cal99", "outcome": "failure"}  # not in the test split
    batches = make_annotation_sample(summaries, _test_ids(success_ids, failure_ids), seed=1)

    all_ids = {i for ids in batches.values() for i in ids}
    assert "ep_cal99" not in all_ids
