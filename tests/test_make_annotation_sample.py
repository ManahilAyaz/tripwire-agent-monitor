import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
from make_annotation_sample import make_annotation_sample, make_overlap_sample  # noqa: E402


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


def _overlap_summaries_and_batches():
    """Three batches shaped like the real annotation_sample split: ~20 failure, ~6-7 success each."""
    summaries = {}
    batches = {}
    for annotator, start in (("manahil", 0), ("aqsa", 100), ("kashmala", 200)):
        failure_ids = [f"ep_{annotator}_f{i:02d}" for i in range(20)]
        success_ids = [f"ep_{annotator}_s{i:02d}" for i in range(7)]
        for episode_id in failure_ids:
            summaries[episode_id] = {"episode_id": episode_id, "outcome": "failure"}
        for episode_id in success_ids:
            summaries[episode_id] = {"episode_id": episode_id, "outcome": "success"}
        batches[annotator] = failure_ids + success_ids
    return summaries, batches


def test_overlap_sample_excludes_reviewers_own_batch():
    summaries, batches = _overlap_summaries_and_batches()
    overlap_ids = make_overlap_sample(summaries, batches, reviewer="aqsa", seed=1)

    assert not set(overlap_ids) & set(batches["aqsa"])


def test_overlap_sample_draws_requested_count_per_source():
    summaries, batches = _overlap_summaries_and_batches()
    overlap_ids = make_overlap_sample(summaries, batches, reviewer="aqsa", n_per_source=5, seed=1)

    # two other sources (manahil, kashmala), 5 each
    assert len(overlap_ids) == 10
    assert len(set(overlap_ids)) == 10
    assert sum(1 for i in overlap_ids if i.startswith("ep_manahil_")) == 5
    assert sum(1 for i in overlap_ids if i.startswith("ep_kashmala_")) == 5


def test_overlap_sample_keeps_the_requested_failure_success_mix_per_source():
    summaries, batches = _overlap_summaries_and_batches()
    overlap_ids = make_overlap_sample(summaries, batches, reviewer="aqsa", n_per_source=5, seed=1)

    for source in ("manahil", "kashmala"):
        source_ids = [i for i in overlap_ids if i.startswith(f"ep_{source}_")]
        n_failure = sum(1 for i in source_ids if summaries[i]["outcome"] == "failure")
        assert n_failure == 4  # round(5 * 60/80) == 4
        assert len(source_ids) - n_failure == 1


def test_overlap_sample_is_deterministic_for_a_fixed_seed():
    summaries, batches = _overlap_summaries_and_batches()

    first = make_overlap_sample(summaries, batches, reviewer="aqsa", seed=42)
    second = make_overlap_sample(summaries, batches, reviewer="aqsa", seed=42)

    assert first == second


def test_overlap_sample_differs_by_reviewer():
    summaries, batches = _overlap_summaries_and_batches()

    aqsa_overlap = make_overlap_sample(summaries, batches, reviewer="aqsa", seed=1)
    manahil_overlap = make_overlap_sample(summaries, batches, reviewer="manahil", seed=1)

    # each reviewer's overlap draws from the *other two* batches, never their own
    assert set(aqsa_overlap) <= set(batches["manahil"]) | set(batches["kashmala"])
    assert set(manahil_overlap) <= set(batches["aqsa"]) | set(batches["kashmala"])
    assert aqsa_overlap != manahil_overlap
