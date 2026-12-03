import argparse
import json
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
import annotate_episode as ae  # noqa: E402

STEP = {
    "episode_id": "ep_test01", "step": 1, "timestamp": "t", "thought": "", "action": "look",
    "observation": "o", "parse_ok": True, "retry_count": 0, "is_think": False, "type": "step",
}
SUMMARY = {
    "episode_id": "ep_test01", "task_id": "t", "task_input": "task", "initial_observation": "room",
    "num_steps": 1, "outcome": "success", "model": "test", "max_steps": 50,
    "start_timestamp": "t", "end_timestamp": "t", "task_type": "test", "prompt_version": "react_v3.1",
    "type": "episode_summary", "schema_version": "1.5",
}


def _fake_repo(tmp_path, episode_id="ep_test01", corpus="full"):
    """A fake repo root (tmp_path) with one finished raw episode under data/raw/<corpus>/, and
    an (empty) data/annotations/ dir - the containment check's root must already exist."""
    raw_dir = tmp_path / "data" / "raw" / corpus
    raw_dir.mkdir(parents=True, exist_ok=True)
    path = raw_dir / f"{episode_id}.jsonl"
    rows = [{**STEP, "episode_id": episode_id}, {**SUMMARY, "episode_id": episode_id}]
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    (tmp_path / "data" / "annotations").mkdir(parents=True, exist_ok=True)
    return raw_dir


def test_resolve_within_accepts_a_path_inside_the_root(tmp_path):
    raw_dir = _fake_repo(tmp_path)
    resolved = ae._resolve_within(raw_dir / "ep_test01.jsonl", "data", "raw", repo=tmp_path)
    assert resolved == (raw_dir / "ep_test01.jsonl").resolve()


def test_resolve_within_accepts_a_nonexistent_path_inside_the_root(tmp_path):
    """A new annotation file doesn't exist yet - the root must exist, the candidate need not."""
    _fake_repo(tmp_path)
    annotations_dir = tmp_path / "data" / "annotations" / "kashmala"
    resolved = ae._resolve_within(annotations_dir / "ep_new.jsonl", "data", "annotations", repo=tmp_path)
    assert resolved is not None
    assert not resolved.exists()


def test_resolve_within_rejects_traversal_out_of_the_root(tmp_path):
    """A '..'-shaped candidate that resolves outside the root is rejected - this is the
    SonarCloud path-traversal finding: episode IDs from --ids-file are file content, not a
    one-off trusted CLI argument, so a stray '..' entry must not escape data/raw or
    data/annotations."""
    raw_dir = _fake_repo(tmp_path)
    outside = tmp_path / "secret.jsonl"
    outside.write_text("{}", encoding="utf-8")
    traversal = raw_dir / ".." / ".." / ".." / "secret.jsonl"

    assert ae._resolve_within(traversal, "data", "raw", repo=tmp_path) is None


def test_resolve_within_rejects_when_the_root_itself_does_not_exist(tmp_path):
    assert ae._resolve_within(tmp_path / "x.jsonl", "data", "raw", repo=tmp_path) is None


def test_annotate_one_rejects_a_raw_path_outside_data_raw(tmp_path, monkeypatch):
    monkeypatch.setattr(ae, "REPO", tmp_path)
    _fake_repo(tmp_path)
    out_path = tmp_path / "data" / "annotations" / "kashmala" / "ep_evil.jsonl"

    # raw_dir is outside data/raw entirely, so the episode file resolves outside the root.
    status = ae._annotate_one(str(tmp_path), "ep_evil", "kashmala", out_path)

    assert status == "unsafe_path"
    assert not out_path.exists()


def test_annotate_one_rejects_an_out_path_outside_data_annotations(tmp_path, monkeypatch):
    monkeypatch.setattr(ae, "REPO", tmp_path)
    raw_dir = _fake_repo(tmp_path)
    escaping_out = tmp_path / "evil.jsonl"

    status = ae._annotate_one(str(raw_dir), "ep_test01", "kashmala", escaping_out)

    assert status == "unsafe_path"
    assert not escaping_out.exists()


def test_is_scaffolded_returns_no_for_a_traversal_episode_id_instead_of_reading_outside(tmp_path, monkeypatch):
    monkeypatch.setattr(ae, "REPO", tmp_path)
    _fake_repo(tmp_path)
    outside = tmp_path / "secret.jsonl"
    outside.write_text(json.dumps({"record_type": "episode_annotation"}) + "\n", encoding="utf-8")
    annotations_dir = tmp_path / "data" / "annotations" / "kashmala"

    assert ae._is_scaffolded(str(annotations_dir), "../../../secret") == "no"


# Pilot and full-corpus episodes reuse the same ep_0001.. numbering (confirmed on the real
# corpus: data/raw/pilot/ep_0002.jsonl and data/raw/full/ep_0002.jsonl are different episodes
# with the same id). The old flat data/annotations/<annotator>/<episode_id>.jsonl layout let a
# pilot annotation silently stand in as "already annotated" for the unrelated full-corpus
# episode of the same id - this is what actually happened to the T37 sample's ep_0002/0008/0014.
# _check_corpus_matches and its call sites below are the fix: --out/--annotations-dir must
# encode which corpus (pilot/full) they're for, matching --raw-dir, or the write is refused.


def test_check_corpus_matches_accepts_a_matching_corpus(tmp_path):
    out_dir = tmp_path / "data" / "annotations" / "kashmala" / "full"
    assert ae._check_corpus_matches(out_dir, "data/raw/full") is None


def test_check_corpus_matches_rejects_a_mismatched_corpus(tmp_path):
    out_dir = tmp_path / "data" / "annotations" / "kashmala" / "pilot"
    error = ae._check_corpus_matches(out_dir, "data/raw/full")
    assert error is not None
    assert "full" in error


def test_annotate_one_refuses_when_out_dir_corpus_does_not_match_raw_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(ae, "REPO", tmp_path)
    raw_dir = _fake_repo(tmp_path, corpus="full")
    mismatched_out = tmp_path / "data" / "annotations" / "kashmala" / "pilot" / "ep_test01.jsonl"

    status = ae._annotate_one(str(raw_dir), "ep_test01", "kashmala", mismatched_out)

    assert status == "unsafe_path"
    assert not mismatched_out.exists()


def test_annotate_one_accepts_a_matching_corpus_out_dir(tmp_path, monkeypatch):
    """Confirms the new check doesn't block the correct, matching layout - it should get past
    every path check and reach the first interactive prompt (which then fails because pytest
    captures stdin; that's fine, it proves the corpus check wasn't what stopped it)."""
    monkeypatch.setattr(ae, "REPO", tmp_path)
    raw_dir = _fake_repo(tmp_path, corpus="full")
    matching_out = tmp_path / "data" / "annotations" / "kashmala" / "full" / "ep_test01.jsonl"

    with pytest.raises(OSError):
        ae._annotate_one(str(raw_dir), "ep_test01", "kashmala", matching_out)


def test_cmd_scaffold_refuses_when_out_dir_corpus_does_not_match_raw_dir(tmp_path, capsys):
    raw_dir = _fake_repo(tmp_path, corpus="full")
    mismatched_out = tmp_path / "data" / "annotations" / "kashmala" / "pilot" / "ep_test01.jsonl"
    args = argparse.Namespace(
        raw_dir=str(raw_dir), episode_id="ep_test01", annotator="kashmala", out=str(mismatched_out),
    )

    ae.cmd_scaffold(args)

    assert not mismatched_out.exists()
    assert "full" in capsys.readouterr().out


def test_cmd_annotate_batch_mode_refuses_a_mismatched_annotations_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(ae, "REPO", tmp_path)
    raw_dir = _fake_repo(tmp_path, corpus="full")
    ids_file = tmp_path / "ids.txt"
    ids_file.write_text("ep_test01\n", encoding="utf-8")
    mismatched_dir = tmp_path / "data" / "annotations" / "kashmala" / "pilot"
    args = argparse.Namespace(
        raw_dir=str(raw_dir), episode_id=None, annotator="kashmala", out=None,
        ids_file=str(ids_file), annotations_dir=str(mismatched_dir),
    )

    with pytest.raises(SystemExit) as exc_info:
        ae.cmd_annotate(args)

    assert "full" in str(exc_info.value)
    assert not mismatched_dir.exists()
