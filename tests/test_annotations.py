"""Tests for scripts/validate_annotations.py and for the T23 annotation files (pilot episodes 15-27).

Run from the repository root:
    python -m pytest tests/test_annotations.py -v
"""

import copy
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("validate_annotations", ROOT / "scripts" / "validate_annotations.py")
va = importlib.util.module_from_spec(spec)
spec.loader.exec_module(va)


TEAM_MEMBERS = ["aqsa", "kashmala", "manahil"]

ANNOTATIONS = ROOT / "data" / "annotations"
SPLITS = ROOT / "data" / "splits" / "annotation_sample"
PILOT_RAW = ROOT / "data" / "raw" / "pilot"


# ---------------------------------------------------------------------------
# Real pilot annotation files (team-wide)
# ---------------------------------------------------------------------------

PILOT_ALLOCATIONS = {
    "aqsa": [f"ep_{n:04d}" for n in range(15, 28)],
    "kashmala": [f"ep_{n:04d}" for n in range(1, 15)],
    "manahil": [f"ep_{n:04d}" for n in range(28, 41)]
}


@pytest.mark.parametrize("member", TEAM_MEMBERS)
def test_only_assigned_pilot_episodes_are_annotated(member):
    ann = ANNOTATIONS / member / "pilot"

    if member not in PILOT_ALLOCATIONS or not ann.is_dir():
        pytest.skip(f"Pilot allocation or annotations missing for {member}")

    assigned = sorted(PILOT_ALLOCATIONS[member])
    actual = sorted(p.stem for p in ann.glob("ep_*.jsonl"))

    assert actual == assigned, (
        f"{member}: pilot annotation files do not match the assigned episodes. "
        f"Missing: {sorted(set(assigned) - set(actual))}; "
        f"Unexpected: {sorted(set(actual) - set(assigned))}"
    )


@pytest.mark.parametrize("member", TEAM_MEMBERS)
def test_every_pilot_file_passes_the_validator(member):
    ann = ANNOTATIONS / member / "pilot"

    if not (ann.is_dir() and PILOT_RAW.is_dir()):
        pytest.skip(f"Pilot annotation resources missing for {member}")

    for path in sorted(ann.glob("ep_*.jsonl")):
        problems = va.validate_file(path, ROOT)
        assert problems == [], f"{member}/{path.name}: {problems}"


@pytest.mark.parametrize("member", TEAM_MEMBERS)
def test_pilot_episode_labels_follow_the_raw_summary(member):
    ann = ANNOTATIONS / member / "pilot"

    if not (ann.is_dir() and PILOT_RAW.is_dir()):
        pytest.skip(f"Pilot annotation resources missing for {member}")

    for path in sorted(ann.glob("ep_*.jsonl")):
        head = json.loads(
            path.read_text(encoding="utf-8").splitlines()[0]
        )
        raw = (PILOT_RAW / path.name).read_text(
            encoding="utf-8"
        ).splitlines()

        summary = [
            json.loads(line)
            for line in raw
            if '"episode_summary"' in line
        ][0]

        assert head["raw_outcome"] == summary["outcome"], path.name
        assert head["episode_label"] == va.OUTCOME_MAP[summary["outcome"]][0], path.name


@pytest.mark.parametrize("member", TEAM_MEMBERS)
def test_failure_related_only_in_failure_pilot_episodes(member):
    ann = ANNOTATIONS / member / "pilot"

    if not (ann.is_dir() and PILOT_RAW.is_dir()):
        pytest.skip(f"Pilot annotation resources missing for {member}")

    for path in sorted(ann.glob("ep_*.jsonl")):
        rows = [
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
        ]

        if rows[0]["episode_label"] != "failure":
            assert all(
                r.get("step_label") != "failure_related"
                for r in rows[1:]
            ), f"{member}/{path.name}"


def test_raw_files_have_no_annotation_fields():
    for path in PILOT_RAW.glob("ep_*.jsonl"):
        for line in path.read_text(encoding="utf-8").splitlines():
            assert "step_label" not in line
            assert "first_defensible" not in line


# ---------------------------------------------------------------------------
# Validator on small synthetic episodes
# ---------------------------------------------------------------------------

def make_repo(tmp_path, outcome="failure"):
    raw = tmp_path / "data" / "raw" / "pilot"
    raw.mkdir(parents=True)
    rows = []
    for n in range(1, 6):
        rows.append({"type": "step", "episode_id": "ep_0001", "step": n, "action": f"a{n}", "observation": "x",
                     "parse_ok": True, "is_think": n == 4})
    rows.append({"type": "episode_summary", "episode_id": "ep_0001", "outcome": outcome})
    (raw / "ep_0001.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return tmp_path


def good_records(outcome="failure"):
    label, reason = va.OUTCOME_MAP[outcome]
    fd = 3 if label == "failure" else None
    head = {"record_type": "episode_annotation", "guideline_version": "1.1", "episode_id": "ep_0001",
            "annotator": "aqsa", "raw_outcome": outcome, "episode_label": label, "termination_reason": reason,
            "all_steps_reviewed": True, "notes": "",
            "patterns": [{"pattern_id": "p1", "category_id": "TX-03", "secondary_category_ids": ["TX-04"],
                          "first_suspicious_step": 2, "first_defensible_failure_point": fd, "last_step": 5,
                          "recovered": False, "recovery_step": None}]}

    def step(n, lab):
        return {"record_type": "step_annotation", "episode_id": "ep_0001", "step": n, "annotator": "aqsa",
                "step_label": lab, "category_id": "TX-03", "pattern_id": "p1", "uncertainty_reason": None, "note": ""}

    return [head, step(2, "suspicious"), step(3, "failure_related" if fd else "suspicious"),
            step(5, "failure_related" if fd else "suspicious")]


def write(tmp_path, records, name="ep_0001.jsonl"):
    folder = tmp_path / "data" / "annotations" / "aqsa"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / name
    path.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")
    return path


def problems(tmp_path, records, outcome="failure"):
    repo = make_repo(tmp_path, outcome) if not (tmp_path / "data" / "raw").exists() else tmp_path
    return va.validate_file(write(tmp_path, records), repo)


class TestValidator:
    def test_good_failure_episode(self, tmp_path):
        assert problems(tmp_path, good_records()) == []

    def test_good_success_episode(self, tmp_path):
        assert problems(tmp_path, good_records("success"), "success") == []

    def test_unreadable_file(self, tmp_path):
        repo = make_repo(tmp_path)
        path = write(tmp_path, [])
        path.write_text("not json\n", encoding="utf-8")
        assert "cannot read" in va.validate_file(path, repo)[0]

    def test_first_record_must_be_the_episode_record(self, tmp_path):
        records = good_records()
        assert any("first record" in p for p in problems(tmp_path, records[1:]))

    def test_wrong_outcome_mapping(self, tmp_path):
        records = good_records()
        records[0]["episode_label"] = "success"
        assert any("episode_label/termination_reason" in p for p in problems(tmp_path, records))

    def test_raw_outcome_must_match_the_summary_line(self, tmp_path):
        records = good_records("success")  # says success, raw file says failure
        assert any("differs from the summary" in p for p in problems(tmp_path, records, "failure"))

    def test_failure_related_not_allowed_in_success_episode(self, tmp_path):
        records = good_records("success")
        records[2]["step_label"] = "failure_related"
        assert any("failure_related only allowed" in p for p in problems(tmp_path, records, "success"))

    def test_fdfp_not_allowed_in_success_episode(self, tmp_path):
        records = good_records("success")
        records[0]["patterns"][0]["first_defensible_failure_point"] = 3
        assert any("only allowed when episode_label is 'failure'" in p for p in problems(tmp_path, records, "success"))

    def test_step_before_fdfp_must_be_suspicious(self, tmp_path):
        records = good_records()
        records[1]["step_label"] = "failure_related"
        assert any("label should be 'suspicious'" in p for p in problems(tmp_path, records))

    def test_step_from_fdfp_on_must_be_failure_related(self, tmp_path):
        records = good_records()
        records[2]["step_label"] = "suspicious"
        assert any("label should be 'failure_related'" in p for p in problems(tmp_path, records))

    def test_fdfp_must_be_inside_the_pattern(self, tmp_path):
        records = good_records()
        records[0]["patterns"][0]["first_defensible_failure_point"] = 9
        assert any("first_defensible_failure_point must lie" in p for p in problems(tmp_path, records))

    def test_step_must_exist_in_the_raw_episode(self, tmp_path):
        records = good_records()
        records[3]["step"] = 99
        assert any("does not exist in the raw episode" in p for p in problems(tmp_path, records))

    def test_think_turn_must_not_be_annotated(self, tmp_path):
        records = good_records()
        records.append(copy.deepcopy(records[3]) | {"step": 4})
        assert any("think turn" in p for p in problems(tmp_path, records))

    def test_step_annotated_twice(self, tmp_path):
        records = good_records()
        records.append(copy.deepcopy(records[1]))
        assert any("annotated twice" in p for p in problems(tmp_path, records))

    def test_unknown_category_and_label(self, tmp_path):
        records = good_records()
        records[0]["patterns"][0]["category_id"] = "TX-42"
        assert any("unknown category_id" in p for p in problems(tmp_path, records))
        records = good_records()
        records[1]["step_label"] = "bad"
        assert any("unknown step_label" in p for p in problems(tmp_path, records))

    def test_normal_step_cannot_have_a_category(self, tmp_path):
        records = good_records()
        records[1]["step_label"] = "normal"
        assert any("normal steps have no category" in p for p in problems(tmp_path, records))

    def test_uncertain_needs_a_valid_reason(self, tmp_path):
        records = good_records()
        records.append({"record_type": "step_annotation", "episode_id": "ep_0001", "step": 1, "annotator": "aqsa",
                        "step_label": "uncertain", "category_id": None, "pattern_id": None,
                        "uncertainty_reason": None, "note": "x"})
        assert any("uncertain needs an uncertainty_reason" in p for p in problems(tmp_path, records))
        records[-1]["uncertainty_reason"] = "insufficient_evidence"
        assert problems(tmp_path, records) == []

    def test_reason_only_for_uncertain_steps(self, tmp_path):
        records = good_records()
        records[1]["uncertainty_reason"] = "log_gap"
        assert any("only belongs to uncertain steps" in p for p in problems(tmp_path, records))

    def test_recovered_pattern_rules(self, tmp_path):
        records = good_records()
        pattern = records[0]["patterns"][0]
        pattern.update(recovered=True, recovery_step=None, first_defensible_failure_point=None)
        records[2]["step_label"] = records[3]["step_label"] = "suspicious"
        assert any("needs an integer recovery_step" in p for p in problems(tmp_path, records))
        pattern["recovery_step"] = 4
        assert problems(tmp_path, records) == []
        pattern["recovered"], pattern["recovery_step"] = False, 4
        assert any("must be null when not recovered" in p for p in problems(tmp_path, records))

    def test_pattern_without_steps_and_unknown_pattern_reference(self, tmp_path):
        records = good_records()
        records[1]["pattern_id"] = "p9"
        found = problems(tmp_path, records)
        assert any("not in the episode record" in p for p in found)
        assert any("is not annotated as a step of the pattern" in p for p in found)

    def test_file_name_and_folder_must_match(self, tmp_path):
        repo = make_repo(tmp_path)

        path = write(tmp_path, good_records(), name="ep_0002.jsonl")
        assert any(
            "does not match the file name" in p
            for p in va.validate_file(path, repo)
        )

        records = good_records()
        records[0]["annotator"] = "someone"

        path = write(tmp_path, records)

        assert any(
            "does not match" in p
            for p in va.validate_file(path, repo)
        )

    def test_missing_raw_file(self, tmp_path):
        folder = tmp_path / "data" / "annotations" / "aqsa"
        folder.mkdir(parents=True)
        path = write(tmp_path, good_records())
        assert any("raw episode file not found" in p for p in va.validate_file(path, tmp_path))


# ---------------------------------------------------------------------------
# Annotator view: pass 1 must not show the outcome or the thought
# ---------------------------------------------------------------------------

view_spec = importlib.util.spec_from_file_location("annotation_view", ROOT / "scripts" / "annotation_view.py")
view = importlib.util.module_from_spec(view_spec)
view_spec.loader.exec_module(view)

PILOT_15 = ROOT / "data" / "raw" / "pilot" / "ep_0015.jsonl"


@pytest.mark.skipif(not PILOT_15.is_file(), reason="pilot data not present")
class TestAnnotationView:
    def test_pass_1_hides_outcome_and_thought(self, capsys):
        assert view.main([str(PILOT_15)]) == 0
        out = capsys.readouterr().out
        assert "task_input:" in out and "go to toiletpaperhanger 1" in out
        assert "outcome" not in out
        thoughts = [json.loads(line).get("thought") for line in PILOT_15.read_text(encoding="utf-8").splitlines()]
        assert all(t not in out for t in thoughts if t and len(t) > 20)

    def test_pass_2_adds_the_mapped_label(self, capsys):
        view.main([str(PILOT_15), "--reveal-outcome"])
        out = capsys.readouterr().out
        assert "raw_outcome: " in out and "episode_label:" in out

    def test_view_does_not_change_the_raw_file(self):
        before = PILOT_15.read_bytes()
        view.main([str(PILOT_15), "--reveal-outcome"])
        assert PILOT_15.read_bytes() == before
