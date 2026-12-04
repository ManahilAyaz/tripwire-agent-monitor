
"""Team-wide checks for full-corpus annotations.

Each annotator's annotations are checked against their own assigned episode IDs
and the full raw corpus.
"""

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

spec = importlib.util.spec_from_file_location(
    "validate_annotations",
    ROOT / "scripts" / "validate_annotations.py",
)
va = importlib.util.module_from_spec(spec)
spec.loader.exec_module(va)

RAW = ROOT / "data" / "raw" / "full"
ANNOTATIONS = ROOT / "data" / "annotations"
SPLITS = ROOT / "data" / "splits" / "annotation_sample"

TEAM_MEMBERS = ["aqsa", "kashmala", "manahil"]


@pytest.mark.parametrize("member", TEAM_MEMBERS)
def test_every_assigned_episode_is_annotated(member):
    ann = ANNOTATIONS / member / "full"
    ids_file = SPLITS / f"{member}_ids.txt"

    if not (ann.is_dir() and ids_file.is_file() and RAW.is_dir()):
        pytest.skip(f"Full annotation resources missing for {member}")

    assigned = sorted(
        line.strip()
        for line in ids_file.read_text().splitlines()
        if line.strip()
    )

    actual = sorted(p.stem for p in ann.glob("ep_*.jsonl"))

    assert actual == assigned, (
        f"{member}: assigned episodes and annotation files do not match. "
        f"Missing: {sorted(set(assigned) - set(actual))}; "
        f"Unexpected: {sorted(set(actual) - set(assigned))}"
    )


@pytest.mark.parametrize("member", TEAM_MEMBERS)
def test_full_annotations_validate_against_full_raw(member):
    ann = ANNOTATIONS / member / "full"

    if not (ann.is_dir() and RAW.is_dir() and any(RAW.glob("ep_*.jsonl"))):
        pytest.skip(f"Full annotations or raw episodes missing for {member}")

    for path in sorted(ann.glob("ep_*.jsonl")):
        errors = va.validate_file(path)
        assert errors == [], f"{member}/{path.name}: {errors}"


def test_find_raw_distinguishes_pilot_and_full(tmp_path):
    pilot = tmp_path / "data" / "raw" / "pilot"
    full = tmp_path / "data" / "raw" / "full"

    pilot.mkdir(parents=True)
    full.mkdir(parents=True)

    (pilot / "ep_0001.jsonl").write_text("{}")
    (full / "ep_0001.jsonl").write_text("{}")

    assert va.find_raw("ep_0001", tmp_path).parent.name == "pilot"
    assert va.find_raw(
        "ep_0001", tmp_path, prefer_full=True
    ).parent.name == "full"
