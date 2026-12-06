"""T34 tests: final annotations, adjudication records and results must agree with the raw trajectories."""
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
import t34_audit  # noqa: E402

EPS = t34_audit.EPISODES
ANN = REPO / "data/annotations"
RES = REPO / "results/t34"


def test_ten_episodes_complete():
    assert len(EPS) == 10
    for ep in EPS:
        for folder in (ANN / "adjudicated/full", ANN / "aqsa/full/t34", ANN / "aqsa/full/t34/original_pass1"):
            assert (folder / f"{ep}.jsonl").exists(), (folder, ep)


def test_independent_audit_has_no_problems():
    assert t34_audit.audit() == []


def test_original_pass1_kept_and_unmodified():
    m = json.loads((RES / "aqsa_t34_manifest.json").read_text(encoding="utf-8"))
    assert len(m["files"]) == 10
    for f in m["files"]:
        data = (REPO / f["pass1_original"]["path"]).read_bytes()
        assert hashlib.sha256(data).hexdigest() == f["pass1_original"]["sha256"]
        assert (REPO / f["adjudicated"]["path"]).exists()
        assert hashlib.sha256((REPO / f["adjudicated"]["path"]).read_bytes()).hexdigest() == f["adjudicated"]["sha256"]
        assert hashlib.sha256((REPO / f["revised"]["path"]).read_bytes()).hexdigest() == f["revised"]["sha256"]


def test_decision_counts_in_documentation():
    n = {ep: sum(1 for s in t34_audit.raw(ep)[0].values() if t34_audit.nh(s)) for ep in EPS}
    assert sum(n.values()) == 159
    assert sum(len(t34_audit.raw(ep)[0]) for ep in EPS) == 432


def test_fdfp_values():
    exp = {"ep_0080": (14, 8), "ep_0110": 32, "ep_0148": 24, "ep_0168": 23, "ep_0237": 41, "ep_0255": 17, "ep_0257": 17, "ep_0273": 27}
    for ep, v in exp.items():
        head = t34_audit.ann(ANN / "adjudicated/full", ep)[0]
        got = sorted(p["first_defensible_failure_point"] for p in head["patterns"] if p["first_defensible_failure_point"] is not None)
        if ep == "ep_0080":
            assert got == [8, 14]
        elif ep == "ep_0273":
            assert 27 in got and 46 in got
        else:
            assert got == [v]


def test_success_episodes_have_no_failure_labels():
    for ep in ("ep_0136", "ep_0214"):
        head, steps, _ = t34_audit.ann(ANN / "adjudicated/full", ep)
        assert head["episode_label"] == "success"
        assert all(r["step_label"] != "failure_related" for r in steps.values())
        assert all(p["first_defensible_failure_point"] is None for p in head["patterns"])


def test_disagreement_records_all_resolved():
    counts = {"kashmala": 89, "manahil": 102}
    for other, n in counts.items():
        recs = [json.loads(x) for x in (RES / f"adjudicated_disagreements_aqsa_vs_{other}.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
        assert len(recs) == n
        assert all(r["resolution"] is not None and r["resolved_by"] for r in recs)
        raw_recs = [json.loads(x) for x in (RES / f"disagreements_aqsa_vs_{other}.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
        assert len(raw_recs) == n and all(r["resolution"] is None for r in raw_recs)


def test_agreement_json_matches_pass1_files():
    for other, units, exact in (("kashmala", 224, 149), ("manahil", 208, 184)):
        a = json.loads((RES / f"agreement_aqsa_vs_{other}.json").read_text(encoding="utf-8"))
        assert a["step_units"] == units and a["step_label_exact_agreement"] == exact


def test_validate_annotations_script_passes_on_t34_files():
    out = subprocess.run([sys.executable, str(REPO / "scripts/validate_annotations.py")], capture_output=True, text=True, cwd=REPO).stdout
    bad = [l for l in out.splitlines() if "t34" in l.lower() or "adjudicated" in l]
    assert all(l.startswith("OK") for l in bad), bad
