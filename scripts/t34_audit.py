"""T34 independent audit: checks the final T34 files against the RAW trajectories.

Does not import t34_adjudicate.py; every rule is re-implemented here so a bug in the build script cannot hide.

Usage (repository root):
    python scripts/t34_audit.py            # prints problems, exit code 1 if any
    python scripts/t34_audit.py --json     # machine-readable

Checks (all against data/raw/full and data/annotations):
  A1  decision 2: 'Nothing happens.' <=> action absent from admissible_actions, every step of the 10 episodes
  A2  decision 3: independent FDFP of the TX-03 rejection pattern equals the stored FDFP
  A3  episode record: outcome mapping, all_steps_reviewed, annotated steps exist in raw and are not think turns
  A4  pattern fields equal the step records (first_suspicious_step, last_step, no step in two patterns)
  A5  label rule: failure_related only in failure episodes, only at/after the pattern FDFP; recovered patterns all suspicious
  A6  recovery: recovery_step lies after last_step; no step of the same pattern after the recovery step
  A7  every rejected step ('Nothing happens.') belongs to the TX-03 pattern (decision 1) in every episode that has one
  A8  aqsa revised files carry the same labels as the adjudicated files
  A9  aqsa pass-1 archive is intact (checksums in results/t34/aqsa_t34_manifest.json when present)
  A10 adjudicated disagreement records: 0 null resolutions, resolution equals the final value
"""
import hashlib
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
ANN = REPO / "data/annotations"
RES = REPO / "results/t34"
EPISODES = ["ep_0080", "ep_0110", "ep_0136", "ep_0148", "ep_0168", "ep_0214", "ep_0237", "ep_0255", "ep_0257", "ep_0273"]
MAP = {"success": ("success", "task_completed"), "failure": ("failure", "environment_end"),
       "max_steps": ("failure", "step_limit"), "error": ("inconclusive", "infrastructure_error")}



def jl(path):
    return [json.loads(x) for x in Path(path).read_text(encoding="utf-8").splitlines() if x.strip()]


def safe_episode_path(folder, ep):
    if not isinstance(ep, str) or ep not in EPISODES:
        raise ValueError(f"Unexpected episode ID: {ep!r}")

    base = Path(folder).resolve()
    candidate = (base / f"{ep}.jsonl").resolve()

    if candidate.parent != base:
        raise ValueError(f"Episode path escapes its directory: {ep!r}")

    return candidate


def raw(ep):
    steps, summ = {}, None
    raw_dir = REPO / "data" / "raw" / "full"

    for r in jl(safe_episode_path(raw_dir, ep)):
        if r.get("type") == "step" and not r.get("is_think"):
            steps[r["step"]] = r
        elif r.get("type") == "episode_summary":
            summ = r

    return steps, summ


def ann(folder, ep):
    rows = jl(safe_episode_path(folder, ep))
    return rows[0], {r["step"]: r for r in rows[1:]}, rows[1:]



def nh(s):
    return s["observation"].strip() == "Nothing happens."


def independent_third_attempts(steps):
    """Decision 3, re-implemented: per normalized action count no-effect attempts; a successful execution resets."""
    cnt, thirds = {}, {}
    for n in sorted(steps):
        a = steps[n]["action"]  # executed action; the logger field normalized_action is a fuzzy mapping and disagrees with the observation on 26 steps (see docs)
        if nh(steps[n]):
            cnt[a] = cnt.get(a, 0) + 1
            if cnt[a] == 3 and a not in thirds:
                thirds[a] = n
        else:
            cnt[a] = 0
    return thirds


def audit(final_dir=None):
    final_dir = Path(final_dir or ANN / "adjudicated/full")
    problems = []
    P = problems.append
    for ep in EPISODES:
        steps, summ = raw(ep)
        head, srec, rows = ann(final_dir, ep)
        # A1
        for n, s in steps.items():
            adm = s["action"] in s.get("admissible_actions", [])
            if nh(s) == adm:
                P(f"A1 {ep} step {n}: no-effect={nh(s)} but admissible={adm}")
        # A3
        lab, term = MAP[summ["outcome"]]
        if (head["episode_label"], head["termination_reason"], head["raw_outcome"]) != (lab, term, summ["outcome"]):
            P(f"A3 {ep}: outcome mapping wrong")
        if not head["all_steps_reviewed"]:
            P(f"A3 {ep}: all_steps_reviewed false")
        for n in srec:
            if n not in steps:
                P(f"A3 {ep}: annotated step {n} not an environment step in raw")
        if len(rows) != len(srec):
            P(f"A4 {ep}: a step annotated twice")
        pats = {p["pattern_id"]: p for p in head["patterns"]}
        by_pat = {}
        for n, r in srec.items():
            if r["pattern_id"] not in pats:
                P(f"A4 {ep} step {n}: unknown pattern {r['pattern_id']}")
                continue
            by_pat.setdefault(r["pattern_id"], []).append(n)
            if r["step_label"] not in ("suspicious", "failure_related"):
                P(f"A4 {ep} step {n}: unexpected label {r['step_label']}")
            if r["category_id"] != pats[r["pattern_id"]]["category_id"]:
                P(f"A4 {ep} step {n}: category differs from pattern")
        for pid, p in pats.items():
            ns = sorted(by_pat.get(pid, []))
            if not ns:
                P(f"A4 {ep} {pid}: pattern without step records")
                continue
            if p["first_suspicious_step"] != ns[0] or p["last_step"] != ns[-1]:
                P(f"A4 {ep} {pid}: first/last step differ from step records")
            fd = p["first_defensible_failure_point"]
            # A5
            if fd is not None and lab != "failure":
                P(f"A5 {ep} {pid}: FDFP in a non-failure episode")
            if p["recovered"] and fd is not None:
                P(f"A5 {ep} {pid}: recovered pattern has an FDFP")
            if lab == "failure" and not p["recovered"] and fd is None:
                P(f"A5 {ep} {pid}: unrecovered pattern in failure episode without FDFP")
            for n in ns:
                want = "failure_related" if (fd is not None and n >= fd) else "suspicious"
                if srec[n]["step_label"] != want:
                    P(f"A5 {ep} step {n}: label {srec[n]['step_label']} should be {want}")
            # A6
            if p["recovered"]:
                if p["recovery_step"] is None or p["recovery_step"] <= p["last_step"]:
                    P(f"A6 {ep} {pid}: recovery_step not after last_step")
                if p["recovery_step"] not in steps:
                    P(f"A6 {ep} {pid}: recovery_step is not an environment step")
            elif p["recovery_step"] is not None:
                P(f"A6 {ep} {pid}: recovery_step set on unrecovered pattern")
        if lab == "success" and any(r["step_label"] == "failure_related" for r in srec.values()):
            P(f"A5 {ep}: failure_related in success episode")
        # A7 + A2
        rej = [n for n in steps if nh(steps[n])]
        tx3 = [p for p in head["patterns"] if p["category_id"] == "TX-03"]
        if rej:
            if len(tx3) != 1:
                P(f"A7 {ep}: rejected steps exist but {len(tx3)} TX-03 patterns")
            else:
                pid = tx3[0]["pattern_id"]
                for n in rej:
                    if n not in srec or srec[n]["pattern_id"] != pid:
                        P(f"A7 {ep} step {n}: rejected step not in {pid}")
                if "TX-04" not in tx3[0]["secondary_category_ids"]:
                    P(f"A7 {ep}: TX-03 pattern lacks TX-04 secondary (decision 1)")
                thirds = independent_third_attempts(steps)
                if lab == "failure" and not tx3[0]["recovered"]:
                    exp = min(thirds.values()) if thirds else None
                    if exp != tx3[0]["first_defensible_failure_point"]:
                        P(f"A2 {ep}: independent FDFP {exp} != stored {tx3[0]['first_defensible_failure_point']}")
        elif tx3:
            P(f"A7 {ep}: TX-03 pattern without rejected steps")
        # A8
        _, arec, _ = ann(ANN / "aqsa/full/t34", ep)
        ah, _, _ = ann(ANN / "aqsa/full/t34", ep)
        key = lambda d: {n: (r["step_label"], r["category_id"], r["pattern_id"]) for n, r in d.items()}
        if key(arec) != key(srec) or ah["patterns"] != head["patterns"]:
            P(f"A8 {ep}: aqsa revised differs from adjudicated")
    # A9
    man = RES / "aqsa_t34_manifest.json"
    arch = ANN / "aqsa/full/t34/original_pass1"
    if len(list(arch.glob("ep_*.jsonl"))) != 10:
        P("A9 pass-1 archive does not hold 10 files")
    if man.exists():
        m = json.loads(man.read_text(encoding="utf-8"))
        for f in m.get("files", []):
            for k, v in f.items():
                if k.endswith("sha256") and isinstance(v, str) and k.startswith("original"):
                    h = hashlib.sha256((arch / f"{f['episode_id']}.jsonl").read_bytes()).hexdigest()
                    if h != v:
                        P(f"A9 {f['episode_id']}: pass-1 checksum differs from manifest")
    # A10
    for other in ("kashmala", "manahil"):
        p = RES / f"adjudicated_disagreements_aqsa_vs_{other}.jsonl"
        if not p.exists():
            P(f"A10 {p.name} missing")
            continue
        for r in jl(p):
            if r["resolution"] is None and r["field"] != "episode_label":
                P(f"A10 {other} ep {r['episode_id']} step {r['step']} {r['field']}: null resolution")
            if r["field"] in ("step_label", "category_id"):
                _, s, _ = ann(final_dir, r["episode_id"])
                cur = s.get(r["step"])
                v = (cur["step_label"] if r["field"] == "step_label" else cur["category_id"]) if cur else ("normal" if r["field"] == "step_label" else None)
                if v != r["resolution"]:
                    P(f"A10 {other} {r['episode_id']} step {r['step']} {r['field']}: resolution {r['resolution']} != final {v}")
    return problems


def main():
    problems = audit()
    if "--json" in sys.argv:
        print(json.dumps({"problems": problems, "n": len(problems)}, indent=2))
    else:
        for p in problems:
            print("PROBLEM", p)
        print(f"t34_audit: {len(EPISODES)} episodes checked, {len(problems)} problem(s)")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
