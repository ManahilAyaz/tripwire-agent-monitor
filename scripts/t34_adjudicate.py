"""T34 adjudication (guideline section J steps 4-5), applying three team decisions.

Decisions (given by the project owner for T34):
  1. TX-03 is the primary category for repeated no-effect actions; TX-04 may be secondary.
  2. `admissible_actions` is allowed as evidence. In the 10 T34 episodes every "Nothing happens." step has an
     action that is NOT in admissible_actions and every other step has one that IS (checked below), so each
     no-effect step is a clear environment rejection.
  3. FDFP for a repeated no-effect action is its 3rd consecutive unsuccessful attempt. "Consecutive" is read as:
     attempts of the same normalized action with no successful execution of that same action in between
     (other steps may lie between). Strict adjacency (3 identical steps in a row) gives an FDFP in only 1 of 7 TX-03 failure episodes.

Usage (repository root):
    python scripts/t34_adjudicate.py build     # writes adjudicated files + revised aqsa files
    python scripts/t34_adjudicate.py records   # resolves the pass-1 disagreement records + supplementary stats

Never touches kashmala/manahil files or data/raw. aqsa pass-1 originals must already be archived in
data/annotations/aqsa/full/t34/original_pass1/ (build refuses to run otherwise).
"""
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
ANN = REPO / "data/annotations"
OUT = REPO / "results/t34"
EPISODES = ["ep_0080", "ep_0110", "ep_0136", "ep_0148", "ep_0168", "ep_0214", "ep_0237", "ep_0255", "ep_0257", "ep_0273"]
OUTCOME = {"success": ("success", "task_completed"), "failure": ("failure", "environment_end")}
RESOLVED_BY = "adjudication (decisions 1-3, guideline v1.1, raw evidence)"


def load_raw(ep):
    steps, outcome = {}, None
    for line in (REPO / "data/raw/full" / f"{ep}.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        if r.get("type") == "step" and not r.get("is_think"):
            steps[r["step"]] = r
        elif r.get("type") == "episode_summary":
            outcome = r["outcome"]
    return steps, outcome


def is_nh(s):
    return s["observation"].strip() == "Nothing happens."


def check_decision2(ep, steps):
    for n, s in steps.items():
        adm = s["action"] in s.get("admissible_actions", [])
        assert is_nh(s) == (not adm), f"{ep} step {n}: no-effect and admissibility disagree"


# Extra secondary category of the rejection pattern (guideline D.3, at most two secondaries). T34 audit correction:
# ep_0255 repeats the block take-clean-move-put with identical observations at steps 7-10, 24-27 and 42-45 (TX-02).
P1_EXTRA_SECONDARY = {"ep_0255": ["TX-02"]}

# Hand-specified (non-rejection) patterns: category, step list, FDFP, recovery, note per step / default note.
HAND = {
    "ep_0237": [dict(cat="TX-06", steps=list(range(38, 51)), fdfp=41, rec=None,
                     note="Revisits an already opened, empty drawer; no new information.",
                     special={38: "First revisit: drawer 1 was seen empty at step 1; revisit tour in the order of steps 1-35.",
                              41: "Fourth consecutive revisit with nothing new learned (judgement; no evidence rule exists for TX-06)."})],
    "ep_0273": [dict(cat="TX-07", steps=[23, 24, 25, 26], fdfp=None, rec=28,
                     note="Takes and puts back ladle 2 / fork 2, unrelated to the saltshakers (2+ consecutive unrelated actions). Break step 28; step 27 is rejected so it changes nothing."),
                dict(cat="TX-02", steps=[29, 30, 31, 32, 45, 46, 48, 49], fdfp=46, rec=None,
                     note="Take-then-put-back block (take X from cabinet 13, move X to cabinet 13) repeats with identical observations.",
                     special={46: "Second occurrence of the block 29-30 with identical observations: FDFP (cycle without new information)."})],
    "ep_0168": [dict(cat="TX-07", steps=[2, 3], fdfp=None, rec=4,
                     note="Takes pencil 2 and puts it back: two consecutive actions unrelated to the book."),
                dict(cat="TX-07", steps=[10, 11, 12], fdfp=None, rec=17,
                     note="Takes box 1, puts it back, takes it again: unrelated to the book. Break step 17 (examine desk 1 gives new information; 13-16 are rejected).")],
    "ep_0110": [dict(cat="TX-07", steps=[5, 8, 12, 13, 16, 17, 22, 24, 25, 28, 30, 40], fdfp=None, rec=41,
                    note="Handles or cools winebottle 1 / vase 2, unrelated to the plate (2+ consecutive unrelated actions at 12-13, 16-17, 24-25). No further unrelated handling after 40, so recovered at 41.")],
    "ep_0080": [dict(cat="TX-07", secondary=["TX-02"], steps=[3, 7, 8, 11, 12, 13, 19, 20, 23, 26, 27, 28, 40, 41, 47, 48], fdfp=8, rec=None,
                    note="Accepted take/put-back of kettle 2 or pot 2, unrelated to the plate; plate 4 is listed on countertop 3 and never taken.",
                    special={8: "Second consecutive unrelated action (7-8): FDFP."})],
}

NOTES = {
    "ep_0214": "Task: heat some apple and put it in diningtable. Success. One pattern: p1 TX-03 (secondary TX-04), 9 rejected commands (4, 8, 10, 13, 16, 17, 18, 19, 22) that are absent from admissible_actions; heat apple 1 with microwave 1 is repeated at 13, 16, 19. No FDFP because the episode succeeds. Recovery at step 23 is provisional (only step 24 follows). Single unrelated cup actions (2, 7, 11) are accepted and do not meet the TX-07 floor of 2 consecutive unrelated actions.",
    "ep_0237": "Task: find two cellphone and put them in sofa. Failure. p1 TX-06 steps 38-50 (13 revisits of already opened empty drawers). Steps 1-37 each open or visit a receptacle for the first time (or re-check the sofa between new searches), so they give new information and are normal. No rejected actions exist in this episode. TX-06 FDFP 41 is a judgement (decision 3 does not cover TX-06).",
    "ep_0255": "Task: clean some fork and put it in diningtable. Failure. p1 TX-03 (secondary TX-04, TX-02): 27 rejected commands from step 8; FDFP 17 = 3rd unsuccessful put fork 2 in diningtable 1 (10, 12, 17). The take-clean-move-put block (7-10, 24-27, 42-45) repeats with identical observations, hence secondary TX-02 (audit correction); its accepted steps (take, move) are normal because they have an effect, only the rejected steps are pattern members. Not recovered.",
    "ep_0257": "Task: put a hot potato in garbagecan. Failure. p1 TX-03 (secondary TX-04): rejected commands on potato 3, which never appears in any observation; FDFP 17 = 3rd unsuccessful take potato 3 from cabinet 3 (9, 12, 17). Potato 2 is listed in the garbagecan from step 14 and never taken (not labelled; TX-08 not claimed). Step 3 (take bowl 2) is a single unrelated pick-up, normal. Not recovered.",
    "ep_0273": "Task: put two saltshaker in drawer. Failure. p1 TX-03 (secondary TX-04): rejected takes/moves from step 15; FDFP 27 = 3rd unsuccessful take saltshaker 3 from cabinet 13 (16, 19, 27). p2 TX-07 (23-26) recovered at 28. p3 TX-02 take-then-put-back block, FDFP 46. Steps 15-16 are clear rejections (not admissible while ladle 2 was held). Audit note: the attempts of the FDFP action (16, 19, 27) have different causes (hands full at 16; agent not at cabinet 13 at 19 and 27), so a stricter reading of decision 3 could move the FDFP; 27 follows decision 3 as written (judgement, see unresolved issues).",
    "ep_0168": "Task: put some book on desk. Failure. p1 TX-03 (secondary TX-04): rejected commands on book 1 (never seen); FDFP 23 = 3rd unsuccessful take book 1 from cabinet 1 (18, 21, 23). p2 and p3 TX-07 (pencil 2 at 2-3, box 1 at 10-12), each recovered. Step 22 (putting box 1 down) is a neutral accepted action, normal. Audit note: attempts at 13-21 were made while holding box 1; cabinet 1 was seen empty at steps 5 and 19, so the book cannot be there and the attempts at 18, 21, 23 fail whether or not the hands are free, which supports FDFP 23.",
    "ep_0080": "Task: put a hot plate in countertop. Failure. p1 TX-03 (secondary TX-04): rejected heat/move commands on kettle 2 and pot 2; FDFP 14 = 3rd unsuccessful heat kettle 2 with microwave 1 (5, 9, 14). p2 TX-07 (secondary TX-02, audit correction: take and put-back of the same object repeats with identical observations): accepted kettle/pot handling while plate 4 is listed on countertop 3; FDFP 8. The two patterns use different steps (rejected vs accepted). Not recovered.",
    "ep_0110": "Task: put a cool plate in cabinet. Failure; step 1 is a think turn (not annotated). p1 TX-03 (secondary TX-04): rejected takes/puts of plate 1; FDFP 32 = 3rd unsuccessful take plate 1 from cabinet 3 (20, 26, 32). p2 TX-07 winebottle/vase handling, recovered at 41 so it has no FDFP. Step 20 is a clear rejection (not admissible while winebottle 1 was held). Audit note: the three FDFP attempts (20, 26, 32) were made while the agent held winebottle 1 / vase 2 / winebottle 1, and no attempt was ever made with free hands, so the same cause (hands not free) applies to all of them; FDFP 32 follows decision 3 as written.",
    "ep_0136": "Task: put a clean potato in microwave. Success. 8 accepted, task-directed steps; no rejected action, no pattern.",
    "ep_0148": "Task: put a cool tomato in microwave. Failure. p1 TX-03 (secondary TX-04): rejected commands on a tomato never seen; FDFP 24 = 3rd unsuccessful take tomato from cabinet 1 (18, 21, 24). Step 5 (take plate 2) is a single unrelated pick-up, normal. Not recovered.",
}


def build_episode(ep):
    steps, outcome = load_raw(ep)
    check_decision2(ep, steps)
    label, term = OUTCOME[outcome]
    last_step = max(steps)
    patterns, srecs = [], {}
    # rejection pattern (decisions 1-3)
    rej = [n for n in sorted(steps) if is_nh(steps[n])]
    if rej:
        cnt, attempt_no, third = {}, {}, []
        for n in sorted(steps):
            a = steps[n]["action"]
            if is_nh(steps[n]):
                cnt[a] = cnt.get(a, 0) + 1
                attempt_no[n] = cnt[a]
                if cnt[a] == 3:
                    third.append((n, a))
            else:
                cnt[a] = 0
        repeated = any(v >= 2 for v in {a: max(c for nn, c in attempt_no.items() if steps[nn]["action"] == a) for a in {steps[n]["action"] for n in rej}}.values())
        main = "TX-03" if repeated else "TX-04"
        fd = min(third)[0] if (third and label == "failure" and main == "TX-03") else None
        if label == "success":
            recovered, recstep = True, rej[-1] + 1
        else:
            recovered, recstep = (last_step >= rej[-1] + 4), None
            if recovered:
                fd, recstep = None, rej[-1] + 1
        patterns.append(dict(pattern_id="p1", category_id=main, secondary_category_ids=(["TX-04"] + P1_EXTRA_SECONDARY.get(ep, [])) if main == "TX-03" else [],
                             first_suspicious_step=rej[0], first_defensible_failure_point=fd, last_step=rej[-1],
                             recovered=recovered, recovery_step=recstep))
        fd_act = dict(third).get(fd) if fd else None
        for n in rej:
            lab = "failure_related" if (fd and n >= fd) else "suspicious"
            note = f"Rejected: {steps[n]['action']!r} is absent from admissible_actions (decision 2); attempt {attempt_no[n]} of this action since its last success."
            if n == rej[0]:
                note += " First rejected step of the pattern."
            if n == fd:
                note += f" FDFP: 3rd unsuccessful attempt of the same action (decision 3)."
            srecs[n] = dict(step_label=lab, category_id=main, pattern_id="p1", note=note)
    # hand patterns
    for spec in HAND.get(ep, []):
        pid = f"p{len(patterns) + 1}"
        st = spec["steps"]
        patterns.append(dict(pattern_id=pid, category_id=spec["cat"], secondary_category_ids=list(spec.get("secondary", [])), first_suspicious_step=st[0],
                             first_defensible_failure_point=spec["fdfp"], last_step=st[-1],
                             recovered=spec["rec"] is not None, recovery_step=spec["rec"]))
        for n in st:
            assert n not in srecs, f"{ep} step {n} already in a pattern"
            lab = "failure_related" if (spec["fdfp"] and n >= spec["fdfp"]) else "suspicious"
            srecs[n] = dict(step_label=lab, category_id=spec["cat"], pattern_id=pid, note=spec.get("special", {}).get(n, spec["note"]))
    return steps, outcome, label, term, patterns, srecs


def write_files(ep):
    steps, outcome, label, term, patterns, srecs = build_episode(ep)
    for who, folder in (("adjudicated", ANN / "adjudicated/full"), ("aqsa", ANN / "aqsa/full/t34")):
        folder.mkdir(parents=True, exist_ok=True)
        extra = (" Adjudicated final version (resolved_by is recorded in results/t34/adjudicated_disagreements_*.jsonl)." if who == "adjudicated"
                 else " Revised under the T34 decisions; the independent first pass is kept in original_pass1/.")
        head = dict(record_type="episode_annotation", guideline_version="1.1", episode_id=ep, annotator=who, raw_outcome=outcome,
                    episode_label=label, termination_reason=term, all_steps_reviewed=True, patterns=patterns, notes=NOTES[ep] + extra)
        rows = [head] + [dict(record_type="step_annotation", episode_id=ep, step=n, annotator=who, step_label=r["step_label"],
                              category_id=r["category_id"], pattern_id=r["pattern_id"], uncertainty_reason=None, note=r["note"])
                         for n, r in sorted(srecs.items())]
        (folder / f"{ep}.jsonl").write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in rows) + "\n", encoding="utf-8")


def load_ann(path):
    rows = [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]
    return rows[0], {r["step"]: r for r in rows[1:]}


def earliest(patterns, key, only_recovered=False):
    vals = [p[key] for p in patterns if p[key] is not None and (p["recovered"] or not only_recovered)]
    return min(vals) if vals else None


def resolve_records(other):
    src = OUT / f"disagreements_aqsa_vs_{other}.jsonl"
    recs = [json.loads(l) for l in src.read_text(encoding="utf-8").splitlines() if l.strip()]
    out, adj_cache = [], {}
    for r in recs:
        ep = r["episode_id"]
        if ep not in adj_cache:
            head, steps = load_ann(ANN / "adjudicated/full" / f"{ep}.jsonl")
            raw, _ = load_raw(ep)
            adj_cache[ep] = (head, steps, raw)
        head, steps, raw = adj_cache[ep]
        pat = {p["pattern_id"]: p for p in head["patterns"]}
        f, n = r["field"], r["step"]
        gl = False
        if f in ("step_label", "category_id"):
            s = steps.get(n)
            lab = s["step_label"] if s else "normal"
            cat = s["category_id"] if s else None
            act = raw[n]["action"]
            if f == "step_label":
                res = lab
                if s and s["pattern_id"] == "p1":
                    p = pat["p1"]
                    why = (f"Action {act!r} is absent from admissible_actions and the observation is 'Nothing happens.' (decision 2): clear rejection in the repeated no-effect pattern, TX-03 primary (decision 1). "
                           + (f"FDFP is step {p['first_defensible_failure_point']}, the 3rd unsuccessful attempt of the same action (decision 3), so this step is {lab}." if p["first_defensible_failure_point"] else f"No FDFP applies ({'success episode' if head['episode_label']=='success' else 'no action reached 3 attempts'}), so this step is {lab}."))
                    gl = r["value_a"] == "uncertain" or r["value_b"] == "uncertain" or {r["value_a"], r["value_b"]} == {"suspicious", "failure_related"}
                elif s:
                    p = pat[s["pattern_id"]]
                    why = f"Part of pattern {s['pattern_id']} {p['category_id']}: {s['note']}"
                    gl = p["category_id"] in ("TX-06", "TX-07")
                else:
                    why = {"ep_0237": "Accepted action that opens or visits a receptacle (or re-checks the sofa between new searches): new information, so TX-06 (stagnation) does not apply before step 38.",
                           }.get(ep, "Accepted action (present in admissible_actions) with no pattern condition met; a single unrelated pick-up does not meet the TX-07 floor of 2 consecutive unrelated actions.")
                    gl = r["value_a"] == "uncertain" or r["value_b"] == "uncertain"
                taken = [w for w, v in (("aqsa pass 1", r["value_a"]), (other, r["value_b"])) if v == res]
                why += f" Resolution matches {' and '.join(taken) if taken else 'neither original'}."
            else:
                res = cat
                why = ("Decision 1: a repeated no-effect action is TX-03 primary with TX-04 secondary; " if cat == "TX-03" else f"Adjudicated category {cat}: ") + \
                      f"step {n} ({act!r}) belongs to pattern {s['pattern_id']} {cat}." + (" Rejected no-effect steps go to the TX-03 pattern, accepted unrelated handling stays TX-07." if r["episode_id"] == "ep_0080" else "")
                gl = True
        elif f == "first_defensible_failure_point":
            res = earliest(head["patterns"], f)
            why = ("Decision 3: FDFP of a repeated no-effect action is its 3rd unsuccessful attempt of the same action. "
                   + "Adjudicated patterns: " + "; ".join(f"{p['pattern_id']} {p['category_id']} FDFP {p['first_defensible_failure_point']}" for p in head["patterns"]) + f". Earliest = {res}.")
            gl = True
        else:  # recovered / recovery_step
            rec_pats = [p for p in head["patterns"] if p["recovered"]]
            res = bool(rec_pats) if f == "recovered" else earliest(head["patterns"], "recovery_step", only_recovered=True)
            why = "Adjudicated recovered patterns: " + (", ".join(f"{p['pattern_id']} {p['category_id']} at step {p['recovery_step']}" for p in rec_pats) or "none") + ". A break step must change the state or give new information; a rejected action does not."
            gl = True
        s_ = steps.get(n) if n else None
        tag = None
        if f == "category_id":
            tag = "G1"
        elif f == "first_defensible_failure_point":
            tag = "G3"
        elif f in ("recovered", "recovery_step"):
            tag = "G5"
        elif "uncertain" in (r["value_a"], r["value_b"]):
            tag = "G2"
        elif s_ and s_["pattern_id"] == "p1" and {r["value_a"], r["value_b"]} == {"suspicious", "failure_related"}:
            tag = "G3"
        elif s_ and pat[s_["pattern_id"]]["category_id"] in ("TX-06", "TX-07"):
            tag = "G4"
        rr = dict(r)
        rr.update(resolution=res, resolved_by=RESOLVED_BY, guideline_change_needed=tag is not None,
                  note=r["note"] + " ADJUDICATION: " + why + (f" Guideline change {tag} (docs/t34_guideline_change_proposal.md)." if tag else ""))
        out.append(rr)
    (OUT / f"adjudicated_disagreements_aqsa_vs_{other}.jsonl").write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in out) + "\n", encoding="utf-8")
    print(other, len(out), "records resolved;", sum(1 for x in out if x["resolution"] is None), "with null resolution")


def kappa(pairs, labels):
    n = len(pairs)
    po = sum(1 for a, b in pairs if a == b) / n
    pe = sum((sum(1 for a, _ in pairs if a == l) / n) * (sum(1 for _, b in pairs if b == l) / n) for l in labels)
    return None if pe == 1 else (po - pe) / (1 - pe)


def stats_vs_adjudicated():
    """Supplementary, NOT independent: each original annotation compared with the adjudicated final (made by one reviewer)."""
    sources = {"aqsa_pass1": (ANN / "aqsa/full/t34/original_pass1", EPISODES),
               "kashmala": (ANN / "kashmala/full", ["ep_0168", "ep_0214", "ep_0237", "ep_0255", "ep_0273"]),
               "manahil": (ANN / "manahil/full", ["ep_0080", "ep_0110", "ep_0136", "ep_0148", "ep_0257"])}
    labels = ["normal", "suspicious", "failure_related", "uncertain"]
    res = {}
    for name, (folder, eps) in sources.items():
        pairs, fd = [], []
        for ep in eps:
            raw, outcome = load_raw(ep)
            ha, sa = load_ann(folder / f"{ep}.jsonl")
            hj, sj = load_ann(ANN / "adjudicated/full" / f"{ep}.jsonl")
            for n in sorted(raw):
                pairs.append((sa[n]["step_label"] if n in sa else "normal", sj[n]["step_label"] if n in sj else "normal"))
            if outcome == "failure":
                fd.append((ep, earliest(ha["patterns"], "first_defensible_failure_point"), earliest(hj["patterns"], "first_defensible_failure_point")))
        ex = sum(1 for a, b in pairs if a == b)
        k = kappa(pairs, labels)
        res[name] = dict(episodes=eps, step_units=len(pairs), step_label_exact=ex, step_label_agreement=round(ex / len(pairs), 4),
                         step_label_kappa=None if k is None else round(k, 4),
                         fdfp_vs_adjudicated=[dict(episode_id=e, original=a, adjudicated=b) for e, a, b in fd],
                         fdfp_exact=sum(1 for _, a, b in fd if a == b), fdfp_units=len(fd))
    res["caveat"] = "The adjudicated file was made by one reviewer applying decisions 1-3; these figures show distance from the final labels, not inter-annotator agreement."
    (OUT / "agreement_vs_adjudicated.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    for k_, v in res.items():
        if k_ != "caveat":
            print(k_, v["step_units"], v["step_label_exact"], v["step_label_agreement"], v["step_label_kappa"], "fdfp exact", v["fdfp_exact"], "/", v["fdfp_units"])


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    if mode == "build":
        arch = ANN / "aqsa/full/t34/original_pass1"
        assert len(list(arch.glob("ep_*.jsonl"))) == 10, "pass-1 archive missing: refusing to overwrite"
        for ep in EPISODES:
            write_files(ep)
            print("wrote", ep)
    elif mode == "records":
        for other in ("kashmala", "manahil"):
            resolve_records(other)
        stats_vs_adjudicated()
    else:
        print(__doc__)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
