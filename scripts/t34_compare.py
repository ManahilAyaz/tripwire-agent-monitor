"""T34 inter-annotator comparison: aqsa vs kashmala on the overlap episodes (guideline section J).

Usage (repository root):
    python scripts/t34_compare.py

Aqsa independent first pass: data/annotations/aqsa/full/t34/original_pass1/ep_XXXX.jsonl (kashmala: data/annotations/kashmala/full/).
Read-only on data/annotations and data/raw. Writes only under results/t34/:
    disagreements_aqsa_vs_{B}.jsonl   every difference, section J disagreement-record format
                                           (resolution / resolved_by / guideline_change_needed stay null: not adjudicated)
    adjudication_pending_{B}.jsonl             one pending item per episode-level group, for the review step
    agreement_aqsa_vs_{B}.json        counts and agreement figures with the units used

Units: every environment step of each episode (think turns excluded); a step not listed in an annotation
file is 'normal' because both files have all_steps_reviewed = true (checked). Annotator A = aqsa, B = kashmala.
"""
import json
import sys
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
A = "aqsa"
SETS = {"kashmala": ["ep_0168", "ep_0214", "ep_0237", "ep_0255", "ep_0273"],
        "manahil": ["ep_0080", "ep_0110", "ep_0136", "ep_0148", "ep_0257"]}
B = sys.argv[1] if len(sys.argv) > 1 else "kashmala"  # python scripts/t34_compare.py [kashmala|manahil]
EPISODES = SETS[B]
LABELS = ["normal", "suspicious", "failure_related", "uncertain"]
OUT = REPO / "results" / "t34"


def load_ann(who, ep):
    folder = REPO / "data/annotations" / who / "full" / ("t34/original_pass1" if who == A else "")  # independent first pass of aqsa (archived before revision)
    rows = [json.loads(l) for l in (folder / f"{ep}.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    return rows[0], {r["step"]: r for r in rows[1:]}


def load_raw(ep):
    steps, outcome = {}, None
    for l in (REPO / "data/raw/full" / f"{ep}.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(l)
        if r.get("type") == "step" and not r.get("is_think"):
            steps[r["step"]] = r
        elif r.get("type") == "episode_summary":
            outcome = r["outcome"]
    return steps, outcome


def earliest(patterns, key):
    vals = [p[key] for p in patterns if p[key] is not None]
    return min(vals) if vals else None


def kappa(pairs, labels):
    n = len(pairs)
    po = sum(1 for a, b in pairs if a == b) / n
    ca, cb = Counter(a for a, _ in pairs), Counter(b for _, b in pairs)
    pe = sum((ca[l] / n) * (cb[l] / n) for l in labels)
    return None if pe == 1 else (po - pe) / (1 - pe)


def dtype_step_label(va, vb):
    if "uncertain" in (va, vb):
        return "ambiguous_observation"
    if (
        (va == "suspicious" and vb == "failure_related")
        or (va == "failure_related" and vb == "suspicious")
    ):
        return "evidence_bar_interpretation"
    return "pattern_boundary"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    disagreements, pending, pairs, cat_pairs = [], [], [], []
    per_episode, fd_rows, rec_rows = {}, [], []
    for ep in EPISODES:
        ha, sa = load_ann(A, ep)
        hb, sb = load_ann(B, ep)
        raw, outcome = load_raw(ep)
        assert ha["all_steps_reviewed"] and hb["all_steps_reviewed"], ep
        assert ha["episode_id"] == hb["episode_id"] == ep and ha["raw_outcome"] == hb["raw_outcome"] == outcome, ep
        for who, s in ((A, sa), (B, sb)):
            assert set(s) <= set(raw), f"{who} {ep}: annotated step missing from raw or is a think turn"
        eg = []

        def add(step, field, va, vb, dtype, note):
            rec = {"record_type": "disagreement", "episode_id": ep, "step": step, "field": field,
                   "annotator_a": A, "value_a": va, "annotator_b": B, "value_b": vb, "disagreement_type": dtype,
                   "resolution": None, "resolved_by": None, "guideline_change_needed": None, "note": note}
            disagreements.append(rec)
            eg.append(rec)

        if ha["episode_label"] != hb["episode_label"]:
            add(None, "episode_label", ha["episode_label"], hb["episode_label"], "other", "Episode label is derived from raw outcome.")
        units = agree = 0
        for n in sorted(raw):
            ra, rb = sa.get(n), sb.get(n)
            la = ra["step_label"] if ra else "normal"
            lb = rb["step_label"] if rb else "normal"
            ca = ra["category_id"] if ra else None
            cb = rb["category_id"] if rb else None
            pairs.append((la, lb))
            units += 1
            ev = f"Raw step {n}: action {raw[n]['action']!r} -> observation {str(raw[n]['observation'])[:160]!r}."
            na = (ra["note"].rstrip(".") if ra and ra["note"] else "no step note (unlisted = normal)" if not ra else "no step note recorded")
            nb = (rb["note"].rstrip(".") if rb and rb["note"] else "no step note (unlisted = normal)" if not rb else "no step note recorded")
            if la == lb:
                agree += 1
            else:
                add(n, "step_label", la, lb, dtype_step_label(la, lb),
                    f"{ev} {A}: {la} ({ca or 'no category'}): {na}. {B}: {lb} ({cb or 'no category'}): {nb}.")
            if ca and cb:
                cat_pairs.append((ca, cb))
                if ca != cb:
                    add(n, "category_id", ca, cb, "category_precedence",
                        f"{ev} Taxonomy difference on a step both annotators flagged. {A}: {ca} ({na}). {B}: {cb} ({nb}).")
        fa, fb = earliest(ha["patterns"], "first_defensible_failure_point"), earliest(hb["patterns"], "first_defensible_failure_point")
        if ha["episode_label"] == "failure":
            fd_rows.append((ep, fa, fb))
            if fa != fb:
                add(None, "first_defensible_failure_point", fa, fb, "evidence_bar_interpretation",
                    f"Earliest FDFP over the annotator's patterns. {A} patterns: " + "; ".join(f"{p['pattern_id']} {p['category_id']} FDFP {p['first_defensible_failure_point']}" for p in ha["patterns"]) +
                    f". {B} patterns: " + "; ".join(f"{p['pattern_id']} {p['category_id']} FDFP {p['first_defensible_failure_point']}" for p in hb["patterns"]) + ".")
        ra_ = any(p["recovered"] for p in ha["patterns"]); rb_ = any(p["recovered"] for p in hb["patterns"])
        rsa, rsb = earliest([p for p in ha["patterns"] if p["recovered"]], "recovery_step"), earliest([p for p in hb["patterns"] if p["recovered"]], "recovery_step")
        rec_rows.append((ep, ra_, rb_, rsa, rsb))
        if ra_ != rb_:
            add(None, "recovered", ra_, rb_, "pattern_boundary", f"Any pattern recovered. {A} recovered patterns: {[p['pattern_id']+' '+p['category_id'] for p in ha['patterns'] if p['recovered']]}; {B}: {[p['pattern_id']+' '+p['category_id'] for p in hb['patterns'] if p['recovered']]}.")
        elif ra_ and rsa != rsb:
            add(None, "recovery_step", rsa, rsb, "pattern_boundary", f"Earliest recovery step among recovered patterns ({A}: {rsa}, {B}: {rsb}).")
        per_episode[ep] = {"episode_label": ha["episode_label"], "episode_label_match": ha["episode_label"] == hb["episode_label"], "step_units": units, "step_label_agree": agree,
                           "step_label_agreement": round(agree / units, 4), "disagreement_records": len(eg),
                           "main_categories_a": [p["category_id"] for p in ha["patterns"]], "main_categories_b": [p["category_id"] for p in hb["patterns"]]}
        by_field = Counter(d["field"] for d in eg)
        steps_d = sorted(d["step"] for d in eg if d["field"] == "step_label")
        pending.append({"record_type": "adjudication_item", "episode_id": ep, "status": "pending", "annotator_a": A, "annotator_b": B,
                        "disagreement_counts_by_field": dict(by_field), "step_label_disagreement_steps": steps_d,
                        "decision": None, "resolved_by": None, "guideline_change_needed": None,
                        "note": "Not adjudicated. Decide with the guideline (sections E, F, G, D.2) in the review step; original files stay unchanged."})
    n = len(pairs)
    exact = sum(1 for a, b in pairs if a == b)
    flagged = [("flagged" if a != "normal" else "normal", "flagged" if b != "normal" else "normal") for a, b in pairs]
    k4 = kappa(pairs, LABELS)
    kb = kappa(flagged, ["normal", "flagged"])
    fd_diff = [abs(a - b) for _, a, b in fd_rows if a is not None and b is not None]
    summary = {
        "annotators": {"A": A, "B": B}, "guideline_version": "1.1",
        "episodes": EPISODES, "episode_label_agreement": f"{sum(1 for ep in EPISODES if per_episode[ep]['episode_label_match'])}/{len(EPISODES)} (labels are derived from raw outcome)",
        "step_units": n, "step_label_exact_agreement": exact, "step_label_agreement": round(exact / n, 4),
        "step_label_kappa_4_labels": None if k4 is None else round(k4, 4),
        "step_label_confusion": {f"{a}|{b}": c for (a, b), c in sorted(Counter(pairs).items())},
        "supplementary_flagged_vs_normal_agreement": round(sum(1 for a, b in flagged if a == b) / n, 4),
        "supplementary_flagged_vs_normal_kappa": None if kb is None else round(kb, 4),
        "category_units_both_flagged": len(cat_pairs), "category_agree": sum(1 for a, b in cat_pairs if a == b),
        "category_agreement": round(sum(1 for a, b in cat_pairs if a == b) / len(cat_pairs), 4) if cat_pairs else None,
        "fdfp_failure_episodes": [{"episode_id": e, A: a, B: b} for e, a, b in fd_rows],
        "fdfp_exact": sum(1 for d in fd_diff if d == 0), "fdfp_within_1": sum(1 for d in fd_diff if d <= 1), "fdfp_within_2": sum(1 for d in fd_diff if d <= 2),
        "fdfp_units": len(fd_rows),
        "recovery_any_pattern": [{"episode_id": e, A: a, B: b, f"{A}_earliest_recovery_step": x, f"{B}_earliest_recovery_step": y} for e, a, b, x, y in rec_rows],
        "disagreement_records_total": len(disagreements), "disagreement_records_by_field": dict(Counter(d["field"] for d in disagreements)),
        "per_episode": per_episode,
    }
    (OUT / f"disagreements_aqsa_vs_{B}.jsonl").write_text("\n".join(json.dumps(d, ensure_ascii=False) for d in disagreements) + "\n", encoding="utf-8")
    (OUT / f"adjudication_pending_{B}.jsonl").write_text("\n".join(json.dumps(d, ensure_ascii=False) for d in pending) + "\n", encoding="utf-8")
    (OUT / f"agreement_aqsa_vs_{B}.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k not in ("per_episode", "step_label_confusion")}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
