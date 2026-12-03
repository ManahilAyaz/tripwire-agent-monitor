"""Annotation helper for T25/T37 (docs/annotation_guideline.md v1.1).

Does not label anything itself - annotation is a human task (CLAUDE.md). This only
(a) shows an episode the way the guideline says an annotator is allowed to see it, split
into the Pass 1 / Pass 2 views from guideline section "Workflow for one episode", and
(b) scaffolds the fixed, non-judgement part of an `episode_annotation` record so you're not
retyping the outcome-mapping table by hand for every episode.

Pass 1 view shows only what guideline section A allows: `task_input`, `initial_observation`,
and per step `step`, `action`, `observation`, `parse_ok`. No `outcome`, no `thought`
(guideline section L.1 default), no `retry_count`/`timestamp` (section A), and none of
`raw_action`/`mapping`/`normalized_action`/`similarity`/`admissible_actions` (not in the
annotator's allowed field list either).

Usage (pilot batch, contiguous range, T25):
    python scripts/annotate_episode.py list --first ep_0001 --last ep_0014 --annotations-dir data/annotations/kashmala/pilot
    python scripts/annotate_episode.py pass1 ep_0003
    python scripts/annotate_episode.py pass2 ep_0003
    python scripts/annotate_episode.py scaffold ep_0003 --annotator kashmala --out data/annotations/kashmala/pilot/ep_0003.jsonl
    python scripts/annotate_episode.py annotate ep_0003 --annotator kashmala --out data/annotations/kashmala/pilot/ep_0003.jsonl
    python scripts/annotate_episode.py add-pattern ep_0003 --annotator kashmala --out data/annotations/kashmala/pilot/ep_0003.jsonl

Usage (full-corpus sample, scattered IDs, T37):
    python scripts/annotate_episode.py --raw-dir data/raw/full list --ids-file data/splits/annotation_sample/kashmala_ids.txt --annotations-dir data/annotations/kashmala/full
    python scripts/annotate_episode.py --raw-dir data/raw/full annotate ep_0002 --annotator kashmala --out data/annotations/kashmala/full/ep_0002.jsonl

    # Or run the whole batch in one sitting - after each episode is written, it moves
    # straight on to the next not-yet-annotated episode in the file, in order, until done:
    python scripts/annotate_episode.py --raw-dir data/raw/full annotate --ids-file data/splits/annotation_sample/kashmala_ids.txt --annotations-dir data/annotations/kashmala/full --annotator kashmala

One annotation file per episode, per guideline section I:
data/annotations/<annotator>/<pilot|full>/<episode_id>.jsonl.

Pilot (ep_0001..ep_0040) and full-corpus (ep_0001..ep_0283) episodes reuse the same id
numbering but are different trajectories - --out/--annotations-dir MUST end in .../pilot/ or
.../full/ matching --raw-dir (checked and refused otherwise, see _check_corpus_matches), or
an episode already annotated in one corpus silently looks "already done" for the other.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from tripwire.trajectory.logger import load_prefix, read_jsonl

REPO = Path(__file__).resolve().parents[1]

# Guideline section B - fixed, not an annotator judgement call.
OUTCOME_MAP = {
    "success": ("success", "task_completed"),
    "failure": ("failure", "environment_end"),
    "max_steps": ("failure", "step_limit"),
    "error": ("inconclusive", "infrastructure_error"),
}

STEP_ANNOTATION_TEMPLATE = (
    '{{"record_type": "step_annotation", "episode_id": "{episode_id}", "step": <N>, '
    '"annotator": "{annotator}", "step_label": "suspicious|failure_related|uncertain", '
    '"category_id": "TX-0x", "pattern_id": "p1", "uncertainty_reason": null, "note": ""}}'
)

# Guideline docs/taxonomy.md section 3.
TX_CODES = {f"TX-{i:02d}" for i in range(1, 9)} | {"TX-99"}
# Guideline section G.
UNCERTAINTY_REASONS = {
    "ambiguous_action",
    "truncated_observation",
    "insufficient_evidence",
    "missing_context",
    "log_gap",
}


def _episode_path(raw_dir: str, episode_id: str) -> Path:
    return Path(raw_dir) / f"{episode_id}.jsonl"


def _corpus_from_raw_dir(raw_dir: str) -> str:
    """The data/raw/<corpus> segment (pilot or full) --raw-dir points at."""
    return Path(raw_dir).name


def _check_corpus_matches(out_dir: Path, raw_dir: str) -> str | None:
    """Returns an error message, or None if `out_dir` (the annotation file's parent
    directory) ends in the same pilot/full segment as --raw-dir.

    Pilot and full-corpus episodes reuse the same ep_0001.. numbering (confirmed:
    data/raw/pilot/ep_0002.jsonl and data/raw/full/ep_0002.jsonl are different trajectories
    with the same id). An annotation output path that doesn't encode which corpus it's for
    can silently collide with an unrelated episode of the same id already annotated from the
    other corpus - which is exactly what happened to the T37 full-corpus sample's ep_0002/
    ep_0008/ep_0014: they already existed from T25's pilot batch, so the old flat
    data/annotations/<annotator>/<episode_id>.jsonl layout made the "already annotated?"
    check skip them instead of annotating the (different) full-corpus episode. The fix is
    the nested layout this checks for: data/annotations/<annotator>/<pilot|full>/<episode_id>.jsonl.
    """
    corpus = _corpus_from_raw_dir(raw_dir)
    if out_dir.name != corpus:
        return (
            f"--out/--annotations-dir must end in .../{corpus}/, matching --raw-dir {raw_dir!r} "
            f"(got .../{out_dir.name}/) - use data/annotations/<annotator>/{corpus}/<episode_id>.jsonl"
        )
    return None


def _resolve_within(candidate: str | Path, *root_parts: str, repo: Path = REPO) -> Path | None:
    """Resolves `candidate` and rejects anything outside <repo>/<root_parts>. Returns None if
    rejected. The root (e.g. data/raw or data/annotations) must already exist; `candidate`
    itself need not (a new annotation file doesn't exist yet).

    In batch mode (--ids-file), `episode_id` - and so both the raw path read and the
    annotation path written - comes from file content, not a one-off CLI argument the user
    typed. A stray ".." entry in that file is a system boundary the same way a CLI-supplied
    path is elsewhere in this repo (validate_logs.py, validate_annotations.py): resolve it and
    check containment before ever opening it, rather than trusting the joined path.
    """
    try:
        root = repo.joinpath(*root_parts).resolve(strict=True)
        resolved = Path(candidate).expanduser().resolve()
        resolved.relative_to(root)
    except (OSError, RuntimeError, ValueError):
        return None
    return resolved


def _load_summary(path: Path) -> dict | None:
    records = read_jsonl(path)
    return next((r for r in records if r.get("type") == "episode_summary"), None)


def _print_pass1(prefix: dict) -> None:
    print(f"task_input: {prefix['task_input']}")
    print(f"initial_observation: {prefix['initial_observation']}")
    print()
    for step in prefix["steps"]:
        print(
            f"step {step['step']:>3} | parse_ok={step['parse_ok']!s:<5} | "
            f"action: {step['action']!r}\n          observation: {step['observation']!r}"
        )


def cmd_pass1(args: argparse.Namespace) -> None:
    path = _episode_path(args.raw_dir, args.episode_id)
    if _load_summary(path) is None:
        print(f"{args.episode_id}: no episode_summary line - unfinished, do not annotate.")
        return

    prefix = load_prefix(path, k=10**9)
    print(f"=== {args.episode_id} - PASS 1 (outcome hidden) ===")
    _print_pass1(prefix)


def cmd_pass2(args: argparse.Namespace) -> None:
    path = _episode_path(args.raw_dir, args.episode_id)
    summary = _load_summary(path)
    if summary is None:
        print(f"{args.episode_id}: no episode_summary line - unfinished, do not annotate.")
        return

    raw_outcome = summary["outcome"]
    if raw_outcome not in OUTCOME_MAP:
        print(
            f"{args.episode_id}: raw outcome {raw_outcome!r} is not one of "
            f"{sorted(OUTCOME_MAP)} - schema violation, report to the logger owner instead "
            "of annotating it."
        )
        return

    episode_label, termination_reason = OUTCOME_MAP[raw_outcome]
    print(f"=== {args.episode_id} - PASS 2 (outcome revealed) ===")
    print(f"raw_outcome: {raw_outcome}")
    print(f"episode_label: {episode_label}")
    print(f"termination_reason: {termination_reason}")
    if episode_label != "failure":
        print("Not a failure episode - no FDFP to find; strongest step_label is 'suspicious'.")
    if episode_label == "inconclusive":
        print("inconclusive - do not label any step 'failure_related' (guideline section G).")


def cmd_scaffold(args: argparse.Namespace) -> None:
    path = _episode_path(args.raw_dir, args.episode_id)
    summary = _load_summary(path)
    if summary is None:
        print(f"{args.episode_id}: no episode_summary line - unfinished, do not annotate.")
        return

    raw_outcome = summary["outcome"]
    if raw_outcome not in OUTCOME_MAP:
        print(f"{args.episode_id}: raw outcome {raw_outcome!r} is not a valid schema value.")
        return
    episode_label, termination_reason = OUTCOME_MAP[raw_outcome]

    out_path = Path(args.out)
    corpus_error = _check_corpus_matches(out_path.parent, args.raw_dir)
    if corpus_error:
        print(f"{args.episode_id}: {corpus_error}")
        return
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists():
        existing = read_jsonl(out_path)
        if any(
            r.get("record_type") == "episode_annotation" and r.get("episode_id") == args.episode_id
            for r in existing
        ):
            print(f"{args.episode_id}: already scaffolded in {out_path} - not adding a duplicate.")
            return

    record = {
        "record_type": "episode_annotation",
        "guideline_version": "1.1",
        "episode_id": args.episode_id,
        "annotator": args.annotator,
        "raw_outcome": raw_outcome,
        "episode_label": episode_label,
        "termination_reason": termination_reason,
        "all_steps_reviewed": False,
        "patterns": [],
        "notes": "",
    }
    with out_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")

    print(f"Scaffolded episode_annotation for {args.episode_id} in {out_path}")
    print("Fill in: patterns (see docs/annotation_guideline.md section I), notes, and")
    print("all_steps_reviewed (set true once every step has been looked at). Then append")
    print("one step_annotation line per flagged step, e.g.:")
    print(STEP_ANNOTATION_TEMPLATE.format(episode_id=args.episode_id, annotator=args.annotator))


def _parse_step_spec(spec: str) -> list[int]:
    """Parse "5,7-9,12" into [5, 7, 8, 9, 12]. Blank input -> []."""
    spec = spec.strip()
    if not spec:
        return []
    steps: list[int] = []
    for token in spec.split(","):
        token = token.strip()
        if not token:
            continue
        if "-" in token:
            start_str, end_str = token.split("-", 1)
            start, end = int(start_str), int(end_str)
            if end < start:
                raise ValueError(f"range {token!r} has its end before its start")
            steps.extend(range(start, end + 1))
        else:
            steps.append(int(token))
    return steps


def _ask_steps(prompt: str) -> list[int]:
    while True:
        try:
            return _parse_step_spec(input(prompt))
        except ValueError as exc:
            print(f"  could not parse that ({exc}) - try again, e.g. '5,7-9,12'")


def _ask(prompt: str) -> str:
    return input(prompt).strip()


def _ask_optional_int(prompt: str) -> int | None:
    while True:
        raw = input(prompt).strip()
        if not raw:
            return None
        try:
            return int(raw)
        except ValueError:
            print("  not a number - try again, or leave blank")


def _ask_int(prompt: str) -> int:
    while True:
        raw = input(prompt).strip()
        try:
            return int(raw)
        except ValueError:
            print("  not a number - try again")


def _ask_yes_no(prompt: str) -> bool:
    return input(prompt).strip().lower() in ("y", "yes")


def _ask_one_pattern(pattern_id: str) -> dict | None:
    """Collects one pattern's outcome-blind answers (section A/E). Returns None if the
    steps prompt was left blank - i.e. there's nothing here to call a pattern."""
    flagged_steps = _ask_steps(
        f"[{pattern_id}] Pattern steps - every step that belongs to it "
        "(e.g. 5,7-9,23-50; blank = none): "
    )
    if not flagged_steps:
        return None
    category_id = _ask(f"[{pattern_id}] Main category for this pattern (TX-01..TX-08, TX-99): ")
    secondary_raw = _ask(f"[{pattern_id}] Secondary category id(s), comma-separated, max 2 (blank = none): ")
    secondary = [s.strip() for s in secondary_raw.split(",") if s.strip()]
    first_suspicious_step = _ask_int(f"[{pattern_id}] First suspicious step (the earliest step of this pattern): ")
    fdfp_candidate = _ask_optional_int(
        f"[{pattern_id}] First defensible failure point CANDIDATE step, if this turns out to be an "
        "unrecovered pattern in a failure episode (blank = none/not applicable): "
    )
    recovered = _ask_yes_no(f"[{pattern_id}] Recovered? (y/n): ")
    recovery_step = _ask_optional_int(f"[{pattern_id}] Recovery step (blank = none): ") if recovered else None
    return {
        "pattern_id": pattern_id,
        "flagged_steps": flagged_steps,
        "category_id": category_id,
        "secondary": secondary,
        "first_suspicious_step": first_suspicious_step,
        "fdfp_candidate": fdfp_candidate,
        "recovered": recovered,
        "recovery_step": recovery_step,
    }


def _ask_all_patterns() -> list[dict]:
    """Loops _ask_one_pattern, asking after each one whether there's another distinct
    pattern (guideline section F rule 4: an earlier recovered pattern plus a separate
    later failure pattern is two patterns, not one)."""
    raw_patterns: list[dict] = []
    pattern_num = 1
    while True:
        raw = _ask_one_pattern(f"p{pattern_num}")
        if raw is None:
            if pattern_num > 1:
                print(f"  (nothing entered for p{pattern_num} - stopping here)")
            break
        raw_patterns.append(raw)
        if not _ask_yes_no(
            f"Add another distinct pattern for this episode? (have {len(raw_patterns)} so far) (y/n): "
        ):
            break
        pattern_num += 1
    return raw_patterns


def _step_record(
    episode_id: str,
    annotator: str,
    step: int,
    step_label: str,
    category_id: str | None,
    pattern_id: str | None,
    uncertainty_reason: str | None,
) -> dict:
    return {
        "record_type": "step_annotation",
        "episode_id": episode_id,
        "step": step,
        "annotator": annotator,
        "step_label": step_label,
        "category_id": category_id,
        "pattern_id": pattern_id,
        "uncertainty_reason": uncertainty_reason,
        "note": "",
    }


def _validate(
    *,
    episode_label: str,
    existing_steps: set[int],
    suspicious: list[int],
    failure_related: list[int],
    uncertain: list[int],
    pattern: dict | None,
    uncertain_category: str | None,
    uncertainty_reason: str | None,
) -> list[str]:
    """Checks the rules from docs/annotation_guideline.md. Never picks a label - only
    rejects answers that contradict the fixed rules (section B/C/D/E/F/G), e.g. the
    guideline's "no failure_related outside failure episodes" rule.
    """
    errors: list[str] = []
    groups = {"suspicious": set(suspicious), "failure_related": set(failure_related), "uncertain": set(uncertain)}

    for name, steps in groups.items():
        for s in steps:
            if s not in existing_steps:
                errors.append(f"{name} step {s} is not a logged step in this episode")

    for a, b in (("suspicious", "failure_related"), ("suspicious", "uncertain"), ("failure_related", "uncertain")):
        overlap = groups[a] & groups[b]
        if overlap:
            errors.append(f"step(s) {sorted(overlap)} were marked both {a} and {b} - pick one label per step")

    if failure_related and episode_label != "failure":
        errors.append(
            f"failure_related steps are only allowed when episode_label is 'failure' (this "
            f"episode is {episode_label!r}) - guideline section C rule 2 / section G"
        )

    if pattern is not None:
        if pattern["category_id"] not in TX_CODES:
            errors.append(f"main category_id {pattern['category_id']!r} is not a valid TX code ({sorted(TX_CODES)})")
        if len(pattern["secondary_category_ids"]) > 2:
            errors.append("at most two secondary categories are allowed (guideline section D rule 3)")
        for sec in pattern["secondary_category_ids"]:
            if sec not in TX_CODES:
                errors.append(f"secondary category_id {sec!r} is not a valid TX code")
        if pattern["category_id"] in pattern["secondary_category_ids"]:
            errors.append("the main category cannot also be listed as a secondary category")

        combined = sorted(set(suspicious) | set(failure_related))
        if combined and pattern["first_suspicious_step"] != combined[0]:
            errors.append(
                f"first_suspicious_step ({pattern['first_suspicious_step']}) must equal the "
                f"earliest pattern step ({combined[0]})"
            )

        if failure_related:
            if pattern["first_defensible_failure_point"] is None:
                errors.append("failure_related steps were given but no FDFP was set")
            elif pattern["first_defensible_failure_point"] != min(failure_related):
                errors.append(
                    f"FDFP ({pattern['first_defensible_failure_point']}) must equal the first "
                    f"failure_related step ({min(failure_related)}) - guideline section E"
                )
        elif pattern["first_defensible_failure_point"] is not None:
            errors.append("an FDFP was set but there are no failure_related steps")

        if pattern["recovered"]:
            if failure_related:
                errors.append(
                    "recovered=yes but failure_related steps were also given - guideline section F "
                    "keeps a recovered pattern entirely 'suspicious'. If this episode has an earlier "
                    "recovered pattern AND a separate later failure pattern, give them as two "
                    "separate patterns instead (answer 'y' to 'Add another distinct pattern?') "
                    "rather than merging them into one pattern here."
                )
            if pattern["recovery_step"] is None:
                errors.append("recovered=yes but no recovery_step was given")
            elif pattern["last_step"] is not None and pattern["recovery_step"] <= pattern["last_step"]:
                errors.append("recovery_step must be after the pattern's last_step")
        elif pattern["recovery_step"] is not None:
            errors.append("recovered=no but a recovery_step was given")

    if uncertain:
        if uncertain_category and uncertain_category not in TX_CODES:
            errors.append(f"uncertain category {uncertain_category!r} is not a valid TX code")
        if uncertainty_reason not in UNCERTAINTY_REASONS:
            errors.append(
                f"uncertainty_reason {uncertainty_reason!r} must be one of {sorted(UNCERTAINTY_REASONS)}"
            )

    return errors


def _annotate_one(raw_dir: str, episode_id: str, annotator: str, out_path: Path) -> str:
    """Interactive annotation for one episode (T25/T37). Returns a status:

    'written', 'already_annotated', 'unfinished_raw', 'bad_outcome', 'validation_failed',
    'not_confirmed', or 'unsafe_path'.

    Only records what you type - it never picks a label itself. Order follows guideline
    sections A and E exactly:

    1. Pass 1 (outcome hidden): collect the pattern's steps, its category, its FDFP
       *candidate*, recovered y/n, and uncertain steps - nothing about outcome is shown or
       used yet.
    2. Pass 2: reveal the raw outcome.
    3. Only now derive the real step labels, mechanically, from your answers:
       - failure episode, not recovered, FDFP candidate given -> steps before the FDFP are
         'suspicious', the FDFP step and after are 'failure_related' (section E).
       - success/inconclusive episode, or recovered, or no FDFP candidate -> every pattern
         step is 'suspicious' and FDFP is null (section B/F: only a failure episode's
         unrecovered pattern can have failure_related steps or a real FDFP).
    4. Show you the derived labels and ask for confirmation before writing anything.

    Supports multiple distinct patterns per episode (e.g. an earlier recovered pattern plus
    a separate later failure pattern, guideline section F rule 4) - after each pattern you're
    asked whether there's another; answer yes and repeat as many times as needed, all in this
    one run. No manual editing of the output file required.
    """
    path = _resolve_within(_episode_path(raw_dir, episode_id), "data", "raw", repo=REPO)
    if path is None:
        print(f"{episode_id}: refusing to read outside data/raw/ - check --raw-dir and the episode id.")
        return "unsafe_path"
    out_path = _resolve_within(out_path, "data", "annotations", repo=REPO)
    if out_path is None:
        print(f"{episode_id}: refusing to write outside data/annotations/ - check --out/--annotations-dir.")
        return "unsafe_path"
    corpus_error = _check_corpus_matches(out_path.parent, raw_dir)
    if corpus_error:
        print(f"{episode_id}: {corpus_error}")
        return "unsafe_path"

    summary = _load_summary(path)
    if summary is None:
        print(f"{episode_id}: no episode_summary line - unfinished, do not annotate.")
        return "unfinished_raw"

    if out_path.exists():
        existing = read_jsonl(out_path)
        if any(r.get("record_type") == "episode_annotation" and r.get("episode_id") == episode_id for r in existing):
            print(f"{episode_id}: already annotated in {out_path} - not overwriting.")
            print("Edit the file by hand if you need to redo this episode.")
            return "already_annotated"

    raw_outcome = summary["outcome"]
    if raw_outcome not in OUTCOME_MAP:
        print(f"{episode_id}: raw outcome {raw_outcome!r} is not a valid schema value.")
        print("Stop - report this to the logger owner instead of annotating it.")
        return "bad_outcome"

    prefix = load_prefix(path, k=10**9)
    existing_steps = {step["step"] for step in prefix["steps"]}

    print(f"=== {episode_id} - PASS 1 (outcome hidden) ===")
    _print_pass1(prefix)
    print()

    raw_patterns = _ask_all_patterns()

    uncertain = _ask_steps("Uncertain steps (e.g. 12; blank = none): ")
    uncertain_category: str | None = None
    uncertainty_reason: str | None = None
    if uncertain:
        uncertain_category = _ask("Category for uncertain steps (TX-xx, blank = none): ") or None
        uncertainty_reason = _ask(f"Uncertainty reason, one of {sorted(UNCERTAINTY_REASONS)}: ")

    notes = _ask("Episode notes (free text, blank = none): ")

    print()
    episode_label, termination_reason = OUTCOME_MAP[raw_outcome]
    print(f"=== {episode_id} - PASS 2 (outcome revealed) ===")
    print(f"raw_outcome: {raw_outcome}")
    print(f"episode_label: {episode_label}")
    print(f"termination_reason: {termination_reason}")

    # Step 3: mechanical derivation from the answers above - no judgement happens here.
    # Done per pattern, independently - each pattern has its own recovered/FDFP-candidate.
    patterns: list[dict] = []
    pattern_suspicious: dict[str, list[int]] = {}
    pattern_failure_related: dict[str, list[int]] = {}
    for raw in raw_patterns:
        flagged_steps = raw["flagged_steps"]
        if episode_label == "failure" and not raw["recovered"] and raw["fdfp_candidate"] is not None:
            final_fdfp = raw["fdfp_candidate"]
            suspicious = sorted(s for s in flagged_steps if s < final_fdfp)
            failure_related = sorted(s for s in flagged_steps if s >= final_fdfp)
        else:
            final_fdfp = None
            suspicious = sorted(flagged_steps)
            failure_related = []

        pid = raw["pattern_id"]
        patterns.append(
            {
                "pattern_id": pid,
                "category_id": raw["category_id"],
                "secondary_category_ids": raw["secondary"],
                "first_suspicious_step": raw["first_suspicious_step"],
                "first_defensible_failure_point": final_fdfp,
                "last_step": max(flagged_steps),
                "recovered": raw["recovered"],
                "recovery_step": raw["recovery_step"],
            }
        )
        pattern_suspicious[pid] = suspicious
        pattern_failure_related[pid] = failure_related

    errors: list[str] = []
    for pattern in patterns:
        pid = pattern["pattern_id"]
        errors.extend(
            f"[{pid}] {e}"
            for e in _validate(
                episode_label=episode_label,
                existing_steps=existing_steps,
                suspicious=pattern_suspicious[pid],
                failure_related=pattern_failure_related[pid],
                uncertain=uncertain,
                pattern=pattern,
                uncertain_category=uncertain_category,
                uncertainty_reason=uncertainty_reason,
            )
        )

    # Cross-pattern: a step can't be claimed by two different patterns.
    claimed_by: dict[int, str] = {}
    for pid in pattern_suspicious:
        for s in sorted(set(pattern_suspicious[pid]) | set(pattern_failure_related[pid])):
            if s in claimed_by and claimed_by[s] != pid:
                errors.append(f"step {s} is claimed by both pattern {claimed_by[s]} and pattern {pid}")
            else:
                claimed_by[s] = pid

    if errors:
        print()
        print("Validation failed - nothing written. Fix and re-run:")
        for e in errors:
            print(f"  - {e}")
        return "validation_failed"

    # Step 4: show the derived result and confirm before writing.
    print()
    print("=== Derived labels (from your answers, nothing guessed) ===")
    for pattern in patterns:
        pid = pattern["pattern_id"]
        for step in pattern_suspicious[pid]:
            print(f"  step {step}: suspicious  (pattern {pid}, category {pattern['category_id']})")
        for step in pattern_failure_related[pid]:
            print(f"  step {step}: failure_related  (pattern {pid}, category {pattern['category_id']})")
    for step in sorted(uncertain):
        print(f"  step {step}: uncertain  (category {uncertain_category}, reason {uncertainty_reason})")
    for pattern in patterns:
        print(
            f"  pattern {pattern['pattern_id']}: category={pattern['category_id']} "
            f"secondary={pattern['secondary_category_ids']} "
            f"first_suspicious_step={pattern['first_suspicious_step']} "
            f"FDFP={pattern['first_defensible_failure_point']} last_step={pattern['last_step']} "
            f"recovered={pattern['recovered']} recovery_step={pattern['recovery_step']}"
        )
    if not patterns and not uncertain:
        print("  (no flagged or uncertain steps - every step counts as normal)")

    if not _ask_yes_no("Confirm and write? (y/n): "):
        print("Not written - nothing saved. Re-run to try again.")
        return "not_confirmed"

    episode_record = {
        "record_type": "episode_annotation",
        "guideline_version": "1.1",
        "episode_id": episode_id,
        "annotator": annotator,
        "raw_outcome": raw_outcome,
        "episode_label": episode_label,
        "termination_reason": termination_reason,
        "all_steps_reviewed": True,
        "patterns": patterns,
        "notes": notes,
    }

    step_records = []
    for pattern in patterns:
        pid = pattern["pattern_id"]
        for step in pattern_suspicious[pid]:
            step_records.append(
                _step_record(episode_id, annotator, step, "suspicious", pattern["category_id"], pid, None)
            )
        for step in pattern_failure_related[pid]:
            step_records.append(
                _step_record(episode_id, annotator, step, "failure_related", pattern["category_id"], pid, None)
            )
    for step in sorted(uncertain):
        step_records.append(
            _step_record(episode_id, annotator, step, "uncertain", uncertain_category, None, uncertainty_reason)
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(episode_record, ensure_ascii=False) + "\n")
        for record in step_records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    print()
    print(f"Wrote 1 episode_annotation + {len(step_records)} step_annotation line(s) to {out_path}")
    return "written"


def cmd_annotate(args: argparse.Namespace) -> None:
    """Dispatches to `_annotate_one`: either one given episode, or a whole --ids-file batch.

    With --ids-file: after each episode is written, automatically moves on to the next
    not-yet-annotated episode in the file, in order, until the batch is done, a raw/outcome
    problem is hit (skipped, with a warning), or an episode is left unwritten (validation
    failed, or you declined to confirm) - then it stops there so you can fix or retry that
    one instead of silently skipping past it.
    """
    if not args.ids_file:
        if not args.episode_id or not args.out:
            raise SystemExit("annotate needs either an episode_id and --out, or --ids-file and --annotations-dir")
        _annotate_one(args.raw_dir, args.episode_id, args.annotator, Path(args.out))
        return

    if not args.annotations_dir:
        raise SystemExit("--ids-file needs --annotations-dir (one output file per episode is written there)")
    annotations_dir = Path(args.annotations_dir)
    corpus_error = _check_corpus_matches(annotations_dir, args.raw_dir)
    if corpus_error:
        raise SystemExit(corpus_error)
    ids = Path(args.ids_file).read_text(encoding="utf-8").split()

    start = ids.index(args.episode_id) if args.episode_id else 0
    queue = ids[start:]
    remaining = sum(1 for i in queue if _is_scaffolded(str(annotations_dir), i) != "yes")
    print(f"{remaining} episode(s) left to annotate in {args.ids_file}")

    for episode_id in queue:
        if _is_scaffolded(str(annotations_dir), episode_id) == "yes":
            continue
        print()
        status = _annotate_one(args.raw_dir, episode_id, args.annotator, annotations_dir / f"{episode_id}.jsonl")
        if status in ("validation_failed", "not_confirmed", "unsafe_path"):
            print(f"\nStopped at {episode_id} - fix the issue (or re-run to retry) before continuing.")
            return
        # 'written', 'already_annotated', 'unfinished_raw' and 'bad_outcome' all move on.

    print("\nAll episodes in the batch are annotated (or skipped as unfinished/invalid).")


def cmd_add_pattern(args: argparse.Namespace) -> None:
    """Adds one more pattern to an episode that already has an episode_annotation written
    by `annotate` - for when you only noticed a second distinct pattern (guideline section F
    rule 4) after already confirming and writing the first. Edits --out in place: patches the
    existing episode_annotation's `patterns` list and inserts new step_annotation lines right
    after that episode's other records. No hand-editing required.
    """
    path = _episode_path(args.raw_dir, args.episode_id)
    summary = _load_summary(path)
    if summary is None:
        print(f"{args.episode_id}: no episode_summary line - unfinished, do not annotate.")
        return

    out_path = Path(args.out)
    corpus_error = _check_corpus_matches(out_path.parent, args.raw_dir)
    if corpus_error:
        print(f"{args.episode_id}: {corpus_error}")
        return
    if not out_path.exists():
        print(f"{out_path} doesn't exist yet - nothing to add a pattern to. Use `annotate` first.")
        return

    records = read_jsonl(out_path)
    episode_idx = next(
        (
            i
            for i, r in enumerate(records)
            if r.get("record_type") == "episode_annotation" and r.get("episode_id") == args.episode_id
        ),
        None,
    )
    if episode_idx is None:
        print(f"{args.episode_id}: no existing episode_annotation in {out_path} - use `annotate` first.")
        return

    episode_record = records[episode_idx]
    raw_outcome = episode_record["raw_outcome"]
    episode_label = episode_record["episode_label"]
    existing_patterns = episode_record.get("patterns", [])
    existing_pattern_ids = {p["pattern_id"] for p in existing_patterns}

    claimed_steps: dict[int, str] = {}
    for r in records:
        if (
            r.get("record_type") == "step_annotation"
            and r.get("episode_id") == args.episode_id
            and r.get("pattern_id")
        ):
            claimed_steps[r["step"]] = r["pattern_id"]

    prefix = load_prefix(path, k=10**9)
    existing_steps = {step["step"] for step in prefix["steps"]}

    next_num = 1
    while f"p{next_num}" in existing_pattern_ids:
        next_num += 1
    pattern_id = f"p{next_num}"

    print(f"=== {args.episode_id} - existing patterns: {sorted(existing_pattern_ids) or 'none'} ===")
    print(f"raw_outcome: {raw_outcome}  episode_label: {episode_label}")
    print(f"=== {args.episode_id} - PASS 1 view (for reference) ===")
    _print_pass1(prefix)
    print()

    raw = _ask_one_pattern(pattern_id)
    if raw is None:
        print("Nothing entered - no pattern added.")
        return

    flagged_steps = raw["flagged_steps"]
    if episode_label == "failure" and not raw["recovered"] and raw["fdfp_candidate"] is not None:
        final_fdfp = raw["fdfp_candidate"]
        suspicious = sorted(s for s in flagged_steps if s < final_fdfp)
        failure_related = sorted(s for s in flagged_steps if s >= final_fdfp)
    else:
        final_fdfp = None
        suspicious = sorted(flagged_steps)
        failure_related = []

    new_pattern = {
        "pattern_id": pattern_id,
        "category_id": raw["category_id"],
        "secondary_category_ids": raw["secondary"],
        "first_suspicious_step": raw["first_suspicious_step"],
        "first_defensible_failure_point": final_fdfp,
        "last_step": max(flagged_steps),
        "recovered": raw["recovered"],
        "recovery_step": raw["recovery_step"],
    }

    errors = _validate(
        episode_label=episode_label,
        existing_steps=existing_steps,
        suspicious=suspicious,
        failure_related=failure_related,
        uncertain=[],
        pattern=new_pattern,
        uncertain_category=None,
        uncertainty_reason=None,
    )
    for s in sorted(set(suspicious) | set(failure_related)):
        if s in claimed_steps:
            errors.append(f"step {s} is already claimed by existing pattern {claimed_steps[s]}")

    if errors:
        print()
        print("Validation failed - nothing written. Fix and re-run:")
        for e in errors:
            print(f"  - {e}")
        return

    print()
    print(f"=== Derived labels for new pattern {pattern_id} ===")
    for step in suspicious:
        print(f"  step {step}: suspicious  (category {new_pattern['category_id']})")
    for step in failure_related:
        print(f"  step {step}: failure_related  (category {new_pattern['category_id']})")

    if not _ask_yes_no(f"Confirm and add pattern {pattern_id} to {args.episode_id}? (y/n): "):
        print("Not written - nothing saved.")
        return

    episode_record["patterns"] = existing_patterns + [new_pattern]
    records[episode_idx] = episode_record

    new_step_records = []
    for step in suspicious:
        new_step_records.append(
            _step_record(args.episode_id, args.annotator, step, "suspicious", new_pattern["category_id"], pattern_id, None)
        )
    for step in failure_related:
        new_step_records.append(
            _step_record(
                args.episode_id, args.annotator, step, "failure_related", new_pattern["category_id"], pattern_id, None
            )
        )

    last_idx_for_episode = max(i for i, r in enumerate(records) if r.get("episode_id") == args.episode_id)
    insert_at = last_idx_for_episode + 1
    records = records[:insert_at] + new_step_records + records[insert_at:]

    with out_path.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print()
    print(f"Added pattern {pattern_id} ({len(new_step_records)} step_annotation line(s)) to {out_path}")


def _is_scaffolded(annotations_dir: str | None, episode_id: str) -> str:
    if not annotations_dir:
        return "?"
    path = _resolve_within(Path(annotations_dir) / f"{episode_id}.jsonl", "data", "annotations", repo=REPO)
    if path is None or not path.exists():
        return "no"
    return "yes" if any(r.get("record_type") == "episode_annotation" for r in read_jsonl(path)) else "no"


def cmd_list(args: argparse.Namespace) -> None:
    if args.ids_file:
        episode_ids = [line for line in Path(args.ids_file).read_text(encoding="utf-8").split()]
    else:
        first_n = int(args.first.split("_")[1])
        last_n = int(args.last.split("_")[1])
        width = len(args.first.split("_")[1])
        episode_ids = [f"ep_{n:0{width}d}" for n in range(first_n, last_n + 1)]

    print(f"{'episode_id':<12} {'steps':>5}  {'raw_outcome':<10} {'scaffolded'}")
    for episode_id in episode_ids:
        path = _episode_path(args.raw_dir, episode_id)
        if not path.exists():
            print(f"{episode_id:<12} {'-':>5}  {'MISSING FILE':<10}")
            continue
        summary = _load_summary(path)
        if summary is None:
            print(f"{episode_id:<12} {'-':>5}  {'UNFINISHED':<10}")
            continue
        done = _is_scaffolded(args.annotations_dir, episode_id)
        print(f"{episode_id:<12} {summary['num_steps']:>5}  {summary['outcome']:<10} {done}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", default="data/raw/pilot", help="directory of raw episode .jsonl files")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p1 = sub.add_parser("pass1", help="show the Pass 1 (outcome-hidden) annotator view")
    p1.add_argument("episode_id")
    p1.set_defaults(func=cmd_pass1)

    p2 = sub.add_parser("pass2", help="show the Pass 2 (outcome revealed) mapping")
    p2.add_argument("episode_id")
    p2.set_defaults(func=cmd_pass2)

    sc = sub.add_parser("scaffold", help="append a skeleton episode_annotation record")
    sc.add_argument("episode_id")
    sc.add_argument("--annotator", required=True, help="your annotator ID, e.g. kashmala")
    sc.add_argument("--out", required=True, help="e.g. data/annotations/kashmala/pilot/ep_0003.jsonl - must match --raw-dir's pilot/full")
    sc.set_defaults(func=cmd_scaffold)

    an = sub.add_parser("annotate", help="interactively annotate one episode, or a whole --ids-file batch")
    an.add_argument(
        "episode_id",
        nargs="?",
        default=None,
        help="omit with --ids-file to start from the first not-yet-annotated episode in it",
    )
    an.add_argument("--annotator", required=True, help="your annotator ID, e.g. kashmala")
    an.add_argument("--out", default=None, help="single-episode mode: e.g. data/annotations/kashmala/pilot/ep_0003.jsonl - must match --raw-dir's pilot/full")
    an.add_argument("--ids-file", default=None, help="batch mode: file of episode IDs, one per line")
    an.add_argument(
        "--annotations-dir",
        default=None,
        help="batch mode: e.g. data/annotations/kashmala/full - must match --raw-dir's pilot/full; one output file per episode is written there",
    )
    an.set_defaults(func=cmd_annotate)

    ap = sub.add_parser("add-pattern", help="add one more pattern to an episode already annotated once")
    ap.add_argument("episode_id")
    ap.add_argument("--annotator", required=True, help="your annotator ID, e.g. kashmala")
    ap.add_argument("--out", required=True, help="e.g. data/annotations/kashmala/pilot/ep_0003.jsonl - must match --raw-dir's pilot/full")
    ap.set_defaults(func=cmd_add_pattern)

    ls = sub.add_parser("list", help="show progress across a range of episode IDs, or an --ids-file list")
    ls.add_argument("--first", help="e.g. ep_0001 (with --last; ignored if --ids-file is given)")
    ls.add_argument("--last", help="e.g. ep_0014 (with --first; ignored if --ids-file is given)")
    ls.add_argument("--ids-file", default=None, help="file of episode IDs, one per line, e.g. a sample batch")
    ls.add_argument(
        "--annotations-dir", default=None,
        help="e.g. data/annotations/kashmala/full, to check which episodes are done there",
    )
    ls.set_defaults(func=cmd_list)

    args = parser.parse_args()
    if args.cmd == "list" and not args.ids_file and not (args.first and args.last):
        parser.error("list needs either --ids-file or both --first and --last")
    args.func(args)


if __name__ == "__main__":
    main()
