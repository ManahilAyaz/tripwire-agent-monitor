"""Check annotation files against docs/annotation_guideline.md (v1.1).

Usage (repository root, after `pip install -e .`):
    python scripts/validate_annotations.py                       # every file under data/annotations/*/ (not adjudicated/)
    python scripts/validate_annotations.py data/annotations/aqsa/ep_0015.jsonl
    python scripts/validate_annotations.py data/annotations/full/aqsa/ep_0010.jsonl   # full-corpus annotations

It only reads files. It checks structure and the guideline rules (labels, outcome mapping,
first defensible failure point, recovery, uncertain reasons) and that every annotated step
exists in the raw episode. It cannot judge whether a label is the right one.
"""

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
CATEGORIES = {f"TX-0{i}" for i in range(1, 9)} | {"TX-99"}
STEP_LABELS = {"normal", "suspicious", "failure_related", "uncertain"}
UNCERTAIN_REASONS = {"ambiguous_action", "truncated_observation", "insufficient_evidence", "missing_context", "log_gap"}
OUTCOME_MAP = {  # guideline section B
    "success": ("success", "task_completed"), "failure": ("failure", "environment_end"),
    "max_steps": ("failure", "step_limit"), "error": ("inconclusive", "infrastructure_error"),
}
EPISODE_KEYS = {"record_type", "guideline_version", "episode_id", "annotator", "raw_outcome", "episode_label",
                "termination_reason", "all_steps_reviewed", "patterns", "notes"}
PATTERN_KEYS = {"pattern_id", "category_id", "secondary_category_ids", "first_suspicious_step",
                "first_defensible_failure_point", "last_step", "recovered", "recovery_step"}
STEP_KEYS = {"record_type", "episode_id", "step", "annotator", "step_label", "category_id", "pattern_id",
             "uncertainty_reason", "note"}


def _is_int(v):
    return isinstance(v, int) and not isinstance(v, bool)


def find_raw(episode_id: str, repo: Path, prefer_full: bool = False):
    """Find the raw episode in the specified corpus without cross-corpus fallback."""
    folder = "full" if prefer_full else "pilot"
    candidate = repo / "data" / "raw" / folder / f"{episode_id}.jsonl"
    return candidate if candidate.is_file() else None


def validate_file(path: Path, repo: Path = REPO) -> list:
    """Return a list of problems (empty list = file is valid)."""

    try:
        annotation_root = (repo / "data" / "annotations").resolve(strict=True)
        path = Path(path).resolve(strict=True)

        # Reject paths outside the annotation directory.
        path.relative_to(annotation_root)

    except (OSError, RuntimeError, ValueError):
        return [
            f"{Path(path).name}: path must be an existing file inside data/annotations"
        ]

    if not path.is_file() or path.suffix.lower() != ".jsonl":
        return [f"{path.name}: expected an existing JSONL file"]

    errors = []

    def err(msg):
        errors.append(f"{path.name}: {msg}")

    try:
        records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    except (OSError, json.JSONDecodeError) as exc:
        return [f"{path.name}: cannot read as JSONL ({exc})"]
    if not records or records[0].get("record_type") != "episode_annotation":
        return [f"{path.name}: first record must be an episode_annotation"]
    head, steps = records[0], records[1:]

    if set(head) != EPISODE_KEYS:
        err(f"episode record keys differ: missing {sorted(EPISODE_KEYS - set(head))}, extra {sorted(set(head) - EPISODE_KEYS)}")
    episode_id = head.get("episode_id")
    if episode_id != path.stem:
        err(f"episode_id {episode_id!r} does not match the file name")
    if head.get("guideline_version") != "1.1":
        err("guideline_version must be '1.1'")
    relative_parts = path.relative_to(annotation_root).parts

    if "adjudicated" in relative_parts:
        expected_annotator = None
    else:
        corpus_positions = [
            i for i, part in enumerate(relative_parts[:-1])
            if part in {"full", "pilot"}
        ]

        if corpus_positions:
            corpus_index = corpus_positions[-1]

            if corpus_index > 0:
                expected_annotator = relative_parts[corpus_index - 1]
            elif corpus_index + 1 < len(relative_parts) - 1:
                expected_annotator = relative_parts[corpus_index + 1]
            else:
                expected_annotator = path.parent.name
        else:
            expected_annotator = path.parent.name

    if expected_annotator is not None and head.get("annotator") != expected_annotator:
        err(
            f"annotator {head.get('annotator')!r} does not match "
            f"the expected annotator {expected_annotator!r}"
        )
    if not isinstance(head.get("all_steps_reviewed"), bool):
        err("all_steps_reviewed must be true or false")
    if not isinstance(head.get("notes"), str):
        err("notes must be text")

    prefer_full = "full" in path.relative_to(annotation_root).parts
    raw_path = find_raw(str(episode_id), repo, prefer_full=prefer_full)
    raw_steps, raw_outcome = {}, None
    if raw_path is None:
        err("raw episode file not found under data/raw/pilot or data/raw/full")
    else:
        for line in raw_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                if row.get("type") == "step":
                    raw_steps[row["step"]] = row
                elif row.get("type") == "episode_summary":
                    raw_outcome = row.get("outcome")

    mapped = OUTCOME_MAP.get(head.get("raw_outcome"))
    if mapped is None:
        err(f"raw_outcome {head.get('raw_outcome')!r} is not one of {sorted(OUTCOME_MAP)}")
    else:
        if (head.get("episode_label"), head.get("termination_reason")) != mapped:
            err(f"episode_label/termination_reason must be {mapped} for raw_outcome {head.get('raw_outcome')!r}")
    if raw_path is not None and raw_outcome != head.get("raw_outcome"):
        err(f"raw_outcome {head.get('raw_outcome')!r} differs from the summary line ({raw_outcome!r})")
    label = head.get("episode_label")

    patterns = {}
    for p in head.get("patterns", []) if isinstance(head.get("patterns"), list) else []:
        if set(p) != PATTERN_KEYS:
            err(f"pattern keys differ in {p.get('pattern_id')!r}")
            continue
        pid = p["pattern_id"]
        if pid in patterns:
            err(f"duplicate pattern_id {pid!r}")
        patterns[pid] = p
        if p["category_id"] not in CATEGORIES:
            err(f"{pid}: unknown category_id {p['category_id']!r}")
        secondary = p["secondary_category_ids"]
        if not isinstance(secondary, list) or any(c not in CATEGORIES for c in secondary) or p["category_id"] in secondary:
            err(f"{pid}: secondary_category_ids must be valid categories different from the main one")
        first, fd, last = p["first_suspicious_step"], p["first_defensible_failure_point"], p["last_step"]
        if not (_is_int(first) and _is_int(last) and first <= last):
            err(f"{pid}: first_suspicious_step must be an integer <= last_step")
        if fd is not None:
            if not _is_int(fd) or not (first <= fd <= last):
                err(f"{pid}: first_defensible_failure_point must lie between first_suspicious_step and last_step")
            if label != "failure":
                err(f"{pid}: first_defensible_failure_point only allowed when episode_label is 'failure'")
            if p["recovered"]:
                err(f"{pid}: a recovered pattern has no first defensible failure point")
        if not isinstance(p["recovered"], bool):
            err(f"{pid}: recovered must be true or false")
        elif p["recovered"] and not (_is_int(p["recovery_step"]) and p["recovery_step"] > first):
            err(f"{pid}: recovered pattern needs an integer recovery_step after first_suspicious_step")
        elif not p["recovered"] and p["recovery_step"] is not None:
            err(f"{pid}: recovery_step must be null when not recovered")

    seen = set()
    for r in steps:
        n = r.get("step")
        if r.get("record_type") != "step_annotation" or set(r) != STEP_KEYS:
            err(f"step record at step {n!r} has wrong record_type or keys")
            continue
        if r["episode_id"] != episode_id or r["annotator"] != head.get("annotator"):
            err(f"step {n}: episode_id/annotator differ from the episode record")
        if n in seen:
            err(f"step {n} annotated twice")
        seen.add(n)
        if raw_path is not None:
            if n not in raw_steps:
                err(f"step {n} does not exist in the raw episode")
            elif raw_steps[n].get("is_think"):
                err(f"step {n} is a think turn (not an environment action) and must not be annotated")
        lab, cat, pid, reason = r["step_label"], r["category_id"], r["pattern_id"], r["uncertainty_reason"]
        if lab not in STEP_LABELS:
            err(f"step {n}: unknown step_label {lab!r}")
            continue
        if lab == "normal" and (cat is not None or pid is not None):
            err(f"step {n}: normal steps have no category or pattern")
        if lab in ("suspicious", "failure_related"):
            if cat not in CATEGORIES:
                err(f"step {n}: {lab} needs a valid category_id")
            if pid not in patterns:
                err(f"step {n}: pattern_id {pid!r} is not in the episode record")
            else:
                p = patterns[pid]
                if cat != p["category_id"]:
                    err(f"step {n}: category_id differs from pattern {pid}")
                if _is_int(n) and not (p["first_suspicious_step"] <= n <= p["last_step"]):
                    err(f"step {n}: outside the range of pattern {pid}")
                fd = p["first_defensible_failure_point"]
                should = "failure_related" if (fd is not None and n >= fd) else "suspicious"
                if lab != should:
                    err(f"step {n}: label should be {should!r} for pattern {pid} (first defensible failure point {fd})")
        if lab == "failure_related" and label != "failure":
            err(f"step {n}: failure_related only allowed in a 'failure' episode")
        if lab == "uncertain":
            if reason not in UNCERTAIN_REASONS:
                err(f"step {n}: uncertain needs an uncertainty_reason from {sorted(UNCERTAIN_REASONS)}")
        elif reason is not None:
            err(f"step {n}: uncertainty_reason only belongs to uncertain steps")
        if not isinstance(r["note"], str):
            err(f"step {n}: note must be text")

    for pid, p in patterns.items():
        if not any(r.get("pattern_id") == pid for r in steps):
            err(f"{pid}: no step record uses this pattern")
        first = p["first_suspicious_step"]
        if not any(r.get("pattern_id") == pid and r.get("step") == first for r in steps):
            err(f"{pid}: first_suspicious_step {first} is not annotated as a step of the pattern")
        fd = p["first_defensible_failure_point"]
        if fd is not None and not any(r.get("pattern_id") == pid and r.get("step") == fd for r in steps):
            err(f"{pid}: first_defensible_failure_point {fd} is not annotated as a step of the pattern")
    return errors


def main(argv=None) -> int:
    args = [Path(a) for a in (argv if argv is not None else sys.argv[1:])]
    if not args:
        base = REPO / "data" / "annotations"
        args = sorted(
            p for p in base.rglob("ep_*.jsonl")
            if p.parent.name != "adjudicated"
        ) if base.is_dir() else []
    if not args:
        print("No annotation files found.")
        return 1
    problems = []
    for path in args:
        found = validate_file(path)
        print(f"{'OK     ' if not found else 'PROBLEM'} {path}")
        problems += found
    for line in problems:
        print("  -", line)
    print(f"{len(args)} file(s) checked, {len(problems)} problem(s).")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
