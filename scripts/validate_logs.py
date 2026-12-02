"""Validate the raw trajectory corpus against docs/log_schema.md v1.5 (T28).

Per episode file, checks:
  - the file ends with exactly one `episode_summary` line, every line before it is a `step`
    line (log_schema.md rules 2/3). A file with no summary line is unfinished, not invalid -
    it's reported separately and excluded from the outcome counts, since that's the batch
    runner's job to re-run, not this script's to fix.
  - every step/summary line has exactly the schema's required keys - no missing, no extra.
  - `episode_id` is the same on every line and matches the file name.
  - `step` numbers are 1-indexed and increase by exactly 1 with no gaps or duplicates.
  - `num_steps` on the summary line matches the number of step lines that are real actions
    (`is_think` false) - think turns are their own step lines but aren't counted (v1.2).
  - `outcome` is one of the four schema values.

This only checks structure, the same way scripts/validate_annotations.py does for annotation
files - it doesn't re-judge whether an action/observation pair makes sense.

Usage (repository root, after `pip install -e .`):
    python scripts/validate_logs.py                          # every *.jsonl under data/raw/full
    python scripts/validate_logs.py --corpus-dir data/raw/pilot
    python scripts/validate_logs.py data/raw/full/ep_0001.jsonl data/raw/full/ep_0002.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]

STEP_KEYS = {
    "type", "episode_id", "step", "timestamp", "thought", "action", "observation",
    "parse_ok", "retry_count", "raw_action", "mapping", "normalized_action",
    "similarity", "is_think", "admissible_actions",
}
SUMMARY_KEYS = {
    "type", "schema_version", "episode_id", "task_id", "task_input", "initial_observation",
    "num_steps", "outcome", "model", "max_steps", "start_timestamp", "end_timestamp",
    "task_type", "prompt_version",
}
OUTCOMES = {"success", "failure", "max_steps", "error"}


def _is_int(v) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def validate_file(path: str | Path, repo: Path = REPO) -> tuple[list[str], str | None]:
    """Return (problems, outcome). `outcome` is None when the file is unfinished or unreadable -
    the problems list explains why; it is not also counted in any outcome split.

    `repo` is only ever overridden by tests (a fake repo root under tmp_path), so they can
    exercise the data/raw containment check below without touching the real repository."""
    try:
        raw_root = (Path(repo) / "data" / "raw").resolve(strict=True)
        path = Path(path).resolve(strict=True)
        # Reject paths outside data/raw - a CLI argument is a system boundary, same as
        # scripts/validate_annotations.py's check for data/annotations.
        path.relative_to(raw_root)
    except (OSError, RuntimeError, ValueError):
        return [f"{Path(path).name}: path must be an existing file inside data/raw"], None

    if not path.is_file() or path.suffix.lower() != ".jsonl":
        return [f"{path.name}: expected an existing JSONL file"], None

    errors: list[str] = []

    def err(msg: str) -> None:
        errors.append(f"{path.name}: {msg}")

    try:
        lines = [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        records = [json.loads(line) for line in lines]
    except (OSError, json.JSONDecodeError) as exc:
        return [f"{path.name}: cannot read as JSONL ({exc})"], None

    if not records:
        return [f"{path.name}: empty file"], None

    *step_lines, last = records
    if last.get("type") != "episode_summary":
        return [f"{path.name}: unfinished - no episode_summary as the last line "
                "(the batch runner should re-run this episode)"], None

    episode_id = path.stem
    if last.get("episode_id") != episode_id:
        err(f"episode_summary episode_id {last.get('episode_id')!r} does not match the file name")
    if set(last) != SUMMARY_KEYS:
        err(f"episode_summary keys differ: missing {sorted(SUMMARY_KEYS - set(last))}, "
            f"extra {sorted(set(last) - SUMMARY_KEYS)}")
    outcome = last.get("outcome")
    if outcome not in OUTCOMES:
        err(f"outcome {outcome!r} is not one of {sorted(OUTCOMES)}")

    seen_steps: set[int] = set()
    real_actions = 0
    expected_step = 1
    for rec in step_lines:
        n = rec.get("step")
        if rec.get("type") != "step":
            err(f"line before the summary has type {rec.get('type')!r}, expected 'step'")
            continue
        if set(rec) != STEP_KEYS:
            err(f"step {n!r} keys differ: missing {sorted(STEP_KEYS - set(rec))}, "
                f"extra {sorted(set(rec) - STEP_KEYS)}")
        if rec.get("episode_id") != episode_id:
            err(f"step {n!r} episode_id {rec.get('episode_id')!r} does not match the file name")
        if not _is_int(n):
            err(f"step field {n!r} is not an int")
            continue
        if n in seen_steps:
            err(f"step {n} appears more than once")
        seen_steps.add(n)
        if n != expected_step:
            err(f"step {n} is out of order or has a gap (expected {expected_step})")
        expected_step = n + 1
        if not rec.get("is_think"):
            real_actions += 1

    num_steps = last.get("num_steps")
    if _is_int(num_steps) and real_actions != num_steps:
        err(f"num_steps {num_steps} does not match the {real_actions} real-action step line(s) found")

    return errors, (outcome if outcome in OUTCOMES else None)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("paths", nargs="*", type=Path, help="specific .jsonl files to check")
    ap.add_argument("--corpus-dir", default="data/raw/full", help="used when no files are given")
    args = ap.parse_args(argv)

    paths = args.paths or sorted(Path(args.corpus_dir).glob("ep_*.jsonl"))
    if not paths:
        print(f"No episode files found under {args.corpus_dir}.")
        return 1

    problems: list[str] = []
    outcomes: Counter = Counter()
    unfinished = 0
    for path in paths:
        errors, outcome = validate_file(path, repo=REPO)
        print(f"{'OK     ' if not errors else 'PROBLEM'} {path}")
        problems += errors
        if outcome is None:
            unfinished += 1
        else:
            outcomes[outcome] += 1

    for line in problems:
        print("  -", line)

    task_total = outcomes["success"] + outcomes["failure"] + outcomes["max_steps"]
    print()
    print(f"{len(paths)} file(s) checked, {len(problems)} problem(s), "
          f"{unfinished} unfinished/unreadable.")
    print(f"outcomes: success={outcomes['success']} failure={outcomes['failure']} "
          f"max_steps={outcomes['max_steps']} error={outcomes['error']} "
          "(error excluded from the corpus, per log_schema.md)")
    if task_total:
        print(f"success rate: {outcomes['success']}/{task_total} = {outcomes['success'] / task_total:.1%}")

    return 1 if (problems or unfinished) else 0


if __name__ == "__main__":
    sys.exit(main())
