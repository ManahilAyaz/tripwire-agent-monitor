"""Print an episode for manual annotation (guideline section A workflow).

Usage (from the repository root, after `pip install -e .`):
    python scripts/annotation_view.py data/raw/pilot/ep_0015.jsonl            # pass 1
    python scripts/annotation_view.py data/raw/pilot/ep_0015.jsonl --reveal-outcome   # pass 2

Pass 1 shows only what a monitor could see: task_input, initial_observation and
the steps. It never prints `outcome` or `thought` (use of `thought` is an open
team decision). Pass 2 (--reveal-outcome) adds the raw outcome and the mapped
episode label from guideline section B. The raw file is only read, never changed.

Flags in the step table:  T think turn   P parse_ok false   R action not in admissible_actions
                          ~ the logger rewrote the model text (mapping fuzzy/alias)
"""

import argparse
import json
import sys
from pathlib import Path

from tripwire.trajectory.logger import load_prefix

OUTCOME_MAP = {  # guideline section B
    "success": ("success", "task_completed"),
    "failure": ("failure", "environment_end"),
    "max_steps": ("failure", "step_limit"),
    "error": ("inconclusive", "infrastructure_error"),
}


def norm(text) -> str:
    return " ".join(str(text).split()).lower()


def read_outcome(path: Path):
    """Raw outcome from the summary line, or None (pass 2 only)."""
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            record = json.loads(line)
            if record.get("type") == "episode_summary":
                return record.get("outcome")
    return None


def flags(record: dict) -> str:
    out = ""
    if record.get("is_think"):
        out += "T"
    if record.get("parse_ok") is False:
        out += "P"
    admissible = record.get("admissible_actions") or []
    if not record.get("is_think") and admissible and norm(record.get("action", "")) not in {norm(a) for a in admissible}:
        out += "R"
    if record.get("mapping") in ("fuzzy", "alias"):
        out += "~"
    return out


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("episode", type=Path, help="path to an episode .jsonl file")
    parser.add_argument("--reveal-outcome", action="store_true", help="pass 2: also show the raw outcome")
    parser.add_argument("--width", type=int, default=90, help="max characters of each observation")
    args = parser.parse_args(argv)

    prefix = load_prefix(args.episode, 10_000)  # steps + task_input + initial_observation, no outcome
    print(f"episode: {args.episode.stem}")
    print(f"task_input: {prefix.get('task_input')}")
    print(f"initial_observation: {str(prefix.get('initial_observation'))[: args.width * 2]}")
    print("step | flags | action | observation")
    for record in prefix["steps"]:
        action = "(think turn)" if record.get("is_think") else record.get("action")
        obs = "" if record.get("is_think") else str(record.get("observation", ""))
        if len(obs) > args.width:
            obs = obs[: args.width - 3] + "..."
        print(f"{record.get('step'):>4} | {flags(record):<3} | {action} | {obs}")
    if args.reveal_outcome:
        raw = read_outcome(args.episode)
        label, reason = OUTCOME_MAP.get(raw, (None, None))
        print(f"raw_outcome: {raw} -> episode_label: {label}, termination_reason: {reason}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
