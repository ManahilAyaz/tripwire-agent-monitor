#!/usr/bin/env python3
"""T36 support: how often does a rejected action name an object that no earlier observation showed?

The AgentErrorTaxonomy (Zhu et al. 2025, arXiv:2509.25370) has Memory "Hallucination (False Memory)" and
Planning "Impossible Action". Our taxonomy has no category for these, but one observable part of them can be
checked from the log alone: a rejected action that names an object ("potato 3") which does not appear in the
reset observation or in any earlier observation. This script counts that. It is descriptive only: nothing
here is used to tune a threshold, and it never reads the episode outcome except to split the counts.

"Rejected" is the project's own T19-B evidence (failure_rules.assess_step): no-effect reply, action absent
from a non-empty admissible_actions list, mapping none/absent. Think turns and parse failures are skipped.
Only names written as "<word> <number>" are checked, so a numberless name such as "tomato" is not counted;
the figures are therefore a lower bound.

Usage:
    python scripts/taxonomy_unobserved_objects.py [--raw-dir data/raw/full] [--out results/t36_unobserved_objects.json]
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tripwire.monitors.failure_rules import REJECTED, assess_step, load_config  # noqa: E402
from tripwire.monitors.rules import normalize_action  # noqa: E402

NAME = re.compile(r"\b([a-z]+ \d+)\b")


def read_episode(path: Path) -> tuple[list[dict], dict]:
    lines = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]
    steps = [x for x in lines if x.get("type") == "step"]
    summary = [x for x in lines if x.get("type") == "episode_summary"][-1]
    return steps, summary


def unobserved_rejections(steps: list[dict], initial_observation: str | None, config=None) -> list[tuple[int, list[str]]]:
    """[(step, [object names never seen before])] for every rejected step of one episode."""
    config = config or load_config()
    seen = normalize_action(initial_observation or "") or ""
    out = []
    for rec in steps:
        if rec.get("is_think"):
            continue
        assessment, _ = assess_step(rec, config)
        if assessment is not None and assessment.status == REJECTED:
            names = sorted(set(NAME.findall(assessment.action)))
            out.append((rec["step"], [n for n in names if n not in seen]))
        if rec.get("parse_ok") is True and isinstance(rec.get("observation"), str):
            seen += " " + (normalize_action(rec["observation"]) or "")
    return out


def summarise(rows: dict[str, tuple[str, list]]) -> dict:
    rejected = sum(len(r) for _, r in rows.values())
    flagged = sum(1 for _, r in rows.values() for _, u in r if u)
    return {
        "episodes": len(rows),
        "episodes_with_rejection": sum(1 for _, r in rows.values() if r),
        "episodes_with_unobserved_object": sum(1 for _, r in rows.values() if any(u for _, u in r)),
        "rejected_steps": rejected,
        "rejected_steps_naming_unobserved_object": flagged,
        "share_of_rejected_steps": round(flagged / rejected, 4) if rejected else None,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--raw-dir", default=str(ROOT / "data" / "raw" / "full"))
    ap.add_argument("--out", default=str(ROOT / "results" / "t36_unobserved_objects.json"))
    args = ap.parse_args(argv)
    files = sorted(Path(args.raw_dir).glob("ep_*.jsonl"))
    if not files:
        print(f"no episodes in {args.raw_dir}", file=sys.stderr)
        return 1
    cfg = load_config()
    rows = {}
    for f in files:
        steps, summary = read_episode(f)
        rows[f.stem] = (summary.get("outcome"), unobserved_rejections(steps, summary.get("initial_observation"), cfg))
    result = {
        "raw_dir": str(args.raw_dir),
        "definition": "rejected = T19-B evidence; unobserved = '<word> <number>' name absent from the reset observation and all earlier observations",
        "all": summarise(rows),
        "failure_or_max_steps": summarise({k: v for k, v in rows.items() if v[0] != "success"}),
        "success": summarise({k: v for k, v in rows.items() if v[0] == "success"}),
        "per_episode": {k: {"outcome": o, "rejected_steps": len(r), "with_unobserved_object": sum(1 for _, u in r if u)}
                        for k, (o, r) in rows.items()},
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: result[k] for k in ("all", "failure_or_max_steps", "success")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
