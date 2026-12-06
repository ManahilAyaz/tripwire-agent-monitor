"""T39: monitoring overhead - how many real Layer 2 (Gemini) calls hybrid and llm_only make, how long
they take, and what that would cost at Google's standard first-party rate for gemini-3.5-flash-lite:
$0.30 / 1M input tokens, $2.50 / 1M output tokens (ai.google.dev/gemini-api/docs/pricing, checked
2026-12-06). rule_only makes zero Layer 2 calls, so it is reported as a zero row for comparison, not run.

Every call made so far (free tier, $0 actually billed) is counted, across every verdict log that exists:
calibration (results/calibration/) and T38's test split (results/test_eval/). A log that does not exist
yet contributes zero, not an error - T38's test-split collection is rate-limited and may still be partial
when this is run (see its own n_pending_collection).

Token counts are an ESTIMATE, not an exact count (the Gemini API's own usage metadata was never captured
in the verdict log):
  - output tokens: from the real stored reply text (`raw` field), ~4 chars/token.
  - input tokens: from reconstructing the real prompt actually sent - the same build_prompts() the live
    monitor uses, fed the real episode steps up to the call's own `prefix_len` - at the same 4 chars/token
    rule of thumb. hybrid's Layer 1 evidence hint was never persisted and is not reconstructed here, so
    hybrid's real input cost is a small, bounded undercount (evidence is at most a few short bullet
    lines, not per-step data).

Run: python scripts/report_overhead.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tripwire.monitors.llm_monitor import build_prompts, load_llm_monitor_config  # noqa: E402
from tripwire.trajectory.logger import read_jsonl  # noqa: E402

RAW_DIR = ROOT / "data" / "raw" / "full"
CHARS_PER_TOKEN = 4.0
INPUT_PRICE_PER_M = 0.30
OUTPUT_PRICE_PER_M = 2.50

LOGS = {
    "hybrid": {
        "calibration": [ROOT / "results" / "calibration" / "l2_verdicts_hybrid.jsonl"],
        "test": [ROOT / "results" / "test_eval" / "l2_verdicts_hybrid_test.jsonl"],
    },
    "llm_only": {
        "calibration": [ROOT / "results" / "calibration" / "l2_verdicts_llm_only.jsonl",
                        ROOT / "results" / "calibration" / "l2_verdicts_llm_only_errors.jsonl"],
        "test": [ROOT / "results" / "test_eval" / "l2_verdicts_llm_only_test.jsonl",
                ROOT / "results" / "test_eval" / "l2_verdicts_llm_only_test_errors.jsonl"],
    },
}

_episode_cache: dict[str, tuple[str | None, str | None, list[dict]]] = {}


def _episode(episode_id: str) -> tuple[str | None, str | None, list[dict]]:
    if episode_id not in _episode_cache:
        records = read_jsonl(RAW_DIR / f"{episode_id}.jsonl")
        summary = next((r for r in records if r.get("type") == "episode_summary"), None)
        steps = [r for r in records if r.get("type") == "step"]
        _episode_cache[episode_id] = (summary.get("task_input") if summary else None,
                                      summary.get("initial_observation") if summary else None, steps)
    return _episode_cache[episode_id]


def estimate_input_tokens(rec: dict, config) -> int | None:
    """None if the episode's raw steps aren't available (shouldn't happen for real collected data)."""
    task_input, initial_observation, steps = _episode(rec["episode_id"])
    prefix_len = rec["prefix_len"]
    prefix_steps = [s for s in steps if s["step"] <= prefix_len]
    if not prefix_steps:
        return None
    prefix = {"task_input": task_input, "initial_observation": initial_observation, "steps": prefix_steps}
    system, user = build_prompts(prefix, (), config)
    return round(len(system + user) / CHARS_PER_TOKEN)


def estimate_output_tokens(rec: dict) -> int:
    return round(len(rec.get("raw") or "") / CHARS_PER_TOKEN)


def load_records(paths: list[Path]) -> list[dict]:
    out = []
    for p in paths:
        if p.exists():
            out += read_jsonl(p)
    return out


def summarize(mode: str) -> dict:
    config = load_llm_monitor_config()
    per_split = {}
    for split, paths in LOGS[mode].items():
        records = load_records(paths)
        n_calls = len(records)
        n_valid = sum(1 for r in records if r.get("valid"))
        n_invalid = n_calls - n_valid
        latencies = [r["latency_s"] for r in records if r.get("latency_s")]
        in_tok = sum(t for r in records if (t := estimate_input_tokens(r, config)) is not None)
        out_tok = sum(estimate_output_tokens(r) for r in records)
        cost = in_tok / 1e6 * INPUT_PRICE_PER_M + out_tok / 1e6 * OUTPUT_PRICE_PER_M
        per_split[split] = {
            "n_calls": n_calls, "n_valid": n_valid, "n_invalid_or_error": n_invalid,
            "mean_latency_s": round(sum(latencies) / len(latencies), 3) if latencies else None,
            "max_latency_s": round(max(latencies), 3) if latencies else None,
            "estimated_input_tokens": in_tok, "estimated_output_tokens": out_tok,
            "estimated_cost_usd": round(cost, 4),
        }
    total_calls = sum(s["n_calls"] for s in per_split.values())
    total_cost = sum(s["estimated_cost_usd"] for s in per_split.values())
    return {"by_split": per_split, "total_calls": total_calls, "total_estimated_cost_usd": round(total_cost, 4)}


def main() -> int:
    out = {
        "task": "T39", "pricing": {"model": "gemini-3.5-flash-lite", "input_per_1M_usd": INPUT_PRICE_PER_M,
                                   "output_per_1M_usd": OUTPUT_PRICE_PER_M,
                                   "source": "https://ai.google.dev/gemini-api/docs/pricing (checked 2026-12-06)",
                                   "note": "all collection so far used the free tier; $0 was actually billed - "
                                           "this projects what the same calls would cost on the paid tier"},
        "token_estimate_method": f"~{CHARS_PER_TOKEN} chars/token (rule of thumb, not an exact tokenizer); "
                                 "input reconstructed from the real prompt via build_prompts(), output from "
                                 "the real stored reply text",
        "rule_only": {"n_calls": 0, "note": "no Layer 2 calls in this mode"},
        "hybrid": summarize("hybrid"),
        "llm_only": summarize("llm_only"),
    }
    out_dir = ROOT / "results" / "test_eval"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "t39_overhead.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")

    print("T39 monitoring overhead (estimated, gemini-3.5-flash-lite paid-tier rate)")
    print("rule_only: 0 calls")
    for mode in ("hybrid", "llm_only"):
        s = out[mode]
        print(f"{mode}: {s['total_calls']} total real Layer 2 calls, "
              f"${s['total_estimated_cost_usd']:.4f} total estimated")
        for split, d in s["by_split"].items():
            print(f"  {split}: {d['n_calls']} calls ({d['n_valid']} valid), "
                  f"mean latency {d['mean_latency_s']}s, ~{d['estimated_input_tokens']}+{d['estimated_output_tokens']} "
                  f"tokens, ${d['estimated_cost_usd']:.4f}")
    print("Wrote", out_dir / "t39_overhead.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
