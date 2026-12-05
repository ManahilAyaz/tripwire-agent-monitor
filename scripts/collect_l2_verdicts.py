"""T35 (continued): collect real Layer 2 (Gemini) verdicts for the calibration split, for either Layer 2
trigger mode - hybrid (on_flag) or llm_only (periodic).

Layer 1's own threshold calibration (configs/rules.yaml's flag_threshold) needs no Layer 2 data - it is
deterministic from the step log. But calibrating a Layer-2-dependent threshold (configs/llm_monitor.yaml's
fusion.alarm_threshold for hybrid, fusion.llm_only_threshold for llm_only) needs a real Layer 2 verdict
wherever that mode's trigger would call it: fuse_hybrid()/l2_score() cannot produce a score without one.
This script is that missing step: replay each calibration episode's already-recorded trajectory through
TripwireMonitor(mode=...) with a real Gemini-backed LLMMonitor, and log every verdict it makes. hybrid calls
Layer 2 only when Layer 1 flags (cooldown + a call cap apply); llm_only calls every `periodic_every_steps`
steps unconditionally and uncapped (trigger.py) - a completely different set of steps, so each mode needs
its own run against its own output file; one verdict log cannot stand in for the other.

No live ALFWorld/Ollama needed: the calibration split's episodes are already-run trajectories in data/raw/full/,
and TripwireMonitor.replay() takes saved step lines exactly like a live run would feed them one at a time
(fusion.py: "Layer 1 is prefix-causal... one pass equals what a live monitor would see").

Output: one JSONL line per real Layer 2 call, with episode_id plus every MonitorVerdict field - the schema
asked for in the "T35: Remaining Work" note (episode_id, valid, going_wrong, failure_point_step, category,
confidence, reason, raw, error, model, prompt_version, retry_count, latency_s, prefix_len).

Resumable: episodes already present in --out are skipped, so a run interrupted by a rate limit or a crash can
be restarted without re-paying for calls already made. Appends, one flush per line, so a partial run is never
silently lost.

Run: python scripts/collect_l2_verdicts.py                    # hybrid -> l2_verdicts_hybrid.jsonl
     python scripts/collect_l2_verdicts.py --mode llm_only     # llm_only -> l2_verdicts_llm_only.jsonl
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dotenv import load_dotenv  # noqa: E402

from tripwire.monitors.fusion import TripwireMonitor, replay  # noqa: E402
from tripwire.monitors.llm_monitor import LLMMonitor, load_llm_monitor_config, make_gemini_llm  # noqa: E402
from tripwire.paths import resolve_config_path, resolve_input_dir, resolve_output_file  # noqa: E402
from tripwire.trajectory.logger import read_jsonl  # noqa: E402

RAW_DIR = ROOT / "data" / "raw" / "full"
CALIBRATION_IDS = ROOT / "data" / "splits" / "calibration_ids.txt"
TEST_IDS = ROOT / "data" / "splits" / "test_ids.txt"
OUT_BY_MODE = {
    "hybrid": ROOT / "results" / "calibration" / "l2_verdicts_hybrid.jsonl",
    "llm_only": ROOT / "results" / "calibration" / "l2_verdicts_llm_only.jsonl",
}
FAILURE_OUTCOMES = ("failure", "max_steps")


def read_ids(path: str | Path) -> list[str]:
    resolved = resolve_config_path(path)
    return [ln.strip() for ln in resolved.read_text(encoding="utf-8").splitlines() if ln.strip()]


def load_episode(episode_id: str, raw_dir: Path) -> tuple[str | None, str | None, list[dict], str]:
    """(task_input, initial_observation, step records, outcome) for one saved episode."""
    records = read_jsonl(raw_dir / f"{episode_id}.jsonl")
    summary = next((r for r in records if r.get("type") == "episode_summary"), None)
    if summary is None:
        raise ValueError(f"{episode_id}: no episode_summary line")
    steps = [r for r in records if r.get("type") == "step"]
    return summary.get("task_input"), summary.get("initial_observation"), steps, summary["outcome"]


def already_done(out_path: str | Path) -> set[str]:
    resolved = resolve_output_file(out_path)
    if not resolved.exists():
        return set()
    return {json.loads(line)["episode_id"] for line in resolved.read_text(encoding="utf-8").splitlines() if line.strip()}


def collect(calibration_ids: list[str], raw_dir: str | Path, out_path: str | Path,
            sleep_between_episodes: float = 0.0, mode: str = "hybrid") -> dict:
    """Run `mode` replay over every calibration episode not already in `out_path`, appending real verdicts."""
    if mode not in ("hybrid", "llm_only"):
        raise ValueError(f"mode must be 'hybrid' or 'llm_only', got {mode!r}")
    raw_dir = resolve_input_dir(raw_dir)
    out_path = resolve_output_file(out_path)
    done = already_done(out_path)

    config = load_llm_monitor_config()
    n_episodes, n_calls, n_valid, n_api_failures = 0, 0, 0, 0
    with out_path.open("a", encoding="utf-8") as f:
        for episode_id in calibration_ids:
            if episode_id in done:
                continue
            task_input, initial_observation, steps, outcome = load_episode(episode_id, raw_dir)
            if outcome not in (*FAILURE_OUTCOMES, "success"):
                raise ValueError(f"{episode_id}: outcome {outcome!r} is not a task result")
            if not steps:
                n_episodes += 1
                continue

            llm_monitor = LLMMonitor(llm=make_gemini_llm(config), config=config)
            monitor = TripwireMonitor(mode=mode, llm_monitor=llm_monitor,
                                       task_input=task_input, initial_observation=initial_observation)
            fused_steps = replay(monitor, steps)
            for fused in fused_steps:
                if not fused.called_llm:
                    continue
                n_calls += 1
                v = fused.verdict
                if v is not None and v.valid:
                    n_valid += 1
                elif v is not None and v.error and v.error.startswith("API failure"):
                    n_api_failures += 1
                record = {"episode_id": episode_id, **dataclasses.asdict(v)}
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
                f.flush()
            n_episodes += 1
            print(f"[{n_episodes}/{len(calibration_ids)}] {episode_id}: "
                  f"{sum(1 for s in fused_steps if s.called_llm)} calls, outcome={outcome}")
            if sleep_between_episodes:
                time.sleep(sleep_between_episodes)

    return {"n_episodes": n_episodes, "n_calls": n_calls, "n_valid": n_valid, "n_api_failures": n_api_failures}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("hybrid", "llm_only"), default="hybrid")
    parser.add_argument("--calibration-ids", default=str(CALIBRATION_IDS))
    parser.add_argument("--test-ids", default=str(TEST_IDS))
    parser.add_argument("--raw-dir", default=str(RAW_DIR))
    parser.add_argument("--out", default=None, help="defaults to l2_verdicts_<mode>.jsonl")
    parser.add_argument("--sleep-between-episodes", type=float, default=0.0)
    args = parser.parse_args()
    out = args.out or str(OUT_BY_MODE[args.mode])

    load_dotenv()

    calibration_ids = read_ids(args.calibration_ids)
    test_ids = set(read_ids(args.test_ids))
    leaked = sorted(set(calibration_ids) & test_ids)
    if leaked:
        raise ValueError(f"calibration ids also in test split (leakage): {leaked[:5]}")

    print(f"collecting real Layer 2 ({args.mode}) verdicts for {len(calibration_ids)} calibration episodes "
          f"-> {out}")
    stats = collect(calibration_ids, args.raw_dir, out, args.sleep_between_episodes, mode=args.mode)
    print(f"\ndone: {stats['n_episodes']} episodes, {stats['n_calls']} real Layer 2 calls "
          f"({stats['n_valid']} valid, {stats['n_api_failures']} API failures after retries)")


if __name__ == "__main__":
    main()
