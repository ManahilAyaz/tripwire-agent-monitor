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

llm_only uses a DIFFERENT collection path (collect_llm_only_checkpoints, below) than hybrid's episode-level
`collect()`: it is checkpoint-resumable (one unit = one (episode_id, step) pair at a multiple of
trigger.periodic_every_steps, not a whole episode), stops cleanly with no retries on a 429
(RESOURCE_EXHAUSTED quota error - retrying a daily quota wastes calls and time for nothing), and writes
each valid/error verdict to disk immediately so a run a 429 cuts off keeps every checkpoint already paid
for. This was added 2026-12-06 after a first llm_only run (under the then-default periodic_every_steps=5,
with retries) burned its whole daily free-tier quota in the first few episodes, retried 5x per call for
every one of the ~1100 remaining attempts anyway (wasted ~10 hours of backoff), and left a verdict log
that was 95% 429 error records. See docs/t35_llm_only_calibration.md for the recovery and the
periodic_every_steps=10 decision.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dotenv import load_dotenv  # noqa: E402

from tripwire.monitors.fusion import TripwireMonitor, load_trigger_config, replay  # noqa: E402
from tripwire.monitors.llm_monitor import (LLMMonitor, MonitorVerdict, build_prompts,  # noqa: E402
                                           load_llm_monitor_config, make_gemini_llm, parse_verdict)
from tripwire.paths import resolve_config_path, resolve_input_dir, resolve_output_file  # noqa: E402
from tripwire.trajectory.logger import read_jsonl  # noqa: E402

RAW_DIR = ROOT / "data" / "raw" / "full"
CALIBRATION_IDS = ROOT / "data" / "splits" / "calibration_ids.txt"
TEST_IDS = ROOT / "data" / "splits" / "test_ids.txt"
OUT_BY_MODE = {
    "hybrid": ROOT / "results" / "calibration" / "l2_verdicts_hybrid.jsonl",
    "llm_only": ROOT / "results" / "calibration" / "l2_verdicts_llm_only.jsonl",
}
ERRORS_BY_MODE = {
    "llm_only": ROOT / "results" / "calibration" / "l2_verdicts_llm_only_errors.jsonl",
}
# T38: the one sanctioned use of the test split, once every threshold that feeds hybrid/llm_only is set.
# Separate output files so a T38 run can never overwrite a calibration verdict log or vice versa.
TEST_OUT_BY_MODE = {
    "hybrid": ROOT / "results" / "test_eval" / "l2_verdicts_hybrid_test.jsonl",
    "llm_only": ROOT / "results" / "test_eval" / "l2_verdicts_llm_only_test.jsonl",
}
TEST_ERRORS_BY_MODE = {
    "llm_only": ROOT / "results" / "test_eval" / "l2_verdicts_llm_only_test_errors.jsonl",
}
FAILURE_OUTCOMES = ("failure", "max_steps")


MAX_ATTEMPTS_PER_CHECKPOINT = 2  # 1 attempt + 1 retry for a non-429 failure; see docs/t35_llm_only_calibration.md


class QuotaExhausted(Exception):
    """A 429 RESOURCE_EXHAUSTED reply with no short retryDelay - the daily free-tier quota is gone
    (confirmed 2026-12-06: Google's own error gave a ~6 hour retryDelay for this), not worth retrying."""


MAX_RATE_LIMIT_RETRIES = 4  # bounds the in-place wait-and-retry loop below, in case of sustained throttling
# Google's free tier also enforces a separate PER-MINUTE request cap (confirmed 2026-12-06: 15
# requests/minute/model, error carries a ~30s retryDelay) that is NOT the daily quota and recovers within
# the run. A 429 is only a (daily, unrecoverable) QuotaExhausted if its own retryDelay is longer than this,
# or it gives no retryDelay at all (unknown shape - treated conservatively, as before).
RATE_LIMIT_MAX_WAIT_S = 90.0


def _is_quota_exhausted(text: str) -> bool:
    return "RESOURCE_EXHAUSTED" in text or "429" in text


def _retry_delay_seconds(text: str) -> float | None:
    m = re.search(r"retryDelay['\"]?\s*:\s*['\"]?(\d+(?:\.\d+)?)s", text)
    return float(m.group(1)) if m else None


def _is_daily_quota_exhausted(text: str) -> bool:
    if not _is_quota_exhausted(text):
        return False
    delay = _retry_delay_seconds(text)
    return delay is None or delay > RATE_LIMIT_MAX_WAIT_S


def _append(path: Path, record: dict) -> None:
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
        f.flush()


class _CheckpointLLM:
    """Stands in for LLMMonitor in TripwireMonitor(mode="llm_only", llm_monitor=...). Returns an
    already-collected valid verdict for a checkpoint step with no new API call; otherwise makes a real
    Gemini call, writing the result to `valid_path` or `errors_path` immediately. A non-429 failure (a
    transient API error, or a reply the fail-safe rule rejects, e.g. a malformed category) gets exactly
    one retry across the whole collection's lifetime (tracked via `attempts`, loaded from `errors_path`
    so it persists across runs) - at temperature=0.0 some of these repeat identically forever (confirmed
    2026-12-06: a malformed-category reply recurred on retry), so past MAX_ATTEMPTS_PER_CHECKPOINT this
    returns the last recorded failure with no new call, and the checkpoint counts as resolved (not
    valid, but not worth calling for again). A 429 that carries a short retryDelay (the free tier's
    separate per-minute request cap, not the daily quota) is waited out in place and retried, up to
    MAX_RATE_LIMIT_RETRIES times, consuming none of the per-checkpoint attempt budget. Raises
    QuotaExhausted (writing nothing) only once a 429 looks like the actual daily quota (no retryDelay,
    or one longer than RATE_LIMIT_MAX_WAIT_S), so the caller can stop the whole run cleanly instead of
    burning the remaining split on calls that cannot succeed today.
    """

    def __init__(self, episode_id: str, cached_by_step: dict[int, MonitorVerdict], attempts: dict[int, int],
                 config, real_llm, valid_path: Path, errors_path: Path):
        self.episode_id = episode_id
        self.cached_by_step = cached_by_step
        self.attempts = attempts
        self.config = config
        self.real_llm = real_llm
        self.valid_path = valid_path
        self.errors_path = errors_path
        self.n_new_valid = 0

    def assess(self, prefix: dict, evidence=()) -> MonitorVerdict:
        last_step = prefix["steps"][-1]["step"]
        cached = self.cached_by_step.get(last_step)
        if cached is not None:
            return cached
        if self.attempts.get(last_step, 0) >= MAX_ATTEMPTS_PER_CHECKPOINT:
            meta = dict(model=self.config.model, prompt_version=self.config.prompt_version,
                        retry_count=0, latency_s=0.0, prefix_len=last_step)
            return MonitorVerdict(False, False, None, None, None, None, "",
                                  f"exhausted {MAX_ATTEMPTS_PER_CHECKPOINT} attempts (non-429, deterministic "
                                  "at temperature=0.0) - see errors file for the last reply", **meta)
        system, user = build_prompts(prefix, evidence, self.config)
        meta = dict(model=self.config.model, prompt_version=self.config.prompt_version,
                    retry_count=0, latency_s=0.0, prefix_len=last_step)
        t0 = time.perf_counter()
        raw = None
        for _ in range(MAX_RATE_LIMIT_RETRIES + 1):
            try:
                raw = self.real_llm(system, user)
                break
            except Exception as exc:  # noqa: BLE001 - classified below, not swallowed
                text = str(exc)
                if _is_daily_quota_exhausted(text):
                    raise QuotaExhausted(text) from exc
                delay = _retry_delay_seconds(text)
                if delay is not None:  # a short per-minute throttle, not the daily quota - wait it out
                    time.sleep(delay + 1.0)
                    continue
                meta["latency_s"] = time.perf_counter() - t0
                verdict = MonitorVerdict(False, False, None, None, None, None, "", f"API failure: {exc}", **meta)
                _append(self.errors_path, {"episode_id": self.episode_id, **dataclasses.asdict(verdict)})
                self.attempts[last_step] = self.attempts.get(last_step, 0) + 1
                return verdict
        else:
            meta["latency_s"] = time.perf_counter() - t0
            verdict = MonitorVerdict(False, False, None, None, None, None, "",
                                     f"still rate-limited after {MAX_RATE_LIMIT_RETRIES} waits", **meta)
            _append(self.errors_path, {"episode_id": self.episode_id, **dataclasses.asdict(verdict)})
            self.attempts[last_step] = self.attempts.get(last_step, 0) + 1
            return verdict
        meta["latency_s"] = time.perf_counter() - t0
        verdict = parse_verdict(raw, last_step, meta)
        record = {"episode_id": self.episode_id, **dataclasses.asdict(verdict)}
        if verdict.valid:
            _append(self.valid_path, record)
            self.n_new_valid += 1
            self.cached_by_step[last_step] = verdict
        else:
            _append(self.errors_path, record)
            self.attempts[last_step] = self.attempts.get(last_step, 0) + 1
        return verdict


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
            sleep_between_episodes: float = 0.0, mode: str = "hybrid", api_key_env: str = "GEMINI_API_KEY") -> dict:
    """Run `mode` replay over every calibration episode not already in `out_path`, appending real verdicts."""
    if mode not in ("hybrid", "llm_only"):
        raise ValueError(f"mode must be 'hybrid' or 'llm_only', got {mode!r}")
    raw_dir = resolve_input_dir(raw_dir)
    out_path = resolve_output_file(out_path)
    done = already_done(out_path)

    config = load_llm_monitor_config()
    api_key = os.environ[api_key_env]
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

            llm_monitor = LLMMonitor(llm=make_gemini_llm(config, api_key=api_key), config=config)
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


def _load_cached_checkpoints(valid_path: Path, checkpoint_interval: int) -> dict[str, dict[int, MonitorVerdict]]:
    """episode_id -> {step: MonitorVerdict} from whatever's already in `valid_path`. Any record whose step
    is not a multiple of `checkpoint_interval` (e.g. left over from a run under a different
    periodic_every_steps) is ignored here, not deleted - it simply does not fill a checkpoint."""
    cache: dict[str, dict[int, MonitorVerdict]] = defaultdict(dict)
    if not valid_path.exists():
        return cache
    verdict_fields = {f.name for f in dataclasses.fields(MonitorVerdict)}
    for rec in read_jsonl(valid_path):
        step = rec["prefix_len"]
        if step % checkpoint_interval == 0:
            cache[rec["episode_id"]][step] = MonitorVerdict(**{k: v for k, v in rec.items() if k in verdict_fields})
    return cache


def _load_error_attempts(errors_path: Path) -> dict[str, dict[int, int]]:
    """episode_id -> {step: how many non-429 failures are already on record for that checkpoint}."""
    attempts: dict[str, dict[int, int]] = defaultdict(lambda: defaultdict(int))
    if not errors_path.exists():
        return attempts
    for rec in read_jsonl(errors_path):
        attempts[rec["episode_id"]][rec["prefix_len"]] += 1
    return attempts


def collect_llm_only_checkpoints(calibration_ids: list[str], raw_dir: str | Path, valid_path: str | Path,
                                  errors_path: str | Path, api_key_env: str = "GEMINI_API_KEY_2") -> dict:
    """Resumable, checkpoint-granular llm_only collection. A checkpoint is one (episode_id, step) pair at
    a multiple of trigger.periodic_every_steps - the exact steps TripwireMonitor(mode="llm_only") calls
    Layer 2 at. A checkpoint is RESOLVED (no further call needed, ever) once it has a valid verdict, or
    once it has failed MAX_ATTEMPTS_PER_CHECKPOINT times with a non-429 error. On a 429 (quota exhausted),
    stops immediately and cleanly - no retries, nothing written for that attempt."""
    raw_dir = resolve_input_dir(raw_dir)
    valid_path = resolve_output_file(valid_path)
    errors_path = resolve_output_file(errors_path)
    llm_config = load_llm_monitor_config()
    checkpoint_interval = load_trigger_config().periodic_every_steps
    real_llm = make_gemini_llm(llm_config, api_key=os.environ[api_key_env])

    cache = _load_cached_checkpoints(valid_path, checkpoint_interval)
    attempts = _load_error_attempts(errors_path)
    episodes = {}
    total_needed = 0
    for episode_id in calibration_ids:
        task_input, initial_observation, steps, outcome = load_episode(episode_id, raw_dir)
        if outcome not in (*FAILURE_OUTCOMES, "success"):
            raise ValueError(f"{episode_id}: outcome {outcome!r} is not a task result")
        checkpoints = list(range(checkpoint_interval, len(steps) + 1, checkpoint_interval))
        episodes[episode_id] = (task_input, initial_observation, steps, checkpoints)
        total_needed += len(checkpoints)

    def resolved(eid: str, step: int) -> bool:
        return step in cache[eid] or attempts[eid][step] >= MAX_ATTEMPTS_PER_CHECKPOINT

    n_valid = sum(sum(1 for s in checkpoints if s in cache[eid]) for eid, (_, _, _, checkpoints) in episodes.items())
    n_resolved = sum(sum(1 for s in checkpoints if resolved(eid, s)) for eid, (_, _, _, checkpoints) in episodes.items())
    print(f"llm_only checkpoints (every {checkpoint_interval} steps): {n_valid} valid, {n_resolved} resolved "
          f"(valid or exhausted), {total_needed} needed, before this run")

    stopped = False
    for episode_id in calibration_ids:
        task_input, initial_observation, steps, checkpoints = episodes[episode_id]
        if not checkpoints or all(resolved(episode_id, s) for s in checkpoints):
            continue
        checkpoint_llm = _CheckpointLLM(episode_id, cache[episode_id], attempts[episode_id], llm_config,
                                        real_llm, valid_path, errors_path)
        monitor = TripwireMonitor(mode="llm_only", llm_monitor=checkpoint_llm,
                                   task_input=task_input, initial_observation=initial_observation)
        try:
            replay(monitor, steps)
        except QuotaExhausted:
            n_valid += checkpoint_llm.n_new_valid
            n_resolved = sum(sum(1 for s in c if resolved(eid, s)) for eid, (_, _, _, c) in episodes.items())
            stopped = True
            print(f"quota exhausted (429) on {episode_id} - stopping cleanly, no retries. "
                  f"{n_valid} valid, {n_resolved} resolved, {total_needed} needed "
                  f"({total_needed - n_resolved} checkpoints left to attempt).")
            break
        n_valid += checkpoint_llm.n_new_valid
        print(f"{episode_id}: {n_valid} valid so far")

    if not stopped:
        n_resolved = sum(sum(1 for s in c if resolved(eid, s)) for eid, (_, _, _, c) in episodes.items())
        print(f"done: {n_valid} valid, {n_resolved}/{total_needed} resolved - every checkpoint attempted.")
    return {"n_valid": n_valid, "total_needed": total_needed, "stopped": stopped}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("hybrid", "llm_only"), default="hybrid")
    parser.add_argument("--split", choices=("calibration", "test"), default="calibration",
                        help="test: T38's one sanctioned use of the test split - skips the leakage check "
                             "(there is nothing left to leak against) and defaults to separate output files")
    parser.add_argument("--calibration-ids", default=None, help="defaults to calibration_ids.txt or test_ids.txt "
                                                                 "depending on --split")
    parser.add_argument("--test-ids", default=str(TEST_IDS))
    parser.add_argument("--raw-dir", default=str(RAW_DIR))
    parser.add_argument("--out", default=None, help="defaults to l2_verdicts_<mode>[_test].jsonl")
    parser.add_argument("--errors-out", default=None, help="llm_only only: defaults to l2_verdicts_<mode>_errors.jsonl")
    parser.add_argument("--api-key-env", default=None,
                        help="env var with the key; defaults to GEMINI_API_KEY for hybrid, GEMINI_API_KEY_2 "
                             "for llm_only (unchanged from before --api-key-env existed, unless overridden)")
    parser.add_argument("--sleep-between-episodes", type=float, default=0.0)
    args = parser.parse_args()
    out_by_mode = TEST_OUT_BY_MODE if args.split == "test" else OUT_BY_MODE
    errors_by_mode = TEST_ERRORS_BY_MODE if args.split == "test" else ERRORS_BY_MODE
    out = args.out or str(out_by_mode[args.mode])
    api_key_env = args.api_key_env or ("GEMINI_API_KEY_2" if args.mode == "llm_only" else "GEMINI_API_KEY")

    load_dotenv()

    ids_path = args.calibration_ids or (str(TEST_IDS) if args.split == "test" else str(CALIBRATION_IDS))
    calibration_ids = read_ids(ids_path)
    if args.split == "test":
        print(f"*** T38: collecting on the TEST split ({len(calibration_ids)} episodes) - "
              "only run this once every threshold feeding this mode is already set. ***")
    else:
        test_ids = set(read_ids(args.test_ids))
        leaked = sorted(set(calibration_ids) & test_ids)
        if leaked:
            raise ValueError(f"calibration ids also in test split (leakage): {leaked[:5]}")

    if args.mode == "llm_only":
        errors_out = args.errors_out or str(errors_by_mode["llm_only"])
        print(f"collecting real Layer 2 (llm_only) checkpoints for {len(calibration_ids)} episodes "
              f"-> {out} (errors -> {errors_out}), key from ${api_key_env}")
        collect_llm_only_checkpoints(calibration_ids, args.raw_dir, out, errors_out, api_key_env)
        return

    print(f"collecting real Layer 2 ({args.mode}) verdicts for {len(calibration_ids)} episodes -> {out}, "
          f"key from ${api_key_env}")
    stats = collect(calibration_ids, args.raw_dir, out, args.sleep_between_episodes, mode=args.mode,
                    api_key_env=api_key_env)
    print(f"\ndone: {stats['n_episodes']} episodes, {stats['n_calls']} real Layer 2 calls "
          f"({stats['n_valid']} valid, {stats['n_api_failures']} API failures after retries)")


if __name__ == "__main__":
    main()
