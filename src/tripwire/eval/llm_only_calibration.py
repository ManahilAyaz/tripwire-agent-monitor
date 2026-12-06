"""T35 (continued): Clopper-Pearson calibration of the llm_only verdict-score alarm threshold
(configs/llm_monitor.yaml's fusion.llm_only_threshold), using real Layer 2 verdicts collected on the
calibration split by scripts/collect_l2_verdicts.py --mode llm_only
(results/calibration/l2_verdicts_llm_only.jsonl).

llm_only is the ablation that ignores Layer 1 entirely: LLMTrigger's periodic mode calls Layer 2 every
`periodic_every_steps` steps, unconditionally and uncapped (trigger.py), and TripwireMonitor's risk for
this mode is just l2_score(active_verdict, cfg) - no fuse_hybrid, no Layer 1 risk mixed in (fusion.py).
Because the periodic schedule is deterministic from the step count alone (independent of what Layer 1 or
Layer 2 ever say), it calls Layer 2 at completely different steps than hybrid's on_flag trigger does -
the hybrid verdict log collected for T35's hybrid work does not cover these calls, and this module's own
verdict log does not cover hybrid's. Each needed its own collection run.

Method: identical in spirit to tripwire.eval.hybrid_calibration, factored into
tripwire.eval.calibration_common so neither module re-implements the replay/sweep logic - only the mode
string passed to TripwireMonitor differs. A ReplayLLM returns each episode's already-collected real
replies, in call order, instead of calling Gemini again, so every number here comes from exactly the
fusion code that runs live.

Candidate thresholds are every distinct score actually achieved on the calibration split (plus 1.0).
Unlike hybrid's fused risk, llm_only's risk is a single verdict's score with no Layer 1 risk mixed in:
l2_weight * confidence / 5 when going_wrong, 0.0 otherwise (l2_score() in fusion.py) - at the configured
l2_weight=1.0 this is one of {0.2, 0.4, 0.6, 0.8, 1.0} or 0.0, a small discrete set in principle, but
achieved values are still read off the data rather than enumerated, so a change to l2_weight or
confidence's range needs no change here.

This module reports the trade-off for every threshold that can behave differently. It does NOT pick one:
no target false-alarm rate / recall / bound is specified anywhere in the repo (same open decision as the
Layer 1 flag threshold and the hybrid alarm threshold).

Collection (scripts/collect_l2_verdicts.py --mode llm_only) splits its output into two files -
VERDICT_LOG (valid verdicts only) and ERRORS_LOG (429s and other failures) - so a run can resume without
re-paying for calls it already has an answer for (see that script's docstring and
docs/t35_llm_only_calibration.md). But score_episode's replay needs exactly ONE record per checkpoint a
fresh replay would call, valid or not - every checkpoint llm_only's periodic trigger reaches gets called
live regardless of what happened last time. load_resolved_verdict_log merges the two files back into
that shape before calibration reads it.
"""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Sequence

from tripwire.eval.calibration_common import (CalibrationError, EpisodeRisk, assert_calibration_only,  # noqa: F401
                                               evaluate_threshold, fmt_or_na, load_verdict_log,
                                               min_detectable_bounds, print_threshold_table, read_ids,
                                               select_by_youdens_j, threshold_candidates, threshold_table,
                                               write_thresholds_csv)
from tripwire.eval.calibration_common import score_episode as _score_episode
from tripwire.eval.calibration_common import score_split as _score_split
from tripwire.monitors.fusion import FusionConfig
from tripwire.monitors.llm_monitor import LLMMonitorConfig
from tripwire.trajectory.logger import read_jsonl

ROOT = Path(__file__).resolve().parents[3]
RAW_DIR = ROOT / "data" / "raw" / "full"
VERDICT_LOG = ROOT / "results" / "calibration" / "l2_verdicts_llm_only.jsonl"
ERRORS_LOG = ROOT / "results" / "calibration" / "l2_verdicts_llm_only_errors.jsonl"


def load_resolved_verdict_log(valid_path: str | Path = VERDICT_LOG,
                              errors_path: str | Path = ERRORS_LOG) -> dict[str, list[dict]]:
    """episode_id -> one record per attempted checkpoint, in step order - valid_path's record for a
    checkpoint if it has one, else errors_path's (its last attempt, if a checkpoint failed more than
    once). This is the shape score_episode/score_split need: it must match what a fresh replay() would
    call, exactly once per checkpoint, regardless of whether that call ever got a valid reply."""
    by_key: dict[tuple[str, int], dict] = {}
    if Path(errors_path).exists():  # no errors yet is a normal outcome, not a missing-file error
        for rec in read_jsonl(errors_path):
            by_key[(rec["episode_id"], rec["prefix_len"])] = rec
    for rec in read_jsonl(valid_path):
        by_key[(rec["episode_id"], rec["prefix_len"])] = rec  # a valid record overrides any error at the same step
    by_episode: dict[str, list[dict]] = defaultdict(list)
    for (episode_id, _step), rec in sorted(by_key.items()):
        by_episode[episode_id].append(rec)
    return dict(by_episode)


def score_episode(episode_id: str, raw_dir: str | Path, verdicts_by_episode: dict[str, list[dict]],
                   fusion_config: FusionConfig | None = None, llm_config: LLMMonitorConfig | None = None
                   ) -> EpisodeRisk:
    return _score_episode("llm_only", episode_id, raw_dir, verdicts_by_episode, fusion_config, llm_config)


def score_split(ids: Sequence[str], verdicts_by_episode: dict[str, list[dict]], test_ids: Sequence[str] = (),
                raw_dir: str | Path = RAW_DIR, fusion_config: FusionConfig | None = None,
                llm_config: LLMMonitorConfig | None = None) -> list[EpisodeRisk]:
    return _score_split("llm_only", ids, verdicts_by_episode, test_ids, raw_dir, fusion_config, llm_config)
