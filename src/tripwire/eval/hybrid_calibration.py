"""T35 (continued): Clopper-Pearson calibration of the hybrid fused-risk alarm threshold
(configs/llm_monitor.yaml's fusion.alarm_threshold), using real Layer 2 verdicts collected on the
calibration split by scripts/collect_l2_verdicts.py (results/calibration/l2_verdicts_hybrid.jsonl).

Layer 1's own flag threshold (see layer1 calibration work) needs no Layer 2 data: Layer 1 is deterministic
from the step log. The hybrid alarm threshold is different - it thresholds the *fused* risk, and
fuse_hybrid() cannot produce a fused score without a real Layer 2 verdict wherever the on_flag trigger
would have called it. That is what the verdict log supplies.

Method: reuse TripwireMonitor/replay unchanged (via tripwire.eval.calibration_common, shared with the
llm_only calibration work). A ReplayLLM returns each episode's already-collected real replies, in call
order, instead of calling Gemini again - so every number here comes from exactly the fusion code that
runs live (fuse_hybrid, LLMTrigger's on_flag cooldown/cap, verdict_ttl_steps), not a re-implementation of
it. l2_weight, on_track_discount and verdict_ttl_steps are held at the fusion config in use (not tuned
here, same stance as rule weights in the Layer 1 work); only alarm_threshold is swept.

Candidate thresholds are every distinct fused risk actually achieved on the calibration split (plus 1.0,
"never alarms"), not a combinatorial enumeration: fused risk mixes Layer 1's few discrete levels with a
verdict's continuous-feeling confidence and an episode's multiple, TTL-windowed calls, so the achievable
set is not practical to enumerate analytically the way Layer 1's rule-combination levels are. Any other
threshold in (prev achieved value, this one] alarms on exactly the same episodes.

Scope: hybrid only (on_flag trigger, cooldown_steps/max_calls_per_episode as configured). llm_only's
periodic trigger calls Layer 2 at different steps on a different schedule, so calibrating
llm_only_threshold needs its own collection run against a separate verdict log - see
tripwire.eval.llm_only_calibration, not done here.

This module reports the trade-off for every threshold that can behave differently. It does NOT pick one:
no target false-alarm rate / recall / bound is specified anywhere in the repo (same open decision as the
Layer 1 flag threshold).
"""
from __future__ import annotations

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

ROOT = Path(__file__).resolve().parents[3]
RAW_DIR = ROOT / "data" / "raw" / "full"
VERDICT_LOG = ROOT / "results" / "calibration" / "l2_verdicts_hybrid.jsonl"


def score_episode(episode_id: str, raw_dir: str | Path, verdicts_by_episode: dict[str, list[dict]],
                   fusion_config: FusionConfig | None = None, llm_config: LLMMonitorConfig | None = None
                   ) -> EpisodeRisk:
    return _score_episode("hybrid", episode_id, raw_dir, verdicts_by_episode, fusion_config, llm_config)


def score_split(ids: Sequence[str], verdicts_by_episode: dict[str, list[dict]], test_ids: Sequence[str] = (),
                raw_dir: str | Path = RAW_DIR, fusion_config: FusionConfig | None = None,
                llm_config: LLMMonitorConfig | None = None) -> list[EpisodeRisk]:
    return _score_split("hybrid", ids, verdicts_by_episode, test_ids, raw_dir, fusion_config, llm_config)
