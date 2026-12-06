# T35 (continued) – llm_only verdict-score threshold: calibration attempted, FIXED instead

**Status: `fusion.llm_only_threshold` is FIXED (not calibrated) at 0.5**, decision 2026-12-06. Unlike
the hybrid alarm threshold (docs/t35_hybrid_calibration.md), the empirical calibration this document
describes did not reach completion - it is recorded here for the record and so a future session can
pick it back up, not as the basis for the fixed value below.

Collection `scripts/collect_l2_verdicts.py --mode llm_only` · calibration code
`src/tripwire/eval/llm_only_calibration.py` · script `scripts/calibrate_llm_only.py` · tests
`tests/test_llm_only_calibration.py`.

## 1. Why llm_only needed its own collection (not reused from hybrid)

llm_only's trigger is `periodic`, not `on_flag` (trigger.py): it calls Layer 2 every
`trigger.periodic_every_steps` steps, unconditionally, ignoring Layer 1 entirely. hybrid calls Layer 2
only when Layer 1 flags, at different steps. The two modes call Layer 2 at completely different points
in the same episodes, so hybrid's verdict log (l2_verdicts_hybrid.jsonl) cannot stand in for llm_only's -
each needs its own real-Gemini collection run against the calibration split.

## 2. Checkpoint interval: fixed at 10 steps

`trigger.periodic_every_steps = 10` (configs/llm_monitor.yaml). On the 136-episode calibration split
this is 549 checkpoints total (one per episode per 10 steps it has). This value is now load-bearing:
T38's test-split run must use the same value, or a fresh replay will make a different number of calls
per episode than whatever verdict log exists for it.

## 3. What happened to the collection

The first collection attempt (under the then-default `periodic_every_steps=5`, with the original
`call_with_retry` 5x-backoff retry policy inherited from the hybrid path) burned the whole Gemini
free-tier daily quota (500 requests/day/key) in the first few episodes, then spent the next several
hours retrying every one of the remaining ~1070 attempts 5x each anyway - because retrying a
*daily* quota error with seconds-scale backoff cannot ever succeed. The resulting log was ~95% `429
RESOURCE_EXHAUSTED` error records and 46 real valid verdicts.

Recovery (2026-12-06), in order:
1. Rewrote collection as checkpoint-resumable (`collect_llm_only_checkpoints`, scripts/collect_l2_verdicts.py):
   one unit of work is one `(episode_id, step)` checkpoint, not a whole episode. On a 429 it stops
   immediately with **no retries** and writes nothing for that attempt, since a daily quota will not
   recover within the run.
2. Changed `periodic_every_steps` 5 -> 10 (so future collection, calibration and T38 all agree on the
   same checkpoint schedule). Re-partitioned the salvageable 46 old verdicts: 20 landed on a step that is
   still a checkpoint under the new interval (steps 10/20/.../50) and were kept with no new call needed;
   26 were off-schedule under the old interval (steps 5/15/25/35/45) and were archived, not deleted
   (`results/calibration/l2_verdicts_llm_only_offcycle_archive.jsonl`) since they are real data, just not
   usable as a checkpoint under the new schedule. All 429s and other errors moved to
   `results/calibration/l2_verdicts_llm_only_errors.jsonl`.
3. A second API key (`GEMINI_API_KEY_2`) was added to get a fresh daily quota. It first failed with `403
   PERMISSION_DENIED` (not a quota error - an access/propagation issue after being newly enabled), which
   resolved itself a few minutes later without any code change.
4. Found a second, independent failure mode: a real (non-quota) Gemini reply with a malformed category -
   `"category": "TX-01 Consecutive Action Repetition"` instead of the bare code `"TX-01"` - which the
   fail-safe parser correctly rejects as invalid (never an alarm, per llm_monitor.py's design). At
   `temperature=0.0` this repeated identically on a manual retry, confirming it is deterministic for that
   prefix, not a transient fluke.
5. Decision: a checkpoint counts as **resolved** once it has a valid verdict, or once it has failed
   `MAX_ATTEMPTS_PER_CHECKPOINT = 2` times with a non-429 error (one attempt + one retry, to rule out a
   transient failure like the 403 above, without retrying a deterministic one forever). This is exactly
   `fusion.py`'s own existing fail-safe behaviour (an invalid verdict already contributes 0 risk) turned
   into a stopping rule, not a new exception to it.
6. Even with all of the above, the second key's own daily quota ran out after collecting 16 more valid
   checkpoints (`37` valid, `40` resolved of `549` needed) - the smoke-testing during steps 3-5 above had
   already spent part of that key's daily allowance before the full run started.

## 4. Final collection state (not enough to calibrate)

| | value |
|---|---|
| checkpoints needed (136 episodes x every 10 steps) | 549 |
| valid verdicts collected | 37 |
| resolved (valid + durably-invalid) | 40 |
| checkpoints never attempted | 509 |

At roughly a few hundred successful calls per key per day against two free-tier keys, finishing the
remaining ~509 checkpoints would take several more days of waiting for daily resets - with no guarantee
a third key would not hit the same wall. `scripts/collect_l2_verdicts.py --mode llm_only` is left in
place, fully resumable exactly where it stopped (it skips every resolved checkpoint with no new call), in
case a team member wants to pick this back up with a billed key or more patience.

## 5. Decision: fix `llm_only_threshold = 0.5` instead

Given section 4, the same Youden's J selection used for the hybrid threshold
(docs/t35_hybrid_calibration.md section 6) is not possible here - it needs the full threshold sweep
table over a complete split, and 37/549 checkpoints is nowhere near enough for that table's Clopper-Pearson
bounds to mean anything (most episodes would have zero or one real checkpoint, nowhere near covering
even one full episode's periodic schedule).

`llm_only_threshold = 0.5` is fixed instead of calibrated, so T38/T39 are not blocked on finishing this
collection:
- `l2_score = l2_weight * confidence / 5` when `going_wrong`, else `0.0` (fusion.py). At the configured
  `l2_weight = 1.0` this is one of `{0.2, 0.4, 0.6, 0.8, 1.0}`.
- 0.5 sits between the achievable 0.4 (confidence 2) and 0.6 (confidence 3) levels, so in practice it
  behaves identically to the previous provisional value of 0.6: alarm iff Layer 2 says `going_wrong` with
  confidence >= 3 ("fairly sure", not just "maybe"). It was not picked from the 37 collected verdicts -
  there are not enough of them to justify picking anything from data.
- This is a **provisional, uncalibrated** value, same status the hybrid alarm_threshold had before T35's
  hybrid work, and the Layer 1 flag_threshold had before Aqsa's. T38's llm_only results must be read with
  that caveat: unlike hybrid, llm_only's threshold is a judgement call, not a calibrated one.

## 6. If someone resumes this later

- Collection: `python scripts/collect_l2_verdicts.py --mode llm_only` (add `--api-key-env
  GEMINI_API_KEY_3` or similar once a working key is available; it is checkpoint-resumable and will skip
  everything already resolved).
- Once `37` (or whatever it has grown to) reaches `549`, run `python scripts/calibrate_llm_only.py` - it
  already has the Youden's J selection wired in (`calibration_common.select_by_youdens_j`, same rule as
  hybrid) and will write `results/calibration/t35_llm_only_calibration.json` with a real
  `selected_threshold`.
- Re-run `scripts/calibrate_hybrid.py`'s cross-check logic is not needed here; just update this
  document's section 5 and `configs/llm_monitor.yaml`'s comment to say CALIBRATED instead of FIXED, and
  re-run T38 for llm_only with the new value.
