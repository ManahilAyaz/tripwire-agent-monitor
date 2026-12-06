# T38 (run rule_only/hybrid/llm_only on the test split) and T39 (monitoring overhead)

**Status: complete. rule_only, hybrid and llm_only all evaluated on the full 136-episode test split**
(a third API key finished llm_only's remaining checkpoints after the first two keys' daily quota ran
out partway through - 534/551 resolved on the first attempt, the other 17 resolved on their one allowed
retry, both covered by the same run since "every checkpoint attempted" was reached before any key ran
out again).

Collection: `scripts/collect_l2_verdicts.py --mode {hybrid,llm_only} --split test` · evaluation:
`scripts/evaluate_test_split.py --mode {rule_only,hybrid,llm_only}` · overhead/cost:
`scripts/report_overhead.py` · tests: `tests/test_evaluate_test_split.py`,
`tests/test_report_overhead.py`, `tests/test_collect_l2_verdicts.py`.

## 1. The test split is used here on purpose, for the first time

Every threshold that feeds hybrid or llm_only is already fixed before this: Layer 1's flag_threshold
(Aqsa), hybrid's alarm_threshold=0.920 (T35, Youden's J), llm_only's threshold=0.5 (T35, fixed in advance
- see `docs/t35_llm_only_calibration.md`). `collect_l2_verdicts.py --split test` is the one path that
reads `test_ids.txt` instead of `calibration_ids.txt`, writes to separate files under
`results/test_eval/` (never the calibration verdict logs), and skips the leakage check that protects
calibration (there is nothing left to leak against - this is the sanctioned use).

## 2. Two ground truths, since test-split annotation coverage is partial

80 of the 136 full-corpus test episodes have a real human annotation (`data/annotations/*/full/`; grew
from 26 to 80 once Aqsa's and Manahil's T31 full-corpus annotations, already on `main`, were pulled into
this branch - see section 7. The pilot corpus under `aqsa/pilot`/`kashmala/pilot`/`manahil/pilot` reuses
the same `ep_NNNN` numbering for different trajectories, so it is excluded - see
`evaluate_test_split.load_full_corpus_ground_truth`). So each mode is scored two ways:
- **outcome-based** (all 136, or however many are resolved): each episode's own `outcome` field
  (success/failure) - detection only (recall, false-alarm rate), the same proxy used throughout T35's
  calibration. No failure point to localize against.
- **annotation-based** (only the annotated subset): the proper T17 ground truth
  (`tripwire.eval.metrics`), with a first defensible failure point (FDFP) - detection AND localization
  (how many steps early/late the first alarm lands).

## 3. Results (2026-12-06, 80-episode annotated ground truth)

| mode | episodes evaluated | outcome recall | outcome false-alarm | annotated (n) | annotated recall | annotated false-alarm | mean abs step shift |
|---|---|---|---|---|---|---|---|
| rule_only | 136/136 | 0.922 | 0.242 | 80 | 0.917 | 0.200 | 6.23 |
| hybrid | 136/136 | 0.913 | 0.212 | 80 | 0.917 | 0.200 | 7.15 |
| llm_only | 136/136 | 0.951 | 0.242 | 80 | 0.967 | 0.150 | 6.04 |

(Earlier in the day, with only 26 annotated episodes: rule_only/hybrid both showed 0.850/0.333 and
llm_only 0.950/0.167 - the ranking between modes held, but the absolute numbers and especially the mean
step shift moved once the sample grew to 80, which is the point of needing the full annotation set.)

llm_only looks the strongest here (highest recall both ways, and the lowest false-alarm rate on the
annotated subset), but its threshold (unlike hybrid's and Layer 1's) was fixed in advance, never
calibrated on data - see section 5 of `docs/t35_llm_only_calibration.md`. Read this as "0.5 happened to
land in a good spot on this split," not as a validated choice; a real calibration run (once quota allows
finishing the calibration-split collection) could move it either way.

rule_only vs hybrid: hybrid trades a little recall for a meaningfully lower false-alarm rate, consistent
with its threshold being calibrated specifically against that trade-off (T35); rule_only's flag_threshold
was calibrated under Aqsa's own, different criterion.

Full numbers (confusion counts, per-episode detail, localization tolerance table): `results/test_eval/
t38_<mode>_test_eval.json`.

## 4. T39: monitoring overhead

`report_overhead.py` sums every real Layer 2 call made so far, across calibration and the test split:

| mode | total real calls | mean latency | estimated cost (paid-tier) |
|---|---|---|---|
| rule_only | 0 | - | $0 (no Layer 2 use) |
| hybrid | 864 (417 calibration + 447 test) | ~3.2s | $0.5407 |
| llm_only | 1736 (1117 calibration + 619 test) | varies (33s mean on calibration - mostly 429 waits before the rate-limit fix; ~3.9s on the fixed test-split run) | $0.8394 |

Total across both modes: $1.3801 projected if every call made so far (free tier, $0 actually billed)
had instead run on the paid tier.

Everything above ran on the Gemini free tier - **$0 was actually billed**; the dollar figures project what
the same calls would cost at Google's standard paid-tier rate for gemini-3.5-flash-lite ($0.30/1M input,
$2.50/1M output tokens, `ai.google.dev/gemini-api/docs/pricing`, checked 2026-12-06). Token counts are an
estimate (~4 chars/token), not an exact count - the API's own usage metadata was never captured in the
verdict log; input is reconstructed from the real prompt actually sent, output from the real stored reply
text. See the module docstring in `report_overhead.py` for the exact method and its known small
undercount (hybrid's Layer 1 evidence hint is not reconstructed).

llm_only's calibration-split mean latency (~33s) looks alarming but is an artifact of the *first*,
broken collection attempt (documented in `docs/t35_llm_only_calibration.md` section 3) - most of those
"calls" are 429 records whose `latency_s` includes time the client spent before the error surfaced, not
real model inference time. The test-split numbers (collected after the rate-limit fix below) are the
representative figure.

## 5. A real bug found and fixed during this: per-minute rate limit misclassified as daily quota

llm_only's test-split collection kept stopping after only ~15-17 calls even on a freshly-sourced key from
a different Google account - inconsistent with a *daily* quota (500/day/key). Reproduced directly against
the API: Google's free tier also enforces a **separate per-minute cap** (15 requests/minute/model),
whose error carries a short `retryDelay` (~30s), not the ~6 hour one a real daily-quota error gives.
`collect_l2_verdicts.py`'s `_is_quota_exhausted` could not tell the two apart and raised `QuotaExhausted`
(a clean, permanent stop) on either.

Fixed: `_is_daily_quota_exhausted` now parses the error's own `retryDelay`; a short one (<=
`RATE_LIMIT_MAX_WAIT_S` = 90s) is waited out and the same checkpoint is retried in place (up to
`MAX_RATE_LIMIT_RETRIES` = 4 times, consuming none of the per-checkpoint attempt budget) instead of
stopping the run. Only a 429 with no `retryDelay`, or one longer than 90s, is still treated as the
unrecoverable daily quota. This took llm_only's test-split run from stalling at 11/551 to clearing
492/551 before genuinely exhausting two keys' daily quota. Tests: `tests/test_collect_l2_verdicts.py`.

## 6. Closed: a third key finished the remaining checkpoints

`GEMINI_API_KEY_3` (a different Google account) picked up where the other two keys' daily quota left
off and finished the run: 534/551 resolved on the first pass, the other 17 on their one allowed retry -
every checkpoint ended up attempted in this single run, so there was nothing left to resume. T39's
numbers (section 4) are final; T38's annotation-based numbers were later refreshed in section 7 below.

## 7. Annotation coverage grew from 26 to 80 episodes

This branch (`w3/t40-demo`) forked from `main` before T31's full-corpus annotation effort merged there
(Aqsa's and Manahil's, PR #79). `data/annotations/` was synced from `origin/main` (pure addition, no
episode_id collided with what was already here) once that merge landed, bringing annotated test-split
coverage from 26 to 80 of 136 episodes - section 3's table is the result of re-running
`evaluate_test_split.py` against the full 80. Only `data/annotations/` was pulled from `main`; this
branch's other divergence from `main` (Layer 1 threshold/calibration updates, T36 taxonomy work, etc.)
was deliberately left alone - it did not bear on T38/T39.
