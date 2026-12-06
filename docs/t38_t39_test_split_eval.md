# T38 (run rule_only/hybrid/llm_only on the test split) and T39 (monitoring overhead)

**Status: rule_only and hybrid complete (136/136 test episodes). llm_only at 492/551 checkpoints
(89%, 117/136 episodes fully resolved) - both Gemini free-tier keys ran out of their daily quota for
2026-12-06 finishing it; resume with `python scripts/collect_l2_verdicts.py --mode llm_only --split
test` once a key has quota again (checkpoint-resumable, skips everything already resolved).**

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

Only 26 of the 136 full-corpus test episodes have a real human annotation (`data/annotations/*/full/`;
the pilot corpus under `aqsa/pilot` and `kashmala/pilot` reuses the same `ep_NNNN` numbering for
different trajectories, so it is excluded - see `evaluate_test_split.load_full_corpus_ground_truth`).
So each mode is scored two ways:
- **outcome-based** (all 136, or however many are resolved): each episode's own `outcome` field
  (success/failure) - detection only (recall, false-alarm rate), the same proxy used throughout T35's
  calibration. No failure point to localize against.
- **annotation-based** (only the annotated subset): the proper T17 ground truth
  (`tripwire.eval.metrics`), with a first defensible failure point (FDFP) - detection AND localization
  (how many steps early/late the first alarm lands).

## 3. Results so far (2026-12-06)

| mode | episodes evaluated | outcome recall | outcome false-alarm | annotated (n) | annotated recall | annotated false-alarm | mean abs step shift |
|---|---|---|---|---|---|---|---|
| rule_only | 136/136 | 0.922 | 0.242 | 26 | 0.850 | 0.333 | 4.25 |
| hybrid | 136/136 | 0.913 | 0.212 | 26 | 0.850 | 0.333 | 5.25 |
| llm_only | 117/136 (19 pending collection) | 0.931 | 0.167 | 23 (3 pending) | 0.941 | 0.167 | 5.64 |

Read llm_only's row with the pending-collection caveat: it is the most favorable-looking so far, but on
19 fewer episodes than the other two, and its threshold (unlike hybrid's and Layer 1's) was never
calibrated on data - see section 5 of `docs/t35_llm_only_calibration.md`.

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
| llm_only | 1609 (1117 calibration + 492 test) | varies (29s mean on calibration - mostly 429 waits before the rate-limit fix; 3.8s on the fixed test-split run) | $0.7662 |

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

## 6. Open: finishing llm_only's last 130 test-split checkpoints

Both keys used today (`GEMINI_API_KEY`, `GEMINI_API_KEY_2`) are at their daily cap. Resume with
`python scripts/collect_l2_verdicts.py --mode llm_only --split test` (optionally `--api-key-env
GEMINI_API_KEY_3` with a fresh key/day) once one has quota - it will skip the 492 already resolved.
Once it reaches 551/551, re-run `evaluate_test_split.py --mode llm_only` and `report_overhead.py` and
update section 3/4's table above.
