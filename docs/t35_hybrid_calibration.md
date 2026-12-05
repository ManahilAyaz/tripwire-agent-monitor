# T35 (continued) – Clopper–Pearson calibration of the hybrid alarm threshold (calibration split)

**Status: calibration evidence complete; threshold NOT selected.** Same open decision as the Layer 1
work: the repo specifies no target false-alarm rate, recall target or confidence-bound rule, so
choosing a threshold needs a criterion the team/supervisor must agree (section 6).

Collection `scripts/collect_l2_verdicts.py` · calibration code `src/tripwire/eval/hybrid_calibration.py`
script `scripts/calibrate_hybrid.py` · tests `tests/test_hybrid_calibration.py`
Outputs `results/calibration/l2_verdicts_hybrid.jsonl` (real Gemini verdict log),
`results/calibration/t35_hybrid_calibration.json`, `results/calibration/t35_hybrid_thresholds.csv`

Run:
```
python scripts/collect_l2_verdicts.py     # once: real Gemini calls over the calibration split
python scripts/calibrate_hybrid.py
```

## 1. Scope and why this needed real Gemini calls

Layer 1's own flag threshold (`configs/rules.yaml`) needs no Layer 2 data - it is deterministic from
the step log alone. The **hybrid** alarm threshold (`configs/llm_monitor.yaml`'s `fusion.alarm_threshold`)
is different: it thresholds the *fused* risk, and `fuse_hybrid()` (`src/tripwire/monitors/fusion.py`)
cannot produce a fused score without a real Layer 2 verdict wherever hybrid's `on_flag` trigger would
have called it. That real verdict log did not exist before this work - `scripts/collect_l2_verdicts.py`
replays every calibration-split episode's already-recorded trajectory through
`TripwireMonitor(mode="hybrid")` with a real Gemini-backed `LLMMonitor` and logs every verdict it makes.

This reused T40's live-demo Gemini path unchanged (`configs/llm_monitor.yaml`, `make_gemini_llm`), and
in the process found the model configured there had stopped working again: `gemini-flash-latest` (the
alias T40 had switched to) now 404s, and `gemini-2.5-flash` 404s outright with *"this model is no longer
available to new users... use gemini-3.5-flash-lite"*. Confirmed `gemini-3.5-flash-lite` works for
`generate_content` with the same key, and pinned it (not an alias) in `configs/llm_monitor.yaml`, with a
comment, since T35/T38 need the model that produced a verdict log to stay fixed rather than drift under it.

No live ALFWorld/Ollama was needed for collection: the calibration split's 136 episodes already have
saved trajectories in `data/raw/full/`, and `TripwireMonitor.replay()` takes saved step lines exactly as
a live run would feed them one at a time (fusion.py: *"Layer 1 is prefix-causal... one pass equals what
a live monitor would see"*).

**Calibration itself also makes no new Gemini calls.** `hybrid_calibration.score_episode()` replays each
episode a second time, but feeds a `_ReplayLLM` the exact raw replies already collected, in call order,
through the real (unmodified) `LLMMonitor`/`TripwireMonitor`/`fuse_hybrid` code. Because Layer 1 is
deterministic, the real `on_flag` trigger fires at exactly the same steps as during collection, so the
replay reproduces the live run's fused risk exactly - confirmed by
`test_score_episode_matches_a_live_run_with_the_same_replies`, which checks the replayed max risk against
a live scripted run bit for bit. This means the threshold sweep below is read off the *actual* fusion
math that will run live, not a re-implementation of it, and a future recollection (e.g. after a prompt or
model change) only needs the collection step rerun, not this module changed.

## 2. Method

- **Data:** the same 136 calibration-split episodes as the Layer 1 work (103 failure, 33 success).
  `assert_calibration_only` refuses any id also in `test_ids.txt`.
- **Labels:** same definition as `eval/metrics.py` and the Layer 1 work - `outcome` in each episode's
  summary (`failure`/`max_steps` = positive, `success` = negative).
- **Real Layer 2 calls:** 417 total across 101 of the 136 episodes (the other 35 never had Layer 1 flag a
  step, so hybrid's `on_flag` trigger never fired for them - identical to why rule_only never flags them
  either). 408 valid verdicts, 6 API failures after retries, 3 unparseable replies (`valid=False`, never
  an alarm, per `llm_monitor.py`'s fail-safe rule) - all handled the same way a live run would.
- **Score:** episode risk = max fused risk (`TripwireMonitor.add_step().risk`) over its agent steps,
  replayed as described in section 1. `l2_weight=1.0`, `on_track_discount=0.5`, `verdict_ttl_steps=5` held
  at the configured values throughout - not tuned here, same stance as Layer 1's rule weights.
- **Threshold semantics:** alarm iff episode risk `>= threshold`. Candidates are every distinct fused
  risk actually achieved on this split (plus 1.0, "never alarms") - not a combinatorial enumeration like
  Layer 1's: fused risk mixes Layer 1's 9 discrete levels with a verdict's confidence and, for some
  episodes, multiple TTL-windowed calls, so the achievable set is not practical to derive analytically.
  Any threshold strictly between two adjacent achieved values behaves like the higher one.
- **Intervals:** exact two-sided 95% Clopper–Pearson, reusing `tripwire.eval.metrics.clopper_pearson`
  unchanged (the same function the Layer 1 work validated against scipy and closed forms).

## 3. Results (calibration split, 103 failures / 33 successes)

| threshold (alarm if fused risk ≥) | TP | FN | FP | TN | recall [95% CP] | false-alarm rate [95% CP] |
|---|---|---|---|---|---|---|
| 0.300 | 99 | 4 | 10 | 23 | 0.961 [0.904, 0.989] | 0.303 [0.156, 0.487] |
| **0.920 (= current 0.5)** | 93 | 10 | 8 | 25 | 0.903 [0.829, 0.952] | 0.242 [0.111, 0.423] |
| 0.944 | 91 | 12 | 8 | 25 | 0.883 [0.805, 0.938] | 0.242 [0.111, 0.423] |
| 1.000 (hardest to reach) | 87 | 16 | 7 | 26 | 0.845 [0.760, 0.909] | 0.212 [0.090, 0.389] |

Observations (descriptive, not a recommendation):
- The configured `alarm_threshold = 0.5` behaves as the 0.920 level: every episode whose fused risk ever
  reaches 0.5 on this split in fact reaches at least 0.920, because a `going_wrong` verdict at confidence
  5 (the modal confidence Gemini returned) drives `fuse_hybrid`'s noisy-OR to saturate close to 1.0
  regardless of Layer 1's own risk - so in practice the hybrid threshold has almost no effect between 0
  and ~0.9 on this data; it only matters for distinguishing 0.92 / 0.944 / 1.0.
- At that level, hybrid's counts (93/10/8/25) are *identical* to Layer 1 alone's at its own configured
  threshold (see the Layer 1 calibration doc's 0.4 row). Layer 2 did not change which episodes get
  flagged on this split: every episode Layer 1 already flagged strongly enough also got a confirming
  `going_wrong` verdict, and episodes Layer 1 missed were missed before Layer 2 was ever asked. Layer 2's
  only visible effect here is *how high* the risk number goes for an already-flagged episode, not whether
  it crosses this alarm_threshold. Whether Layer 2 earns its cost (6 API failures, 417 calls, real latency
  - see T39) given this, or whether it would matter more at a different `alarm_threshold`,
  `l2_weight`, or on a different split, is open.
- Pushing to the achievable top (1.0, i.e. requiring every call on the path to agree at top confidence)
  removes 2 false alarms relative to 0.92 but costs 6 more missed failures - the same shape of trade-off
  the Layer 1 work found, for the same underlying reason (33 successes, 103 failures).
- **Sample-size limit:** identical to the Layer 1 work - with 33 successes the false-alarm upper bound
  can never be below 0.106, and with 103 failures the recall lower bound can never exceed 0.965, at any
  threshold, on this split.

## 4. Verification performed

- 13 new tests, all pass: replay reproduces a live scripted run bit-for-bit (risk and call count);
  mixed verdicts score lower than all-going-wrong; call-count mismatch between a replay and a stale log
  raises; zero-step / unknown-outcome episodes handled; threshold-candidate dedup and monotonic recall;
  Clopper-Pearson interval sanity; split-leak and duplicate-id rejection; verdict-log grouping.
- Full suite: 733 passed (plus `tests/test_annotations.py`'s one pre-existing, environment-dependent
  failure - a local annotation-file-count check unrelated to anything here, fails identically without
  any of this work's files).
- Real collection count matches the plan exactly: 417 calls, the number given in the original
  "T35: Remaining Work" note.

## 5. Caveats

- `l2_weight`, `on_track_discount` and `verdict_ttl_steps` are **not** tuned here - this covers the
  hybrid alarm *threshold* only, same split of scope as Layer 1's flag-threshold-only coverage.
- `llm_only_threshold` (the `llm_only` ablation mode) is a **separate** piece of work: `llm_only`'s
  trigger is `periodic`, not `on_flag` (fusion.py), so it calls Layer 2 at different steps on a different
  schedule - this verdict log does not cover it, and it needs its own collection run against its own log
  before it can be calibrated the same way.
- Same corpus limitation as the Layer 1 work: one agent/model (llama3.1:8b) on ALFWorld, 136 calibration
  episodes; intervals are statistical uncertainty on this split only, not generalisation.
- Episode-level detection only, same as Layer 1's calibration - how early the first alarm lands relative
  to the annotated failure point (FDFP) is T17/T38's job on annotated episodes, not this calibration.

## 6. Decision needed before a threshold can be selected

Same three open questions as the Layer 1 work (not re-litigated here, same answer should probably cover
both):
1. Objective: a maximum false-alarm rate, a minimum recall, or a trade-off score?
2. Point estimate or Clopper–Pearson bound (and which side) must meet it?
3. Tie-break among thresholds with identical results (0.92/0.944 are close but distinct here, unlike
   Layer 1's exact ties).

Once agreed, apply it to `fusion.alarm_threshold` in `configs/llm_monitor.yaml`, and only then evaluate
once on the test split (T38). `llm_only_threshold` still needs its own collection + calibration first.

## 7. Relation to the Layer 1 calibration work

That work (docs/t35_layer1_calibration.md) correctly scopes itself to T21+T28 only and explicitly leaves
Layer 2/hybrid calibration as "T16/T29/T30/T38 territory, not done here" - this document is that
remaining territory, picked up separately since no task in the plan explicitly owned it. The two pieces
together are what "T35 complete" needs to mean before T38 runs rule_only, llm_only and hybrid on the test
split: `llm_only_threshold` calibration is still outstanding (section 5).
