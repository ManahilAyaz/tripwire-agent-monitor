# T35 – Clopper–Pearson calibration of the Layer 1 threshold (calibration split)

**Status: calibration evidence complete; threshold NOT selected.** The repo specifies no target false-alarm rate, recall target or confidence-bound rule, so choosing a threshold needs a criterion the team/supervisor must agree (section 6).

Code `src/tripwire/eval/layer1_calibration.py` · script `scripts/calibrate_layer1.py` · tests `tests/test_layer1_calibration.py`
Outputs `results/calibration/t35_layer1_calibration.json`, `results/calibration/t35_layer1_thresholds.csv`

Run: `PYTHONPATH=src python scripts/calibrate_layer1.py` (add `--check-only` for just the split checks).

## 1. Scope and dependencies

T35 depends only on **T21** (Layer 1 risk score and per-step flag) and **T28** (corpus and calibration/test split). It needs **no Gemini calls, no Layer 2 verdict log and no fusion code**: Layer 1 is deterministic and computed from the step log. Nothing here imports `llm_monitor`, `fusion` or `trigger`. Layer 2 / hybrid calibration is T16/T29/T30 territory and is not done here.

## 2. Method

- **Data:** the 136 episodes in `data/splits/calibration_ids.txt` only. The script refuses any id that is also in `test_ids.txt`, and a test confirms no test episode file is opened.
- **Labels:** `outcome` in each file's `episode_summary` (`failure`/`max_steps` = positive, `success` = negative; all 136 are 103 failure + 33 success; no other outcomes). This is the same detection definition as `eval/metrics.py`. Annotation (FDFP) labels cover only some episodes, so localisation is not calibrated here.
- **Scores:** `tripwire.monitors.layer1.evaluate` with `configs/rules.yaml` run once per episode; episode risk = max per-step `risk_score`. Layer 1 is prefix-causal (a test re-scores every prefix of 6 episodes and finds identical scores; the earlier session checked all 136), so one pass equals what a live monitor would see.
- **Threshold semantics:** the flag is `risk >= threshold`; an episode is alarmed at `t` iff its episode risk `>= t`. At the configured `flag_threshold = 0.35` this reproduces Layer 1's own episode flags (asserted by the script and a test).
- **Candidate thresholds:** the risk score takes only 9 values (one per set of fired rules): 0, 0.3, 0.4, 0.51, 0.58, 0.6, 0.706, 0.72, 0.804. Any threshold in (previous level, level] behaves exactly like that level, so these are the *only* distinct choices. The configured 0.35 is in (0.3, 0.4] and behaves as the 0.4 level. Threshold 1.0 (above every level) is shown as the "never alarms" end; 0 is excluded (it would flag every step, and `Layer1Config` forbids it).
- **Intervals:** exact two-sided 95% Clopper–Pearson, reusing the existing `tripwire.eval.metrics.clopper_pearson` unchanged (checked against `scipy.stats.binomtest(...).proportion_ci(method="exact")`, the two defining tail equations, and closed forms for k=0 and k=n).

## 3. Results (calibration split, 103 failures / 33 successes)

Recall = failures alarmed / 103. False-alarm rate = successes alarmed / 33.

| threshold (alarm if risk ≥) | TP | FN | FP | TN | recall [95% CP] | false-alarm rate [95% CP] |
|---|---|---|---|---|---|---|
| 0.300 | 99 | 4 | 10 | 23 | 0.961 [0.904, 0.989] | 0.303 [0.156, 0.487] |
| **0.400 (= current 0.35)** | 93 | 10 | 8 | 25 | 0.903 [0.829, 0.952] | 0.242 [0.111, 0.423] |
| 0.510 | 92 | 11 | 8 | 25 | 0.893 [0.817, 0.945] | 0.242 [0.111, 0.423] |
| 0.580 | 92 | 11 | 8 | 25 | 0.893 [0.817, 0.945] | 0.242 [0.111, 0.423] |
| 0.600 | 92 | 11 | 8 | 25 | 0.893 [0.817, 0.945] | 0.242 [0.111, 0.423] |
| 0.706 | 87 | 16 | 7 | 26 | 0.845 [0.760, 0.909] | 0.212 [0.090, 0.389] |
| 0.720 | 87 | 16 | 7 | 26 | 0.845 [0.760, 0.909] | 0.212 [0.090, 0.389] |
| 0.804 | 55 | 48 | 2 | 31 | 0.534 [0.433, 0.633] | 0.061 [0.007, 0.202] |
| 1.000 (never alarms) | 0 | 103 | 0 | 33 | 0.000 [0.000, 0.035] | 0.000 [0.000, 0.106] |

Observations (descriptive, not a recommendation):
- Recall and false-alarm rate both fall monotonically as the threshold rises; there is no threshold that keeps recall high and false alarms low. Going from 0.4 to 0.72 removes one false alarm and costs 6 failures; getting to 2 false alarms (0.804) costs 38 more failures.
- At the current setting the 8 false-alarm successes are ep_0022, ep_0112, ep_0139, ep_0143, ep_0181, ep_0190, ep_0247, ep_0260 (max risks 0.804, 0.72, 0.804, 0.72, 0.72, 0.72, 0.72, 0.6). The 10 missed failures (ep_0082, 0114, 0120, 0158, 0166, 0215, 0240, 0242, 0248, 0282) peak at 0.3 (six) or 0 (four).
- First flag step among flagged failures: median 24 (range 6–50).
- **Sample-size limit:** with only 33 successes the false-alarm upper bound can never be below 0.106 (even with 0 false alarms), and with 103 failures the recall lower bound can never exceed 0.965. A strict bound-based target (e.g. "upper bound ≤ 5%") is unreachable on this split regardless of threshold.

## 4. Verification performed

- 31 new T35 tests, all pass: CP vs scipy and tail equations; `≥` boundary (risk equal to threshold alarms, just above does not); TP+FN / FP+TN totals; monotonicity; 9 achievable levels; equivalent-threshold interval; split overlap / missing / unassigned detection; refusal of test ids; no test file opened during a real run; one-pass = prefix-by-prefix scores; table at 0.35 equals Layer 1's own flags; frozen real result (93/10/8/25).
- Full suite: 740 passed, 7 skipped, 2 failed. The 2 failures (`tests/test_runner.py::test_make_groq_llm_*`) are because the `openai` package is not installed in this environment; they fail identically without any T35 files and touch nothing here.
- Real split check: 136 + 136 ids, 0 overlap, all 272 raw episodes assigned.

## 5. Caveats

- Rule thresholds (repeat counts, stagnation K=10) and rule weights are **not** tuned here; T35 as assigned covers the Layer 1 *flag threshold*. Changing weights changes the score levels in section 2.
- The corpus is a single agent/model (llama3.1:8b) on ALFWorld; intervals are statistical uncertainty on 136 episodes only, not generalisation.
- Episode-level detection only (any flagged step). How early the first flag is relative to the annotated failure point is a T17 evaluation on annotated episodes, not part of this calibration.

## 6. Decision needed before a threshold can be selected

Nothing in `README.md`, `IMPROVEMENTS.md` or `docs/` states these; they are not assumed:
1. Objective: a maximum false-alarm rate, a minimum recall, or a trade-off score?
2. Point estimate or Clopper–Pearson bound (and which side) must meet it? (Section 3 shows strict bounds are unreachable with 33 successes.)
3. Tie-break among thresholds with identical results (0.51/0.58/0.60 and 0.706/0.72 are identical on this data).

Once agreed, apply it to `t35_layer1_thresholds.csv`, set `layer1.flag_threshold` in `configs/rules.yaml`, and only then evaluate once on the test split (T17).

## 7. Relation to the previous session's work

The earlier T35 attempt built a Layer 2 (Gemini) / hybrid fusion calibration workflow and stopped "blocked on Gemini verdicts". That is the T16/T29/T30/T38 scope, not T35. Its Layer 1 figures (93/103, 8/33) are independently reproduced here. Its files are kept unchanged in the delivery under `separate_layer2_work_from_previous_session/` and are not part of T35.
