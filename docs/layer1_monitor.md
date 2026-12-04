# Layer 1 Rule Monitor (T10, T19, T20)

**Status:** Provisional and uncalibrated. Detection only. Not reviewed by the team or supervisor.

**Code:**
- `src/tripwire/monitors/rules.py` (T10)
- `src/tripwire/monitors/failure_rules.py` (T19)
- `src/tripwire/monitors/stagnation.py` (T20)
- `src/tripwire/monitors/layer1.py` (Layer 1 integration)

**Config:** `configs/rules.yaml`  
**Tests:** `tests/test_rules.py`, `tests/test_failure_rules.py`, `tests/test_stagnation.py`, `tests/test_layer1.py`

## What it does

For every valid agent step in the provided trajectory prefix (steps 1..k, from `load_prefix`), Layer 1 combines three monitors and reports which rules fire, a risk score, and a flag.

It evaluates only the records in the supplied prefix. It does not use future steps or the final episode outcome when calculating risk scores.

The monitor does not read `thought` or `retry_count`.

Think turns are ignored. Parse failures are not treated as valid agent actions by T10 and T19. They are still passed to the T15 signal extractor for T20, where they do not count as agent steps or reset the stagnation counter.

Layer 1 is detection-only. It does not correct, steer, or otherwise control the agent.

## Rules

| Rule | Taxonomy | Signal | Fires at a step when |
|---|---|---|---|
| `repeated_action` | TX-01 | SIG-01 | The step is the 3rd or later identical action in a row, regardless of the environment reply. |
| `repeated_unsuccessful_action` | TX-03 | SIG-05 | The step is the 3rd or later attempt of the same action that received a no-effect reply. Attempts need not be consecutive. |
| `invalid_action_burst` | TX-04 | SIG-04 | The current step is rejected and at least 3 of the last 5 environment actions were rejected. |
| `stagnation` | TX-06 | SIG-07 | The extracted stagnation length reaches the configured threshold (default 10). |

### T10: Repeated action

Detects consecutive repetitions of the same normalized action. It does not consider whether the action succeeded or failed.

The default threshold is 3. Alerts continue at every subsequent step while the repeated-action run continues.

### T19: Unsuccessful and rejected actions

A step is examined only when it is a normal agent step with a valid step number, a non-blank action, `parse_ok = true`, and a string observation.

Each examined step receives one status:

- **Effective:** The observation is not a configured no-effect reply.
- **No effect:** The observation is a no-effect reply, but there is not enough evidence to call the action invalid.
- **Rejected:** The observation is a no-effect reply, the action was not in the offered `admissible_actions`, and `mapping` is `none` or absent.

The default no-effect observation list contains `Nothing happens.`

A bare `Nothing happens.` does not prove that an action was invalid. If the action was admissible, or the admissible-action list was missing or empty, it is not counted as rejected.

Actions rewritten by the logger through fuzzy or alias mapping are not counted as rejected.

**T19-A: `repeated_unsuccessful_action`**

Counts no-effect and rejected attempts for each normalized action across the prefix. It fires at every attempt from the configured threshold onward (default 3).

It does not check whether the environment situation changed between attempts. Therefore, it is a candidate indicator, not proof of failure.

**T19-B: `invalid_action_burst`**

Uses a sliding window of the last 5 examined environment actions. It fires at a rejected action when at least 3 actions in that window were rejected.

### T20: Stagnation

T20 uses the SIG-07 feature produced by the T15 `SignalExtractor`.

The feature measures consecutive agent steps since the observation was last new. It uses observation novelty as a proxy for lack of progress; it does not prove that the task itself has made no progress.

The default threshold is 10. An alert is produced at every usable agent step where `stagnation_length` is greater than or equal to the threshold.

Think turns and parse failures do not count as agent steps and do not reset the stagnation counter.

T20 is available only when the T15 extractor or supplied signal rows are usable. If the extractor cannot be imported, rejects the prefix, or produces no usable stagnation values, Layer 1 reports T20 as unavailable in `rule_status`. T10 and T19 remain active, and unavailable T20 signals do not contribute to the risk score.

## Risk score

Layer 1 combines firing rules into groups to avoid counting closely related rules twice.

| Group | Rules | Default weight |
|---|---|---:|
| `same_action_repetition` | `repeated_action`, `repeated_unsuccessful_action` | 0.6 |
| `rejected_actions` | `invalid_action_burst` | 0.3 |
| `no_progress` | `stagnation` | 0.3 |

Within the same group, only the largest weight among the firing rules is used.

The independent group scores are combined using noisy-OR:

`risk = 1 - product(1 - group_score)`

The default flag threshold is 0.35. A step is flagged when its risk score is greater than or equal to this threshold.

Examples:

- T10 alone: 0.4
- T19 repeated unsuccessful action alone: 0.6
- T19 invalid-action burst alone: 0.3
- T20 stagnation alone: 0.3
- T10 repetition + T20 stagnation: 0.58
- Same-action repetition group + rejected-actions group: 0.72
- All three groups firing: 0.804

This score is a manually designed heuristic, not a probability of failure. The weights and threshold are provisional and have not been calibrated.

## Configuration

The provisional defaults are stored in `configs/rules.yaml`.

- T10 repeated-action threshold: 3
- T19 repeated-unsuccessful-action threshold: 3
- T19 invalid-action-burst threshold: 3 within a window of 5
- T20 stagnation threshold: 10
- Layer 1 flag threshold: 0.35
- Layer 1 weights: 0.4, 0.6, 0.3, and 0.3 respectively for the four rules

All thresholds and weights are provisional. They were chosen by reasoning and are not calibrated detection parameters.

## Descriptive profile of the 40 pilot episodes

An earlier run using the T10 and T19 rules only was performed to observe how the rules behaved on the pilot corpus.

In that run, 30 of 31 failure episodes and 2 of 9 success episodes had at least one flagged step. The first flag came at a median of step 22 for failure episodes and 21.5 for success episodes. A total of 346 of 1,718 steps were flagged.

These are descriptive results from the earlier T10/T19-only configuration. They are not validation results or detection-performance claims, and they should not be presented as results of the integrated T10/T19/T20 monitor.

## Limitations and remaining work

- **Calibration:** Thresholds and weights have not been calibrated. This remains future work (T27 and later).
- **T15 dependency:** T20 depends on the availability and correctness of the T15 SIG-07 extractor. If it is unavailable, Layer 1 reports that status and continues with T10 and T19.
- **Observation novelty:** SIG-07 uses repeated observations as a proxy for stagnation. Repeated observations do not necessarily mean that the agent has made no actual task progress.
- **No-effect observations:** The default no-effect message list has been checked only against the available pilot and Corpus_Full observations. Other environments may use different messages.
- **Overlapping evidence:** The rules can identify related patterns. Group-based scoring reduces double-counting, but it does not eliminate all overlap.
- **Evaluation:** The pilot corpus is small. Further testing on a larger and more varied dataset is needed before making performance claims.
- **Review:** The implementation and provisional settings have not yet been reviewed by the team or supervisor.
