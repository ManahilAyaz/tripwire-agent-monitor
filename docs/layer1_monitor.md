# Layer 1 rule monitor (T19, T21)

Status: provisional and uncalibrated. Detection only. Not reviewed by the team or supervisor.

Code: `src/tripwire/monitors/rules.py` (T10), `failure_rules.py` (T19), `layer1.py` (T21).
Config: `configs/rules.yaml`. Tests: `tests/test_rules.py`, `tests/test_failure_rules.py`, `tests/test_layer1.py`.

## What it does

For every environment action in the provided trajectory prefix (steps 1..k, from `load_prefix`), the monitor reports which rules fire, a risk score, and a flag. It evaluates only the records in the supplied prefix and does not use future steps or the final episode outcome when calculating risk scores. It does not read `thought` or `retry_count`. Think turns (`is_think = true`) are ignored, while parse failures (`parse_ok = false`) are skipped because they are not valid agent actions.

## Rules

| Rule | Taxonomy | Signal | Fires at a step when |
|---|---|---|---|
| `repeated_action` | TX-01 | SIG-01 | the step is the 3rd or later identical action in a row (replies not looked at) |
| `repeated_unsuccessful_action` | TX-03 | SIG-05 | the step is the 3rd or later attempt of the same action that had no visible effect (attempts need not be neighbours) |
| `invalid_action_burst` | TX-04 | SIG-04 | the step is rejected and at least 3 of the last 5 environment actions were rejected |
| `stagnation` | TX-06 | SIG-07 | not available: T20 needs Manahil's T15 signal extractor |

A step is "no effect" when the reply is a no-effect message (default list: exactly `Nothing happens.`). It is "rejected" only when, in addition, the sent action is not in `admissible_actions` and `mapping` is `none`. A bare `Nothing happens.` is therefore not treated as proof of an invalid action. Steps the logger rewrote (`mapping` fuzzy or alias) are effective and are not counted.

All numbers above are provisional, chosen by reasoning, not calibrated.

## Score

Per step: risk = 1 - product(1 - weight) over firing groups, where `repeated_action` and `repeated_unsuccessful_action` form one group (the larger weight counts) and `invalid_action_burst` is the other. Default weights 0.4, 0.6, 0.3. Flag when risk >= 0.35. This is a hand-made heuristic, not a probability, and nothing supports stronger claims yet. The two groups still overlap a little (repeating an invalid action fires both).

## Descriptive profile of the 40 pilot episodes (not a validation)

Run once with the default settings, only to see how the rules behave. 30 of 31 failure episodes and 2 of 9 success episodes had at least one flagged step; the first flag came at a median of step 22 (failure) and 21.5 (success). 346 of 1,718 steps were flagged. The sample is small and the thresholds were not tuned on it. These numbers must not be quoted as detection performance.

## What is missing

- Stagnation (T20): depends on T15. It is reported as pending in `rule_status` and does not affect the score.
- The no-effect message list has been checked only on the pilot and Corpus_Full observations (in all of them `Nothing happens.` coincides with a not-admissible action). Other environments may differ.
- Calibration of thresholds and weights (T27 and later) has not been done.
