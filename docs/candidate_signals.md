# Candidate Observable Signals (T08)

## 1. Purpose and scope

This document defines observable signals that Tripwire can use to identify suspicious behaviour while an AI agent is still running.

The signals are based on information available in the trajectory prefix. They are intended to detect possible problems early, not to determine whether an entire episode has failed.

Implementation status is recorded separately for each signal:

- **T10:** SIG-01 repeated-action rule.
- **T15:** feature extraction for SIG-02 to SIG-07.
- **T19:** repeated unsuccessful actions and invalid-action bursts using failure evidence from the trajectory.
- **T20:** stagnation rule using T15's SIG-07 feature.
- **T21:** Layer 1 risk scoring and per-step flags. Its current scoring configuration covers the T10/T19 rules; T20 stagnation is not yet included in the aggregate score.

All thresholds are provisional and uncalibrated. They must be evaluated against pilot trajectories before being treated as reliable detection thresholds.

### Scope rules

- Monitors use only the available trajectory prefix: `task_input`, `initial_observation`, and steps 1..k obtained through the agreed prefix-loading interface.
- Monitors must never use `outcome` or steps after k to calculate a signal or make a detection decision.
- No signal in this document reads the `thought` field. Its use for monitoring remains subject to the team/supervisor decision.
- A signal indicates suspicious behaviour, not confirmed episode failure. See `docs/taxonomy.md`, section 2.1.
- FYP-I covers detection and evaluation only. It does not include correcting, steering, recovering, or replanning the agent.

## 2. Notation and conventions

- Steps are numbered t = 1, ..., N in execution order. Step numbers are 1-indexed.
- \(a_t\) is the action at step t.
- \(o_t\) is the observation returned after the action.
- `norm(x)` trims whitespace, collapses consecutive whitespace into one space, and converts text to lowercase. Action normalization is implemented by `normalize_action()` in `src/tripwire/monitors/rules.py`.
- An **agent step** is a step where `parse_ok = true` and `is_think` is not true.
- A think turn (`is_think = true`) is not an environment action.
- A parse failure (`parse_ok = false`) means the logger substituted an action such as `look`; the substituted action was not selected by the agent.
- Think turns and parse-failure steps are ignored by the current action-based rules and by T15's agent-step features. They do not count as agent actions and do not advance or reset the corresponding agent-step counters.
- When a rule groups consecutive agent actions, it may bridge missing step numbers only when the skipped steps are known ignored records, such as think turns or parse failures. An unexplained gap or unusable record must not automatically be treated as an ignored step.
- `retry_count` records API retries. It is not an additional agent action and is not used as evidence of behavioural repetition.
- W represents a window size measured in eligible agent steps unless a rule explicitly defines another unit.

**Important distinction:** `parse_ok = true` means the agent produced a parseable action. It does not prove that the environment accepted the action or that the action made progress.

## 3. Summary of candidate signals

| ID | Name | Taxonomy | Main feature/input | Current status |
|---|---|---|---|---|
| SIG-01 | Consecutive Action Run Length | TX-01 | Normalized actions | Implemented in T10; threshold 3, provisional |
| SIG-02 | Cyclic Action Pattern | TX-02 | T15/GRAPHECTORY `cycle_length` | Feature available; alert rule and threshold not configured |
| SIG-03 | Repeated Observation Run Length | TX-05 | T15 `obs_run_length` | Feature extracted; separate alert rule not implemented |
| SIG-04 | No-Effect / Invalid-Action Evidence | TX-03, TX-04 | Observation, action, `admissible_actions`, `mapping` | T19 invalid-action-burst rule implemented |
| SIG-05 | Repeated Unsuccessful Action Count | TX-03 | Repeated unsuccessful attempts of the same action | T19 rule implemented |
| SIG-06 | Action Diversity in a Window | TX-01, TX-02, TX-06 | T15 `action_diversity_window` | Feature extracted; separate alert rule not implemented |
| SIG-07 | Observation Novelty / Stagnation Length | TX-06 | T15 `stagnation_length` | T20 stagnation rule implemented; threshold 10, provisional |
| SIG-08 | Goal Relevance Check | TX-07 | Task input and recent actions/observations | Candidate for Layer 2 |
| SIG-09 | Tool-Call Failure Rate | TX-04 | Tool-call result/error fields | Unavailable in the current trajectory schema |
| SIG-10 | Ignored-Observation Check | TX-08 | Task input, observations, subsequent actions | Candidate for Layer 2 |
| SIG-11 | Step Budget Consumption | TX-06 (context) | Current step and step limit | Candidate; live step-limit availability is unresolved |

Manual annotation (T09) is not itself a signal. It provides reference labels against which the signals and monitor decisions can be evaluated.

### 3.1 Feature extraction and rule responsibilities

Feature extraction and alert decisions are separate responsibilities.

T15's `SignalExtractor` calculates per-step observable features. A rule monitor uses a feature or trajectory evidence to decide whether an alert threshold has been reached.

The fact that T15 calculates a feature does not automatically mean that every downstream rule consumes it.

| Signal | Feature/evidence source | Current rule behaviour |
|---|---|---|
| SIG-01 | T10 calculates repeated normalized actions from trajectory records | T10 raises an alert when the configured repeated-action threshold is reached |
| SIG-02 | T15/GRAPHECTORY `cycle_length` | No alert threshold or configured rule yet |
| SIG-03 | T15 `obs_run_length` | Extracted, but no separate alert rule is implemented |
| SIG-04 | T19 evaluates observation text together with action validity evidence | T19 raises an invalid-action-burst alert |
| SIG-05 | T19 evaluates unsuccessful attempts of the same normalized action | T19 raises an alert when the configured count is reached |
| SIG-06 | T15 `action_diversity_window` | Extracted, but no separate alert rule is implemented |
| SIG-07 | T15 `stagnation_length` | T20 consumes this feature and applies its configured threshold |
| SIG-08, SIG-10 | Semantic monitor | Proposed Layer 2 signals |
| SIG-09 | Required tool-call fields are absent | Cannot currently be calculated |
| SIG-11 | Step number and an externally available step limit | No live rule currently implemented |

T19 independently evaluates the trajectory evidence for SIG-04 and SIG-05. It must not be described as consuming T15's corresponding feature values unless that integration is explicitly implemented.

T20 is different: it directly consumes T15's `stagnation_length` feature. It does not recalculate observation novelty.

### 3.2 Not included: repeated thoughts

Repeated reasoning is not included as a signal here.

The `thought` field is not used by the current Tripwire monitor rules. In Manahil's GRAPHECTORY design, thoughts are stored on graph nodes, while LivePlan and LANGUTORY handle related reasoning/text analysis. A separate thought-repetition signal here could duplicate that work.

Until the team/supervisor decide otherwise, monitors and annotators must not use `thought` as evidence.

## 4. Signal definitions

### SIG-01: Consecutive Action Run Length

| Field | Content |
|---|---|
| What it measures | How many consecutive agent actions have the same normalized action text. |
| Required input | Ordered trajectory records containing `action`, `step`, `parse_ok`, and `is_think`. |
| Calculation | The run starts at 1 for the first eligible agent action. For the next eligible agent action, increment the run if its normalized action matches the previous eligible agent action; otherwise reset the run to 1. Think turns and parse failures are ignored and do not interrupt the run. The rule must not bridge an unexplained or unusable record. |
| Alert condition | Alert when the run reaches K occurrences, including the first occurrence. The current provisional value is K = 3. |
| Example | Step 1: `look`; step 2: think turn; step 3: `look`; step 4: parse failure; step 5: `look`. The three eligible agent actions are all `look`, so the run reaches 3 at step 5. |
| Suspicious pattern | The agent keeps issuing the same action without changing its approach. |
| Deterministic | Yes. |
| Limitations and false positives | Repeating an action can be harmless, such as checking an environment again. It does not detect multi-action cycles; SIG-02 is intended to cover that behaviour. Different arguments remain different actions. API retries do not create extra agent actions. |
| Implementation | `src/tripwire/monitors/rules.py` (T10). Configured in `configs/rules.yaml` under `repeated_action.threshold`. |
| Current threshold | 3, provisional and uncalibrated. |

### SIG-02: Cyclic Action Pattern

| Field | Content |
|---|---|
| What it measures | Whether an agent is repeating a multi-action pattern rather than simply repeating one action. |
| Required input | T15/GRAPHECTORY's per-step `cycle_length` feature. |
| Feature meaning | `cycle_length` represents the number of agent actions since the same action was last performed. `None` means the action has not appeared before; 1 means the same action was performed on the immediately preceding agent action; 2 represents a return after one different action, such as A, B, A. |
| Calculation | The feature is supplied by T15/GRAPHECTORY. The monitor should use the supplied value rather than implement a separate graph-wide cycle detector. A rule threshold and its interpretation still need to be agreed and configured. |
| Example | Actions A, B, A produce a `cycle_length` of 2 for the final A under the clarified feature definition. Whether that value alone should trigger an alert remains undecided. |
| Suspicious pattern | Repeatedly returning to an earlier action or state without useful progress. |
| Deterministic | The feature is deterministic according to its implementation; the alert decision still requires a selected threshold. |
| Limitations and false positives | Legitimate tasks can involve alternating actions. A repeated action does not necessarily mean the agent is stuck. The feature's exact interpretation must be preserved when designing the alert rule. |
| Implementation | Feature supplied through T15/GRAPHECTORY. A separate configured SIG-02 alert rule is not currently implemented. |

### SIG-03: Repeated Observation Run Length

| Field | Content |
|---|---|
| What it measures | How many consecutive eligible agent steps return the same normalized observation. |
| Required input | T15's per-step `obs_run_length` feature, calculated from observation text. |
| Calculation | T15 calculates the observation-run feature. A separate rule could alert when the run reaches a selected threshold, but that threshold and rule have not been implemented. |
| Example | Four consecutive eligible agent steps return the same observation. The observation run reaches 4. |
| Suspicious pattern | The agent continues acting while receiving the same environment response. |
| Deterministic | Yes, for exact normalized text comparisons. |
| Limitations and false positives | Repeated observations can be normal for actions such as `look` or `inventory`. Small text differences can hide repetition, while identical text does not always prove that the underlying environment state is unchanged. |
| Implementation | Feature extracted by T15. A separate SIG-03 alert rule is not currently implemented. |

### SIG-04: No-Effect / Invalid-Action Evidence

| Field | Content |
|---|---|
| What it measures | Whether an action received a known no-effect response and whether the available evidence supports classifying it as rejected or invalid. |
| Required input | `action`, `observation`, `parse_ok`, `admissible_actions`, and `mapping` from the trajectory records. |
| Calculation | T19 first matches the normalized observation against the configured no-effect message list. A matching message alone does not prove an invalid action. For the current rejected-action classification, `admissible_actions` must be a non-empty list of usable actions, the attempted action must be absent from that list, and `mapping` must be absent or `none`. If admissibility information is missing or empty, the no-effect observation is treated as unsuccessful evidence with unknown validity, not as confirmed rejection. |
| Current message evidence | `configs/rules.yaml` contains the provisional message `"nothing happens."`, compared after normalization. |
| Alert condition | T19's `invalid_action_burst` rule alerts when at least 3 rejected actions occur within the last 5 eligible environment actions. |
| Example | An agent sends an action that is not in the available `admissible_actions`, the mapping is `none`, and the environment responds with `"Nothing happens."`. This contributes to the rejected-action count. |
| Suspicious pattern | Several actions are rejected or produce no effect within a short window. |
| Deterministic | Rule-based, but dependent on the correctness of the no-effect message list and the available validity evidence. |
| Limitations and false positives | A no-effect response alone is not proof of an invalid action. A valid action can also have no visible effect. One rejected action is not enough to conclude that the agent is failing. |
| Implementation | T19 in `src/tripwire/monitors/failure_rules.py`, configured under `failure_evidence` and `invalid_action_burst` in `configs/rules.yaml`. |

**Relationship with T15:** T15 also extracts no-effect-related features, including `no_effect`, `no_effect_run`, and `no_effect_share_window`. T19's invalid-action classification is a separate calculation based on its own evidence requirements. These two paths should not be assumed to produce identical classifications.

### SIG-05: Repeated Unsuccessful Action Count

| Field | Content |
|---|---|
| What it measures | How often the same normalized action is attempted and receives unsuccessful/no-effect evidence. |
| Required input | `action`, `observation`, `parse_ok`, and the evidence required by T19. |
| Calculation | T19 groups unsuccessful attempts by normalized action. Attempts do not need to be adjacent. The count increases when the same action is attempted again with qualifying no-effect/rejected evidence. |
| Alert condition | T19 raises an alert when the count for the same normalized action reaches 3. |
| Example | The agent attempts `take mug 1 from countertop 1` at steps 12, 14, and 16. Each attempt receives qualifying no-effect evidence. The count reaches 3 at step 16. |
| Suspicious pattern | The agent repeatedly retries the same unsuccessful action without an effective change in approach. |
| Deterministic | Rule-based, subject to the no-effect evidence classification. |
| Limitations and false positives | A retry may be reasonable after the environment changes. The count alone does not prove that nothing changed between attempts. The rule reports repeated unsuccessful attempts; it does not establish the full semantic context of the retry. |
| Implementation | T19 in `src/tripwire/monitors/failure_rules.py`, configured under `repeated_unsuccessful_action.threshold` in `configs/rules.yaml`. |

**Relationship with T15:** T15 provides unsuccessful-action-related feature values, but the current T19 rule independently evaluates its own evidence and counts. Do not describe T19 as consuming T15's SIG-05 output unless that integration is added.

### SIG-06: Action Diversity in a Window

| Field | Content |
|---|---|
| What it measures | How varied the agent's recent actions are. |
| Required input | T15's `action_diversity_window` feature. |
| Calculation | The feature represents the diversity of normalized actions in the selected recent window. A simple interpretation is the number of unique normalized actions divided by the number of eligible actions in the window. |
| Example | For six actions A, A, B, A, A, B, there are two unique actions. The diversity is 2/6 = 0.33. |
| Suspicious pattern | Very low action diversity may support evidence of repetition or stagnation. |
| Deterministic | Yes. |
| Limitations and false positives | Some tasks naturally require repeating a small set of actions. Low diversity alone does not establish lack of progress and should be treated as supporting evidence. |
| Implementation | Feature extracted by T15. A separate SIG-06 alert rule is not currently implemented. |

### SIG-07: Observation Novelty / Stagnation Length

| Field | Content |
|---|---|
| What it measures | How many consecutive agent steps have passed since the agent last received an observation that was new within the available prefix. |
| Required input | T15's `stagnation_length` feature, calculated using observations and `initial_observation`. |
| Calculation | T15 normalizes observations and tracks which ones have already appeared. `initial_observation` counts as already seen. When an agent step returns a new observation, the counter becomes 0. When it returns an observation already seen, the counter increases by 1. The current repeated-observation step is included in the counter. |
| Alert condition | T20 alerts at an agent step when `stagnation_length` is greater than or equal to the configured threshold. The current threshold is 10. |
| Example | If an observation is new at step 3 and the next 10 eligible agent steps return observations already seen in the prefix, the counter reaches 10 on the tenth repeated-observation step. |
| Suspicious pattern | The agent continues taking actions without receiving new observation text. |
| Deterministic | The feature is deterministic, but it is only an observation-novelty proxy. It does not directly measure task progress. |
| Limitations and false positives | A task can make genuine progress without producing new observation text. Small text changes can make an old situation appear new. Repeated `"Nothing happens."` responses also increase this counter, so SIG-07 can overlap with T19 evidence. |
| Implementation | T15 extracts `stagnation_length`. T20 in `src/tripwire/monitors/stagnation.py` consumes that feature; it does not recalculate novelty. |
| Current threshold | 10, provisional and uncalibrated, configured under `stagnation.threshold` in `configs/rules.yaml`. |

#### T20 behaviour and limitations

- T20 reads the T15 fields `step`, `is_agent_step`, and `stagnation_length`.
- Think turns and parse failures are ignored because T15 marks them as non-agent rows. They do not advance or reset the counter.
- A non-agent row cannot independently raise an alert.
- Missing, invalid, or unusable SIG-07 values are reported as unavailable. They are never treated as zero.
- T20 evaluates the supplied prefix from left to right. Later steps and the final episode outcome are not used to decide earlier alerts.
- T20 is implemented as a standalone rule. Its existence does not mean that stagnation is already included in T21's aggregate risk score.

### SIG-08: Goal Relevance Check

| Field | Content |
|---|---|
| What it measures | Whether the agent's recent actions are relevant to the task instruction. |
| Required input | `task_input` and a recent window of actions and observations. |
| Calculation | A semantic monitor evaluates whether the recent behaviour is aligned, unclear, or off-task, with a short explanation. |
| Example | Task: put a mug in the coffee machine. Recent actions repeatedly involve unrelated knives and forks without a plausible sub-goal. |
| Suspicious pattern | The agent appears to be pursuing an unrelated objective. |
| Deterministic | No. |
| Limitations and false positives | Legitimate sub-goals may initially look unrelated. LLM judgements can vary and may be incorrect. This signal should be used selectively. |
| Layer | Layer 2 candidate. |

### SIG-09: Tool-Call Failure Rate

| Field | Content |
|---|---|
| What it measures | How often tool calls fail and whether the same failing call is repeated. |
| Required input | Tool name, arguments, result, or error status for each call. |
| Calculation | Failed calls divided by total calls in a recent window. Identical failing calls could also be counted. |
| Example | Three failed calls out of four total calls gives a failure rate of 0.75. |
| Suspicious pattern | Repeated tool failures or a high failure rate. |
| Deterministic | Yes, if the required fields are available. |
| Limitations and false positives | The current ALFWorld trajectory schema does not provide the required tool-call fields. ALFWorld actions are text commands. `parse_ok` is not a tool-error indicator. |
| Layer | Layer 1 candidate, currently unavailable. |

### SIG-10: Ignored-Observation Check

| Field | Content |
|---|---|
| What it measures | Whether the agent appears to ignore useful information provided by an observation. |
| Required input | `task_input`, an observation, and subsequent actions within the available prefix. |
| Calculation | A semantic monitor evaluates whether the observation contains information relevant to the task and whether the subsequent available actions make use of it. The result may be yes, no, or unclear. |
| Example | An observation identifies a mug on a countertop during a task that requires placing a mug in a coffee machine, but the following actions repeatedly search unrelated locations. |
| Suspicious pattern | The agent repeatedly fails to use information that appears relevant to its task. |
| Deterministic | No. |
| Limitations and false positives | The object may not be the correct target, and the agent may have a legitimate reason to delay acting on the information. The semantic monitor must not use future steps outside the supplied prefix. If enough subsequent steps are not yet available, the signal must return pending or not evaluated. |
| Layer | Layer 2 candidate. |

### SIG-11: Step Budget Consumption

| Field | Content |
|---|---|
| What it measures | How much of the allowed step budget has been used. |
| Required input | Current step number and the episode's step limit. |
| Calculation | \(B_t = t / max\_steps\). |
| Example | At step 30 with a limit of 50, budget consumption is 0.6. |
| Suspicious pattern | Not suspicious by itself. It can provide context when other signals are active. |
| Deterministic | Yes, if the step limit is available. |
| Limitations and false positives | Different tasks may need different numbers of steps. In the current schema, `max_steps` is available in the episode summary rather than as a live step-level field. Its availability to a monitor during an unfinished episode needs to be resolved. |
| Layer | Layer 1 context candidate, not currently implemented as an alert rule. |

## 5. Data requirements and schema availability

The monitor must distinguish between raw trajectory fields and features calculated by T15.

| Data or feature | Source | Used by | Current note |
|---|---|---|---|
| `step` | Trajectory step record | T10, T15, T19, T20 | 1-indexed step number |
| `action` | Trajectory step record | SIG-01, SIG-05, SIG-06 | Original action text; normalized for comparison |
| `observation` | Trajectory step record | SIG-03, SIG-04, SIG-05, SIG-07, SIG-08, SIG-10 | Used as observable environment feedback |
| `parse_ok` | Trajectory step record | Action-based and observation-based rules | False means the logged action is a substitution, not an agent-selected action |
| `is_think` | Trajectory step record | T10 and T15 agent-step handling | Think turns are not environment actions |
| `retry_count` | Trajectory step record | None | API retries are not additional agent actions |
| `timestamp` | Trajectory step record | None currently | Not required by the listed signals |
| `thought` | Trajectory step record | None currently | Not used by monitors; use remains undecided |
| `task_input` | Episode summary / prefix loader | SIG-08, SIG-10 | Live availability before the summary is written needs confirmation |
| `initial_observation` | Episode summary / prefix loader | SIG-07 | Passed to T15 so the initial observation counts as already seen |
| `admissible_actions` | Current trajectory schema used by T19 | SIG-04 | Used to distinguish rejected actions from valid actions with no visible effect |
| `mapping` | Current trajectory schema used by T19 | SIG-04 | Used as part of T19's rejection evidence |
| `outcome` | Episode summary | Evaluation only | Never used by live detection rules |
| `max_steps` | Episode summary | SIG-11 | Not currently available as a live step-level value |
| `cycle_length` | T15/GRAPHECTORY feature | SIG-02 | Calculated feature; not a raw JSONL field |
| `obs_run_length` | T15 `SignalExtractor` | SIG-03 | Extracted feature |
| `no_effect`, `no_effect_run`, `no_effect_share_window` | T15 `SignalExtractor` | SIG-04-related analysis | Separate from T19's rejection classification |
| `unsuccessful_repeats_current`, `max_unsuccessful_repeats` | T15 `SignalExtractor` | SIG-05-related analysis | T19 currently performs its own unsuccessful-action counting |
| `action_diversity_window` | T15 `SignalExtractor` | SIG-06 | Extracted feature |
| `stagnation_length` | T15 `SignalExtractor` | SIG-07 / T20 | Consumed directly by T20 |
| Tool name, arguments, result/error | Not in current schema | SIG-09 | Unavailable unless the schema is changed by team agreement |

## 6. Use of `thought`

The trajectory schema includes a `thought` field, but the team/supervisor decision about whether monitors and annotators may use it remains unresolved.

Until that decision is made:

- No signal in this document reads `thought`.
- T10, T19, and T20 do not use it as detection evidence.
- The Layer 1 monitor must not use it to calculate risk.
- Annotators should not use it when assigning taxonomy labels.
- Repeated thoughts are not added as a separate signal in this document.

If the policy changes later, the decision and its implications should be documented before any monitor or annotation code starts using the field.

## 7. Combining signals in Layer 1

T21 implements a Layer 1 risk score and per-step flag using the available deterministic rule results.

The current configuration in `configs/rules.yaml` contains:

| Setting | Current value | Meaning |
|---|---:|---|
| Repeated-action weight | 0.4 | Weight when the repeated-action rule fires |
| Repeated-unsuccessful-action weight | 0.6 | Weight when the repeated-unsuccessful-action rule fires |
| Invalid-action-burst weight | 0.3 | Weight when the invalid-action-burst rule fires |
| Flag threshold | 0.35 | A step is flagged when its risk score reaches or exceeds this value |

The weights are heuristic starting points. They are not learned from data, and the risk score is not a calibrated probability.

Repeated action and repeated unsuccessful action can describe overlapping behaviour. The current Layer 1 design avoids simply adding both weights together for the same behaviour; it uses the larger weight for that shared group. Invalid-action-burst evidence is treated as a separate group.

The current Layer 1 implementation/configuration must be described with the following distinction:

- T10 supplies the repeated-action rule.
- T19 supplies repeated-unsuccessful-action and invalid-action-burst rules.
- T20 has a working standalone stagnation rule, but the current T21 scoring configuration does not assign stagnation a weight or include it in the aggregate score.
- SIG-02, SIG-03, and SIG-06 have extracted features but do not currently have separate alert rules in the configuration.
- SIG-08 and SIG-10 remain semantic Layer 2 candidates.

The Layer 1 score and its thresholds require evaluation on annotated pilot trajectories. They must not be presented as validated probabilities or proof of episode failure.

## 8. Open points for team review

1. **Threshold calibration:** T10, T19, and T20 thresholds are provisional. Evaluate them on pilot trajectories and compare their alerts with manual annotations.
2. **SIG-02:** Decide whether and how to use `cycle_length` in an alert rule. The feature meaning has been clarified, but the rule threshold and configuration are still missing.
3. **SIG-03:** Decide whether a separate repeated-observation alert rule is useful and select its threshold using pilot data.
4. **SIG-04 evidence:** Validate the no-effect message list against real ALFWorld observations. Keep no-effect evidence separate from proof of invalidity.
5. **T15/T19 consistency:** T15's no-effect-related features and T19's rejection classification are separate calculations. Decide whether they should be harmonized or remain separate, and document the intended distinction.
6. **SIG-05 consistency:** T15 extracts unsuccessful-action-related features, while T19 currently counts unsuccessful attempts independently. Any future integration must preserve the agreed feature contract.
7. **SIG-06:** Decide whether action diversity should remain a supporting feature or receive its own alert rule.
8. **T20/T21 integration:** Decide whether stagnation should be added to T21's aggregate risk score. T20 is implemented independently, but the current Layer 1 configuration does not score it.
9. **Prefix availability:** Confirm how `task_input`, `initial_observation`, and `max_steps` are provided to a monitor during an unfinished episode.
10. **Observation logging:** Confirm whether observations can be truncated in the stored trajectory. Truncation can affect exact observation matching and novelty calculations.
11. **Tool fields:** Decide whether tool-call metadata will ever be added to the schema. SIG-09 cannot be calculated without it.
12. **Parse failures:** Current rules ignore parse-failure substitutions as agent actions. The team should keep measuring them as data-quality events, such as TX-99 with note `parse_failure`, rather than treating them automatically as behavioural failures.
13. **Thought policy:** Obtain the supervisor/team decision on whether `thought` may be used by monitors or annotators. Until then, it remains excluded.
14. **Evaluation:** Compare rule-only and hybrid monitoring using precision, recall, F1, detection latency, remaining steps at first alert, and false alarms. Use pilot data carefully and avoid treating the current thresholds as validated.

