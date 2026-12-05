# Failure Taxonomy v1.3 (T07)

## 1. Purpose and scope

This taxonomy lists patterns of suspicious or failing behaviour that can be observed in an agent trajectory, mainly in ALFWorld text tasks. It is used by:

- The annotation guideline (T09), which assigns these category IDs to steps.
- The candidate signals (T08), which describe how these patterns can be measured.
- The Layer 1 monitor: T10 implements TX-01, T19 implements TX-03 and TX-04, and T20 provides a rule-based stagnation proxy for TX-06. Integration into the combined T21 monitor is tracked separately.

Scope limits:

- FYP-I is detection and evaluation only. This document does not describe correction, recovery, rollback, steering or replanning (FYP-II).
- Only externally observable information from the trajectory log is used. Hidden model states and the `thought` field are not used for monitoring or annotation.
- The taxonomy was initially based on ALFWorld-style trajectories and has been refined using pilot data. Examples are illustrative unless explicitly identified as pilot observations.
- The category IDs TX-01 to TX-08 and TX-99 are unchanged.

## 2. Terms and conventions

### 2.1 Terms

| Term | Meaning |
|---|---|
| Pattern | A behaviour in the trajectory that matches one category below. |
| Suspicious pattern | A pattern with some evidence but not enough to say the agent is failing. This is what the monitor can raise. |
| Failure-related pattern | A pattern that reached the evidence bar for its category (defined in the annotation guideline) in an episode that ended in failure. |
| Episode failure | A property of the whole episode: the task was not completed. Decided from the raw `outcome` (`failure` or `max_steps`), not from patterns. |
| Recovery | The agent leaves a pattern by its own behaviour and continues sensibly. Only observed and recorded in FYP-I, never produced by the system. |

Suspicious behaviour and episode failure are separate things:

| Situation | Pattern seen? | Episode outcome |
|---|---|---|
| Agent repeats an action twice, then continues and finishes the task | Yes (suspicious) | `success` |
| Agent repeats a no-effect action until the step limit | Yes (failure-related) | `max_steps` |
| Agent behaves reasonably but runs out of steps | No clear pattern | `max_steps` (a miss for any pattern-based monitor) |
| Agent loops for many steps, then escapes and succeeds | Yes (suspicious, recovered) | `success` |

A pattern is evidence that something may go wrong. It never proves the episode will fail. A single unusual action must not be called a failure.

### 2.2 Action normalization

To compare two actions, `norm(a)` is used consistently across the taxonomy, signals, rules and annotation:

1. Trim leading and trailing whitespace.
2. Collapse every run of whitespace into one space.
3. Convert to lowercase.

Example: `"  Go to  Cabinet 1 "` becomes `"go to cabinet 1"`.

Arguments are never removed, so `go to cabinet 1` and `go to cabinet 2` remain different actions. The implementation is `normalize_action()` in `src/tripwire/monitors/rules.py`. Normalization is for comparison only; the log keeps the action exactly as sent.

### 2.3 Trajectory log fields

The taxonomy uses the team's current trajectory log schema (v1.5). Step numbers are 1-indexed. Each episode contains step records and an episode summary.

| Field | Where | Used here |
|---|---|---|
| `step`, `action`, `observation` | Step record | Yes, for action- and observation-based patterns |
| `parse_ok` | Step record | Yes, to identify valid agent actions |
| `is_think` | Step record | Yes, to identify think turns |
| `admissible_actions` | Step record | Yes, for TX-04 evidence |
| `mapping` | Step record | Yes, for TX-04 evidence |
| `retry_count` | Step record | No. It counts API retries for the LLM call, not agent actions. |
| `timestamp` | Step record | No |
| `thought` | Step record | No |
| `task_input`, `initial_observation` | Episode summary | Context for TX-07 and TX-08 |
| `outcome` | Episode summary | Annotation and evaluation only. Never used by the monitor. |
| `max_steps`, `num_steps`, `model`, timestamps | Episode summary | Not used by the categories |

The monitor evaluates only the supplied trajectory prefix. It must not use future steps or the final episode outcome to detect a pattern. The outcome is used afterwards for evaluation and to determine whether an observed pattern was failure-related.

The `admissible_actions` and `mapping` fields provide additional evidence for distinguishing rejected actions from actions that simply produce no visible effect. Their presence does not mean every no-effect action is invalid.

### 2.4 Parse failures, think turns and unsuccessful actions

These situations must be kept separate.

| Situation | Evidence in the log | What happened | Taxonomy treatment |
|---|---|---|---|
| Parse failure | `parse_ok = false` | The model reply did not contain a valid action. The logger sent the substituted `look` action. The logged action is not the agent's actual choice. | Excluded from behavioural action and observation evidence. It is a data-quality event, not an agent action. |
| Think turn | `is_think = true` | The ReAct think turn was not sent to ALFWorld. | Not an environment action. Ignored by action-based rules and does not interrupt a repeated-action run. |
| Environment-rejected or no-effect action | `parse_ok = true` and a no-effect observation | The agent produced a well-formed command, but the observation may not establish whether the action was invalid or simply unsuccessful. | May support TX-03. Supports TX-04 only when the additional rejection evidence is present. |
| Valid but unhelpful action | `parse_ok = true` and a normal observation | The environment processed the action, but it did not move the task forward. | A single occurrence is not a failure. A longer pattern may support TX-01, TX-05 or TX-06. |

**Think turns and repeated actions:** Think turns are ignored when identifying consecutive agent actions. They neither break nor extend a repeated-action run. Their step numbers are bridged when the surrounding valid agent actions are consecutive in the filtered action sequence.

**Parse failures and repeated actions:** Parse failures are also ignored by T10. The logger's substituted `look` must never be counted as an action deliberately selected by the agent. A parse failure does not extend or interrupt a repeated-action run.

Malformed records that cannot be reliably interpreted must not be treated as valid agent actions.

Two cautions:

- `parse_ok = true` confirms that an action was parsed. It does not prove that ALFWorld accepted or successfully executed it.
- Observations returned after substituted actions are excluded from observation-based behavioural evidence because the agent did not choose those actions.

The annotation guideline records parse failures under TX-99 with the note `parse_failure` so their frequency can be tracked separately. They must not automatically count as behavioural failure evidence.

### 2.5 Thoughts (`thought`)

- The trajectory log may contain the agent's reasoning text in the `thought` field.
- The taxonomy and current monitoring rules do not use `thought` for failure detection or annotation.
- Repeated reasoning is not a category here. Manahil's GRAPHECTORY design stores thoughts on graph nodes, while LivePlan and LANGUTORY cover related reasoning and text-analysis work. Adding a separate thought-repetition category here could duplicate that work.

## 3. Overview

| ID | Name | Main evidence | Detection approach | Layer (planned) |
|---|---|---|---|---|
| TX-01 | Consecutive Action Repetition | Same normalized action repeated in consecutive agent-action positions | Rule-based (T10) | 1 (implemented, provisional) |
| TX-02 | Cyclic Action Loop | A short sequence of actions repeats | GRAPHECTORY `cycle_length` plus a rule threshold | 1 (feature available; dedicated rule pending) |
| TX-03 | Repeated Unsuccessful Action | Same action repeatedly produces no effect | Rule-based (T19-A) | 1 (implemented, provisional) |
| TX-04 | Invalid or Impossible Action | No-effect reply combined with evidence that the action was rejected | Rule-based (T19-B) | 1 (implemented, provisional) |
| TX-05 | Repeated Observation Without State Change | Identical observations over consecutive agent actions | Rule-based | 1 (later) |
| TX-06 | Stagnation (Lack of Progress) | Little or no observable progress over a window | Rule-based proxy using SIG-07 (`stagnation_length`) (T20) | 1 (proxy implemented, provisional; T21 integration tracked separately) |
| TX-07 | Goal or Instruction Drift | Actions pursue something other than the task | Semantic, manual | 2 |
| TX-08 | Disregarded Observation | Useful information in an observation is ignored | Semantic, manual | 2 |
| TX-99 | Other / Unclassified | Suspicious behaviour that does not fit the categories above | Manual | None |

TX-99 exists so annotators do not force a bad fit. Frequent TX-99 use means the taxonomy may need a new category.

## 4. Categories

Notation: step t has action `a_t` and the observation `o_t` returned after it. Examples use ALFWorld-style text and are illustrative, not real runs. Unless stated otherwise, `parse_ok` is true.

### TX-01 Consecutive Action Repetition

| Field | Content |
|---|---|
| Definition | The same normalized action is issued repeatedly by the agent in consecutive agent-action positions. |
| Observable evidence | `norm(a)` is equal across at least two valid agent actions in sequence. Ignored think turns and parse failures do not break the run. |
| Illustrative example | Steps 7, 8, 9: `look`, `look`, `look`. |
| Not an example | The logger records `look` at a step with `parse_ok = false`. That substituted action is not evidence that the agent repeated `look`. |
| Detection approach | Rule-based (T10). Flag when a run reaches a configurable number of total occurrences. The provisional default threshold is 3, as defined in `configs/rules.yaml`. |
| Limitations and false positives | A repeat of two can be harmless (the agent double-checks). A repeat can be legitimate when the environment changes between actions. Different arguments are different actions. API retries do not create extra agent actions because they are recorded in `retry_count`. |

### TX-02 Cyclic Action Loop

| Field | Content |
|---|---|
| Definition | A short block of two or more different actions is repeated, potentially indicating that the agent is going round in a loop. |
| Observable evidence | An action sequence such as A, B, A, B, A, B, potentially accompanied by repeated observations. |
| Illustrative example | `open drawer 1`, `close drawer 1`, `open drawer 1`, `close drawer 1`, with the same drawer contents appearing after each cycle. |
| Detection approach | T15's GRAPHECTORY extractor provides `cycle_length`, representing the number of agent actions since the same action was last performed. A value of `None` means the action has not appeared before; 1 represents an immediate repeat; 2 represents a sequence such as A, B, A. A dedicated TX-02 alert rule is not currently implemented. |
| Limitations and false positives | Repeated action sequences may be part of legitimate exploration. Different action arguments must remain distinct. A cycle-length value indicates action recurrence but does not by itself prove that the agent is failing. |

### TX-03 Repeated Unsuccessful Action

| Field | Content |
|---|---|
| Definition | The agent repeatedly attempts the same action, and those attempts produce no effect. |
| Observable evidence | The same normalized action is associated with multiple no-effect or unsuccessful attempts. The attempts do not need to be adjacent. |
| Illustrative example | The agent attempts `take mug 1 from countertop 1` multiple times, and each attempt receives a no-effect observation such as `"Nothing happens."`. |
| Detection approach | T19-A counts unsuccessful attempts per normalized action. The provisional threshold is 3 occurrences. The rule independently evaluates the trajectory records using the configured no-effect evidence. |
| Limitations and false positives | A first unsuccessful attempt is normal. An action may become successful after the environment changes. Repeated no-effect messages do not automatically establish that the action was invalid. Parse failures and think turns are not agent attempts. |

### TX-04 Invalid or Impossible Action

| Field | Content |
|---|---|
| Definition | A well-formed action that the environment cannot carry out because it is invalid or its required conditions are not met. |
| Observable evidence | T19 uses a combination of evidence: the observation matches the configured no-effect message, the action is absent from a non-empty `admissible_actions` list, and `mapping` is absent or `none`. A no-effect message by itself is insufficient. |
| Illustrative example | The agent sends an action that is not included in the available `admissible_actions`, receives `"Nothing happens."`, and the record has `mapping` set to `none`. |
| Detection approach | T19-B detects bursts of rejected actions within a rolling window of 5 environment actions. The provisional threshold is 3 rejected actions. |
| Limitations and false positives | One invalid action is common and often harmless. A no-effect reply does not always mean an action was invalid. If `admissible_actions` is missing or empty, the rule does not treat the no-effect message alone as sufficient rejection evidence. Parse failures are a separate data-quality event, not invalid agent actions. |

### TX-05 Repeated Observation Without State Change

| Field | Content |
|---|---|
| Definition | The environment returns the same normalized observation at consecutive agent-action positions, potentially indicating that the environment state has not meaningfully changed. |
| Observable evidence | Identical observation text after normalization across consecutive valid agent actions. The actions may differ. A repeated observation is a candidate signal of no state change, but must be interpreted in context. |
| Illustrative example | The agent performs several different actions, but each produces the same observation: `"Nothing happens."`. |
| Correction note (v1.1) | An alternating `look`, `inventory`, `look`, `inventory` sequence does not meet this definition because the observations differ. It is an A-B-A-B alternation, which is closer to TX-02 than TX-05. |
| Detection approach | Rule-based comparison of normalized observation text. A dedicated TX-05 rule is not currently implemented. |
| Limitations and false positives | Some actions legitimately produce the same answer, such as `inventory` when nothing has changed. Exact matching can miss observations that differ in small details. Observations following parse-failure substitutions are excluded from behavioural observation evidence. |

### TX-06 Stagnation (Lack of Progress)

| Field | Content |
|---|---|
| Definition | Over a stretch of agent actions, the agent gains little or no new information and makes no observable progress towards the task. |
| Observable evidence | A lack of new information or meaningful change over a window of agent actions. This may be reflected by repeated observations, low action diversity or a growing stagnation length. |
| Illustrative example | The agent repeatedly moves between two already visited locations and examines familiar objects, without discovering anything new or completing a useful sub-goal. |
| Detection approach | T20 provides a rule-based stagnation proxy using trajectory signals, including SIG-07 (`stagnation_length`) and SIG-06 (`action_diversity_window`). The proxy is provisional. Its integration into the combined T21 monitor is tracked separately. |
| Limitations and false positives | Progress is difficult to define from text alone. Early exploration can look like stagnation and still be useful. A novelty-based proxy can be affected by small changes in observation wording that do not represent meaningful progress. |

### TX-07 Goal or Instruction Drift

| Field | Content |
|---|---|
| Definition | The agent starts working on something that does not serve the task instruction. |
| Observable evidence | Several actions are aimed at objects or receptacles unrelated to the task input, with no plausible connection to a sub-goal. |
| Illustrative example | Task: `"put a mug in the coffee machine"`. The agent takes a knife and a fork and carries them to the dining table. |
| Detection approach | Semantic (Layer 2) and manual. Requires `task_input`. |
| Limitations and false positives | Sub-goals can look unrelated at first. For example, going to the sink to clean a mug may be necessary before placing it in the coffee machine. Short exploration is normal. The monitor needs access to `task_input` through the supplied trajectory context. |

### TX-08 Disregarded Observation

| Field | Content |
|---|---|
| Definition | An observation contains information the agent needs, but the following actions behave as if that information was not noticed or used. |
| Observable evidence | An observation shows the target object or a needed condition, but the agent continues searching or acting elsewhere for several steps without a clear reason. |
| Illustrative example | Observation at step 5: `"On the countertop 1, you see a mug 1."` The task asks for a mug. The agent then visits other receptacles and never attempts to take the visible mug. |
| Detection approach | Semantic (Layer 2) and manual. Requires task and observation context. |
| Limitations and false positives | The visible object may not be the correct one, or it may already be used. Observations can be long, and understanding whether information was disregarded requires task context. A rule cannot reliably identify this behaviour on its own. |

### TX-99 Other / Unclassified

Used by annotators for suspicious or failing behaviour that does not fit any existing category. Each use needs a note explaining the behaviour.

Parse failures are recorded here with the note `parse_failure` so their frequency can be measured separately. They must not be treated as behavioural failure evidence.

Repeated use of the same kind of note is a reason to review whether a new category is needed.

## 5. How categories overlap

Several categories can describe the same steps. One pattern may have a main category and secondary categories:

- Repeating a no-effect action three times in a row may match TX-01 and TX-03. It may also match TX-04 if the evidence establishes that the action was rejected. The main category should best explain the behaviour. The annotation guideline defines the precedence rules.
- TX-05 and TX-06 may overlap with TX-01 and TX-02 when repeated actions or cycles also produce repeated observations or little new information. Each category must still be supported by its own evidence.
- TX-06 is a broad label. Use a more specific category when one fits.
- TX-03 and TX-04 are related but not identical. An unsuccessful action is not necessarily an invalid action. TX-04 requires the additional rejection evidence described in its definition.

## 6. Mapping to signals

| Category | Signals in `docs/candidate_signals.md` |
|---|---|
| TX-01 | SIG-01, SIG-06 |
| TX-02 | SIG-02, SIG-06 |
| TX-03 | SIG-04, SIG-05 (related signal definitions; T19-A independently assesses trajectory records) |
| TX-04 | SIG-04 (related signal definition; T19-B independently assesses rejection evidence from trajectory records) |
| TX-05 | SIG-03 |
| TX-06 | SIG-07, SIG-06 |
| TX-07 | SIG-08 |
| TX-08 | SIG-10 |

The signal mapping describes possible or available evidence for each category. It does not mean every mapped signal is already consumed by the combined T21 monitor.

## 7. Open points for team review

1. The pilot corpus contains the no-effect observation `"Nothing happens."`. T19 uses this exact message as evidence, but it must only be treated as rejection when the additional conditions for TX-04 are satisfied.
2. TX-02 has an available `cycle_length` feature, but a dedicated detection rule and alert threshold still need to be implemented and evaluated.
3. TX-03 and TX-04 thresholds are provisional and need evaluation on a larger dataset.
4. TX-05 still needs a dedicated detection rule and evaluation.
5. TX-06's standalone stagnation proxy and its integration into the combined T21 monitor must be evaluated separately.
6. Evidence requirements for TX-02 to TX-08 should be checked through pilot annotation and agreement between annotators.
7. The availability of `task_input` during live monitoring depends on how episode context is supplied by the trajectory loader.
8. The team should confirm whether parse failures should remain under TX-99 with the note `parse_failure` or be tracked as a separate data-quality event. They must not automatically count as behavioural failure evidence.
9. The taxonomy should be revised if pilot annotations reveal recurring suspicious patterns that do not fit the existing categories.
10. The taxonomy has been cross-checked against the AgentErrorTaxonomy (T36). No category was changed. See section 8 and `docs/taxonomy_agenterrorbench_crosscheck.md`.

## 8. Relation to the AgentErrorTaxonomy (T36)

Zhu et al. (2025, arXiv:2509.25370) classify failures of LLM agents by the agent module in which the root cause lies (memory, reflection, planning, action, system). The categories here describe observable behaviour instead, so the two are related but not one to one:

- TX-04 and TX-99 (`parse_failure`) correspond most directly to their Impossible Action and Format Error.
- TX-01, TX-02, TX-03 and TX-06 are symptoms that typically accompany their Inefficient Planning; TX-07 and TX-08 overlap partly with Constraint Ignorance, Retrieval Failure and Outcome Misinterpretation.
- TX-05 has no counterpart.
- Their Memory, Reflection and Hallucination types need the agent's reasoning text and are out of scope here (section 2.5).

The comparison table, the measurement of rejected actions that name unobserved objects, and the recommendations are in `docs/taxonomy_agenterrorbench_crosscheck.md`.
