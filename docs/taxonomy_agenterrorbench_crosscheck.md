# Taxonomy cross-check against AgentErrorBench / AgentErrorTaxonomy (T36)

**Status:** Draft for team review. The mapping is the author's reading of published definitions. It has not been checked by an independent annotator or by the other authors of Tripwire.
**Taxonomy checked:** `docs/taxonomy.md` (TX-01 to TX-08, TX-99; IDs unchanged by this task).

## 1. Source and what was verified

| Item | Detail |
|---|---|
| Primary source | K. Zhu, Z. Liu, B. Li, M. Tian, et al. *Where LLM Agents Fail and How They Can Learn From Failures.* arXiv:2509.25370 (v1, 29 Sep 2025). Introduces the AgentErrorTaxonomy, the AgentErrorBench dataset and the AgentDebug method. |
| Read in full | Main text, Appendix A.2 (taxonomy figure and Table 2 with definitions), A.4 (per-benchmark distributions, Fig. 11 for ALFWorld), A.6 (error-type examples). |
| Not verified | The released dataset (the paper points to https://github.com/ulab-uiuc/AgentDebug). No trajectory labels were inspected, and the model that generated the AgentErrorBench ALFWorld trajectories was not established from the text read. |
| Benchmark size | 200 annotated failed trajectories: 100 ALFWorld, 50 WebShop, 50 GAIA. Ten annotators; Cohen's kappa 0.55 "across modules" (the paper calls this substantial; on the Landis and Koch 1977 scale 0.41 to 0.60 is "moderate"). |
| ALFWorld module totals (Fig. 11) | Memory 18, Reflection 22, Planning 33, Action 14, System 13 (sum 100). Per-type counts in the figure were not used because the figure text is ambiguous when extracted. |

Inconsistencies inside the paper that affect how the mapping can be cited:

- Table 2 and Fig. 9 list 17 error types. Figures 3 and 11 also use "Invalid Action" and "Misalignment", and use "Progress Misjudge" where Table 2 says "Progress Misassessment". "Planning-Action Disconnect" in Table 2 appears to be the same idea as "Misalignment" in the figures. This document uses the Table 2 names and mentions the figure names where they matter.
- The introduction describes the taxonomy as spanning "planning, tool use, memory, and reflection". Section 2.1 and Table 2 define five modules: Memory, Reflection, Planning, Action, System.

## 2. The two taxonomies answer different questions

| | AgentErrorTaxonomy / AgentErrorBench | Tripwire taxonomy |
|---|---|---|
| Unit | Error type per agent module (memory, reflection, planning, action, system) at a decision step | Observable behavioural pattern over steps (TX-01 to TX-08) |
| What it names | Root cause inside the agent | Surface symptom visible in actions and observations |
| Evidence used | The agent's memory, reflection and plan text from a modular prompt, plus the environment reply | Actions, observations, `admissible_actions`, `mapping`, `parse_ok`, `is_think`; never `thought` and never the outcome (`docs/taxonomy.md` section 2.3 and 2.5) |
| Trajectories | Failed only | Successful and failed (a pattern can occur in a success) |
| Timing | Offline, whole trajectory | Prefix-only, step by step |
| Key step | Earliest step whose correction would prevent the failure (found by counterfactual re-rollout) | First defensible failure point: earliest step at which prefix evidence meets the bar |

Consequence: our categories can be related to theirs, but not mapped one to one, and detection or localization numbers are not comparable. They locate a causal root cause with hindsight. We locate the earliest point a pattern is defensible from the prefix.

## 3. Tripwire category to AgentErrorTaxonomy

Relation key: **Direct** = same behaviour defined from comparable evidence. **Partial** = overlaps with part of an AET type. **Symptom of** = our pattern is what an AET type typically looks like in the log, but AET names the cause. **None** = no counterpart.

| Tripwire | Closest AET type (module) | Relation | Basis and caveat |
|---|---|---|---|
| TX-01 Consecutive Action Repetition | Inefficient Planning (Planning) | Symptom of | The paper's own Inefficient Planning example (A.6, Fig. 23, ALFWorld) ends in repeated `look` actions that return "Nothing happens". AET has no repetition type; repetition is how the error shows up. |
| TX-02 Cyclic Action Loop | Inefficient Planning (Planning); Retrieval Failure (Memory) | Symptom of | Section 5.2 says memory and reflection errors lead to repeated cycles of flawed action selection. No type is defined by cycling itself. |
| TX-03 Repeated Unsuccessful Action | Outcome Misinterpretation (Reflection); Impossible Action (Planning) | Symptom of | The agent keeps retrying after a no-effect reply. In the Format Error example (Fig. 25) the failing action persists across later steps. AET assigns the cause (misreading feedback, or an impossible step). |
| TX-04 Invalid or Impossible Action | Impossible Action (Planning); Format Error (Action); "Invalid Action" in the ALFWorld figure | Partial | Same behaviour, different evidence. AET labels by annotator judgement of the agent's plan. TX-04 requires a no-effect reply, an action absent from `admissible_actions`, and `mapping` none or absent. Format Error covers malformed action text, which for us is often a `parse_ok = false` event rather than TX-04. |
| TX-05 Repeated Observation Without State Change | none | None | AET has no observation-level category. |
| TX-06 Stagnation | Inefficient Planning (Planning); Step Limit Exhaustion (System) | Partial | Both describe wasted steps. Progress Misassessment (Reflection) is the agent's own wrong judgement and is not observable without reasoning text. Step Limit covers the case where behaviour is reasonable but the budget runs out; our taxonomy section 2.1 records that as a miss for any pattern-based monitor. |
| TX-07 Goal or Instruction Drift | Constraint Ignorance (Planning); Planning-Action Disconnect (Action) | Partial | Constraint Ignorance is about ignoring task limits (WebShop example, Fig. 22). Planning-Action Disconnect needs the plan text, which we do not use. In Fig. 21 an action unrelated to the task (take a soapbottle for a soapbar task) is labelled Impossible Action, so the same behaviour can land in different AET types. |
| TX-08 Disregarded Observation | Retrieval Failure (Memory); Outcome Misinterpretation (Reflection) | Partial | Both cover information that was available and not used. AET attributes it to memory or reflection; TX-08 only records that the following actions ignore it. |
| TX-99 (note `parse_failure`) | Format Error (Action) | Direct, with a caveat | Both separate malformed output from reasoning errors. Ours arises when the model reply has no valid action and the logger substitutes `look` (`docs/taxonomy.md` section 2.4). |

## 4. AgentErrorTaxonomy type to Tripwire

| AET module and type | In scope for a black-box ALFWorld monitor? | Tripwire counterpart |
|---|---|---|
| Memory: Over-simplification / Incomplete Summary | No. Needs the agent's memory text. | None |
| Memory: Hallucination (False Memory) | Partly. The agent's memory is unseen, but its actions can name objects that were never observed. | TX-04 evidence (section 5 measures it) |
| Memory: Retrieval Failure | Partly, through behaviour only. | TX-08, TX-02 |
| Reflection: Progress Misassessment | No. Needs the agent's own assessment. | None (TX-06 is an observable proxy for lack of progress) |
| Reflection: Outcome Misinterpretation | Partly, through behaviour only. | TX-03, TX-08 |
| Reflection: Causal Misattribution | No. | None |
| Reflection: Hallucination | No. | None |
| Planning: Constraint Ignorance | Partly. | TX-07 |
| Planning: Impossible Action | Yes. | TX-04 |
| Planning: Inefficient Planning | Yes, as symptoms. | TX-01, TX-02, TX-06 |
| Action: Planning-Action Disconnect (figures: Misalignment) | No. Needs plan text. | TX-07 only partly |
| Action: Format Error | Yes. | TX-99 `parse_failure`; TX-04 when the action is well-formed text but not admissible |
| Action: Parameter Error | Partly. | TX-04 (for example an object that does not exist) |
| System: Step Limit Exhaustion | Yes, as an outcome. | `max_steps` outcome; no pattern category |
| System: Tool Execution Error, LLM Limit, Environment Error | No. Not agent behaviour. | None. API retries and failures are logged separately (`retry_count`, `llm_monitor.failures`). |

## 5. One measurable gap: actions that name an object never observed

The AET types Hallucination (False Memory), Parameter Error and Impossible Action all include the agent acting on an object that is not there. Tripwire has no category or note for this, although several of the 27 full-corpus annotations (T33) record it in episode notes (`ep_0010`, `ep_0053`, `ep_0118`, `ep_0198`, and in part `ep_0021`, `ep_0142`).

`scripts/taxonomy_unobserved_objects.py` counts it from the logs. A step is rejected by the project's own T19-B evidence (`failure_rules.assess_step`). An object name written as "word number" is unobserved if it is absent from the reset observation and from every earlier observation. The result is written to `results/t36_unobserved_objects.json`.

| Subset (full corpus, 272 episodes) | Episodes with a rejection | Episodes with an unobserved object | Rejected steps | Rejected steps naming an unobserved object |
|---|---|---|---|---|
| All | 233 | 82 | 4,217 | 1,171 (27.8%) |
| Failure or max_steps (206) | 201 | 80 | 3,985 | 1,155 (29.0%) |
| Success (66) | 32 | 2 | 232 | 16 (6.9%) |

An independent first implementation (own rejection test, without the `mapping` check) gave identical totals.

How to read it:

- It is descriptive. It is not a detection rule, it was not used to set any threshold, and it uses the outcome only to split the table.
- It is a lower bound. Numberless names (the `tomato` in `ep_0279`) are not checked, and an object may be first seen after the rejected step.
- It does not say why the agent used the name. AET would call some of these Hallucination (False Memory) and some Parameter Error; the log cannot separate them.

## 6. Recommendations

| # | Recommendation | Decision | Reason |
|---|---|---|---|
| R1 | Keep category IDs and names TX-01 to TX-08 and TX-99 unchanged. | Applied (no change) | `llm_monitor.CATEGORIES`, the annotation validator and all annotation files use these IDs. Nothing in the comparison shows a category that is wrong or missing. |
| R2 | Add a short cross-reference to `docs/taxonomy.md` (new section 8, open point 10, title v1.3). | Applied | Makes the relation to the literature explicit without changing any definition. |
| R3 | Add an optional annotation note tag `unobserved_object` for TX-03/TX-04 patterns where the action names an object never observed. | Proposed for guideline v2 (T24), not applied | It is a note, not a category, so existing files stay valid. It needs agreement from the other annotators before use, and the 27 existing files were not edited. |
| R4 | In the report, describe TX categories as observable symptoms and AET as root-cause modules; do not compare detection or localization scores with AgentDebug. | Proposed for T47/T48 | The tasks, evidence and key-step definitions differ (section 2). |
| R5 | Treat AET's kappa of 0.55 as context for our T34 result, not as a target. | Proposed | Different annotator numbers, label sets and units. T34 is pending its inputs. |
| R6 | Do not add Memory, Reflection or Hallucination categories. | Rejected | They need the agent's internal reasoning text, which the black-box scope excludes. |
| R7 | Do not split TX-04 into Format, Impossible and Parameter subtypes. | Rejected for now | The log cannot separate them without annotator judgement, which would likely lower agreement. Revisit only if T34 shows TX-04 is too coarse. |
| R8 | Do not add System categories for tool, LLM or environment errors. | Rejected | They are not agent behaviour and are logged separately. |

## 7. Limitations

- The mapping rests on the paper's definitions and examples. The released dataset was not inspected, so no claim is made about how many AgentErrorBench ALFWorld trajectories would receive each TX label.
- The paper's own naming is not fully consistent (section 1), so the AET names above follow Table 2.
- The AgentErrorBench agent uses a modular memory, reflection, plan and action prompt. Tripwire monitors a ReAct agent (Llama 3.1 8B via Groq) whose `thought` field is not used. Pattern frequencies are therefore not comparable.
- Section 5 uses one lexical rule and has not been checked against human labels.

## 8. References

- Zhu, K., Liu, Z., Li, B., Tian, M., et al. (2025). *Where LLM Agents Fail and How They Can Learn From Failures.* arXiv:2509.25370.
- Shridhar, M., et al. (2020). *ALFWorld: Aligning Text and Embodied Environments for Interactive Learning.* arXiv:2010.03768 (the environment used by AgentErrorBench and by Tripwire).
- Landis, J. R. and Koch, G. G. (1977). The measurement of observer agreement for categorical data. *Biometrics*, 33(1), 159-174.
