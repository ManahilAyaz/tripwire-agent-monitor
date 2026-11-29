# Literature synthesis and gap analysis (T04)

Working draft for the report's introduction and literature review (T43 expands it). Six papers, 2025-2026.
Numbers for AgentRx and AgentDebug are from our earlier reading notes. Re-check them against the papers before they go in the final report.

## 1. The shared concept
All six papers build on the **decisive error**: the earliest step of a failed trajectory whose correction would have turned the outcome into a success (Who&When, Eq. 4-5). They differ in *when* they act and *what they need*.

## 2. The six papers

| Paper | When | Method | Needs | Main result | Limit |
|---|---|---|---|---|---|
| **Who&When** (Zhang et al., ICML 2025, 2505.00212) | after failure | Prompt an LLM with the whole log (all-at-once), step by step, or binary search | LLM calls over long logs | Best agent-level accuracy 53.5%, step-level 14.2%; some methods below random; o1 and R1 not reliably better than GPT-4o. 127 systems, 184 annotated tasks | Weak step localisation; accuracy falls as logs get longer |
| **AgentRx** (Barke et al., 2602.02475) | after failure | Generate constraints from tool schemas and policies, check each step, keep an evidence log, then let an LLM judge. 9-category failure taxonomy (115 trajectories) | Tool schemas, policies | Step accuracy up to 54% on tau-bench (about 32% for its simple baseline) | Needs a finished trajectory; long open-ended runs stay hard |
| **AgentDebug** (Zhu et al., 2509.25370) | after failure | 5-module error taxonomy (memory, reflection, planning, action, system); counterfactual testing; re-run from the critical step with feedback | A replayable environment | AgentErrorBench (200 trajectories, ALFWorld/WebShop/GAIA); step accuracy 45.0% vs 28.0%; task success up to +26% relative | Single agent; re-simulation is expensive |
| **AgentForesight** (Zhang et al., 2605.08715) | live | Formalises *online auditing* (CONTINUE or ALARM on each prefix). 7B auditor trained in two RL stages (BPPO then GRPO) on AFTRAJ-2K (2,272 trajectories) | A labelled corpus and 2 H200 GPUs | Exact-F1 66.44 vs 46.56 for the best proprietary judge; false alarm rate 2.4%; transfers to Who&When | Detection only; false alarms on harmless self-correction |
| **LivePlan** (Liu et al., 2608.06701) | live | Deterministic monitor on GRAPHECTORY and LANGUTORY (10 drift signals) plus an LLM advisor called only when a rule fires; can block an action | SWE-agent coding trajectories | Resolution rate +9.9% on average (up to +15.2) at about $0.08 per instance | Phases and rules built for coding; reports how often signals fire and the resolution rate, but no precision/recall of the monitor against labelled failure steps |
| **Doomed from the Start** (Ruan et al., 2607.06503) | live | Linear probes on hidden states at rounds 1-6, with Clopper-Pearson-calibrated abort gates | Open-weight model internals | Up to 60.2% of tokens saved at 90% recall (TextCraft); formal recall certificate | Abort only; offline replay; cannot attribute the step; no use with API models |

## 3. What the papers show about the approach
- **Raw prompting is a weak base** (Who&When). Giving the judge structured evidence helps (AgentRx).
- **Cheap deterministic checks first, LLM only when needed** works and avoids invented problems. LivePlan's Figure 1 shows an advisor LLM inventing a problem and breaking a run that was succeeding.
- **Post-hoc methods do not carry over to the online setting.** AgentForesight ran an AgentDebug-style prompt baseline (Qwen2.5-7B, the Phase-2 critical-step prompt, not the full re-simulation pipeline). It scored lowest among its same-backbone baselines (9.63 Exact-F1). The authors blame the post-hoc assumption of a known failure and a full trajectory, which breaks on prefixes.
- **Thresholds need statistics.** Doomed's Clopper-Pearson bound turns "looks reasonable" into a recall guarantee, and it shows how much data a strict target needs (about 114 successes for 0.974).
- **Labelling is hard.** Who&When and AgentDebug report annotator disagreement (AgentDebug kappa 0.55), so agreement must be measured.

## 4. Gap
Compared across five properties, none of the six combines all of them:

| Property | Who&When | AgentRx | AgentDebug | AgentForesight | LivePlan | Doomed |
|---|---|---|---|---|---|---|
| Online (prefix only) | no | no | no | yes | yes | yes |
| Black-box (works with any API model) | yes | yes | yes | yes | yes | **no** |
| No model training | yes | yes | yes | **no** | yes | needs a probe |
| Validated against human-labelled failure steps | yes | yes | yes | yes | **not reported** | outcome labels only |
| Evaluated beyond coding / on a general embodied task | yes | yes | yes | yes | **no** | partly |

To our knowledge, among these six papers, nobody has tested a **black-box, training-free, online monitor** (deterministic rules plus a selectively-called LLM) on a general long-horizon task and measured it against human-labelled decisive steps. That is the gap Tripwire addresses. Only AgentDebug and LivePlan close the loop with correction, and neither does it online with a validated detector. FYP-II adds the correction layer.

## 5. What Tripwire takes from each paper
- GRAPHECTORY and LANGUTORY, and "rules first, LLM second" (LivePlan).
- Clopper-Pearson threshold calibration and the data-size check (Doomed).
- A failure taxonomy and the evidence-before-judgement idea (AgentRx, AgentDebug).
- Annotation protocol, tolerance-window step accuracy and agreement reporting (Who&When, AgentDebug).
- Exact-F1, step shift and false alarm rate (AgentForesight).
- ALFWorld (Shridhar et al., ICLR 2021) as the environment, shared with AgentDebug and Doomed.

## 6. References
Zhang et al., *Which Agent Causes Task Failures and When?*, ICML 2025, arXiv:2505.00212. Barke et al., *AgentRx*, arXiv:2602.02475. Zhu et al., *Where LLM Agents Fail and How They Can Learn From Failures*, arXiv:2509.25370. Zhang et al., *AgentForesight*, arXiv:2605.08715. Liu et al., *Online Monitoring and Corrective Steering of Programming Agents*, arXiv:2608.06701. Ruan et al., *Doomed from the Start*, arXiv:2607.06503. Shridhar et al., *ALFWorld*, ICLR 2021.
