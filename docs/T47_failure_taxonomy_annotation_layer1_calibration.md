# T47: Failure Taxonomy, Annotation, Layer 1 Monitoring and Threshold Calibration

## 1. Failure Taxonomy

### 1.1 Purpose and Scope

The Tripwire failure taxonomy defines observable patterns that may indicate that a long-horizon AI agent is failing to make progress towards completing a task. It provides a common labelling framework for human annotators and supports the development and evaluation of the deterministic Layer 1 monitoring component.

The taxonomy is designed for ReAct-style agents operating in ALFWorld. It uses only information available in the recorded trajectory, including agent actions, environment observations, tool results and execution outcomes. It does not use the agent's private reasoning, thought text, internal activations or other hidden model states.

The taxonomy is intended to distinguish ordinary exploration and recoverable mistakes from suspicious behaviour and actions that are associated with failure. A single unusual action does not automatically indicate that an episode is failing. Labels are assigned by considering the available evidence and the surrounding trajectory.

### 1.2 Taxonomy Categories

The current taxonomy version is v1.3. It contains eight observable failure-pattern categories and one category for records that cannot be reliably interpreted.

| Category ID | Category | Description and observable evidence |
|---|---|---|
| TX-01 | Repeated Action | The agent repeats the same action without meaningful progress. Evidence includes identical or substantially equivalent actions appearing repeatedly in the trajectory. |
| TX-02 | Repeated Object Reference | The agent repeatedly refers to or targets an object in a way that does not contribute to task progress. The surrounding observations are considered when deciding whether the reference is meaningful. |
| TX-03 | Repeated Unsuccessful Action | The agent repeatedly attempts an action that produces no meaningful effect. The attempts may be separated by other actions and do not necessarily need to be consecutive. |
| TX-04 | Invalid Action | The environment rejects an action or the recorded evidence establishes that the action is invalid in the current state. A vague or uninformative observation alone is insufficient evidence. |
| TX-05 | Incorrect State Assumption | The agent behaves as if the environment is in a state that is inconsistent with the observations available in the trajectory. |
| TX-06 | Stagnation | The agent makes little or no meaningful progress towards the task despite taking additional actions. Repetition and lack of state change may provide supporting evidence. |
| TX-07 | Planning or Execution Drift | The agent's actions move away from the task objective or repeatedly fail to follow a useful sequence of actions. The label requires observable evidence rather than assumptions about hidden reasoning. |
| TX-08 | Premature or Incorrect Termination | The agent stops or indicates completion when the recorded evidence does not establish that the task has been completed successfully. |
| TX-99 | Uninterpretable Record | The trajectory record cannot be reliably interpreted or labelled, for example because required information is missing or the record cannot be parsed. |

The categories are used to describe observable behaviour, not to infer the agent's intentions. Annotators must rely on the trajectory evidence and should use uncertainty labels when the available information is insufficient to support a confident classification.

### 1.3 Observable Evidence and Limitations

The taxonomy follows a black-box monitoring approach. The monitor and annotators can inspect recorded actions, observations, environment responses and other available execution metadata. They cannot inspect the agent's private reasoning or internal model state.

The final episode outcome may be used by human annotators during outcome-aware review and analysis. However, the online Layer 1 monitor does not use future actions, the final episode outcome or information that would not yet be available at the current trajectory step.

A separate analysis of rejected actions identified 1,171 out of 4,217 rejected actions (27.8%) as naming an object that was absent from the preceding observations. This pattern appeared in 80 out of 206 failed episodes, compared with 2 out of 66 successful episodes. These results suggest that references to unobserved objects may provide a useful additional signal.

This measurement is a lower-bound lexical analysis. It does not establish that every object reference absent from the recorded observation is necessarily incorrect, because the environment may contain information that is not represented in the observation text. Therefore, `unobserved_object` is treated as a possible supplementary signal rather than a separate failure category in the current taxonomy.

## 2. Annotation Methodology and Results

### 2.1 Annotation Guideline

Human annotation follows Annotation Guideline v1.1. The guideline provides instructions for assigning episode-level and step-level labels, identifying observable failure patterns, recording evidence and handling uncertain cases.

The annotation process uses a two-pass approach:

1. **Pass 1 – Behaviour-based review:** The annotator examines the trajectory and identifies suspicious or failure-related behaviour using the available step-level evidence.
2. **Pass 2 – Outcome-aware review:** The annotator considers the episode outcome and reviews whether the identified behaviour is associated with the final success or failure of the episode.

The guideline distinguishes between normal behaviour, suspicious behaviour, failure-related behaviour and uncertain cases. Annotators also record the relevant taxonomy category and supporting evidence.

The Failure-Driven First Point (FDFP) records the earliest step at which the trajectory shows evidence of behaviour that is meaningfully associated with failure. It helps identify where potentially problematic behaviour first appears rather than treating the final unsuccessful outcome as evidence that every earlier action was incorrect.

Recovery is also considered during annotation. An agent may make an unsuccessful attempt and subsequently recover through a useful action. Such an attempt should not automatically be treated as proof that the entire trajectory is failing. Annotators consider the surrounding steps and whether meaningful progress resumes.

The guideline also allows uncertainty to be recorded when the available observations do not support a reliable decision. This avoids assigning failure categories based only on assumptions about the agent's hidden reasoning.

### 2.2 Pilot Annotation

A pilot corpus of 40 ALFWorld trajectories was used to test the annotation process and identify issues in the taxonomy and guideline.

The pilot corpus contained 9 successful episodes and 31 failed episodes. The work was divided among the three team members as follows:

| Annotator | Pilot episode assignment | Number of episodes |
|---|---|---:|
| Aqsa Zaib | EP_0015–EP_0027 | 13 |
| Kashmala Saghar | EP_0001–EP_0014 | 14 |
| Manahil Ayaz | EP_0028–EP_0040 | 13 |
| **Total** | **EP_0001–EP_0040** | **40** |

Each team member annotated the episodes assigned to them using the shared annotation guideline. The pilot exercise helped assess whether the taxonomy categories could be applied consistently to ALFWorld trajectories and whether the annotation records contained sufficient evidence for later analysis.

The pilot annotations were also used to identify areas where category definitions and annotation instructions needed clarification. The pilot results were therefore treated as an initial validation of the annotation process rather than as a final estimate of annotation quality.

### 2.3 Full-Corpus Preparation

After the pilot stage, the full trajectory corpus was prepared for annotation and evaluation.

The cleaned corpus contained 272 episodes:

| Episode outcome | Number of episodes |
|---|---:|
| Failed episodes | 206 |
| Successful episodes | 66 |
| **Total** | **272** |

A further 11 episodes were set aside during preparation. These consisted of four duplicate pilot-game episodes and seven repeated-game episodes. They were excluded from the cleaned corpus used for the subsequent split.

The 272 cleaned episodes were divided into calibration and test sets using a stratified 50/50 split. Stratification preserved the outcome distribution across the two sets.

| Dataset split | Total episodes | Failed episodes | Successful episodes |
|---|---:|---:|---:|
| Calibration | 136 | 103 | 33 |
| Test | 136 | 103 | 33 |
| **Total** | **272** | **206** | **66** |

The 80-episode human annotation sample was selected from the test split. This kept the annotated evaluation sample separate from the calibration data used to select the Layer 1 flag threshold.

### 2.4 Full-Corpus Annotation Assignment

The 80-episode annotation sample was divided among all three team members.

| Annotator | Full-corpus episode assignment | Number of episodes |
|---|---|---:|
| Aqsa Zaib | 27 assigned episodes | 27 |
| Kashmala Saghar | 26 assigned episodes | 26 |
| Manahil Ayaz | 27 assigned episodes | 27 |
| **Total** | **Full annotation sample** | **80** |

All three team members contributed to the full-corpus annotation work. The annotations were stored in separate annotator-specific directories to keep each annotator's records identifiable and to support later comparison.

The pilot and full-corpus annotation directories are separate. Consequently, episode identifiers may appear in both stages without indicating that the same annotation file was reused.

The 80 annotated episodes provide a human-labelled sample for examining observable failure behaviour and evaluating the monitoring approach. They are not the entire 272-episode corpus.

### 2.5 Inter-Annotator Agreement

T34 compared overlapping annotations to measure agreement between annotators. The comparison used five overlapping episodes for each annotator pair.

The results are summarised below.

| Agreement measure | Aqsa vs. Kashmala | Aqsa vs. Manahil |
|---|---:|---:|
| Overlapping episodes | 5 | 5 |
| Exact step-label agreement | 66.52% | 88.46% |
| Cohen's kappa for four step labels | 0.4886 | 0.8024 |
| Supplementary flagged-vs-normal agreement | 76.79% | 96.63% |
| Supplementary flagged-vs-normal kappa | 0.5341 | 0.9326 |
| Category agreement | 90.91% | 25.74% |

The episode-level outcome labels agreed on all five overlapping episodes in both comparisons. However, these episode labels are derived from the recorded raw outcomes and should not be interpreted as independent human annotation agreement.

The results show that agreement varied depending on the annotator pair and the measure being considered. Aqsa and Kashmala achieved 66.52% exact step-label agreement, while Aqsa and Manahil achieved 88.46%. The category-level results also differed: Aqsa and Kashmala achieved 90.91% category agreement, whereas Aqsa and Manahil achieved 25.74%.

This distinction is important because agreement on a general step label does not necessarily mean that annotators selected the same specific failure category. The lower category agreement in the Aqsa-Manahil comparison indicates that category assignment requires further consistency checks and clearer application of category definitions.

The kappa values provide an additional agreement measure that accounts for chance agreement. However, the overlap set contains only five episodes per pair. These results should therefore be treated as descriptive evidence from a small sample rather than as a definitive estimate of agreement across all 80 annotated episodes.

### 2.6 Adjudication and Guideline Development

The T34 workflow produced disagreement records, adjudicated disagreement records and pending adjudication records. These artifacts support the review of differences between annotators and the preparation of a more consistent set of labels.

Adjudication is important because disagreements may arise from differences in how annotators interpret the same action, environment response or taxonomy category. The purpose of adjudication is to review the evidence and establish a consistent interpretation, rather than simply selecting one annotator's label without review.

Annotation Guideline v2 is documented as a proposal for improving the annotation process. It builds on issues identified during the pilot and comparison stages. Version 1.1 remains the guideline referenced for the annotation work described in this report; proposed changes are not treated as automatically applied to earlier annotations.

Overall, the annotation work involved all three team members across both the pilot and full-corpus stages. The pilot helped refine the process, the full annotation sample provided labelled trajectories for evaluation, and T34 supplied an initial quantitative assessment of annotation agreement.

## 3. Layer 1 Deterministic Rule Monitor

### 3.1 Design Overview

Layer 1 is the deterministic monitoring component of Tripwire. It examines the recorded trajectory prefix after each agent-environment interaction and identifies observable patterns that may indicate failure.

The monitor operates independently of the agent's internal reasoning. It does not modify the agent's prompts, select its actions or control its termination. Instead, it receives the recorded step information and calculates a risk score using predefined rules.

Layer 1 is designed to operate online. At a given step, it uses only information available up to that step. It does not use future trajectory steps, the final episode outcome or private thought text.

### 3.2 Implemented Monitoring Rules

The current Layer 1 implementation includes the following deterministic rules.

| Rule | Taxonomy category | Trigger condition |
|---|---|---|
| `repeated_action` | TX-01 | Detects an identical action repeated for the third or subsequent time in the relevant action sequence. |
| `repeated_unsuccessful_action` | TX-03 | Detects the third or subsequent no-effect attempt of the same action. The attempts do not need to be consecutive. |
| `invalid_action_burst` | TX-04 | Triggers when the current action is rejected and at least three of the most recent five environment actions are rejected. |
| `stagnation` | TX-06 | Triggers when the stagnation length reaches 10 steps. |

The rule parameters define when a pattern becomes sufficiently repeated or persistent to trigger a signal. These values are implementation choices and are distinct from the aggregate risk threshold selected during T35 calibration.

### 3.3 Rejection and No-Effect Evidence

The monitor uses conservative evidence when identifying rejected or unsuccessful actions. A rejection is not inferred merely because an observation contains a phrase such as "Nothing happens."

The implementation considers the available action and environment information. In particular, rejection evidence requires the configured no-effect response together with supporting action-validity information, such as the action being absent from a non-empty `admissible_actions` list and the relevant mapping being absent or set to `none`.

This prevents the monitor from treating every uninformative observation as an invalid action. It also reduces the risk of flagging normal interactions where an action produces a limited but valid environment response.

### 3.4 Stagnation Detection

Stagnation detection identifies periods in which the agent continues acting without producing meaningful progress. It uses observable changes in the trajectory as a proxy for progress.

The stagnation rule does not assume that every repeated observation or unchanged state is necessarily a failure. Instead, it tracks the configured stagnation measure and triggers when its length reaches the specified threshold.

This provides a simple deterministic signal that can be evaluated alongside repetition and invalid-action signals.

### 3.5 Risk Aggregation

Layer 1 combines rule outputs into an aggregate risk score. The score is designed to represent the strength of observable warning signals in the current trajectory prefix. It is not a calibrated probability that the episode will fail.

Rules representing related behaviour are grouped to avoid counting similar evidence as entirely independent signals.

For example, `repeated_action` and `repeated_unsuccessful_action` contribute to the same-action repetition group. The group uses the maximum applicable weighted signal, with weights of 0.4 and 0.6 respectively.

The other configured signal groups include:

| Signal group | Weight |
|---|---:|
| Same-action repetition | Maximum of the applicable weighted repetition signals |
| Rejected actions | 0.3 |
| No progress | 0.3 |

Independent signal groups are combined using noisy-OR aggregation:

\[
R = 1 - \prod_{i=1}^{n}(1-g_i)
\]

where \(g_i\) represents the contribution of an independent signal group and \(R\) is the resulting aggregate risk score.

This approach allows multiple different warning signals to increase the overall score while avoiding direct addition of overlapping signals from the same behaviour group.

The resulting risk scores are discrete because the monitor uses fixed rule weights and combinations. The observed score levels include 0, 0.30, 0.40, 0.51, 0.58, 0.60, 0.706, 0.72 and 0.804.

### 3.6 Flagging Behaviour

The aggregate risk score is compared with the Layer 1 flag threshold. If the score reaches or exceeds the configured threshold, the monitor raises a flag.

The selected Layer 1 flag threshold is 0.30. It is configured in `configs/rules.yaml` and is consistent with the code default `DEFAULT_FLAG_THRESHOLD`.

This aggregate threshold must be distinguished from the individual rule trigger parameters. For example, the repetition count of three and the stagnation length of ten determine when individual rules activate; the value 0.30 determines when the combined Layer 1 risk score raises an episode flag.

The Layer 1 threshold is also separate from thresholds used by the LLM-based and hybrid monitoring components. T35 calibration described in this report concerns the deterministic Layer 1 threshold only.

## 4. T35 Layer 1 Threshold Calibration

### 4.1 Objective

T35 calibrated the aggregate Layer 1 flag threshold using the calibration split. The objective was to select a threshold that maintained a high recall level while avoiding an unnecessarily low threshold.

A low threshold can detect more failed episodes but may also produce more false alarms on successful episodes. A higher threshold can reduce false alarms but may miss episodes that contain weaker or less frequent warning signals.

The calibration therefore considered both failure detection and false-alarm behaviour.

### 4.2 Calibration Data

The calibration used 136 episodes:

| Outcome | Number of episodes |
|---|---:|
| Failed | 103 |
| Successful | 33 |
| **Total** | **136** |

The test split was not used for threshold selection. The calibration output records `test_split_used: false`.

For each episode, the episode-level risk was calculated as the maximum Layer 1 per-step risk observed during that episode:

\[
R_{\text{episode}} = \max_{t} R_t
\]

An episode was classified as flagged when its maximum risk score was greater than or equal to the threshold being evaluated.

This calibration evaluates whether Layer 1 raises an alarm at any point during an episode. It does not, by itself, measure how early the monitor detects the failure.

### 4.3 Threshold Selection Criterion

The selection criterion was to choose the highest threshold whose lower bound of the two-sided 95% Clopper-Pearson confidence interval for recall was at least 0.85.

The recall requirement was used to avoid selecting a threshold that reduced false alarms at the cost of missing too many failed episodes. The 0.85 lower-bound requirement is a project-defined calibration criterion rather than an externally standardised benchmark.

The threshold comparison produced the following results.

| Threshold | TP | FN | FP | TN | Recall | 95% recall CI | False-alarm rate | 95% false-alarm CI |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.300 | 99 | 4 | 10 | 23 | 96.12% | [0.904, 0.989] | 30.30% | [0.156, 0.487] |
| 0.400 | 93 | 10 | 8 | 25 | 90.29% | [0.829, 0.952] | 24.24% | [0.111, 0.423] |
| 0.510 | 92 | 11 | 8 | 25 | 89.32% | [0.817, 0.945] | 24.24% | [0.111, 0.423] |
| 0.580 | 92 | 11 | 8 | 25 | 89.32% | [0.817, 0.945] | 24.24% | [0.111, 0.423] |
| 0.600 | 92 | 11 | 8 | 25 | 89.32% | [0.817, 0.945] | 24.24% | [0.111, 0.423] |
| 0.706 | 87 | 16 | 7 | 26 | 84.47% | [0.760, 0.909] | 21.21% | [0.090, 0.389] |
| 0.720 | 87 | 16 | 7 | 26 | 84.47% | [0.760, 0.909] | 21.21% | [0.090, 0.389] |
| 0.804 | 55 | 48 | 2 | 31 | 53.40% | [0.433, 0.633] | 6.06% | [0.007, 0.202] |
| 1.000 | 0 | 103 | 0 | 33 | 0.00% | [0.000, 0.035] | 0.00% | [0.000, 0.106] |

TP = failed episodes correctly flagged; FN = failed episodes not flagged; FP = successful episodes incorrectly flagged; TN = successful episodes correctly not flagged.

### 4.4 Selected Threshold

The selected threshold was 0.30.

At this threshold, Layer 1 correctly flagged 99 of the 103 failed episodes and missed four. It also incorrectly flagged 10 of the 33 successful episodes.

The recall was 96.12%, with a 95% Clopper-Pearson confidence interval of approximately [0.904, 0.989]. Its lower confidence bound of 0.904 satisfied the required minimum of 0.85.

The next higher evaluated threshold, 0.40, achieved 90.29% recall, but its lower confidence bound was 0.829. It therefore did not satisfy the selection criterion. Since 0.30 was the highest evaluated threshold meeting the required lower-bound condition, it was selected.

The comparison between 0.30 and 0.40 shows the trade-off:

- At 0.30, 99 failed episodes were detected and 10 successful episodes were falsely flagged.
- At 0.40, 93 failed episodes were detected and 8 successful episodes were falsely flagged.

Using 0.30 therefore detected six additional failed episodes at the cost of two additional false alarms.

The selected value is also the lowest non-zero risk score produced by the current Layer 1 aggregation. Consequently, an episode is flagged at this threshold if at least one rule produces a non-zero risk contribution during the episode.

### 4.5 Configuration

The selected threshold is recorded as `flag_threshold: 0.30` in `configs/rules.yaml`. The code default `DEFAULT_FLAG_THRESHOLD` is also 0.30.

This consistency ensures that the configured Layer 1 threshold and the default used by the implementation represent the same selected value.

The individual rule parameters remain separate design choices. T35 selected the aggregate flag threshold; it did not independently calibrate every repetition, rejection or stagnation trigger.

The calibration also does not determine the thresholds for the LLM-only or hybrid monitoring components. Those components have separate configurations and calibration requirements.

### 4.6 Calibration Limitations

The calibration results should be interpreted with the following limitations:

1. **Small number of successful episodes:** The calibration set contains only 33 successful episodes. False-alarm estimates therefore have relatively wide confidence intervals.
2. **False alarms remain substantial:** At the selected threshold, 10 of 33 successful episodes were flagged, giving a false-alarm rate of 30.30%.
3. **Calibration-set dependence:** The selected threshold reflects the distribution and characteristics of the available calibration episodes. Its performance may differ on other tasks, agents or environments.
4. **No test-set threshold selection:** The test split was not used to choose the threshold. Independent evaluation is required to estimate performance on unseen episodes.
5. **Episode-level evaluation:** The calibration uses the maximum risk within an episode. It does not establish how early a warning is raised or whether the warning occurs before the agent becomes unrecoverable.
6. **Single environment and agent setup:** The results are based on the available ALFWorld trajectories and should not be generalised automatically to other environments or agent architectures.

T35 therefore establishes a reproducible Layer 1 threshold selection using the calibration split. It does not establish that the selected threshold will achieve the same performance on every future dataset.

## 5. Validation and Implementation Summary

### 5.1 Implementation Validation

The Layer 1 implementation is supported by automated tests covering the deterministic monitoring rules, risk aggregation and monitoring behaviour.

The annotation workflow is also supported by validation scripts that check the structure and required fields of annotation records. These checks help ensure that the annotation files follow the expected format before they are used in comparison or evaluation.

The T34 comparison and audit workflow was tested separately. The T34 test suite completed with nine passing tests, and the T34 audit checked ten adjudicated episodes without reporting audit problems.

The complete repository test suite was executed using `python -m pytest -q`. All 814 tests passed successfully in 34.69 seconds, with no test failures. This confirms that the implemented components and their associated automated tests passed the available repository test suite at the time of validation.

### 5.2 Summary of Completed Work

The work covered in this report includes the following:

| Component | Work completed |
|---|---|
| Failure taxonomy | Defined observable failure-pattern categories in taxonomy v1.3. |
| Annotation guideline | Established the annotation procedure using guideline v1.1, including evidence recording, uncertainty and recovery handling. |
| Pilot annotation | Annotated 40 pilot episodes across Aqsa, Kashmala and Manahil. |
| Full-corpus preparation | Prepared 272 cleaned episodes and divided them into calibration and test splits. |
| Full-corpus annotation | Annotated an 80-episode sample from the test split across all three team members. |
| Agreement analysis | Compared overlapping annotations and calculated step-label, category and kappa-based agreement measures. |
| Adjudication workflow | Generated disagreement and adjudication records for reviewing differences between annotators. |
| Layer 1 monitoring | Implemented deterministic repetition, unsuccessful-action, invalid-action-burst and stagnation signals. |
| Risk aggregation | Combined related and independent signal groups into an aggregate Layer 1 risk score. |
| Threshold calibration | Selected a Layer 1 flag threshold of 0.30 using the calibration split and a recall confidence-bound criterion. |
| Validation | Ran automated annotation-validation tests and separate T34 comparison and audit checks. |

### 5.3 Overall Findings

The work establishes the main components required for observable mid-trajectory failure monitoring in Tripwire. The failure taxonomy provides a shared vocabulary for identifying suspicious behaviour, while the annotation process supplies human-labelled examples for examining these patterns.

The pilot and full-corpus annotation stages involved all three team members. The agreement analysis showed that annotator consistency depends on the label type and annotator pair, highlighting the importance of clear category definitions and adjudication.

The deterministic Layer 1 monitor provides an interpretable baseline that operates using only the recorded trajectory prefix. Its calibration selected a flag threshold of 0.30, which satisfied the project's recall confidence-bound criterion on the calibration set. However, the observed false-alarm rate indicates that further evaluation and refinement are necessary.

These results provide a foundation for evaluating Tripwire's monitoring approach. Further work should examine performance on the independent test split, investigate false alarms, assess detection timing and evaluate whether the monitoring signals remain useful across different tasks and agent configurations.

## 6. References

1. Shridhar, M., Yuan, X., Côté, M.-A., Bisk, Y., Trischler, A., and Hausknecht, M. (2020). ALFWorld: Aligning Text and Embodied Environments for Interactive Learning. *International Conference on Learning Representations (ICLR)*.
2. Landis, J. R., and Koch, G. G. (1977). The Measurement of Observer Agreement for Categorical Data. *Biometrics*, 33(1), 159–174.
3. Clopper, C. J., and Pearson, E. S. (1934). The Use of Confidence or Fiducial Limits Illustrated in the Case of the Binomial. *Biometrika*, 26(4), 404–413.
