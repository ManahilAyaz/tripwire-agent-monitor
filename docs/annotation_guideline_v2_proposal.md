# Annotation Guideline v2: proposed changes (T24, preparation only)

Status: PROPOSAL by Aqsa Zaib. Nothing in this file is agreed by the team or the supervisor. The current guideline stays `docs/annotation_guideline.md` (v1.1) until the team agrees. This file is not the finished v2.

## 1. What this is based on, and what is missing

- Based on: my own annotation of pilot episodes 15 to 27 (T23, `data/annotations/aqsa/`): 574 environment actions, 220 of them answered with "Nothing happens.", 176 steps labelled `failure_related`, 59 `suspicious`, 7 `uncertain`. These are counts of my own labels, not a measure of quality.
- Missing: the annotations of batch 1 (episodes 1-14, Kashmala, T25) and batch 3 (episodes 28-40, Manahil, T18). Without them nothing here comes from a disagreement.
- No disagreement can be measured from the three batches alone. The batches are disjoint: each pilot episode is annotated by exactly one person. Agreement needs an overlap (for example every annotator also labels a few episodes from another batch). This is a decision for the team (see section 4).
- Therefore: no agreement figure and no disagreement example is given here. Every item below is a PROPOSED change that came up while I annotated, not an agreed one.

## 2. Proposed changes (all PROPOSED, none agreed)

| ID | Section | Proposed change | Why (from my annotation) |
|---|---|---|---|
| P1 | C rule 7, D | Allow annotators to use `admissible_actions` and `mapping` (schema v1.5) as evidence of environment rejection. Rejected = `parse_ok` true, the sent action is not in `admissible_actions`, `mapping` is `none`, and the reply is "Nothing happens.". A "Nothing happens." on an admissible action stays "valid command, no visible effect". | v1.1 predates these fields. Read strictly, rule 7 makes almost every rejection `uncertain`: 220 of 574 steps in my batch were answered "Nothing happens.". I used the admissibility evidence in all 13 files (stated in each episode note). In this data every "Nothing happens." coincided with a not-admissible action, so the change would not alter my labels, but it makes the evidence explicit. |
| P2 | D | Add a rule for choosing between TX-03 and TX-04: if one command is repeated and dominates the rejections, main category TX-03; if the rejected commands are mostly different, main category TX-04; list the other as secondary. | I used this rule (TX-04 in ep_0016, 0025, 0026; TX-03 in ep_0015, 0017, 0018, 0019, 0020, 0022, 0027). In several episodes both fit and a second annotator could choose differently. |
| P3 | E.1 | State how the "third attempt" for TX-03 is counted: the third no-effect attempt of the same normalized action anywhere in the prefix, taking the earliest action that reaches three. For TX-04: the third rejected action within six steps. | I used these two readings for the first defensible failure point (FDFP) in 10 episodes. v1.1 gives a floor and a judgement condition but not a counting rule. This is a counting convention for annotators and is not meant to copy the detector thresholds (guideline E.2); the team should decide whether numbers belong here at all. |
| P4 | C, I | Say that think turns (`is_think` true) are never annotated and are skipped when judging "consecutive" or "within six steps". | ep_0024 and ep_0026 contain think turns. `scripts/validate_annotations.py` rejects annotations of think turns. |
| P5 | I | A step belongs to at most one pattern. When two patterns overlap in time, rejected steps go to the TX-03/TX-04 pattern and effective off-task steps go to TX-07 or TX-06. | ep_0016 and ep_0019 have a TX-07 pattern and a TX-03/TX-04 pattern at the same time. |
| P6 | E.1 (TX-07) | A single pick-up of a wrong or similar object (cup for mug, tissuebox for toiletpaper, bowl, fork, laptop) is `uncertain` with `insufficient_evidence`. TX-07 needs two consecutive unrelated steps, and "unrelated" must be explained in the note. | ep_0015 step 7, ep_0018 step 2, ep_0019 step 25, ep_0022 step 11. |
| P7 | E.1 (TX-06), F | Count environment actions, not step numbers, for TX-06 and for the "next 3 available steps" in recovery. Say whether the bar is in actions. A change of behaviour in the last fewer-than-3 steps of a failing episode, without progress, stays unrecovered. | ep_0024 (TX-06 borderline: 7 actions in 11 step numbers) and ep_0027 (steps 44-50). |
| P8 | A, L | Adopt `scripts/annotation_view.py` as the annotator view: pass 1 shows no outcome and no `thought`, pass 2 (`--reveal-outcome`) shows the raw outcome and the mapped label. | Gives a concrete answer to open decision L.4 and keeps the `thought` decision (L.1) open. |
| P9 | I | Fix one annotator ID convention. v1.1 says `A1`; the proposed folder layout uses the annotator's name. I used `aqsa` for both folder and `annotator`. | The validator checks that the two match. |
| P10 | I | Keep one annotation file per episode and use `scripts/validate_annotations.py` before committing. | It checks the v1.1 rules (outcome mapping, FDFP only in failure episodes, recovery fields, think turns). It cannot judge whether a label is right. |

## 3. Cases I found hard (examples for the review, not disagreements)

| Episode | Question | What I did |
|---|---|---|
| ep_0016 | Is the FDFP of the TX-04 pattern step 18 (third rejection within six steps) or step 43 (identical command repeated)? | Step 18; open judgement, noted in the file. |
| ep_0019 | Is cooling a lettuce in a "cool a mug" task TX-07 from step 30, or only a detour? | TX-07 with FDFP 30 (two consecutive unrelated steps); steps 25 and 26 `uncertain`. |
| ep_0024 | Is steps 45-54 stagnation or normal search for the second mug? Is taking the mug back at step 55 an undo? | TX-06 with FDFP 54 (borderline), step 55 `uncertain`. |
| ep_0027 | Did the agent recover in steps 44-50 (no rejections)? | No: it still holds the fork and has no ladle, so the pattern continues to step 50. |

## 4. Needed before this can become v2

1. The T18 and T25 annotation files (and any overlap sample) so that real disagreements can be compared and listed.
2. A team decision on whether to add an overlap round, and on the items in section 2.
3. The open decisions already listed in guideline section L (`thought`, parse failures, counts versus conditions, annotator view, file layout).

After that, v2 can be written from the agreed items, with an agreed/proposed column in the change summary.
