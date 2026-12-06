# T34: guideline changes applied and proposed (for guideline v1.2)

`docs/annotation_guideline.md` (v1.1) was NOT edited. Every annotation file and `validate_annotations.py` require `guideline_version` "1.1". The three T34 decisions below were applied to the 10 T34 episodes by `scripts/t34_adjudicate.py`. The team should fold them into a v1.2 text and bump the validator together.

| ID | Applied rule (T34 decision) | Where the v1.1 text is unclear | Suggested wording |
|---|---|---|---|
| G1 | Decision 1: a repeated no-effect action is TX-03 primary, TX-04 secondary. | D.2 lists "repeated action with no-effect reply: TX-03" and "invalid action: TX-04" with no rule for overlap. Annotators split (Aqsa TX-03; Kashmala and Manahil TX-04) on 69 steps (8 against Kashmala, 61 against Manahil). | "If the same normalized action gets a no-effect reply at least twice, the pattern is TX-03 and TX-04 is secondary. Use TX-04 as main only when no action is repeated." |
| G2 | Decision 2: `admissible_actions` is allowed as evidence for rejection. | Section A lists the annotator fields without `admissible_actions`, C.7 sends an unexplained no-effect step to `uncertain`, and `docs/taxonomy.md` section 2.3 already names `admissible_actions` as TX-04 evidence. | Add `admissible_actions` to the annotator fields (and to the annotator view). "An action absent from admissible_actions with a no-effect reply is a clear rejection." In the 10 T34 episodes this held for all 159 no-effect steps, and every other step was admissible. |
| G3 | Decision 3: FDFP of a TX-03 pattern is the 3rd consecutive unsuccessful attempt of the same action. | H.3 calls the third attempt a judgement. "Consecutive" is not defined. | "Count attempts of the same normalized action; a successful execution of that action resets the count. The FDFP is the step of the 3rd unsuccessful attempt. Other actions may lie between the attempts." Strict adjacency (3 identical steps in a row) would give an FDFP in 1 of 7 T34 TX-03 failure episodes. |
| G4 | Not decided by the team: TX-06 and TX-07 FDFP and floors stay judgement (TX-07: 2 consecutive unrelated actions; TX-06 FDFP 41 in ep_0237). | E.2 gives floors but no count for TX-06, and no rule for take-and-put-back of an unrelated object. | Decide a count for TX-06 and say whether take-and-put-back counts as unrelated. |
| G5 | Recovery break step must change the state or give new information (a rejected action does not). | F rule 2 says "does something different" without saying whether a rejected action counts. Aqsa/Kashmala differ by 1 step in ep_0273. | Add that sentence to F rule 2. |

Not changed and still open: L.1 (`thought`), L.2 (TX-99), L.3 (counts versus conditions).

## Added by the T34 audit

| ID | Applied rule | Suggested wording |
|---|---|---|
| G6 | Count attempts by the executed `action`, not by the logger field `normalized_action` (a fuzzy mapping that disagrees with the observation on 26 steps of the T34 episodes). | "Use `action`; confirm it against the observation text. Do not use `normalized_action` for repeat counts." |
| G7 | A pattern may carry TX-02 as a secondary category when a take / put-back or take-clean-move-put block repeats with identical observations (ep_0255 p1, ep_0080 p2). | D.3: "Add TX-02 as secondary when a block of different actions repeats with the same observations inside another pattern." |
| G8 | Accepted steps between rejected steps of a TX-03 pattern are `normal` (they have an effect); only rejected steps are members of the rejection pattern. Accepted unrelated handling goes to its own TX-07 pattern. | State this in D.5 or I. |
