# T34 Inter-Annotator Agreement: final report

Guideline: `docs/annotation_guideline.md` v1.1, plus three project decisions for T34 (section 2). The guideline file itself was not edited (see `docs/t34_guideline_change_proposal.md`).

## 1. Status

| Item | Status |
|---|---|
| Aqsa independent first pass, 10 episodes | Done, archived unchanged in `original_pass1/` |
| Aqsa vs Kashmala (5 episodes), independent | Done, 89 disagreement records |
| Aqsa vs Manahil (5 episodes), independent | Done, 102 disagreement records |
| Adjudication of all 191 records | Done by one reviewer (Claude) under decisions 1-3; no human second review |
| Adjudicated final labels, 10 episodes | Done, `data/annotations/adjudicated/full/` |
| Aqsa files revised to the final labels | Done, `data/annotations/aqsa/full/t34/` |
| Guideline v1.2 text | Not written; proposal only |

The two pairwise comparisons are kept separate and are not pooled.

## 2. Decisions applied

1. TX-03 is primary for a repeated no-effect action; TX-04 is secondary. A pattern with no repeated action would be TX-04 primary (none occurred).
2. `admissible_actions` is evidence. Checked on all 432 steps of the 10 episodes: all 159 "Nothing happens." steps have an action that is absent from the list, and all 273 other steps have one that is present. So every no-effect step is a clear rejection, and all `uncertain` steps with an unexplained no-effect reply were resolved. No `uncertain` step remains.
3. FDFP of a TX-03 pattern = the 3rd consecutive unsuccessful attempt of the same normalized action. Interpretation used: attempts of the same action, where a successful execution of that action resets the count and other steps may lie between. Strict adjacency (3 identical steps in a row) gives an FDFP in only ep_0148 (step 26) of the 7 TX-03 failure episodes, so it was not usable. Step-level labels follow: suspicious before the FDFP, failure_related from it.

Other conventions: one rejection pattern per episode (a gap filled by off-task or take-and-put-back steps is not a recovery); decisions 1-3 do not cover TX-06, TX-07 and TX-02, which stay judgement (TX-07 floor: 2 consecutive unrelated actions; a single unrelated pick-up is normal).

## 3. Files

| Path | Content |
|---|---|
| `data/annotations/aqsa/full/t34/original_pass1/ep_XXXX.jsonl` | Aqsa independent first pass (10 files, byte-identical to the first delivery) |
| `data/annotations/aqsa/full/t34/ep_XXXX.jsonl` | Aqsa files revised to the final labels (10 files) |
| `data/annotations/adjudicated/full/ep_XXXX.jsonl` | Adjudicated final (10 files, `annotator` = adjudicated) |
| `data/annotations/manahil/full/` | Manahil originals, 5 files, copied unchanged from her upload |
| `results/t34/agreement_aqsa_vs_kashmala.json`, `agreement_aqsa_vs_manahil.json` | Independent pass-1 agreement |
| `results/t34/disagreements_aqsa_vs_*.jsonl` | 89 and 102 disagreement records as found (resolution null) |
| `results/t34/adjudicated_disagreements_aqsa_vs_*.jsonl` | The same records with `resolution`, `resolved_by`, `guideline_change_needed` and the evidence |
| `results/t34/agreement_vs_adjudicated.json` | Supplementary: each original vs the final |
| `results/t34/aqsa_t34_manifest.json` | File list with checksums |
| `scripts/t34_compare.py`, `scripts/t34_adjudicate.py` | Comparison and adjudication (read raw and annotations only) |

Groups, from the repo: Kashmala set = ep_0168, ep_0214, ep_0237, ep_0255, ep_0273. Manahil set = ep_0080, ep_0110, ep_0136, ep_0148, ep_0257 (ep_0257 is Manahil's and ep_0168 is Kashmala's, the reverse of the original task note).

## 4. Independent agreement (Aqsa pass 1, made before the decisions)

Annotator A = aqsa, B = other. Units: every environment step of the episodes (think turns excluded); an unlisted step is normal (`all_steps_reviewed` true in all files). Kappa re-derived by hand from the confusion matrices.

| Measure | vs Kashmala (5 ep) | vs Manahil (5 ep) |
|---|---|---|
| Step units | 224 | 208 |
| Episode label agreement | 5/5 | 5/5 |
| Step label agreement | 149/224 = 66.52% | 184/208 = 88.46% |
| Cohen's kappa, 4 labels | 0.4886 | 0.8024 |
| Flagged vs normal: agreement / kappa | 76.79% / 0.5341 | 96.63% / 0.9326 |
| Category, steps both flagged | 80/88 = 90.91% | 26/101 = 25.74% |
| FDFP exact / within 1 / within 2 | 0/4, 0/4, 1/4 | 2/4, 2/4, 2/4 |

Per episode, step label agreement: Kashmala set ep_0168 76.0%, ep_0214 87.5%, ep_0237 24.0%, ep_0255 92.0%, ep_0273 64.0%. Manahil set ep_0080 90.0%, ep_0110 74.0%, ep_0136 100%, ep_0148 98.0%, ep_0257 90.0%.

These are the valid agreement figures. They reflect disagreements that existed before decisions 1-3, for example TX-03 vs TX-04 (69 steps) and `uncertain` steps. Agreement after the decisions was not measured independently, because the annotators did not re-annotate.

## 5. Adjudication

All 191 records have a resolution (0 null), `resolved_by` = adjudication, and the evidence in `note`. The resolution matches: Aqsa pass 1 in 68 of 89 (Kashmala set) and 84 of 102 (Manahil set); the other annotator in 18 and 16; neither in 3 and 2. The five "neither" records: ep_0255 step 30 (normal/uncertain -> failure_related: clear rejection, past the FDFP), ep_0273 step 8 (uncertain/suspicious -> normal: single pick-up), ep_0273 FDFP (41 and 20 -> 27), ep_0110 steps 25 and 28 (failure_related/normal -> suspicious: the TX-07 pattern recovered at 41, so it has no FDFP).

Main outcomes:

- ep_0237: Kashmala's TX-06 on steps 1-9 and 13-37 is not upheld: each of those steps opens or visits a receptacle for the first time, so new information is gained. TX-06 starts at step 38.
- ep_0214, ep_0148, ep_0257, ep_0110: TX-03 primary with TX-04 secondary (decision 1).
- ep_0080: Manahil's single TX-07 pattern is split: accepted kettle/pot handling stays TX-07 (FDFP 8), rejected heat/move commands become TX-03 (FDFP 14).
- ep_0168: Kashmala's TX-07 on the pencil and box pick-ups is upheld (Aqsa had `uncertain`), as two recovered patterns; her FDFP 18 becomes 23.
- FDFP now follows decision 3 everywhere: ep_0255 17 (Kashmala 15), ep_0257 17 (Manahil 13), ep_0110 32 (Manahil 32, Aqsa 37 then 13), ep_0148 24, ep_0168 23, ep_0273 27, ep_0080 14 (TX-07 gives 8, the episode's earliest).

Final per episode:

| Episode | Outcome | Patterns | Step records | Aqsa labels changed pass 1 -> final |
|---|---|---|---|---|
| ep_0080 | failure | p1 TX-03 FDFP 14; p2 TX-07 FDFP 8 | 33 | 1 of 50 |
| ep_0110 | failure | p1 TX-03 FDFP 32; p2 TX-07 recovered 41 | 23 | 13 of 50 |
| ep_0136 | success | none | 0 | 0 of 8 |
| ep_0148 | failure | p1 TX-03 FDFP 24 | 21 | 1 of 50 |
| ep_0168 | failure | p1 TX-03 FDFP 23; p2, p3 TX-07 recovered 4 and 17 | 34 | 6 of 50 |
| ep_0214 | success | p1 TX-03 recovered 23 (provisional) | 9 | 3 of 24 |
| ep_0237 | failure | p1 TX-06 FDFP 41 | 13 | 1 of 50 |
| ep_0255 | failure | p1 TX-03 FDFP 17 | 28 | 1 of 50 |
| ep_0257 | failure | p1 TX-03 FDFP 17 | 30 | 1 of 50 |
| ep_0273 | failure | p1 TX-03 FDFP 27; p2 TX-07 recovered 28; p3 TX-02 FDFP 46 | 26 | 8 of 50 |

Supplementary, not independent (the final labels come from one reviewer): step label agreement of each original with the final: Aqsa pass 1 397/432 = 91.90% (kappa 0.869, FDFP exact 6/8), Kashmala 166/224 = 74.11% (kappa 0.591, FDFP exact 0/4), Manahil 198/208 = 95.19% (kappa 0.918, FDFP exact 3/4).

## 6. Validation actually run

- `python scripts/validate_annotations.py`: 115 files checked, 0 problems (includes the 10 pass-1 originals, 10 revised, 10 adjudicated, Kashmala and Manahil files).
- Independent re-implementation of decisions 2 and 3 against the final files: 0 problems; revised Aqsa files equal the adjudicated content (annotator and notes differ only).
- Pass-1 comparison outputs regenerated from the archive: byte-identical to the first run.
- Original files: all 517 files present before this work were unchanged except two `.pytest_cache` files rewritten by test runs.
- `python -m pytest -q`: 750 passed, 5 skipped, 1 failed. The failure is `tests/test_annotations_full.py::test_every_assigned_episode_is_annotated[manahil]`: Manahil has 27 assigned episodes and only these 5 files exist, so 22 are missing. It cannot be fixed until her other files are provided; the test was not edited. (Earlier runs also failed 2 runner tests because `openai` was not installed in the sandbox; installing it fixed them.)

## 7. Unresolved issues and limits

- The adjudication was done by one reviewer, the same model that produced Aqsa's annotations, and it upheld Aqsa pass 1 in most records. No human reviewer or third team member checked it (section J step 4 is not met in a strict sense). A human review of the 5 "neither" records, the TX-06/TX-07/TX-02 FDFPs and ep_0237 is advisable.
- "Consecutive" in decision 3 is an interpretation (section 2). A different reading changes the FDFPs.
- TX-06, TX-07 and TX-02 FDFPs are judgement (ep_0237 step 41, ep_0273 step 46, ep_0080 step 8).
- Annotation files still say `guideline_version` "1.1" although decisions 1-3 are not in that text.
- Each overlap has only 5 episodes; ep_0237 alone has 38 of the 75 Kashmala step-label disagreements and ep_0136 adds 8 trivial steps to the Manahil set. Figures are descriptive. No target value exists in the guideline.
- Kashmala and Manahil recorded no step notes, so their reasoning was not available.
- The independent pass-1 agreement was measured before the decisions; post-decision agreement is only the supplementary comparison with the adjudicated labels.
- Manahil's other 22 assigned episodes are not in the repo (see the failing test).

## 8. Reproduce

```
python scripts/t34_compare.py kashmala
python scripts/t34_compare.py manahil
python scripts/t34_adjudicate.py build      # refuses to run without the pass-1 archive
python scripts/t34_adjudicate.py records
python scripts/validate_annotations.py
```

## 9. Audit addendum (T34 final audit)

All 10 episodes were re-checked against the raw trajectories with an independent script (`scripts/t34_audit.py`, which does not import the build script). Section 6 above is superseded by the test results below.

- Corrected: secondary category TX-02 added to ep_0255 p1 (take-clean-move-put block repeats with identical observations at steps 7-10, 24-27, 42-45) and to ep_0080 p2 (take / put-back of the same object repeats with identical observations). Notes extended for ep_0110, ep_0168, ep_0273 with the cause of the rejected attempts (hands full, wrong location, object never present). No step label, FDFP, recovery step or main category changed: the audit reproduced all of them from raw.
- Found and documented: the logger field `normalized_action` is a fuzzy mapping and differs from the executed `action` on 26 steps of these episodes (for example ep_0110 step 25: action "take vase 2 from cabinet 13", normalized "take plate 1 from cabinet 3", observation confirms the vase). All T34 counting (decisions 2 and 3) uses `action`. Counting with `normalized_action` would move ep_0110's FDFP from 32 to 36.
- Regenerated: adjudicated and revised Aqsa files, `adjudicated_disagreements_*.jsonl` (191 records, 0 null), `agreement_vs_adjudicated.json`, manifest checksums. Pass-1 comparison outputs (`agreement_aqsa_vs_*.json`, `disagreements_aqsa_vs_*.jsonl`) were regenerated and are byte-identical to the previous run. `adjudication_pending_*.jsonl` (written by `t34_compare.py`) are now included.
- Tests actually run: `tests/test_t34.py` 9 passed. Full suite (`PYTHONPATH=src python -m pytest -q`): 785 passed, 1 skipped, 2 failed. The 2 failures are `tests/test_annotations.py::test_only_assigned_pilot_episodes_are_annotated[manahil]` and `::test_every_pilot_file_passes_the_validator[manahil]`; both concern Manahil's pilot file `ep_0028.jsonl` (annotator "M1", duplicated steps), are not T34 files and were not edited. `scripts/validate_annotations.py`: 138 files checked, 28 problems, all in that same ep_0028 file; every T34 file is OK.
