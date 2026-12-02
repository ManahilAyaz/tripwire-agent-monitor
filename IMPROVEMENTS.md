# Tripwire: Improvement Ideas & Open Advice

A running list of suggestions from planning chats, to consider later.
Status: 🔲 not done · 🔄 in progress / requested · ✅ done · 💡 optional idea

_Last updated: 2026-11-27_

---

## 1. Project scope (FYP-II)

| # | Idea | Why | Status |
|---|---|---|---|
| 1.1 | **Correction layer**: when Tripwire raises an alarm, give the agent targeted feedback; compare success with vs without correction | Answers the "project is too simple" feedback; turns "detect" into "detect and fix". LivePlan got roughly +5 to +15 percentage points this way. | 🔄 Tasks T57–T62 added; **needs supervisor approval**, then update the proposal's Scope and Objectives (correction is currently listed as out of scope) |
| 1.2 | Run the correction experiment on ALFWorld **`valid_unseen` (134 games)** | The standard benchmark used by ReAct, Reflexion and RPMS, so results are directly comparable with papers | 💡 FYP-II |
| 1.3 | Test a **second environment** (WebShop / ScienceWorld) | Shows Tripwire isn't specific to ALFWorld; already on the future-work slide | 💡 |
| 1.4 | Monitor **more than one agent model** (e.g. Llama 8B + a larger model) | Shows Tripwire works across agents | 💡 |
| 1.5 | Reuse the removed "You are at / You are holding" line as **correction feedback** content | It helped the agent, so it belongs in the correction layer, not the baseline | 💡 FYP-II |
| 1.6 | Correction feedback must **never reveal the answer** (only use what the agent has done or seen) and be **capped** (e.g. 2 per episode) | Keeps the correction honest | 🔲 FYP-II design rule |

## 2. Agent & data collection

| # | Idea | Why | Status |
|---|---|---|---|
| 2.1 | Remove the **11 extra episodes** (4 pilot overlaps + 7 duplicate copies) → 272 unique; keep them in `_excluded/` with `EXCLUDED.md` | Pilot games were used for tuning; duplicates bias results | ✅ done (`data/raw/full/EXCLUDED.md`) |
| 2.2 | **Fix game sampling**: no replacement, fixed shuffled order saved to disk, so resuming never repeats a task | Needed for the correction runs (each test task exactly once) | ✅ done (`batch_runner.sequential_game_order`, `scripts/run_batch.py`) |
| 2.3 | **T28 splits**: 272 → 50/50 calibration/test, stratified by outcome, fixed seed | Honest tuning vs evaluation | ✅ done (`scripts/make_splits.py` → `data/splits/{calibration,test}_ids.txt`; 136/136, 103 failure + 33 success each) |
| 2.4 | Add a `--split` option (`train` / `eval_in_distribution` / `eval_out_of_distribution`) to `run_batch.py` | Needed for 1.2 | 💡 |
| 2.5 | `react_v3.1` is **frozen**. Any change becomes `react_v4` and requires new data. Never mix versions. | Consistent data | ✅ rule |
| 2.6 | Batch runner should print the **actual error**, not guess "Groq quota exhausted" | That message was misleading on Ollama | 🔲 |
| 2.7 | Commit the **`LLM_BASE_URL` / `LLM_API_KEY` patch** and `configs/agent_ollama.yaml`; update the model comment in `configs/agent.yaml` | The code that produced the data should be in the repo | 🔲 check |
| 2.8 | Update the **Qwen mentions** in Manahil's T01 script and the `docs/log_schema.md` example to `llama3.1:8b` | Consistency | 🔲 Manahil |
| 2.9 | Known small mapping miss: extra adjectives like "put **cool** bread 1…" aren't stripped | Rare (a handful in 1,718 steps); not worth a new version | ✅ accepted, note in report |
| 2.10 | Mapping threshold 0.8 was kept after adding text normalization | Decided from the "none" cases | ✅ |

## 3. Annotation

| # | Idea | Why | Status |
|---|---|---|---|
| 3.1 | Annotate **~100 from the test split** (+ ~25 double-labelled for Cohen's κ), keeping the success/failure mix | Matches the proposal (80–120, 25% double); the test split is where Tripwire is evaluated | 🔲 after T28 |
| 3.2 | Make the annotate tool **accept lowercase** category codes (`tx-04` → `TX-04`) | Avoids re-entering answers | 🔲 |
| 3.3 | Tool supports only **one pattern per episode**; consider adding multi-pattern support | Needed for recovered-then-failed episodes (guideline F.4) | 💡 |
| 3.4 | **Guideline v2 topics** (for Aqsa, T24):<br>• how to treat `think:` steps<br>• harmless actions undone immediately (lettuce, vase put back once): normal or TX-07 recovered?<br>• don't flag correct actions inside a loop; capture the loop via the TX-02 secondary<br>• may annotators use the new `admissible_actions` field as TX-04 evidence? | These cases came up while annotating; they need one team-wide rule | 🔲 bring to the review |
| 3.5 | 💡 Extra result: run an **LLM annotator** on the same trajectories and compare with the human labels | Supports the choice to label by hand (Who&When: AI found the failure step only 14.2% of the time) | 💡 |
| 3.6 | Keep the **pilot's 40 out of threshold tuning** (guideline E.2) | Avoids circular evaluation | ✅ rule |

## 4. For the report / defense

| # | Point to state | Status |
|---|---|---|
| 4.1 | Agent: Meta Llama 3.1 8B Instruct, 4-bit (Q4_K_M), served locally via Ollama on a Kaggle T4; runs locally for rate limits + reproducibility; Tripwire uses only the external trajectory | 🔲 |
| 4.2 | Prompts: original ReAct ALFWorld few-shot examples, matched to task type, updated to current `move X to Y` syntax; added: admissible-action list + verb-aware mapping (log mapping counts exact/alias/fuzzy/none) | 🔲 |
| 4.3 | Baseline: 22.5% pilot (9/40), 23.7% full corpus (67/283); compare with 7–8B papers (~18–36%) | 🔲 |
| 4.4 | ALFWorld's own 50-step cap ends episodes (same as ReAct's setup); failures all run to 50 steps, successes ~19 | 🔲 |
| 4.5 | Data: 272 unique trajectories from ALFWorld's train split, excluding pilot and ReAct example games | 🔲 |
| 4.6 | Comparable to AgentErrorBench (100 annotated ALFWorld trajectories) and Who&When (184 annotated traces) | 🔲 |
| 4.7 | Hand annotation: shared guideline, outcome hidden in Pass 1, 25% double-labelled with κ, uncertain cases reviewed (same recipe as Who&When / AgentErrorBench) | 🔲 |
| 4.8 | Stay **black-box**: don't read model hidden states even though the weights are local (that's Probe Cascade's approach) | ✅ rule |

## 5. Team & planning

| # | Idea | Status |
|---|---|---|
| 5.1 | Update **CLAUDE.md** to the new timeline (FYP-I 3 weeks / FYP-II 4 weeks) and PR plan | 🔲 |
| 5.2 | Add **FYP-II dates** to the timeline sheet once the semester start is known | 🔲 |
| 5.3 | Tell Aqsa the main failure modes for Layer 1: repeated invalid actions, no progress until the 50-step cap, cycles (take → put back → fail) | 🔲 |
| 5.4 | Manahil: re-run GRAPHECTORY/LANGUTORY + signal extractor on the Llama data (schema v1.5 has new fields) | 🔲 |
