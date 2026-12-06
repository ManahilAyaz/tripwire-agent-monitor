# Tripwire: mid-trajectory failure detection for LLM agents

Tripwire watches an LLM agent (ReAct, Llama 3.1-8B via Groq) while it works on long-horizon ALFWorld
household tasks, and flags the earliest sign that the episode is heading toward failure - using only
externally observable behaviour (actions, observations, timing), no training and no model internals.

## Why

Long-horizon LLM agents fail in ways that are often visible well before the episode ends - looping on the
same action, repeating the same failed action, or making no measurable progress - but nothing watches for
this live. Tripwire is a lightweight, black-box monitor that sits alongside an existing agent and raises an
alarm as soon as the trajectory looks like it's going wrong, without touching the agent's own prompting or
model choice.

## Architecture

```
Layer 1 (rule-based, every step)          Layer 2 (Gemini, called selectively)        Fusion
──────────────────────────────            ──────────────────────────────────         ──────────────
repeated actions                                                                      combines Layer 1's
repeated failures/invalid actions   -->    called only when Layer 1 flags       -->    risk + Layer 2's
stagnation / no progress                   (hybrid) or on a fixed periodic             verdict into one
                                            schedule (llm_only ablation)                score + alarm
```

Three evaluated configurations (`fusion.py`):
- **rule_only** - Layer 1 alone, no LLM calls.
- **hybrid** - Layer 1 scores every step; Layer 2 is called only on the step Layer 1 flags (`on_flag`
  trigger, cooldown + per-episode cap), fused into one risk score.
- **llm_only** - an ablation that ignores Layer 1 entirely; Layer 2 is called on a fixed periodic schedule
  (`trigger.periodic_every_steps`), unconditionally.

## Quickstart

```bash
git clone https://github.com/ManahilAyaz/tripwire-agent-monitor.git && cd tripwire-agent-monitor
pip install -r requirements.txt && pip install -e .
cp .env.example .env        # add GROQ_API_KEY / GEMINI_API_KEY (never commit .env)
pytest
```

### Running the live demo

`scripts/demo.py` needs ALFWorld, which does **not** run natively on Windows - use WSL2, Colab, or the
provided Kaggle notebook:

```bash
python scripts/demo.py --mode {rule_only,hybrid,llm_only} --episode-id ep_demo_0001
```

`notebooks/run_demo_kaggle.ipynb` sets up Ollama (Llama 3.1 8B) + ALFWorld + Gemini on a Kaggle T4 GPU and
runs all three modes end to end; `notebooks/run_demo_kaggle_outputs.ipynb` is a saved, already-executed run
with real output (see [T40](#t40-live-demo) below). Trajectories land in `data/results/` /
`results/raw/` as JSONL.

## Repo layout

| Path | Contents |
|---|---|
| `src/tripwire/env/`, `agent/` | ALFWorld wrapper, ReAct agent, Groq client |
| `src/tripwire/trajectory/` | JSONL trajectory logger, schema |
| `src/tripwire/runner/` | batch runner, live hook, overhead counter |
| `src/tripwire/representation/` | GRAPHECTORY (state/action graph) and LANGUTORY (text-pattern) views |
| `src/tripwire/signals/` | per-step feature extraction from both representations |
| `src/tripwire/monitors/` | `rules.py` (Layer 1), `llm_monitor.py` (Layer 2), `fusion.py`, `trigger.py` |
| `src/tripwire/eval/` | metrics (P/R/F1, localization), calibration, agreement |
| `src/tripwire/baselines/` | post-hoc failure attribution baseline |
| `configs/` | `agent.yaml`, `rules.yaml`, `llm_monitor.yaml`, `experiments/{rule_only,hybrid,llm_only}.yaml` |
| `docs/` | setup guide, log schema, taxonomy, annotation guideline, calibration write-ups |
| `scripts/` | batch running, validation, splitting, calibration, evaluation, overhead, demo |
| `data/` | `raw/{pilot,full}` trajectories, `annotations/{aqsa,kashmala,manahil}/{pilot,full}`, `splits/` |
| `results/` | `calibration/`, `test_eval/` - committed metrics and thresholds (raw per-run output is gitignored) |
| `notebooks/` | Colab/Kaggle setup, corpus generation, pilot batch, demo (+ an executed-outputs copy) |
| `report/` | FYP report chapters |
| `tests/` | one test file per module above |

## FYP-I: what's done

**Setup, agent, logging (W1)**
- ALFWorld + Llama-3.1-8B-via-Groq ReAct agent, with retries/backoff on rate limits and a max-step cap.
- Full JSONL trajectory logger to a shared schema (`docs/log_schema.md`): one line per step, one episode
  summary line, externally observable fields only (no hidden state).
- Resumable batch runner (skips already-saved episode IDs, since the Groq free tier interrupts long runs).
- GRAPHECTORY (NetworkX state/action graph) and LANGUTORY (text-pattern) trajectory representations, plus
  a per-step signal extractor over both.

**Failure taxonomy, annotation, Layer 1 (W1-W2)**
- Failure taxonomy (now v1.3) of observable ALFWorld failure categories, later cross-checked against
  AgentErrorTaxonomy.
- Annotation guideline v1 -> v2 (revised from pilot disagreements), used to hand-annotate episodes with a
  failure label and first defensible failure point (FDFP).
- Pilot batch (3 annotators, ~28 episodes) and then the **full corpus, all three annotators, 80 annotated
  episodes** (`data/annotations/{aqsa,kashmala,manahil}/full/`).
- Layer 1 rule monitor: repeated actions, repeated failures/invalid actions, stagnation/no-progress checks,
  combined into one per-step rule risk score and flag, with unit tests on synthetic trajectories.
- Full corpus generated (100-300 trajectories), validated, and split into calibration/test sets with a
  fixed seed, stratified by outcome.

**Layer 2, evaluation module (W2-W3)**
- Layer 2 LLM semantic monitor prototype (Gemini, prefix-only prompt).
- Evaluation module: precision/recall/F1, step localization, latency, false-alarm rate
  (`tripwire.eval.metrics`).
- Live hook: Layer 1 runs after every agent step (basis for the FYP-I demo and later the full hybrid demo).

## FYP-II work already done (ahead of the W1-W2 schedule)

- **Fusion + trigger** - `on_flag` trigger (Layer 2 called only when Layer 1 flags) and hybrid risk-score
  fusion with an alarm threshold.
- **Full-corpus annotation completed** - all three annotators' thirds merged (80/80 planned full-corpus
  episodes annotated).
- <a id="t35"></a>**T35: threshold calibration** - Clopper-Pearson calibration on the calibration split.
  Hybrid's `alarm_threshold` is calibrated at **0.920** (Youden's J; the proposal's <=10% false-alarm
  target at 95% CP confidence was infeasible at this split size). `llm_only_threshold` was **fixed at 0.5
  in advance, not calibrated** - its own calibration-split collection kept hitting Gemini free-tier quota
  limits across three different API keys; see `docs/t35_llm_only_calibration.md` and
  `docs/t35_hybrid_calibration.md`.
- <a id="t38"></a>**T38/T39: test-split evaluation + overhead** - rule_only, hybrid and llm_only all run on
  the full 136-episode test split, scored both by outcome (proxy, all 136) and by the 80 annotated
  episodes (proper FDFP localization). See [Results](#results-t38) below.
  `docs/t38_t39_test_split_eval.md` has the full write-up, including a real bug found and fixed along the
  way: Gemini's free tier enforces a separate per-minute rate limit in addition to its daily quota, which
  an earlier version of the collection script misclassified as an unrecoverable daily-quota stop.
- <a id="t40-live-demo"></a>**T40: live demo** - `scripts/demo.py` runs any of the three modes live, with
  a Kaggle notebook (Ollama + ALFWorld + real Gemini calls) as the sanctioned way to run it off Windows.
  Verified end to end: 5 episodes (1 rule_only, 3 hybrid, 1 llm_only), real alarms raised in every mode,
  real Layer 2 verdicts returned, zero crashed episodes.
- Taxonomy cross-checked against AgentErrorTaxonomy, with its own test coverage.
- Groundwork for inter-annotator agreement: a stratified double-annotation overlap sampler
  (`eval/agreement.py`) for Cohen's kappa - the kappa computation/report itself is still open (see below).

<a id="results-t38"></a>
## Results so far (T38, 2026-12-06, 80-episode annotated ground truth)

| mode | outcome recall | outcome false-alarm | annotated recall | annotated false-alarm | mean abs step shift |
|---|---|---|---|---|---|
| rule_only | 0.922 | 0.242 | 0.917 | 0.200 | 6.23 |
| hybrid | 0.913 | 0.212 | 0.917 | 0.200 | 7.15 |
| llm_only | 0.951 | 0.242 | 0.967 | 0.150 | 6.04 |

llm_only looks strongest here, but its threshold was fixed in advance rather than calibrated - read this
as "0.5 happened to land in a good spot on this split," not a validated choice.

**T39: monitoring overhead** (projected paid-tier cost; everything so far ran free, $0 actually billed)

| mode | real Layer 2 calls | projected cost |
|---|---|---|
| rule_only | 0 | $0 |
| hybrid | 864 | $0.5407 |
| llm_only | 1736 | $0.8394 |

Full numbers: `results/test_eval/t38_<mode>_test_eval.json`, `results/test_eval/t39_overhead.json`.

## FYP-II: what's left

The correction layer is FYP-II's main new contribution (detection only so far; nothing intervenes yet):

- **Correction layer** - category-specific feedback generation from the alarm's failure category
  (Gemini), feedback templates per category (loop, invalid action, stagnation), and an intervention hook
  that injects feedback when the alarm fires (capped per episode).
- **With-correction vs no-correction experiment** on the test split, plus a generic-vs-category-specific
  feedback ablation.
- **Post-hoc failure attribution baseline** (Layer 1 did not run live) - for comparison against Tripwire's
  live detection.
- **Inter-annotator agreement** - finish the double-annotation pass and report Cohen's kappa (sampler is
  built; the actual double-annotated labels and kappa number are not yet in).
- **Full metrics + ablation tables, plots** (AUROC/PR curves) across all three modes and, once it exists,
  with/without correction.
- **False positive / negative analysis by failure category.**
- Report chapters, final presentation, rehearsal, and the FYP-II defense.
- Demo polish (backup video) and a tagged, reproducible code release.

## Timeline

### FYP-I (completed)

| Week | Dates | Theme |
|---|---|---|
| W1 | Nov 16-22 | Setup, agent, logging, representations, taxonomy v1, annotation guideline v1, Layer 1 rule checks start |
| W2 | Nov 23-29 | Signal extractor, eval module, Layer 1 combined + rule checks finished, pilot annotation (3 batches), full corpus generation started |
| W3 | Nov 30-Dec 6 | Layer 2 prototype, live Layer 1 hook, corpus validated + split, guideline v2, FYP-I report + defense |

### FYP-II (in progress)

| Week | Theme | Status |
|---|---|---|
| W1 - Integration | `on_flag` trigger, hybrid fusion + alarm, full-corpus annotation, T35 calibration, live demo | **Done** |
| W2 - Correction + experiments | T38/T39 test-split eval + overhead, correction layer (feedback + intervention hook), double-annotation + kappa, taxonomy cross-check | T38/T39/taxonomy done; correction layer and kappa not started |
| W3 - Evaluation | Full metrics/ablation tables, plots, with/without-correction experiment, FP/FN analysis, demo polish + reproducibility README | Not started |
| W4 - Report + defense | Final report, presentation, proofreading, rehearsal, FYP-II defense | Not started |

Per-task detail (owner, hours, dependencies) is tracked in the team's weekly task plan
(`Tripwire FYP Weekly Task Plan - Complete.csv`), task IDs T01-T68.

## Known limitations / open items for FYP-II

- **llm_only's threshold is uncalibrated** - fixed at 0.5 in advance because its calibration-split
  collection repeatedly hit Gemini free-tier quota across three API keys. A real calibration run (once
  quota allows finishing collection) could move it either way.
- **Annotation coverage on the test split is partial** - 80 of 136 episodes have a real human annotation;
  the rest are scored outcome-only (no localization).
- **Cohen's kappa not yet computed** - the double-annotation overlap sample exists, but the labels and the
  final agreement number are still open.
- **Token counts in the T39 cost estimate are approximate** (~4 chars/token), not the API's own usage
  metadata, which was never captured in the verdict log.
- **No correction/intervention yet** - Tripwire currently only detects and alarms; it does not act on the
  agent.

## Team workflow

See [docs/branching_rules.md](docs/branching_rules.md). One commit per task ID, one PR per week minimum,
never push to `main` directly.

## Team

Manahil Ayaz, Kashmala Saghar, Aqsa Zaib; Supervisor: Dr. Fahad Sherwani, FAST-NUCES Karachi.
