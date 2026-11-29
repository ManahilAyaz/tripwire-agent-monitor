"""Signal extractor (T15): per-step FACTS for the rule monitor and the LLM monitor. No thresholds here.

Feed it the step lines of a prefix one at a time (docs/log_schema.md). It sees steps 1..k only.
Thresholds and alerts belong to the rule monitor (T10/T19, configs/rules.yaml). It uses `action`, `observation`,
`parse_ok`, `is_think` and (via GRAPHECTORY) `mapping`. It never reads `thought` (use of thought is still undecided).

Agent step = `parse_ok` true and not a think turn. Think turns and parse failures are not agent actions: they update
nothing, they do not break a run, and their StepSignals carries the running values forward unchanged.
Runs and cycle lengths are counted over agent steps, so a think turn between two identical actions does not break
the repeat. (docs/candidate_signals.md says runs need consecutive step numbers. With think turns that would break
runs. This module follows GRAPHECTORY's rule; the rule monitor owner must decide whether SIG-01 does too.)

Contract, by candidate signal (docs/candidate_signals.md):
  SIG-02  cycle_length          from GRAPHECTORY: agent actions since this action was last done.
                                None = first time (or not an agent step), 1 = same action twice in a row, 2 = A,B,A ...
  SIG-03  obs_run_length        consecutive agent steps with the same normalised observation (>= 1).
  SIG-04  no_effect             observation starts with a no-effect message (default: "nothing happens").
          no_effect_run         consecutive no_effect agent steps.
          no_effect_share_window  share of no_effect among the last `window` agent steps (None until a full window).
  SIG-05  unsuccessful_repeats_current  U(a_t): no-effect attempts so far of the current action (any distance apart).
          max_unsuccessful_repeats      max over actions of U(a).
  SIG-06  action_diversity_window  unique actions / window over the last `window` agent steps (None until a full window).
  SIG-07  stagnation_length     S_t: agent steps since the observation was last new. `initial_observation` counts as seen.
  extra   phase, phase_run_length   from LANGUTORY (letter of this line, length of the run of that letter).
Not provided: SIG-01 (rule monitor computes it), SIG-08/10 (Layer 2), SIG-09 (no tool fields),
SIG-11 (the step limit is not in the prefix).
"""
from __future__ import annotations

import re
from collections import Counter, deque
from dataclasses import dataclass

from tripwire.representation.graphectory import Graphectory
from tripwire.representation.langutory import NO_EFFECT_PREFIXES, Langutory


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


@dataclass(frozen=True)
class StepSignals:
    step: int
    is_agent_step: bool
    cycle_length: int | None
    obs_run_length: int
    no_effect: bool | None
    no_effect_run: int
    no_effect_share_window: float | None
    unsuccessful_repeats_current: int | None
    max_unsuccessful_repeats: int
    action_diversity_window: float | None
    stagnation_length: int
    phase: str
    phase_run_length: int


class SignalExtractor:
    def __init__(self, initial_observation: str | None = None, window: int = 5,
                 no_effect_prefixes: tuple[str, ...] = NO_EFFECT_PREFIXES) -> None:
        """`window` is W for SIG-04/SIG-06 (provisional, not validated). `initial_observation` comes from the
        prefix loader; if None, the first observation counts as new."""
        if window < 1:
            raise ValueError("window must be >= 1")
        self.window = window
        self._prefixes = tuple(_norm(p) for p in no_effect_prefixes)
        self.graph = Graphectory()
        self.lang = Langutory()
        self._seen: set[str] = {_norm(initial_observation)} if initial_observation is not None else set()
        self._last_obs: str | None = None
        self._obs_run = 0
        self._ne_run = 0
        self._ne_window: deque[bool] = deque(maxlen=window)
        self._act_window: deque[str] = deque(maxlen=window)
        self._unsucc: Counter[str] = Counter()
        self._stag = 0

    @classmethod
    def from_steps(cls, steps: list[dict], initial_observation: str | None = None, window: int = 5,
                   **kw) -> list[StepSignals]:
        ex = cls(initial_observation, window, **kw)
        return [ex.add_step(s) for s in steps]

    def add_step(self, step: dict) -> StepSignals:
        """Add the next step line. Returns the signals as of this step."""
        info = self.graph.add_step(step)          # also validates order and rejects a summary line
        phase = self.lang.add_step(step)
        cycle = ne = current_u = None
        if info.is_agent_step:
            obs = _norm(step["observation"])
            self._obs_run = self._obs_run + 1 if obs == self._last_obs else 1
            self._last_obs = obs
            ne = obs.startswith(self._prefixes)
            self._ne_run = self._ne_run + 1 if ne else 0
            self._ne_window.append(ne)
            self._act_window.append(info.action)
            if ne:
                self._unsucc[info.action] += 1
            self._stag = self._stag + 1 if obs in self._seen else 0
            self._seen.add(obs)
            cycle, current_u = info.cycle_length, self._unsucc[info.action]
        full = len(self._act_window) == self.window
        _, run = self.lang.current_run()
        return StepSignals(
            step=info.step, is_agent_step=info.is_agent_step, cycle_length=cycle,
            obs_run_length=self._obs_run, no_effect=ne, no_effect_run=self._ne_run,
            no_effect_share_window=sum(self._ne_window) / self.window if full else None,
            unsuccessful_repeats_current=current_u,
            max_unsuccessful_repeats=max(self._unsucc.values(), default=0),
            action_diversity_window=len(set(self._act_window)) / self.window if full else None,
            stagnation_length=self._stag, phase=phase, phase_run_length=run,
        )
