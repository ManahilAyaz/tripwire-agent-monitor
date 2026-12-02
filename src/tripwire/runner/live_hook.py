"""Live Layer 1 hook (T26): runs Layer 1 after every agent step while an episode is still running.

Wire this in as `on_step` for `agent.react_agent.run_episode` to get a running risk score and
flag as the agent plays, instead of only being able to evaluate a finished (or on-disk,
partially written) trajectory file via `monitors.layer1.evaluate_prefix`. Nothing here touches
disk - the hook only ever sees the prefix the runner itself has produced so far, which already
satisfies log_schema.md's no-leak rule: there's no `outcome` to leak yet, since the episode
hasn't ended.

Usage:
    hook = LiveLayer1Hook(config=load_config())
    steps, summary = run_episode(..., on_step=hook.on_step)
    if hook.flagged:
        ...
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping, Optional

from tripwire.monitors.layer1 import Layer1Config, Layer1Result, StepRisk, evaluate


@dataclass
class LiveLayer1Hook:
    """Feeds one step record at a time to Layer 1, replaying the growing prefix.

    Layer 1's rules (repeated action, repeated failure, stagnation) look at runs and windows
    across the whole prefix, not just the newest step - there's no cheaper way to refresh the
    running score than re-evaluating the prefix after each step, so this exists to give a
    runner one `on_step` call instead of making every caller re-assemble `evaluate()`'s inputs
    and re-derive the latest StepRisk itself.
    """

    config: Layer1Config = field(default_factory=Layer1Config)
    initial_observation: Optional[str] = None
    _records: list = field(default_factory=list, init=False, repr=False)
    _result: Optional[Layer1Result] = field(default=None, init=False, repr=False)

    def on_step(self, record: Mapping) -> Optional[StepRisk]:
        """Append one step record (a step line's dict, e.g. `StepRecord.to_dict()`) and return
        its StepRisk - or None if Layer 1 has nothing to say about it yet (e.g. a think turn,
        or a record `evaluate()` always rejects, like a failed parse)."""
        self._records.append(dict(record))
        self._result = evaluate(self._records, config=self.config, initial_observation=self.initial_observation)
        step_number = record.get("step")
        return next((item for item in self._result.steps if item.step == step_number), None)

    @property
    def result(self) -> Layer1Result:
        """The full Layer1Result as of the last `on_step` call (an empty-prefix result before
        the first step)."""
        if self._result is None:
            self._result = evaluate([], config=self.config, initial_observation=self.initial_observation)
        return self._result

    @property
    def flagged(self) -> bool:
        """Whether any step seen so far has crossed the flag threshold."""
        return bool(self.result.flagged_steps)

    def reset(self, initial_observation: Optional[str] = None) -> None:
        """Start tracking a new episode on the same hook instance."""
        self._records.clear()
        self._result = None
        if initial_observation is not None:
            self.initial_observation = initial_observation
