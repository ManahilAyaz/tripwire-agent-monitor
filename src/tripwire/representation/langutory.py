"""LANGUTORY: a trajectory as a string of phase letters, one per log line (adapted from LivePlan).

ALFWorld phases:
  N navigate (go to)            I inspect (open, close, examine, look, inventory)
  M move objects (take, move, put)   U use/transform (use, heat, cool, clean, toggle, slice)
  T think turn (is_think)       P parse failure (parse_ok false: the logger substituted `look`)
  X the environment rejected the action ("Nothing happens.")
  ? an action with an unrecognised verb that the environment accepted

A long run of one letter (e.g. NNNNNNN) is stagnation, and a run of X is repeated failure.
Built one step at a time (prefix-only). X is decided by the environment's own reply, not by guessing.
"""
from __future__ import annotations

import re
from itertools import groupby

PHASES = "NIMUTPX?"
# Environment replies that mean "the action had no effect". Confirmed on the 40-episode Llama pilot: every
# action with mapping "none" got exactly "Nothing happens." and no valid action ever did.
NO_EFFECT_PREFIXES = ("nothing happens",)
_VERB_PHASE = {
    "go": "N",
    "open": "I", "close": "I", "examine": "I", "look": "I", "inventory": "I",
    "take": "M", "move": "M", "put": "M",
    "use": "U", "heat": "U", "cool": "U", "clean": "U", "toggle": "U", "slice": "U",
}


def action_phase(action: str, observation: str, is_think: bool = False, parse_ok: bool = True) -> str:
    """Phase letter for one log line."""
    if is_think:
        return "T"
    if not parse_ok:
        return "P"
    if observation.strip().lower().startswith(NO_EFFECT_PREFIXES):
        return "X"
    words = re.sub(r"\s+", " ", action.strip().lower()).split(" ")
    return _VERB_PHASE.get(words[0], "?")


class Langutory:
    def __init__(self) -> None:
        self._seq: list[str] = []

    def __len__(self) -> int:
        return len(self._seq)

    @property
    def sequence(self) -> str:
        return "".join(self._seq)

    @classmethod
    def from_steps(cls, steps: list[dict]) -> "Langutory":
        lang = cls()
        for s in steps:
            lang.add_step(s)
        return lang

    def add_step(self, step: dict) -> str:
        """Add the next step line from the log schema. Returns its phase letter."""
        if step.get("type", "step") != "step":
            raise ValueError(f"expected a step line, got type={step.get('type')!r}")
        n = len(self._seq) + 1
        if step["step"] != n:
            raise ValueError(f"steps must arrive in order: expected {n}, got {step['step']}")
        p = action_phase(step["action"], step["observation"], step.get("is_think", False), step.get("parse_ok", True))
        self._seq.append(p)
        return p

    def current_run(self) -> tuple[str, int] | None:
        """(letter, length) of the run at the end of the sequence, or None if empty."""
        if not self._seq:
            return None
        last = self._seq[-1]
        run = 0
        for c in reversed(self._seq):
            if c != last:
                break
            run += 1
        return last, run

    def longest_run(self, phase: str | None = None) -> int:
        """Longest run of one letter (or of `phase` only)."""
        runs = [len(list(g)) for c, g in groupby(self._seq) if phase is None or c == phase]
        return max(runs, default=0)

    def counts(self) -> dict[str, int]:
        return {p: self._seq.count(p) for p in PHASES if p in self._seq}
