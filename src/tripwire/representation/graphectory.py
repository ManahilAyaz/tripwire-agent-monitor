"""GRAPHECTORY: a trajectory as a directed graph (adapted from LivePlan).

Node = a distinct action sent to the environment (normalised). Edge = "this action came right after that one".
Revisiting a node is a back-edge. A self-loop is the same action twice in a row, and a longer cycle
(A, B, A, B) is oscillation. Repeated actions and oscillation are read from here.

Schema v1.5 notes (docs/log_schema.md):
- Think turns (`is_think: true`, action "") and parse failures (`parse_ok: false`, the logger substituted `look`)
  are log lines but not agent actions. They add no node or edge and do not break a repeat run. Cycle lengths
  are counted in real actions, not log lines.
- `action` is what was sent to the environment. `mapping == "none"` means it matched no valid command
  (usually an invalid action), so repeated invalid actions show up as back-edges and self-loops.

Built one step at a time, so it only knows steps 1..k (prefix-only: no outcome, no future).
"""
from __future__ import annotations

import re
from dataclasses import dataclass

import networkx as nx


def normalize_action(action: str) -> str:
    """Lower-case and collapse whitespace so 'Go To  Fridge 1' equals 'go to fridge 1'."""
    return re.sub(r"\s+", " ", action.strip().lower())


@dataclass(frozen=True)
class StepInfo:
    step: int                          # log step number (think turns count)
    action: str                        # normalised; "" for a think turn
    is_think: bool
    is_revisit: bool                   # this action was done before (back-edge)
    prev_visit_step: int | None        # log step of the last earlier visit
    cycle_length: int | None           # real actions since last visit. 1 = self-loop, 2 = A,B,A ...
    is_self_loop: bool                 # same action as the previous real action
    same_obs_as_prev_visit: bool | None  # same observation as last time (no progress)
    parse_ok: bool
    mapping: str | None                # "exact" | "alias" | "fuzzy" | "none" (v1.3+), None on older logs
    raw_action: str | None             # what the model produced before mapping (v1.1+)

    @property
    def is_agent_step(self) -> bool:
        """True for a real agent action (not a think turn, not a parse failure)."""
        return not self.is_think and self.parse_ok


class Graphectory:
    def __init__(self) -> None:
        self.graph = nx.DiGraph()
        self._infos: list[StepInfo] = []
        self._actions: list[str] = []          # real actions only
        self._back_edges: list[tuple[int, str | None, str]] = []

    def __len__(self) -> int:
        """Number of log lines added (think turns included)."""
        return len(self._infos)

    @property
    def num_actions(self) -> int:
        return len(self._actions)

    @classmethod
    def from_steps(cls, steps: list[dict]) -> "Graphectory":
        g = cls()
        for s in steps:
            g.add_step(s)
        return g

    def add_step(self, step: dict) -> StepInfo:
        """Add the next step line from the log schema. Returns its StepInfo."""
        if step.get("type", "step") != "step":
            raise ValueError(f"expected a step line, got type={step.get('type')!r}")
        n = len(self._infos) + 1
        if step["step"] != n:
            raise ValueError(f"steps must arrive in order: expected {n}, got {step['step']}")
        common = dict(step=n, parse_ok=step.get("parse_ok", True),
                      mapping=step.get("mapping"), raw_action=step.get("raw_action"))

        if step.get("is_think", False) or not step.get("parse_ok", True):
            info = StepInfo(action="", is_think=bool(step.get("is_think", False)), is_revisit=False, prev_visit_step=None,
                            cycle_length=None, is_self_loop=False, same_obs_as_prev_visit=None, **common)
            self._infos.append(info)
            return info

        action = normalize_action(step["action"])
        obs = step["observation"]
        visits = self.graph.nodes[action]["visits"] if action in self.graph else []
        prev_visit = visits[-1] if visits else None
        prev_action = self._actions[-1] if self._actions else None
        k = len(self._actions) + 1                      # ordinal of this real action

        if action not in self.graph:
            self.graph.add_node(action, visits=[])
        self.graph.nodes[action]["visits"].append(
            {"step": n, "index": k, "observation": obs, "thought": step.get("thought", "")})
        if prev_action is not None:
            if self.graph.has_edge(prev_action, action):
                edge = self.graph[prev_action][action]
                edge["count"] += 1
                edge["steps"].append(n)
            else:
                self.graph.add_edge(prev_action, action, count=1, steps=[n])

        info = StepInfo(
            action=action, is_think=False,
            is_revisit=prev_visit is not None,
            prev_visit_step=prev_visit["step"] if prev_visit else None,
            cycle_length=k - prev_visit["index"] if prev_visit else None,
            is_self_loop=prev_action == action,
            same_obs_as_prev_visit=(prev_visit["observation"] == obs) if prev_visit else None,
            **common)
        if info.is_revisit:
            self._back_edges.append((n, prev_action, action))
        self._infos.append(info)
        self._actions.append(action)
        return info

    def step_info(self, k: int) -> StepInfo:
        """StepInfo for log step k (1-indexed)."""
        return self._infos[k - 1]

    def back_edges(self) -> list[tuple[int, str | None, str]]:
        """(log step, previous action, action) for every action that revisits an earlier one."""
        return list(self._back_edges)

    def visit_count(self, action: str) -> int:
        a = normalize_action(action)
        return len(self.graph.nodes[a]["visits"]) if a in self.graph else 0

    def current_run_length(self) -> int:
        """Times in a row the latest real action has been repeated (0 if no actions yet)."""
        if not self._actions:
            return 0
        run = 0
        for a in reversed(self._actions):
            if a != self._actions[-1]:
                break
            run += 1
        return run
