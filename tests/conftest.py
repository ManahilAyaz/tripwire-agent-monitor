"""Shared test helpers for building a fake episode's raw trajectory file - previously duplicated
identically across test_hybrid_calibration.py, test_llm_only_calibration.py and
test_evaluate_test_split.py."""
import json


def step(n, action="go to a", obs="ok", **kw):
    return {"type": "step", "step": n, "action": action, "observation": obs, "thought": "", "parse_ok": True,
            "is_think": False, "mapping": "exact", "raw_action": action, **kw}


def repeated(n):
    return [step(i) for i in range(1, n + 1)]


def write_episode(tmp_path, episode_id, steps, outcome="failure", task_input="t", initial_observation="o"):
    lines = [json.dumps(s) for s in steps]
    lines.append(json.dumps({"type": "episode_summary", "episode_id": episode_id, "outcome": outcome,
                              "task_input": task_input, "initial_observation": initial_observation,
                              "num_steps": len(steps)}))
    (tmp_path / f"{episode_id}.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
