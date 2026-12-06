import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
from report_overhead import estimate_input_tokens, estimate_output_tokens  # noqa: E402

from tripwire.monitors.llm_monitor import load_llm_monitor_config


def write_episode(tmp_path, episode_id, n_steps, task_input="clean the mug", initial_observation="kitchen"):
    lines = [json.dumps({"type": "step", "step": i, "action": "go to a", "observation": "ok", "thought": "",
                        "parse_ok": True, "is_think": False}) for i in range(1, n_steps + 1)]
    lines.append(json.dumps({"type": "episode_summary", "episode_id": episode_id, "outcome": "failure",
                              "task_input": task_input, "initial_observation": initial_observation,
                              "num_steps": n_steps}))
    (tmp_path / f"{episode_id}.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_estimate_input_tokens_grows_with_prefix_len(tmp_path, monkeypatch):
    import report_overhead
    monkeypatch.setattr(report_overhead, "RAW_DIR", tmp_path)
    monkeypatch.setattr(report_overhead, "_episode_cache", {})
    write_episode(tmp_path, "ep_z", 20)
    config = load_llm_monitor_config()
    short = estimate_input_tokens({"episode_id": "ep_z", "prefix_len": 5}, config)
    long = estimate_input_tokens({"episode_id": "ep_z", "prefix_len": 15}, config)
    assert short is not None and long is not None
    assert long > short


def test_estimate_output_tokens_from_raw_reply_length():
    short = estimate_output_tokens({"raw": "ok"})
    long = estimate_output_tokens({"raw": "x" * 400})
    assert long > short
    assert estimate_output_tokens({"raw": None}) == 0
