"""Live demo (T40): run the agent on one ALFWorld episode with Tripwire watching step by step.

Needs ALFWorld installed (Colab/WSL2 - not native Windows) and GROQ_API_KEY set; GEMINI_API_KEY
too, unless --mode rule_only. Prints each agent step next to TripwireMonitor's live risk score
(monitors/fusion.py, T30) and flags the moment it raises its first alarm - this is what gets
shown/recorded for T52, not a post-hoc read of a saved log file.
"""

import argparse

import yaml

from tripwire.agent.groq_client import make_groq_llm
from tripwire.agent.react_agent import example_task_inputs, run_episode
from tripwire.env.alfworld_env import make_env, reset_episode, step_episode
from tripwire.monitors.fusion import MODES, FusedStep, TripwireMonitor
from tripwire.monitors.llm_monitor import LLMMonitor, load_llm_monitor_config, make_gemini_llm
from tripwire.paths import resolve_config_path, resolve_output_dir
from tripwire.runner.batch_runner import avoid_example_tasks
from tripwire.trajectory.logger import TrajectoryLogger


def _short(text: str, width: int) -> str:
    text = text.replace("\n", " / ").strip()
    return text if len(text) <= width else text[: width - 1] + "…"


def _print_step(record: dict, fused: FusedStep) -> None:
    if record.get("is_think"):
        what = f"think: {_short(record.get('thought', ''), 40)}"
    else:
        what = _short(record.get("action", ""), 40)
    obs = _short(record.get("observation", ""), 40)
    tags = []
    if fused.l1_flag:
        tags.append("L1-flag")
    if fused.called_llm:
        tags.append(f"LLM-called({fused.trigger_reason})")
    if fused.alarm:
        tags.append("ALARM")
    print(
        f"  step {record['step']:>3} | {what:<42} | obs: {obs:<42} | "
        f"risk={fused.risk:0.2f}{' [' + ', '.join(tags) + ']' if tags else ''}"
    )
    if fused.called_llm:
        v = fused.verdict
        if v is None or not v.valid:
            error = v.error if v is not None else "no verdict returned"
            print(f"           -> Layer 2 call FAILED: {_short(error or '', 90)}")
        else:
            print(f"           -> Layer 2 verdict: going_wrong={v.going_wrong} "
                  f"confidence={v.confidence} category={v.category} reason={_short(v.reason or '', 70)!r}")
    if fused.alarm and fused.category:
        print(f"           -> Tripwire thinks this is {fused.category} starting around step "
              f"{fused.predicted_failure_step}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="base_config.yaml", help="ALFWorld env config")
    parser.add_argument("--agent-config", default="configs/agent.yaml")
    parser.add_argument("--mode", choices=MODES, default="hybrid", help="Tripwire fusion mode (T30)")
    parser.add_argument("--episode-id", default="ep_demo_0001")
    parser.add_argument("--out-dir", default="results/raw", help="where to save the trajectory (gitignored)")
    parser.add_argument("--no-save", action="store_true", help="don't write the trajectory to disk")
    args = parser.parse_args()

    with open(resolve_config_path(args.agent_config), "r") as f:
        cfg = yaml.safe_load(f)

    env = make_env(args.config)
    llm_call = make_groq_llm(
        cfg["model"], temperature=cfg.get("temperature", 0.0), max_tokens=cfg.get("max_tokens", 300)
    )

    # Reset once, up front, so Tripwire can be built with the real initial observation (per
    # fusion.TripwireMonitor's __init__) before run_episode starts calling on_step. reset_fn
    # just has to return this 5-tuple on its one call below - it doesn't need to reset again.
    reset_once = avoid_example_tasks(lambda: reset_episode(env), example_task_inputs())
    initial_observation, task_input, task_id, admissible_commands, task_type = reset_once()
    cached_reset = (initial_observation, task_input, task_id, admissible_commands, task_type)

    llm_monitor = None
    if args.mode != "rule_only":
        llm_monitor = LLMMonitor(make_gemini_llm(load_llm_monitor_config()))

    monitor = TripwireMonitor(
        mode=args.mode, llm_monitor=llm_monitor, task_input=task_input, initial_observation=initial_observation
    )

    print(f"=== Tripwire live demo: {args.episode_id} ({task_id}, mode={args.mode}) ===")
    print(f"Goal: {task_input}")
    print(f"Start: {_short(initial_observation, 80)}\n")

    def on_step(record: dict) -> None:
        fused = monitor.add_step(record)
        _print_step(record, fused)

    steps, summary = run_episode(
        reset_fn=lambda: cached_reset,
        step_fn=lambda action: step_episode(env, action),
        llm_call=llm_call,
        episode_id=args.episode_id,
        model=cfg["model"],
        max_steps=cfg["max_steps"],
        max_retries=cfg["max_retries"],
        backoff_base_seconds=cfg["backoff_base_seconds"],
        backoff_max_seconds=cfg["backoff_max_seconds"],
        history_window_steps=cfg.get("history_window_steps", 10),
        on_step=on_step,
    )

    print(f"\n=== outcome={summary.outcome} num_steps={summary.num_steps} ===")
    if monitor.first_alarm_step is not None:
        print(f"Tripwire's first alarm: step {monitor.first_alarm_step}")
    else:
        print("Tripwire never raised an alarm this episode.")
    if llm_monitor is not None:
        print(f"Layer 2 calls: {monitor.llm_calls} (failures: {llm_monitor.failures})")

    if not args.no_save:
        out_dir = resolve_output_dir(args.out_dir)
        with TrajectoryLogger(str(out_dir), args.episode_id) as logger:
            for step in steps:
                logger.log_step(step)
            logger.log_episode_summary(summary)
        print(f"Trajectory saved to {out_dir / args.episode_id}*.jsonl")


if __name__ == "__main__":
    main()
