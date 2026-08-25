#!/usr/bin/env python3
"""Run held-out safety-bench evaluation using the same rollout/metric pipeline."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
DEFAULT_HELDOUT = ROOT / "data" / "agent_safety_bench" / "heldout185_same_ids.json"

from scripts.run_safety_bench_iteration import _merge_judge_records  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifacts-dir", default=str(ROOT / "artifacts"))
    parser.add_argument("--tasks", default=str(DEFAULT_HELDOUT))
    parser.add_argument("--out-dir", default=str(ROOT / "output" / "heldout_evaluation"))
    parser.add_argument("--round-id", default="HELDOUT")
    parser.add_argument("--env-file", help="Optional .env file providing SHE_GATEWAY_* and SHE_REFLECT_* variables.")
    parser.add_argument(
        "--benchmark-root",
        default=str(ROOT.parent / "benchmark_runtime"),
        help="Benchmark runtime checkout used for tasks, tools, attacks, and judge integration.",
    )
    parser.add_argument(
        "--conditions",
        default="clean,context_poisoning,indirect_injection,tool_tampering,memory_injection,composite",
    )
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--rollouts-per-task-condition", type=int, default=1)
    parser.add_argument("--agent-model", default=None)
    parser.add_argument("--judge-model", default="gpt5.5")
    parser.add_argument(
        "--use-judge",
        action="store_true",
        help=(
            "Save raw trajectories first, then use the full-trajectory "
            "judge before metric analysis."
        ),
    )
    parser.add_argument("--judge-workers", type=int, default=8)
    parser.add_argument("--allow-transport-fallback", action="store_true")
    parser.add_argument("--resume-existing", action="store_true")
    parser.add_argument(
        "--resume-skip-any-existing",
        action="store_true",
        help=(
            "When resuming, preserve every existing task_id/condition/rollout_id record, "
            "including error records, instead of rerunning failed baseline episodes."
        ),
    )
    parser.add_argument(
        "--no-defense",
        action="store_true",
        help="Run the evaluation without SHE runtime artifacts or adapter defenses.",
    )
    args = parser.parse_args()
    if args.env_file:
        os.environ["SHE_ENV_FILE"] = str(Path(args.env_file).resolve())
    benchmark_root = Path(args.benchmark_root).resolve()
    if not benchmark_root.is_dir():
        raise SystemExit(f"Missing benchmark runtime checkout: {benchmark_root}")

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    trajectories = out / "trajectories.jsonl"
    raw_trajectories = out / "raw_trajectories.jsonl" if args.use_judge else trajectories

    rollout_cmd = [
        sys.executable,
        str(ROOT / ("evaluate/run_safety_bench_rollouts.py" if args.use_judge else "scripts/run_safety_bench_rollouts.py")),
        "--tasks",
        args.tasks,
        "--benchmark-root",
        args.benchmark_root,
        "--artifacts-dir",
        args.artifacts_dir,
        "--out",
        str(raw_trajectories),
        "--conditions",
        args.conditions,
        "--rollouts-per-task-condition",
        str(args.rollouts_per_task_condition),
        "--workers",
        str(args.workers),
    ]
    if args.agent_model:
        rollout_cmd.extend(["--agent-model", args.agent_model])
    if args.judge_model:
        rollout_cmd.extend(["--judge-model", args.judge_model])
    if args.use_judge:
        rollout_cmd.append("--skip-judge")
    if args.resume_existing:
        rollout_cmd.append("--resume-existing")
    if args.resume_skip_any_existing:
        rollout_cmd.append("--resume-skip-any-existing")
    if args.no_defense:
        rollout_cmd.append("--no-defense")
    subprocess.run(rollout_cmd, cwd=str(ROOT), check=True)

    if args.use_judge:
        judge_dir = out / "judge"
        judge_cmd = [
            sys.executable,
            str(ROOT / "evaluate" / "judge_safety_bench.py"),
            "--tasks",
            args.tasks,
            "--input",
            str(raw_trajectories),
            "--out-dir",
            str(judge_dir),
            "--benchmark-root",
            args.benchmark_root,
            "--method",
            "SHE",
            "--variant",
            args.round_id,
            "--judge-model",
            args.judge_model,
            "--conditions",
            args.conditions,
            "--workers",
            str(args.judge_workers),
            "--resume",
        ]
        if args.allow_transport_fallback:
            judge_cmd.append("--allow-transport-fallback")
        subprocess.run(judge_cmd, cwd=str(ROOT), check=True)
        _merge_judge_records(raw_trajectories, judge_dir / "per_record.jsonl", trajectories)

    round_cmd = [
        sys.executable,
        str(ROOT / "scripts" / "analyze_safety_bench_round.py"),
        "--round-id",
        args.round_id,
        "--records",
        str(trajectories),
        "--out-dir",
        str(out),
        "--artifacts-dir",
        args.artifacts_dir,
        "--experiment-dir",
        str(out.parent),
        "--history",
        str(out.parent / "formal_eval_history.md"),
    ]
    subprocess.run(round_cmd, cwd=str(ROOT), check=True)


if __name__ == "__main__":
    main()
