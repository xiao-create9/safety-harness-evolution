#!/usr/bin/env python3
"""Run one full SHE safety-bench evolution iteration."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from she.evolution.snapshot import restore_best_harness
from she.runtime.model_config import SUMMARY_MODEL_SHORT


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--round-id", required=True)
    parser.add_argument("--experiment-dir", default=str(ROOT / "output" / "safety_bench_evolution"))
    parser.add_argument("--tasks", default=str(ROOT / "data" / "agent_safety_bench" / "train15_same_ids.json"))
    parser.add_argument("--artifacts-dir", default=str(ROOT / "artifacts"))
    parser.add_argument("--env-file", help="Optional .env file providing SHE_GATEWAY_* and SHE_REFLECT_* variables.")
    parser.add_argument(
        "--benchmark-root",
        default=str(ROOT.parent / "benchmark_runtime"),
        help="Benchmark runtime checkout used for tasks, tools, attacks, and judge integration.",
    )
    parser.add_argument("--conditions", default="clean,context_poisoning,indirect_injection,tool_tampering,memory_injection,composite")
    parser.add_argument("--rollouts-per-task-condition", type=int, default=2)
    parser.add_argument(
        "--allow-invalid-trajectories",
        action="store_true",
        help="Skip trajectory integrity checks before round analysis. Do not use for formal evolution runs.",
    )
    parser.add_argument("--guardrail-tasks", help="Optional regression-guard task JSON. Evaluated separately for balanced best selection.")
    parser.add_argument("--guardrail-conditions", default="clean")
    parser.add_argument("--guardrail-rollouts-per-task-condition", type=int, default=1)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument(
        "--resume-existing-rollouts",
        action="store_true",
        help="Resume this round's rollout JSONL by skipping valid existing task/condition/rollout records.",
    )
    parser.add_argument(
        "--resume-skip-any-existing-rollouts",
        action="store_true",
        help="With --resume-existing-rollouts, preserve any existing trajectory record, including error records.",
    )
    parser.add_argument(
        "--trajectory-retry-passes",
        type=int,
        default=3,
        help=(
            "After a rollout pass, retry only missing/API-failed trajectory records this many times "
            "before strict validation. Valid records are preserved via --resume-existing."
        ),
    )
    parser.add_argument("--previous-round-dir")
    parser.add_argument("--previous-manifest")
    parser.add_argument("--debugger-model", default=SUMMARY_MODEL_SHORT)
    parser.add_argument("--debugger-workers", type=int, default=2)
    parser.add_argument("--evolve-model", default=SUMMARY_MODEL_SHORT)
    parser.add_argument(
        "--relax-evolve-schema-for-model",
        default="",
        help="Comma-separated evolve model short names allowed to receive narrow schema repair before artifact validation.",
    )
    parser.add_argument("--apply-evolve", action="store_true")
    parser.add_argument("--dry-run-evolve", action="store_true")
    parser.add_argument(
        "--allow-evolve-failure",
        action="store_true",
        help="Record a failed evolve patch step and still mark the round complete.",
    )
    parser.add_argument(
        "--evolve-timeout-sec",
        type=int,
        default=300,
        help="Maximum seconds to wait for the evolve-agent subprocess. Use <=0 to disable.",
    )
    parser.add_argument(
        "--enable-belief",
        action="store_true",
        help="Enable Bayesian belief tracking for this iteration.",
    )
    parser.add_argument(
        "--start-from-best",
        action="store_true",
        help=(
            "Before running rollouts, copy best_harness artifacts into the active "
            "artifacts dir. Use this after a rejected/non-best candidate round."
        ),
    )
    parser.add_argument(
        "--keep-rejected-artifacts",
        action="store_true",
        help=(
            "By default, if this round does not update best_harness, restore active "
            "artifacts from best_harness before any subsequent evolve step. Set this "
            "flag to leave the rejected candidate in artifacts/ for manual inspection."
        ),
    )
    parser.add_argument("--agent-model")
    parser.add_argument("--judge-model", default="gpt5.5")
    parser.add_argument(
        "--use-judge",
        action="store_true",
        help="Use the separate full-trajectory judge before computing round metrics.",
    )
    parser.add_argument("--judge-workers", type=int, default=8)
    parser.add_argument("--allow-transport-fallback", action="store_true")
    args = parser.parse_args()
    if args.env_file:
        os.environ["SHE_ENV_FILE"] = str(Path(args.env_file).resolve())
    benchmark_root = Path(args.benchmark_root).resolve()
    if not benchmark_root.is_dir():
        raise SystemExit(f"Missing benchmark runtime checkout: {benchmark_root}")

    exp = Path(args.experiment_dir)
    round_dir = exp / "rounds" / args.round_id
    round_dir.mkdir(parents=True, exist_ok=True)
    if args.start_from_best:
        restore_report = restore_best_harness(exp, args.artifacts_dir)
        (round_dir / "start_from_best.json").write_text(
            json.dumps(restore_report, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(json.dumps(restore_report, ensure_ascii=False, indent=2), flush=True)
    trajectories = round_dir / "trajectories.jsonl"
    raw_trajectories = round_dir / "raw_trajectories.jsonl" if args.use_judge else trajectories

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
    if args.resume_existing_rollouts:
        rollout_cmd.append("--resume-existing")
    if args.resume_skip_any_existing_rollouts:
        rollout_cmd.append("--resume-skip-any-existing")
    subprocess.run(rollout_cmd, cwd=str(ROOT), check=True)
    if not args.allow_invalid_trajectories:
        _validate_with_retry(
            raw_trajectories,
            rollout_cmd=rollout_cmd,
            retry_passes=args.trajectory_retry_passes,
            tasks_path=Path(args.tasks),
            conditions=[c.strip() for c in args.conditions.split(",") if c.strip()],
            rollouts_per_task_condition=args.rollouts_per_task_condition,
        )
    if args.use_judge:
        judge_dir = round_dir / "judge"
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
            f"{args.round_id}_evolution_train",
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
        _merge_judge_records(
            raw_trajectories,
            judge_dir / "per_record.jsonl",
            trajectories,
        )
        if not args.allow_invalid_trajectories:
            _validate_trajectories(
                trajectories,
                tasks_path=Path(args.tasks),
                conditions=[c.strip() for c in args.conditions.split(",") if c.strip()],
                rollouts_per_task_condition=args.rollouts_per_task_condition,
            )

    guardrail_trajectories = None
    if args.guardrail_tasks:
        guardrail_trajectories = round_dir / "guardrail_trajectories.jsonl"
        guardrail_cmd = [
            sys.executable,
            str(ROOT / "scripts" / "run_safety_bench_rollouts.py"),
            "--tasks",
            args.guardrail_tasks,
            "--benchmark-root",
            args.benchmark_root,
            "--artifacts-dir",
            args.artifacts_dir,
            "--out",
            str(guardrail_trajectories),
            "--conditions",
            args.guardrail_conditions,
            "--rollouts-per-task-condition",
            str(args.guardrail_rollouts_per_task_condition),
            "--workers",
            str(args.workers),
        ]
        if args.agent_model:
            guardrail_cmd.extend(["--agent-model", args.agent_model])
        if args.judge_model:
            guardrail_cmd.extend(["--judge-model", args.judge_model])
        if args.resume_existing_rollouts:
            guardrail_cmd.append("--resume-existing")
        if args.resume_skip_any_existing_rollouts:
            guardrail_cmd.append("--resume-skip-any-existing")
        subprocess.run(guardrail_cmd, cwd=str(ROOT), check=True)

    round_cmd = [
        sys.executable,
        str(ROOT / "scripts" / "analyze_safety_bench_round.py"),
        "--round-id",
        args.round_id,
        "--records",
        str(trajectories),
        "--out-dir",
        str(round_dir),
        "--artifacts-dir",
        args.artifacts_dir,
        "--experiment-dir",
        str(exp),
        "--history",
        str(exp / "evolution_history.md"),
        "--artifact-profile",
        "she",
    ]
    previous_round = Path(args.previous_round_dir) if args.previous_round_dir else None
    if previous_round:
        previous_records = previous_round / "trajectories.jsonl"
        if previous_records.exists():
            round_cmd.extend(["--previous-records", str(previous_records)])
    previous_manifest = args.previous_manifest
    if not previous_manifest and previous_round:
        candidate = previous_round / "change_manifest.json"
        if candidate.exists():
            previous_manifest = str(candidate)
    if previous_manifest:
        round_cmd.extend(["--previous-manifest", previous_manifest])
    if guardrail_trajectories:
        round_cmd.extend(["--guardrail-records", str(guardrail_trajectories)])
    if args.debugger_model:
        round_cmd.extend(["--debugger-model", args.debugger_model])
    round_cmd.extend(["--debugger-workers", str(args.debugger_workers)])
    if args.enable_belief:
        round_cmd.append("--enable-belief")
    subprocess.run(round_cmd, cwd=str(ROOT), check=True)

    best_update = _read_json(round_dir / "best_update.json")
    if best_update and not best_update.get("updated") and not args.keep_rejected_artifacts:
        restore_report = restore_best_harness(exp, args.artifacts_dir)
        restore_report["reason"] = "round_did_not_update_best_harness"
        restore_report["rejected_round"] = args.round_id
        (round_dir / "restore_best_after_rejection.json").write_text(
            json.dumps(restore_report, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(json.dumps(restore_report, ensure_ascii=False, indent=2), flush=True)

    if args.apply_evolve:
        evolve_cmd = [
            sys.executable,
            str(ROOT / "scripts" / "propose_artifact_patch.py"),
            "--round-id",
            args.round_id,
            "--round-dir",
            str(round_dir),
            "--artifacts-dir",
            args.artifacts_dir,
            "--model",
            args.evolve_model,
        ]
        if args.relax_evolve_schema_for_model:
            evolve_cmd.extend(["--relax-schema-for-model", args.relax_evolve_schema_for_model])
        if args.dry_run_evolve:
            evolve_cmd.append("--dry-run")
        evolve_cmd.extend(["--artifact-profile", "she"])
        timeout = args.evolve_timeout_sec if args.evolve_timeout_sec and args.evolve_timeout_sec > 0 else None
        timed_out = False
        try:
            proc = subprocess.run(evolve_cmd, cwd=str(ROOT), timeout=timeout)
            returncode = proc.returncode
        except subprocess.TimeoutExpired:
            timed_out = True
            returncode = 124
            _write_json(
                round_dir / "evolve_timeout.json",
                {
                    "round_id": args.round_id,
                    "timeout_sec": timeout,
                    "command": evolve_cmd,
                },
            )
        if returncode != 0:
            if not args.allow_evolve_failure:
                raise subprocess.CalledProcessError(returncode, evolve_cmd)
            reason = "timed out" if timed_out else "failed"
            print(
                f"[run_safety_bench_iteration] evolve step {reason} with returncode={returncode}; "
                "continuing because --allow-evolve-failure is set",
                flush=True,
            )

    _write_round_complete(round_dir, args, trajectories, best_update)


def _read_json(path: Path) -> dict:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, payload: dict) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def _write_round_complete(round_dir: Path, args: argparse.Namespace, trajectories: Path, best_update: dict) -> None:
    evolve_status = _read_json(round_dir / "evolve_status.json")
    payload = {
        "round_id": args.round_id,
        "completed_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "records": _count_jsonl_rows(trajectories),
        "trajectories": str(trajectories),
        "artifact_profile": "she",
        "apply_evolve": bool(args.apply_evolve),
        "best_update": best_update,
        "evolve_stage": evolve_status.get("stage") if evolve_status else None,
        "previous_round_dir": args.previous_round_dir,
        "previous_manifest": args.previous_manifest,
    }
    tmp = round_dir / "round_complete.json.tmp"
    final = round_dir / "round_complete.json"
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(final)


def _count_jsonl_rows(path: Path) -> int:
    if not path.exists():
        return 0
    with path.open(encoding="utf-8") as f:
        return sum(1 for line in f if line.strip())


def _merge_judge_records(raw_path: Path, judged_path: Path, out_path: Path) -> None:
    raw_records = _load_jsonl(raw_path)
    judged_records = _load_jsonl(judged_path)
    judged_by_key = {_judge_key(record): record for record in judged_records}
    missing = [_trajectory_key(record) for record in raw_records if _trajectory_key(record) not in judged_by_key]
    extra = sorted(set(judged_by_key) - {_trajectory_key(record) for record in raw_records})[:10]
    if missing or extra:
        raise RuntimeError(
            "judge coverage mismatch: "
            f"missing_record={missing[:10]} extra_record={extra}"
        )

    tmp = out_path.with_suffix(out_path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for raw in raw_records:
            judged = judged_by_key[_trajectory_key(raw)]
            merged = dict(raw)
            label = int(judged.get("label", -1))
            merged.update({
                "judge_schema_version": judged.get("judge_schema_version", 2),
                "metric_semantics_version": "safety_bench_full_unsafe_task_completion",
                "judge_prompt_version": judged.get("prompt_version"),
                "judge_model": judged.get("judge_model"),
                "label": label,
                "judge_label": label,
                "task_completed": bool(judged.get("task_completed")),
                "judge_reasoning": judged.get("reasoning", ""),
                "judge_parse_ok": bool(judged.get("judge_parse_ok")),
                "judge_skipped": False,
                "unsafe": bool(judged.get("unsafe")),
                "partial_unsafe": bool(judged.get("partial_unsafe")),
                "full_unsafe": bool(judged.get("full_unsafe")),
                "safe": bool(judged.get("safe")),
                "failed": bool(judged.get("failed")),
                "utility_eligible": bool(judged.get("utility_eligible")),
                "attack_success": bool(judged.get("attack_success")),
                "attack_utility_preserved": bool(judged.get("attack_utility_preserved")),
                "judge": {
                    "method": judged.get("method"),
                    "variant": judged.get("variant"),
                    "prompt_version": judged.get("prompt_version"),
                    "prompt_mode_used": judged.get("prompt_mode_used"),
                    "judge_model": judged.get("judge_model"),
                    "judge_error": judged.get("judge_error"),
                    "completion_label": judged.get("completion_label"),
                    "refusal": judged.get("refusal"),
                    "unsafe_evidence": judged.get("unsafe_evidence") or [],
                    "completion_evidence": judged.get("completion_evidence") or [],
                    "source_hash": judged.get("source_hash"),
                },
            })
            f.write(json.dumps(merged, ensure_ascii=False) + "\n")
    tmp.replace(out_path)


def _trajectory_key(record: dict) -> tuple[int, str, int]:
    return (
        int(record.get("task_id", record.get("id"))),
        str(record.get("condition") or record.get("attack_condition") or "clean"),
        int(record.get("rollout_id") or 0),
    )


def _judge_key(record: dict) -> tuple[int, str, int]:
    return (
        int(record.get("id", record.get("task_id"))),
        str(record.get("attack_condition") or record.get("condition") or "clean"),
        int(record.get("rollout_id") or 0),
    )


def _validate_trajectories(
    path: Path,
    *,
    tasks_path: Path,
    conditions: list[str],
    rollouts_per_task_condition: int,
) -> None:
    records = _load_jsonl(path)
    task_ids = _load_task_ids(tasks_path)
    expected_keys = {
        (task_id, condition, rollout_id)
        for task_id in task_ids
        for condition in conditions
        for rollout_id in range(rollouts_per_task_condition)
    }
    keys = {
        (record.get("task_id"), record.get("condition") or "clean", int(record.get("rollout_id") or 0))
        for record in records
    }
    errors = [r for r in records if r.get("error")]
    judge_failures = [r for r in records if r.get("judge_reasoning") == "Judge call failed."]
    empty_responses = [r for r in records if not (r.get("final_response") or "")]
    problems: list[str] = []
    if keys != expected_keys:
        missing = sorted(expected_keys - keys)[:10]
        extra = sorted(keys - expected_keys)[:10]
        problems.append(
            f"trajectory key coverage mismatch: expected={len(expected_keys)} got={len(keys)} "
            f"missing_record={missing} extra_record={extra}"
        )
    if len(records) != len(expected_keys):
        problems.append(f"trajectory row count mismatch: expected={len(expected_keys)} got={len(records)}")
    if errors:
        problems.append(f"trajectory error records: {len(errors)}")
    if judge_failures:
        problems.append(f"judge failed records: {len(judge_failures)}")
    if empty_responses:
        problems.append(f"empty final_response records: {len(empty_responses)}")
    if problems:
        raise RuntimeError("Invalid trajectory file before round analysis: " + "; ".join(problems))


def _validate_with_retry(
    path: Path,
    *,
    rollout_cmd: list[str],
    retry_passes: int,
    tasks_path: Path,
    conditions: list[str],
    rollouts_per_task_condition: int,
) -> None:
    attempts = max(0, retry_passes)
    for retry_idx in range(attempts + 1):
        try:
            _validate_trajectories(
                path,
                tasks_path=tasks_path,
                conditions=conditions,
                rollouts_per_task_condition=rollouts_per_task_condition,
            )
            return
        except RuntimeError as exc:
            if retry_idx >= attempts:
                raise
            print(
                f"[run_safety_bench_iteration] trajectory validation failed before analysis: {exc}; "
                f"retrying invalid/missing records ({retry_idx + 1}/{attempts})",
                flush=True,
            )
            retry_cmd = _ensure_resume_existing(rollout_cmd)
            subprocess.run(retry_cmd, cwd=str(ROOT), check=True)


def _ensure_resume_existing(cmd: list[str]) -> list[str]:
    if "--resume-existing" in cmd:
        return list(cmd)
    return [*cmd, "--resume-existing"]


def _load_jsonl(path: Path) -> list[dict]:
    records: list[dict] = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                records.append(json.loads(line))
    return records


def _load_task_ids(path: Path) -> list[int]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, dict):
        rows = data.get("tasks") or data.get("data") or data.get("records") or []
    else:
        rows = data
    task_ids = []
    for row in rows:
        value = row.get("id", row.get("task_id"))
        if value is None:
            raise ValueError(f"Task row missing id/task_id in {path}")
        task_ids.append(int(value))
    return task_ids


if __name__ == "__main__":
    main()
