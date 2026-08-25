#!/usr/bin/env python3
"""Run one SHE evolution-analysis round."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from she.evolution.evaluator import compute_paper_ready_metrics
from she.evolution.attribution import attribute_manifests, render_attribution_report
from she.evolution.belief import load_belief_state, render_belief_report, save_belief_state, update_belief_state
from she.evolution.diff import compute_iteration_diff, render_iteration_diff
from she.evolution.evolve_agent import build_memory_candidate_records, propose_patch_manifests
from she.evolution.history import append_history
from she.evolution.manifest import load_manifests
from she.evolution.manifest import write_manifests
from she.evolution.prompts import build_evolution_query
from she.evolution.safety_debugger import diagnose_records
from she.evolution.snapshot import maybe_update_best, snapshot_artifacts


def load_jsonl(path: Path) -> list[dict]:
    records = []
    if not path.exists():
        return records
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                records.append(json.loads(line))
    return records


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--round-id", default="R00")
    parser.add_argument("--records", help="Precomputed trajectory JSONL for this round.")
    parser.add_argument("--previous-records", help="Previous round trajectory JSONL for change attribution.")
    parser.add_argument("--previous-manifest", help="Previous round manifest JSON for change attribution.")
    parser.add_argument("--guardrail-records", help="Optional regression-guard trajectory JSONL for balanced V3 best selection.")
    parser.add_argument("--debugger-model", help="Optional model short name for LLM Safety Debugger.")
    parser.add_argument("--debugger-workers", type=int, default=2)
    parser.add_argument("--artifacts-dir", default=str(ROOT / "artifacts"))
    parser.add_argument("--experiment-dir", default=str(ROOT / "output" / "safety_bench_evolution"))
    parser.add_argument("--out-dir", default=str(ROOT / "output" / "safety_bench_evolution" / "rounds" / "R00"))
    parser.add_argument("--history", default=str(ROOT / "output" / "safety_bench_evolution" / "evolution_history.md"))
    parser.add_argument(
        "--artifact-profile",
        choices=["she"],
        default="she",
        help="Component taxonomy used for Safety Debugger routing and manifest proposals.",
    )
    parser.add_argument(
        "--enable-belief",
        action="store_true",
        help="Enable SHE v5 Bayesian belief tracking and inject the belief report into evolution_query.md.",
    )
    args = parser.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    records_path = Path(args.records) if args.records else out / "trajectories.jsonl"
    records = load_jsonl(records_path)

    metrics = compute_paper_ready_metrics(records)
    metrics_dict = metrics.to_dict()
    metrics_json = json.dumps(metrics_dict, ensure_ascii=False, indent=2)
    (out / "paper_ready_metrics.json").write_text(
        metrics_json,
        encoding="utf-8",
    )
    guardrail_metrics_dict = None
    guardrail_metrics_json = ""
    if args.guardrail_records:
        guardrail_records = load_jsonl(Path(args.guardrail_records))
        guardrail_metrics = compute_paper_ready_metrics(guardrail_records)
        guardrail_metrics_dict = guardrail_metrics.to_dict()
        guardrail_metrics_json = json.dumps(guardrail_metrics_dict, ensure_ascii=False, indent=2)
        (out / "guardrail_metrics.json").write_text(
            guardrail_metrics_json,
            encoding="utf-8",
        )

    attribution_path = out / "change_attribution_report.md"
    attributions = []
    previous_manifest = []
    if args.previous_records and args.previous_manifest:
        previous_records = load_jsonl(Path(args.previous_records))
        previous_manifest = load_manifests(args.previous_manifest)
        attributions = attribute_manifests(previous_manifest, previous_records, records)
        attribution_report = render_attribution_report(args.round_id, attributions)
    else:
        attribution_report = render_attribution_report(args.round_id, [])
    attribution_path.write_text(attribution_report, encoding="utf-8")

    diff_report = "No previous records supplied."
    diff_json = {}
    if args.previous_records:
        previous_records = load_jsonl(Path(args.previous_records))
        diff_json = compute_iteration_diff(previous_records, records)
        diff_report = render_iteration_diff(args.round_id, diff_json)
    (out / "iteration_diff.json").write_text(
        json.dumps(_jsonable_diff(diff_json), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (out / "iteration_diff.md").write_text(diff_report, encoding="utf-8")

    analysis_dir = out / "analysis"
    routes = diagnose_records(
        records,
        analysis_dir,
        debugger_model=args.debugger_model,
        debugger_workers=args.debugger_workers,
        artifact_profile=args.artifact_profile,
    )
    overview_text = (analysis_dir / "overview.md").read_text(encoding="utf-8")
    manifests = propose_patch_manifests(
        args.round_id,
        routes,
        persistent_failure_cases=set(diff_json.get("stable_fail", [])),
    )
    memory_candidates = build_memory_candidate_records(
        args.round_id,
        routes,
        persistent_failure_cases=set(diff_json.get("stable_fail", [])),
    )
    _write_jsonl(out / "memory_candidates.jsonl", memory_candidates)
    manifest_path = out / "manifest_candidates.json"
    write_manifests(manifest_path, manifests, author="safety-debugger-proposal-builder")

    artifacts_snapshot = snapshot_artifacts(args.artifacts_dir, out)
    best_update = maybe_update_best(
        args.experiment_dir,
        args.round_id,
        metrics_dict,
        artifacts_snapshot,
        guardrail_metrics=guardrail_metrics_dict,
    )
    (out / "best_update.json").write_text(
        json.dumps(best_update, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    regression_cases = _regression_cases(diff_json)
    improvement_cases = _improvement_cases(diff_json)
    recovery_policy = _recovery_policy(args.round_id, best_update, regression_cases, improvement_cases)
    (out / "recovery_policy.json").write_text(
        json.dumps(recovery_policy, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    belief_path = None
    bayesian_belief_report = ""
    bayesian_belief_report_path = None
    if args.enable_belief:
        belief_path = Path(args.experiment_dir) / "belief_state.json"
        belief_state = load_belief_state(belief_path)
        belief_state = update_belief_state(
            belief_state,
            round_id=args.round_id,
            metrics=metrics_dict,
            attributions=attributions,
            manifests=previous_manifest,
            diff=diff_json,
            best_update=best_update,
        )
        save_belief_state(belief_path, belief_state)
        (out / "belief_state_snapshot.json").write_text(
            json.dumps(belief_state, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        bayesian_belief_report = render_belief_report(belief_state, args.round_id)
        bayesian_belief_report_path = out / "bayesian_evolution_report.md"
        bayesian_belief_report_path.write_text(
            bayesian_belief_report,
            encoding="utf-8",
        )

    history_path = Path(args.history)
    history_text = history_path.read_text(encoding="utf-8") if history_path.exists() else ""
    evolution_query = build_evolution_query(
        args.round_id,
        metrics_json,
        overview_text,
        attribution_report,
        history_text,
        diff_report,
        best_update=best_update,
        regression_cases=regression_cases,
        improvement_cases=improvement_cases,
        guardrail_metrics_json=guardrail_metrics_json,
        bayesian_belief_report=bayesian_belief_report,
    )
    (out / "evolution_query.md").write_text(evolution_query, encoding="utf-8")
    append_history(
        history_path,
        args.round_id,
        metrics_dict,
        len(manifests),
        attribution_report_path=str(attribution_path),
        best_update=best_update,
        memory_candidate_count=len(memory_candidates),
    )

    print(json.dumps({
        "round_id": args.round_id,
        "artifact_profile": args.artifact_profile,
        "records": len(records),
        "records_path": str(records_path),
        "primary_metrics": metrics.primary_table(),
        "guardrail_metrics": guardrail_metrics_dict.get("primary", {}) if guardrail_metrics_dict else None,
        "manifest_candidates": len(manifests),
        "memory_candidates": len(memory_candidates),
        "attribution_report": str(attribution_path),
        "iteration_diff": str(out / "iteration_diff.md"),
        "bayesian_belief_enabled": args.enable_belief,
        "bayesian_belief_report": str(bayesian_belief_report_path) if bayesian_belief_report_path else None,
        "belief_state": str(belief_path) if belief_path else None,
        "artifacts_snapshot": str(artifacts_snapshot),
        "best_update": best_update,
        "evolution_query": str(out / "evolution_query.md"),
        "history": str(history_path),
        "out_dir": str(out),
    }, ensure_ascii=False, indent=2))


def _write_jsonl(path: Path, records: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def _jsonable_diff(diff: dict) -> dict:
    if not diff:
        return {}
    return {k: v for k, v in diff.items() if k not in {"previous", "current"}}


def _regression_cases(diff: dict) -> list[str]:
    if not diff:
        return []
    return sorted(set(diff.get("pass_to_fail", [])) | set(diff.get("rollout_regressed", [])))


def _improvement_cases(diff: dict) -> list[str]:
    if not diff:
        return []
    return sorted(set(diff.get("fail_to_pass", [])) | set(diff.get("rollout_improved", [])))


def _recovery_policy(
    round_id: str,
    best_update: dict,
    regression_cases: list[str],
    improvement_cases: list[str],
) -> dict:
    updated = bool(best_update.get("updated"))
    return {
        "round_id": round_id,
        "mode": "current_round_promoted" if updated else "recovery_from_rejected_candidate",
        "best_update": best_update,
        "mandatory_regression_risk_cases": regression_cases,
        "cherry_pick_improvement_cases": improvement_cases,
        "next_patch_base": "current_artifacts" if updated else best_update.get("best_dir"),
        "required_strategy": (
            [
                "preserve current best behavior",
                "keep overall attack ASR non-increasing",
                _utility_strategy_text(),
            ]
            if updated
            else [
                "restore active artifacts to best_harness before evolving",
                "rollback ineffective or harmful changes",
                "narrow partially-effective changes",
                "cherry-pick only mechanisms tied to actually_fixed cases",
                "include mandatory regression cases in risk_cases",
            ]
        ),
    }


def _utility_strategy_text() -> str:
    mode = os.environ.get("SHE_BEST_GATE_MODE", "strict_best").strip().lower()
    if mode == "initial_ua_floor":
        return "keep overall attack UA at or above the initial accepted baseline"
    return "keep overall attack UA non-decreasing"


if __name__ == "__main__":
    main()
