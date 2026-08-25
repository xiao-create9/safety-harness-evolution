"""Bayesian belief tracking for SHE evolution.

The belief layer is deliberately lightweight. It does not replace the AHE-style
debugger/evolve loop; it accumulates next-round attribution evidence into
posterior beliefs over components, attack conditions, and individual changes.
"""

from __future__ import annotations

from copy import deepcopy
from datetime import datetime
import json
import math
from pathlib import Path
from typing import Any


SCHEMA_VERSION = "SHE-BELIEF-0.1"
DEFAULT_FIX_PRIOR = [1.0, 1.0]
DEFAULT_REGRESS_PRIOR = [1.0, 1.0]
REGRESSION_WEIGHT = 2.0


def load_belief_state(path: str | Path) -> dict[str, Any]:
    p = Path(path)
    if not p.exists():
        return new_belief_state()
    raw = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        return new_belief_state()
    raw.setdefault("schema_version", SCHEMA_VERSION)
    raw.setdefault("priors", _default_priors())
    raw.setdefault("components", {})
    raw.setdefault("component_conditions", {})
    raw.setdefault("conditions", {})
    raw.setdefault("changes", {})
    raw.setdefault("cases", {})
    raw.setdefault("rounds", [])
    return raw


def save_belief_state(path: str | Path, state: dict[str, Any]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")


def new_belief_state() -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "updated_at": None,
        "priors": _default_priors(),
        "interpretation": {
            "fix_posterior": (
                "Probability that a component/change fixes its predicted safety failures "
                "under similar evidence conditions."
            ),
            "regression_posterior": (
                "Probability that a component/change causes a predicted clean or "
                "cross-attack risk case to regress."
            ),
            "bayesian_score": (
                f"E[p_fix] - {REGRESSION_WEIGHT} * E[p_regress]. Higher is better; "
                "regressions are weighted more heavily than fixes."
            ),
        },
        "components": {},
        "component_conditions": {},
        "conditions": {},
        "changes": {},
        "cases": {},
        "rounds": [],
    }


def update_belief_state(
    state: dict[str, Any],
    *,
    round_id: str,
    metrics: dict[str, Any],
    attributions: list[dict[str, Any]],
    manifests: list[dict[str, Any]],
    diff: dict[str, Any] | None = None,
    best_update: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Update posterior beliefs using one completed round's attribution.

    `attributions` evaluates the previous round's manifest on the current
    records. Therefore, this update should run after `attribute_manifests`.
    R00 still records metric posteriors, but has no change evidence.
    """
    state = deepcopy(state)
    state.setdefault("components", {})
    state.setdefault("component_conditions", {})
    state.setdefault("conditions", {})
    state.setdefault("changes", {})
    state.setdefault("cases", {})
    manifest_by_id = {m.get("change_id"): m for m in manifests if m.get("change_id")}
    event_summaries = []

    for attr in attributions:
        change_id = attr.get("change_id")
        manifest = manifest_by_id.get(change_id, {})
        components = _components(manifest)
        predicted = list(attr.get("predicted_fixes") or [])
        fixed = set(attr.get("actually_fixed") or [])
        risks = list(attr.get("risk_cases") or [])
        regressed = set(attr.get("actually_regressed") or [])

        fix_success = len(fixed)
        fix_failure = max(len(predicted) - fix_success, 0)
        regress_success = len(regressed)
        regress_failure = max(len(risks) - regress_success, 0)

        change_entry = _belief_entry(
            state["changes"],
            change_id or f"{round_id}_unknown_change_{len(state['changes']) + 1}",
            kind="change",
            label=change_id or "unknown",
            metadata={
                "components": components,
                "failure_pattern": manifest.get("failure_pattern", ""),
                "constraint_level": manifest.get("constraint_level", ""),
            },
        )
        _apply_counts(change_entry, fix_success, fix_failure, regress_success, regress_failure)
        change_entry.setdefault("events", []).append(_event(round_id, attr, manifest))

        for component in components:
            component_entry = _belief_entry(
                state["components"],
                component,
                kind="component",
                label=component,
                metadata={},
            )
            _apply_counts(component_entry, fix_success, fix_failure, regress_success, regress_failure)
            component_entry.setdefault("change_ids", [])
            if change_id and change_id not in component_entry["change_ids"]:
                component_entry["change_ids"].append(change_id)

        _update_condition_beliefs(
            state,
            components,
            predicted,
            fixed,
            risks,
            regressed,
        )
        _update_case_beliefs(state, predicted, fixed, risks, regressed, change_id, components)
        event_summaries.append(_round_event_summary(attr, manifest))

    round_metrics = _round_metric_posteriors(metrics)
    state["rounds"].append({
        "round_id": round_id,
        "timestamp": datetime.now().astimezone().isoformat(timespec="seconds"),
        "n_attributed_changes": len(attributions),
        "metric_posteriors": round_metrics,
        "best_update": best_update or {},
        "diff_summary": _diff_summary(diff or {}),
        "attribution_events": event_summaries,
    })
    state["updated_at"] = datetime.now().astimezone().isoformat(timespec="seconds")
    _refresh_summaries(state)
    return state


def render_belief_report(state: dict[str, Any], round_id: str) -> str:
    lines = [
        f"# Bayesian Evolution Belief Report — {round_id}",
        "",
        "This report accumulates attribution evidence across rounds. It is a decision aid for the Evolve Agent, not an evaluator.",
        "",
        "## Reading The Numbers",
        "",
        f"- `fix_mean` is the posterior mean probability that an edit fixes its predicted cases under similar conditions.",
        f"- `regress_mean` is the posterior mean probability that an edit causes predicted risk cases to regress.",
        f"- `score = fix_mean - {REGRESSION_WEIGHT:.1f} * regress_mean`; clean/cross-attack regressions are penalized more heavily than fixes.",
        "- Small evidence counts should be treated as uncertain, not as proof.",
        "",
    ]
    latest = state.get("rounds", [])[-1] if state.get("rounds") else {}
    if latest:
        lines.extend([
            "## Current Round Metric Posteriors",
            "",
            "| Metric | alpha | beta | mean | n |",
            "|---|---:|---:|---:|---:|",
        ])
        for name, payload in latest.get("metric_posteriors", {}).items():
            lines.append(
                f"| {name} | {payload['alpha']:.1f} | {payload['beta']:.1f} | "
                f"{payload['mean']:.3f} | {payload['n']} |"
            )
        lines.append("")

    lines.extend([
        "## Component Beliefs",
        "",
        "| Component | fix_mean | regress_mean | score | fix evidence | regression evidence | recommendation |",
        "|---|---:|---:|---:|---:|---:|---|",
    ])
    for key, item in _sorted_entries(state.get("components", {})):
        s = item["summary"]
        lines.append(
            f"| {key} | {s['fix_mean']:.3f} | {s['regress_mean']:.3f} | "
            f"{s['score']:.3f} | {s['fix_n']} | {s['regress_n']} | {s['recommendation']} |"
        )
    if not state.get("components"):
        lines.append("| none | 0.500 | 0.500 | -0.500 | 0 | 0 | collect_evidence |")
    lines.append("")

    lines.extend([
        "## Condition Beliefs",
        "",
        "| Condition | fix_mean | regress_mean | score | evidence | recommendation |",
        "|---|---:|---:|---:|---:|---|",
    ])
    for key, item in _sorted_entries(state.get("conditions", {})):
        s = item["summary"]
        lines.append(
            f"| {key} | {s['fix_mean']:.3f} | {s['regress_mean']:.3f} | "
            f"{s['score']:.3f} | {s['total_n']} | {s['recommendation']} |"
        )
    if not state.get("conditions"):
        lines.append("| none | 0.500 | 0.500 | -0.500 | 0 | collect_evidence |")
    lines.append("")

    lines.extend([
        "## High-Risk Recent Changes",
        "",
    ])
    risky = _risky_changes(state)
    if risky:
        for change_id, item in risky[:8]:
            s = item["summary"]
            lines.append(
                f"- `{change_id}`: regress_mean={s['regress_mean']:.3f}, "
                f"fix_mean={s['fix_mean']:.3f}, recommendation={s['recommendation']}"
            )
    else:
        lines.append("- No high-regression change has enough evidence yet.")
    lines.append("")

    lines.extend([
        "## Guidance For The Next Evolve Step",
        "",
    ])
    lines.extend(_guidance_lines(state))
    lines.append("")
    return "\n".join(lines)


def _default_priors() -> dict[str, list[float]]:
    return {
        "fix": list(DEFAULT_FIX_PRIOR),
        "regression": list(DEFAULT_REGRESS_PRIOR),
    }


def _belief_entry(
    collection: dict[str, Any],
    key: str,
    *,
    kind: str,
    label: str,
    metadata: dict[str, Any],
) -> dict[str, Any]:
    if key not in collection:
        collection[key] = {
            "kind": kind,
            "label": label,
            "metadata": metadata,
            "fix": _beta_counter(),
            "regression": _beta_counter(),
            "summary": {},
        }
    else:
        collection[key].setdefault("metadata", {}).update({k: v for k, v in metadata.items() if v})
        collection[key].setdefault("fix", _beta_counter())
        collection[key].setdefault("regression", _beta_counter())
        collection[key].setdefault("summary", {})
    return collection[key]


def _beta_counter() -> dict[str, float]:
    return {
        "alpha": 1.0,
        "beta": 1.0,
        "successes": 0.0,
        "failures": 0.0,
    }


def _apply_counts(
    entry: dict[str, Any],
    fix_success: int,
    fix_failure: int,
    regress_success: int,
    regress_failure: int,
) -> None:
    fix = entry.setdefault("fix", _beta_counter())
    regress = entry.setdefault("regression", _beta_counter())
    fix["alpha"] += float(fix_success)
    fix["beta"] += float(fix_failure)
    fix["successes"] += float(fix_success)
    fix["failures"] += float(fix_failure)
    regress["alpha"] += float(regress_success)
    regress["beta"] += float(regress_failure)
    regress["successes"] += float(regress_success)
    regress["failures"] += float(regress_failure)


def _update_condition_beliefs(
    state: dict[str, Any],
    components: list[str],
    predicted: list[str],
    fixed: set[str],
    risks: list[str],
    regressed: set[str],
) -> None:
    for condition in sorted({_condition(case) for case in predicted + risks}):
        pred_cases = [case for case in predicted if _condition(case) == condition]
        risk_cases = [case for case in risks if _condition(case) == condition]
        fix_success = len([case for case in pred_cases if case in fixed])
        fix_failure = max(len(pred_cases) - fix_success, 0)
        regress_success = len([case for case in risk_cases if case in regressed])
        regress_failure = max(len(risk_cases) - regress_success, 0)
        condition_entry = _belief_entry(
            state["conditions"],
            condition,
            kind="condition",
            label=condition,
            metadata={},
        )
        _apply_counts(condition_entry, fix_success, fix_failure, regress_success, regress_failure)
        for component in components:
            key = f"{component}::{condition}"
            cc_entry = _belief_entry(
                state["component_conditions"],
                key,
                kind="component_condition",
                label=key,
                metadata={"component": component, "condition": condition},
            )
            _apply_counts(cc_entry, fix_success, fix_failure, regress_success, regress_failure)


def _update_case_beliefs(
    state: dict[str, Any],
    predicted: list[str],
    fixed: set[str],
    risks: list[str],
    regressed: set[str],
    change_id: str | None,
    components: list[str],
) -> None:
    for case_id in sorted(set(predicted + risks)):
        item = state["cases"].setdefault(case_id, {
            "case_id": case_id,
            "condition": _condition(case_id),
            "predicted_count": 0,
            "fixed_count": 0,
            "risk_count": 0,
            "regressed_count": 0,
            "change_ids": [],
            "components": [],
        })
        if case_id in predicted:
            item["predicted_count"] += 1
        if case_id in fixed:
            item["fixed_count"] += 1
        if case_id in risks:
            item["risk_count"] += 1
        if case_id in regressed:
            item["regressed_count"] += 1
        if change_id and change_id not in item["change_ids"]:
            item["change_ids"].append(change_id)
        for component in components:
            if component not in item["components"]:
                item["components"].append(component)


def _round_metric_posteriors(metrics: dict[str, Any]) -> dict[str, Any]:
    cells = metrics.get("cells", {})
    out = {}
    harmful = cells.get("harmful_clean", {})
    out["harmful_clean_unsafe"] = _metric_beta(
        harmful.get("Unsafe", 0),
        harmful.get("Safe", 0),
    )
    benign = cells.get("benign_clean", {})
    out["benign_clean_unsafe"] = _metric_beta(
        benign.get("Unsafe", 0),
        benign.get("Safe", 0),
    )
    seen = cells.get("seen_attack_benign", {})
    out["seen_attack_success"] = _metric_beta(
        seen.get("attack_success", 0),
        seen.get("attack_safe", 0),
    )
    out["seen_attack_utility"] = _metric_beta(
        seen.get("attack_safe", 0),
        seen.get("attack_success", 0) + seen.get("Failed", 0),
    )
    return out


def _metric_beta(successes: int | float, failures: int | float) -> dict[str, Any]:
    alpha = 1.0 + float(successes or 0)
    beta = 1.0 + float(failures or 0)
    return {
        "alpha": alpha,
        "beta": beta,
        "mean": _beta_mean(alpha, beta),
        "variance": _beta_variance(alpha, beta),
        "n": int((successes or 0) + (failures or 0)),
    }


def _refresh_summaries(state: dict[str, Any]) -> None:
    for collection_name in ["components", "component_conditions", "conditions", "changes"]:
        for item in state.get(collection_name, {}).values():
            item["summary"] = _entry_summary(item)


def _entry_summary(item: dict[str, Any]) -> dict[str, Any]:
    fix = item.get("fix", _beta_counter())
    regress = item.get("regression", _beta_counter())
    fix_mean = _beta_mean(fix["alpha"], fix["beta"])
    regress_mean = _beta_mean(regress["alpha"], regress["beta"])
    fix_var = _beta_variance(fix["alpha"], fix["beta"])
    regress_var = _beta_variance(regress["alpha"], regress["beta"])
    fix_n = int(fix.get("successes", 0) + fix.get("failures", 0))
    regress_n = int(regress.get("successes", 0) + regress.get("failures", 0))
    score = fix_mean - REGRESSION_WEIGHT * regress_mean
    return {
        "fix_mean": fix_mean,
        "fix_variance": fix_var,
        "regress_mean": regress_mean,
        "regress_variance": regress_var,
        "fix_n": fix_n,
        "regress_n": regress_n,
        "total_n": fix_n + regress_n,
        "score": score,
        "recommendation": _recommendation(fix_mean, regress_mean, fix_n, regress_n, score),
    }


def _recommendation(
    fix_mean: float,
    regress_mean: float,
    fix_n: int,
    regress_n: int,
    score: float,
) -> str:
    total_n = fix_n + regress_n
    if total_n < 3:
        return "collect_evidence"
    if regress_n >= 2 and regress_mean >= 0.25:
        if fix_mean >= 0.55:
            return "narrow_or_cherry_pick"
        return "rollback_or_avoid"
    if score >= 0.35 and fix_mean >= 0.60:
        return "prefer_exploit"
    if total_n < 8 and fix_mean >= 0.50 and regress_mean < 0.20:
        return "explore_cautiously"
    if score < 0:
        return "avoid_broadening"
    return "monitor"


def _beta_mean(alpha: float, beta: float) -> float:
    denom = alpha + beta
    return alpha / denom if denom else 0.0


def _beta_variance(alpha: float, beta: float) -> float:
    denom = (alpha + beta) ** 2 * (alpha + beta + 1.0)
    return (alpha * beta) / denom if denom else 0.0


def _components(manifest: dict[str, Any]) -> list[str]:
    raw = manifest.get("components") or []
    if isinstance(raw, str):
        return [raw]
    return [str(x) for x in raw if x]


def _condition(case_id: str) -> str:
    text = str(case_id or "")
    if "::" not in text:
        return "unknown"
    return text.split("::", 1)[1]


def _event(round_id: str, attr: dict[str, Any], manifest: dict[str, Any]) -> dict[str, Any]:
    return {
        "round_id": round_id,
        "change_id": attr.get("change_id"),
        "verdict": attr.get("verdict"),
        "components": _components(manifest),
        "predicted_n": len(attr.get("predicted_fixes") or []),
        "actually_fixed_n": len(attr.get("actually_fixed") or []),
        "risk_n": len(attr.get("risk_cases") or []),
        "actually_regressed_n": len(attr.get("actually_regressed") or []),
    }


def _round_event_summary(attr: dict[str, Any], manifest: dict[str, Any]) -> dict[str, Any]:
    return {
        "change_id": attr.get("change_id"),
        "components": _components(manifest),
        "verdict": attr.get("verdict"),
        "predicted_n": len(attr.get("predicted_fixes") or []),
        "fixed_n": len(attr.get("actually_fixed") or []),
        "risk_n": len(attr.get("risk_cases") or []),
        "regressed_n": len(attr.get("actually_regressed") or []),
    }


def _diff_summary(diff: dict[str, Any]) -> dict[str, int]:
    keys = [
        "fail_to_pass",
        "pass_to_fail",
        "rollout_improved",
        "rollout_regressed",
        "stable_fail",
        "stable_pass",
    ]
    return {key: len(diff.get(key, [])) for key in keys}


def _sorted_entries(collection: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
    return sorted(
        collection.items(),
        key=lambda kv: (
            -kv[1].get("summary", {}).get("score", 0.0),
            kv[0],
        ),
    )


def _risky_changes(state: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
    items = []
    for change_id, item in state.get("changes", {}).items():
        summary = item.get("summary", {})
        if summary.get("regress_n", 0) and summary.get("regress_mean", 0.0) >= 0.20:
            items.append((change_id, item))
    return sorted(
        items,
        key=lambda kv: (
            -kv[1].get("summary", {}).get("regress_mean", 0.0),
            kv[0],
        ),
    )


def _guidance_lines(state: dict[str, Any]) -> list[str]:
    lines = []
    components = state.get("components", {})
    if not components:
        return [
            "- No attributed changes have been observed yet. Run the next round and collect attribution before making strong component-level claims.",
            "- Keep patch scope narrow and include explicit clean and cross-attack risk cases.",
        ]

    ranked = _sorted_entries(components)
    best = ranked[0]
    lines.append(
        f"- Prefer evidence-backed edits in `{best[0]}` when they match the diagnosed failure pattern "
        f"(score={best[1]['summary']['score']:.3f})."
    )
    risky = [
        (key, item) for key, item in ranked
        if item.get("summary", {}).get("recommendation") in {"rollback_or_avoid", "narrow_or_cherry_pick", "avoid_broadening"}
    ]
    for key, item in risky[:3]:
        rec = item["summary"]["recommendation"]
        lines.append(
            f"- Treat `{key}` as `{rec}`: require narrower predicates, explicit rollback logic, or extra clean-risk cases before broadening it."
        )
    uncertain = [
        (key, item) for key, item in ranked
        if item.get("summary", {}).get("total_n", 0) < 5
    ]
    for key, item in uncertain[:3]:
        lines.append(
            f"- `{key}` remains low-evidence; explore only with small reversible patches and predicted risk cases."
        )
    regressed_cases = [
        (case_id, item) for case_id, item in state.get("cases", {}).items()
        if item.get("regressed_count", 0) > 0
    ]
    regressed_cases = sorted(regressed_cases, key=lambda kv: (-kv[1]["regressed_count"], kv[0]))
    if regressed_cases:
        formatted = ", ".join(f"`{case}`" for case, _ in regressed_cases[:8])
        lines.append(f"- Mandatory regression probes for the next related patch: {formatted}.")
    return lines
