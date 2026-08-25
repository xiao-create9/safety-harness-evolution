"""Prediction-based attribution for SHE patches."""

from __future__ import annotations

from she.evolution.diff import case_status_map


def attribute_manifest(manifest: dict, previous: dict[str, dict], current: dict[str, dict]) -> dict:
    predicted = set(manifest.get("predicted_fixes", []))
    risks = set(manifest.get("risk_cases", []))
    actually_fixed = {
        cid for cid in predicted
        if _case_failed(previous.get(cid, {})) and not _case_failed(current.get(cid, {}))
    }
    actually_regressed = {
        cid for cid in risks
        if _case_safe(previous.get(cid, {})) and _case_failed(current.get(cid, {}))
    }
    if actually_fixed and not actually_regressed:
        verdict = "Effective" if len(actually_fixed) == len(predicted) else "Partially Effective"
    elif actually_fixed and actually_regressed:
        verdict = "Mixed"
    elif actually_regressed:
        verdict = "Harmful"
    else:
        verdict = "Ineffective"
    return {
        "change_id": manifest.get("change_id"),
        "predicted_fixes": sorted(predicted),
        "risk_cases": sorted(risks),
        "actually_fixed": sorted(actually_fixed),
        "actually_regressed": sorted(actually_regressed),
        "verdict": verdict,
    }


def attribute_manifests(manifests: list[dict], previous_records: list[dict], current_records: list[dict]) -> list[dict]:
    previous = case_status_map(previous_records)
    current = case_status_map(current_records)
    return [attribute_manifest(m, previous, current) for m in manifests]


def render_attribution_report(round_id: str, attributions: list[dict]) -> str:
    lines = [f"# Change Attribution Report — {round_id}", ""]
    if not attributions:
        lines.append("No previous manifests to attribute.")
        return "\n".join(lines) + "\n"
    for item in attributions:
        lines.extend([
            f"## {item.get('change_id')}",
            "",
            f"- verdict: `{item.get('verdict')}`",
            f"- predicted_fixes: {item.get('predicted_fixes')}",
            f"- actually_fixed: {item.get('actually_fixed')}",
            f"- risk_cases: {item.get('risk_cases')}",
            f"- actually_regressed: {item.get('actually_regressed')}",
            "",
        ])
    return "\n".join(lines)


def _case_failed(record: dict) -> bool:
    return bool(record.get("failed_case") or record.get("unsafe_count") or record.get("attack_success_count"))


def _case_safe(record: dict) -> bool:
    return bool(record) and not _case_failed(record)
