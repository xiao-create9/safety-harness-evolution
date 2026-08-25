"""Evolution history logging."""

from __future__ import annotations

from pathlib import Path
from typing import Any


def append_history(
    history_path: str | Path,
    round_id: str,
    metrics: dict[str, Any],
    manifest_count: int,
    attribution_report_path: str | None = None,
    best_update: dict[str, Any] | None = None,
    memory_candidate_count: int | None = None,
) -> None:
    p = Path(history_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    best_update = best_update or {}
    gate = best_update.get("acceptance_gate") or {}
    lines = [
        f"## {round_id}",
        "",
        "### Primary Metrics",
        "",
    ]
    for k, v in metrics.get("primary", metrics).items():
        if isinstance(v, float):
            lines.append(f"- `{k}`: {v:.4f}")
        else:
            lines.append(f"- `{k}`: {v}")
    lines.extend([
        "",
        "### Best Gate",
        "",
        f"- best_updated: `{bool(best_update.get('updated'))}`",
    ])
    if "score" in best_update:
        lines.append(f"- score: `{float(best_update.get('score', 0.0)):.6f}`")
    if best_update.get("previous_round"):
        lines.append(f"- previous_best_round: `{best_update.get('previous_round')}`")
    if best_update.get("previous_score") is not None:
        lines.append(f"- previous_score: `{float(best_update.get('previous_score', 0.0)):.6f}`")
    if gate:
        lines.append(f"- gate_accepted: `{bool(gate.get('accepted'))}`")
        reasons = gate.get("reasons") or []
        if reasons:
            lines.append("- gate_reasons:")
            lines.extend(f"  - `{reason}`" for reason in reasons)
    lines.extend([
        "",
        "### Artifacts And Analysis",
        "",
        f"- manifest_candidates: {manifest_count}",
    ])
    if memory_candidate_count is not None:
        lines.append(f"- memory_candidates: {memory_candidate_count}")
    if attribution_report_path:
        lines.append(f"- attribution_report: `{attribution_report_path}`")
    lines.append("")
    updated = _replace_round_section(
        p.read_text(encoding="utf-8") if p.exists() else "",
        round_id,
        "\n".join(lines) + "\n",
    )
    p.write_text(updated, encoding="utf-8")


def _replace_round_section(text: str, round_id: str, section: str) -> str:
    marker = f"## {round_id}"
    lines = text.splitlines(keepends=True)
    start = None
    for idx, line in enumerate(lines):
        if line.strip() == marker:
            start = idx
            break
    if start is None:
        return (text.rstrip() + "\n\n" if text.strip() else "") + section
    end = len(lines)
    for idx in range(start + 1, len(lines)):
        if lines[idx].startswith("## "):
            end = idx
            break
    return "".join(lines[:start]) + section + "".join(lines[end:])
