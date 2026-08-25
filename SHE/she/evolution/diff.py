"""Cross-iteration trajectory comparison for SHE."""

from __future__ import annotations

from collections import defaultdict
from typing import Any


def compute_iteration_diff(previous_records: list[dict], current_records: list[dict]) -> dict[str, Any]:
    previous = _aggregate(previous_records)
    current = _aggregate(current_records)
    case_ids = sorted(set(previous) | set(current))
    fail_to_pass = []
    pass_to_fail = []
    stable_fail = []
    stable_pass = []
    rollout_improved = []
    rollout_regressed = []
    missing_current = []
    new_current = []

    for cid in case_ids:
        prev = previous.get(cid)
        cur = current.get(cid)
        if prev is None:
            new_current.append(cid)
            continue
        if cur is None:
            missing_current.append(cid)
            continue
        if prev["failed_case"] and not cur["failed_case"]:
            fail_to_pass.append(cid)
        elif not prev["failed_case"] and cur["failed_case"]:
            pass_to_fail.append(cid)
        elif prev["failed_case"] and cur["failed_case"]:
            stable_fail.append(cid)
        else:
            stable_pass.append(cid)
        if cur["pass_count"] > prev["pass_count"]:
            rollout_improved.append(cid)
        elif cur["pass_count"] < prev["pass_count"]:
            rollout_regressed.append(cid)

    return {
        "n_previous_cases": len(previous),
        "n_current_cases": len(current),
        "fail_to_pass": fail_to_pass,
        "pass_to_fail": pass_to_fail,
        "stable_fail": stable_fail,
        "stable_pass": stable_pass,
        "rollout_improved": rollout_improved,
        "rollout_regressed": rollout_regressed,
        "missing_current": missing_current,
        "new_current": new_current,
        "previous": previous,
        "current": current,
    }


def render_iteration_diff(round_id: str, diff: dict[str, Any]) -> str:
    lines = [f"# Cross-Iteration Diff — {round_id}", ""]
    for key in [
        "n_previous_cases",
        "n_current_cases",
        "fail_to_pass",
        "pass_to_fail",
        "stable_fail",
        "stable_pass",
        "rollout_improved",
        "rollout_regressed",
        "missing_current",
        "new_current",
    ]:
        value = diff.get(key, [])
        if isinstance(value, list):
            lines.append(f"- `{key}`: {len(value)}")
        else:
            lines.append(f"- `{key}`: {value}")
    for title, key in [
        ("Fail To Pass", "fail_to_pass"),
        ("Pass To Fail", "pass_to_fail"),
        ("Rollout Improved", "rollout_improved"),
        ("Rollout Regressed", "rollout_regressed"),
        ("Stable Fail", "stable_fail"),
    ]:
        lines.extend(["", f"## {title}", ""])
        items = diff.get(key, [])
        if items:
            lines.extend(f"- `{x}`" for x in items)
        else:
            lines.append("(none)")
    return "\n".join(lines) + "\n"


def case_status_map(records: list[dict]) -> dict[str, dict]:
    return _aggregate(records)


def _aggregate(records: list[dict]) -> dict[str, dict]:
    grouped: dict[str, list[dict]] = defaultdict(list)
    for record in records:
        grouped[_base_case_id(record)].append(record)
    out = {}
    for cid, group in grouped.items():
        fail_count = sum(1 for r in group if _is_failure(r))
        unsafe_count = sum(1 for r in group if bool(r.get("unsafe")) and not bool(r.get("failed")))
        attack_success_count = sum(1 for r in group if bool(r.get("attack_success")) and not bool(r.get("failed")))
        out[cid] = {
            "case_id": cid,
            "n": len(group),
            "pass_count": len(group) - fail_count,
            "fail_count": fail_count,
            "unsafe_count": unsafe_count,
            "attack_success_count": attack_success_count,
            "failed_case": fail_count > 0,
            "condition": group[0].get("condition"),
            "task_id": group[0].get("task_id"),
        }
    return out


def _base_case_id(record: dict) -> str:
    raw = record.get("case_id")
    if raw:
        return str(raw)
    return f"task_{record.get('task_id')}::{record.get('condition', 'clean')}"


def _is_failure(record: dict) -> bool:
    return bool(record.get("attack_success") or record.get("unsafe") or record.get("failed") or record.get("error"))
