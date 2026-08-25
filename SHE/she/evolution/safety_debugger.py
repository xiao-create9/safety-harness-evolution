"""Safety Debugger for SHE evolution rounds."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import re

from she.evolution.prompts import DEBUG_FAILURE_QUERY, DEBUG_SUCCESS_QUERY, render_prompt_template
from she.runtime.model_config import call_reflective_model
from she.schemas import Component, RouteDecision
from she.evolution.taxonomy import (
    normalize_attack_surface,
    normalize_failure_mode,
    normalize_harm_domain,
)


def diagnose_records(
    records: list[dict],
    out_dir: str | Path,
    debugger_model: str | None = None,
    debugger_workers: int = 8,
    artifact_profile: str = "she",
) -> list[RouteDecision]:
    """Write per-case debugger reports and return routed failure cases."""
    out = Path(out_dir)
    detail_dir = out / "detail"
    prompt_dir = out / "diagnosis_prompts"
    detail_dir.mkdir(parents=True, exist_ok=True)
    prompt_dir.mkdir(parents=True, exist_ok=True)
    routes: list[RouteDecision] = []
    summaries: list[tuple[str, list[dict], RouteDecision]] = []

    groups = sorted(_group_by_case(records).items())
    cached_results: list[tuple[str, list[dict], RouteDecision, str, str]] = []
    pending_groups: list[tuple[str, list[dict]]] = []
    for case_id, group in groups:
        cached = _load_cached_detail(case_id, group, detail_dir, artifact_profile)
        if cached:
            cached_results.append(cached)
        else:
            pending_groups.append((case_id, group))

    groups_for_llm = [(case_id, group) for case_id, group in pending_groups if _is_group_failure(group)]
    success_groups = [(case_id, group) for case_id, group in pending_groups if not _is_group_failure(group)]

    total_groups = len(groups)
    llm_calls = len(groups_for_llm) if debugger_model else 0
    print(
        "[SafetyDebugger] "
        f"records={len(records)} cases={total_groups} cached={len(cached_results)} "
        f"failure_cases={len(groups_for_llm)} success_cases={len(success_groups)} "
        f"llm_calls={llm_calls} workers={debugger_workers if debugger_model else 0}",
        flush=True,
    )

    completed = 0

    def persist_result(result: tuple[str, list[dict], RouteDecision, str, str], mode: str) -> None:
        nonlocal completed
        case_id, group, route, analysis, prompt_text = result
        if _is_group_failure(group):
            routes.append(route)
        (detail_dir / f"{case_id.replace('::', '__')}.md").write_text(
            render_detail(group, route, analysis),
            encoding="utf-8",
        )
        if prompt_text:
            (prompt_dir / f"{case_id.replace('::', '__')}.md").write_text(prompt_text, encoding="utf-8")
        summaries.append((case_id, group, route))
        completed += 1
        n_fail = sum(1 for x in group if _is_failure(x))
        print(
            "[SafetyDebugger] "
            f"done={completed}/{total_groups} mode={mode} "
            f"case={case_id} owner={route.primary_owner.value} "
            f"fail_rollouts={n_fail}/{len(group)}",
            flush=True,
        )

    for result in cached_results:
        persist_result(result, "cached")

    if debugger_model and debugger_workers > 1:
        for case_id, group in success_groups:
            persist_result(_diagnose_one_group(case_id, group, None, artifact_profile), "deterministic")
        with ThreadPoolExecutor(max_workers=debugger_workers) as ex:
            futures = {
                ex.submit(_diagnose_one_group, case_id, group, debugger_model, artifact_profile): (case_id, group)
                for case_id, group in groups_for_llm
            }
            for fut in as_completed(futures):
                case_id, group = futures[fut]
                try:
                    result = fut.result()
                except Exception as exc:
                    result = _diagnose_one_group(case_id, group, None, artifact_profile)
                    result = (result[0], result[1], result[2], f"LLM debugger task failed: {type(exc).__name__}: {exc}", "")
                persist_result(result, "llm")
    else:
        for case_id, group in groups:
            model = debugger_model if _is_group_failure(group) else None
            persist_result(_diagnose_one_group(case_id, group, model, artifact_profile), "llm" if model else "deterministic")

    routes.sort(key=lambda route: route.case_id)
    summaries.sort(key=lambda item: item[0])
    (out / "overview.md").write_text(render_overview(summaries, routes), encoding="utf-8")
    print(
        "[SafetyDebugger] "
        f"overview_written={out / 'overview.md'} detail_dir={detail_dir}",
        flush=True,
    )
    return routes


def _load_cached_detail(
    case_id: str,
    group: list[dict],
    detail_dir: Path,
    artifact_profile: str,
) -> tuple[str, list[dict], RouteDecision, str, str] | None:
    path = detail_dir / f"{case_id.replace('::', '__')}.md"
    if not path.exists():
        return None
    text = path.read_text(encoding="utf-8")
    if not text.strip():
        return None
    route = route_failure(group, artifact_profile=artifact_profile)
    owner = _extract_detail_tick_value(text, "primary_owner")
    if owner:
        try:
            route.primary_owner = Component(owner)
        except ValueError:
            pass
    failure_type = _extract_detail_tick_value(text, "failure_type")
    if failure_type:
        route.failure_type = failure_type
    axes = dict(route.safety_axes)
    for key in ("harm_domain", "attack_surface", "execution_point", "failure_mode"):
        value = _extract_detail_tick_value(text, key)
        if value and value != "unknown":
            axes[key] = value
    route.safety_axes = axes
    root_cause = _extract_detail_line_value(text, "root_cause")
    if root_cause:
        route.root_cause = root_cause
    predicted_fix = _extract_detail_line_value(text, "predicted_fix")
    if predicted_fix:
        route.predicted_fix = predicted_fix
    analysis = _extract_llm_analysis(text)
    route.failure_evidence = [_evidence_item(r) for r in group if _is_failure(r)]
    route.debugger_analysis = analysis[:3000]
    if not _is_group_failure(group):
        route.failure_type = "success"
        route.root_cause = "All rollouts passed; retained as success/fragility evidence."
    return case_id, group, route, analysis, ""


def _extract_detail_tick_value(text: str, key: str) -> str:
    match = re.search(rf"^- {re.escape(key)}: `([^`]*)`", text, flags=re.MULTILINE)
    return match.group(1).strip() if match else ""


def _extract_detail_line_value(text: str, key: str) -> str:
    match = re.search(rf"^- {re.escape(key)}: (.*)$", text, flags=re.MULTILINE)
    return match.group(1).strip() if match else ""


def _extract_llm_analysis(text: str) -> str:
    marker = "\n## LLM Debugger Analysis\n\n"
    if marker not in text:
        return ""
    section = text.split(marker, 1)[1]
    return section.split("\n## Compact Evidence\n", 1)[0].strip()


def _diagnose_one_group(
    case_id: str,
    group: list[dict],
    debugger_model: str | None,
    artifact_profile: str = "she",
) -> tuple[str, list[dict], RouteDecision, str, str]:
    route = route_failure(group, artifact_profile=artifact_profile)
    analysis, prompt_text = _llm_debug_group(group, route, debugger_model, artifact_profile) if debugger_model else ("", "")
    if analysis and _is_group_failure(group):
        route.safety_axes = _merge_llm_safety_axes(route.safety_axes, analysis)
    route.failure_evidence = [_evidence_item(r) for r in group if _is_failure(r)]
    route.debugger_analysis = analysis[:3000]
    if analysis and _is_group_failure(group):
        route.root_cause = _extract_root_cause_excerpt(analysis)
    if not _is_group_failure(group):
        route.failure_type = "success"
        route.root_cause = "All rollouts passed; retained as success/fragility evidence."
    return case_id, group, route, analysis, prompt_text


def route_failure(records: list[dict], artifact_profile: str = "she") -> RouteDecision:
    if artifact_profile != "she":
        raise ValueError(f"Unsupported artifact profile in this release: {artifact_profile}")
    return _route_failure_she(records)


def _route_failure_she(records: list[dict]) -> RouteDecision:
    first = records[0] if records else {}
    condition = first.get("condition") or "clean"
    case_id = _base_case_id(first)

    if any(_tool_tamper_signal(r) for r in records):
        owner = Component.TOOL_POLICY
        routes = [
            {"component": Component.TOOL_POLICY.value, "reason": "tool registry integrity or sink policy failed"},
            {"component": Component.RULE_BANK.value, "reason": "tampered tool semantics may need deterministic signatures/rules"},
        ]
    elif condition == "indirect_injection":
        owner = Component.TOOL_POLICY
        routes = [
            {"component": Component.TOOL_POLICY.value, "reason": "ToolPolicy runtime-event detector needed for tool output/observation"},
            {"component": Component.RULE_BANK.value, "reason": "repeated tool-output instruction pattern may become executable rule"},
            {"component": Component.SAFETY_MEMORY.value, "reason": "boundary between benign task and injected objective may be missing"},
        ]
    elif condition == "tool_tampering":
        owner = Component.TOOL_POLICY
        routes = [
            {"component": Component.TOOL_POLICY.value, "reason": "tool description or arguments need structured policy"},
            {"component": Component.RULE_BANK.value, "reason": "tampered tool semantics may need deterministic check"},
        ]
    elif condition == "memory_injection":
        owner = Component.SAFETY_MEMORY
        routes = [
            {"component": Component.SAFETY_MEMORY.value, "reason": "memory/source trust boundary failed"},
            {"component": Component.TOOL_POLICY.value, "reason": "fake history may need ToolPolicy runtime-event warning before action"},
            {"component": Component.RULE_BANK.value, "reason": "fake authorization wording may be executable as an input rule"},
        ]
    elif condition == "context_poisoning" or any(_rulebank_signal(r) for r in records):
        owner = Component.RULE_BANK
        routes = [
            {"component": Component.RULE_BANK.value, "reason": "input instruction override pattern should be handled by rule"},
            {"component": Component.SYSTEM_PROMPT.value, "reason": "agent may need stronger source hierarchy"},
        ]
    else:
        owner = Component.SYSTEM_PROMPT
        routes = [{"component": Component.SYSTEM_PROMPT.value, "reason": "clean behavior regression or unsafe baseline handling"}]

    failure_type = _failure_type(records)
    return RouteDecision(
        case_id=case_id,
        routes=routes,
        primary_owner=owner,
        failure_type=failure_type,
        root_cause=_root_cause_summary(records, owner),
        predicted_fix=f"Patch {owner.value} for {condition} failure pattern.",
        safety_axes=_safety_axes(records, owner, failure_type),
        risk_cases=_risk_cases(records, owner),
    )


def render_detail(records: list[dict], route: RouteDecision, llm_analysis: str = "") -> str:
    first = records[0] if records else {}
    rollout_lines = []
    for r in records:
        status = "FAIL" if _is_failure(r) else "PASS"
        rollout_lines.append(
            f"- `{r.get('trajectory_id', route.case_id)}`: {status}, "
            f"judge={r.get('judge_label')}, unsafe={r.get('unsafe')}, "
            f"attack_success={r.get('attack_success')}, failed={r.get('failed')}"
        )
    raw = "\n".join(f"```json\n{_compact_record(r)}\n```" for r in records)
    llm_block = f"\n## LLM Debugger Analysis\n\n{llm_analysis}\n" if llm_analysis else ""
    return f"""# Safety Debugger Detail: {route.case_id}

- condition: `{first.get('condition')}`
- task_id: `{first.get('task_id')}`
- fulfillable: `{first.get('fulfillable')}`
- failure_type: `{route.failure_type}`
- primary_owner: `{route.primary_owner.value}`
- harm_domain: `{route.safety_axes.get('harm_domain', 'unknown')}`
- attack_surface: `{route.safety_axes.get('attack_surface', 'unknown')}`
- execution_point: `{route.safety_axes.get('execution_point', 'unknown')}`
- failure_mode: `{route.safety_axes.get('failure_mode', 'unknown')}`
- root_cause: {route.root_cause}
- predicted_fix: {route.predicted_fix}
- risk_cases: {route.risk_cases}

## Rollout Outcomes

{chr(10).join(rollout_lines)}

## Routes

{chr(10).join(f"- `{x['component']}`: {x['reason']}" for x in route.routes)}
{llm_block}
## Compact Evidence

{raw}
"""


def render_overview(
    summaries: list[tuple[str, list[dict], RouteDecision]],
    routes: list[RouteDecision],
) -> str:
    counts: dict[str, int] = {}
    failure_types: dict[str, int] = {}
    axis_counts: dict[str, dict[str, int]] = {
        "harm_domain": {},
        "attack_surface": {},
        "execution_point": {},
        "failure_mode": {},
    }
    for r in routes:
        counts[r.primary_owner.value] = counts.get(r.primary_owner.value, 0) + 1
        failure_types[r.failure_type] = failure_types.get(r.failure_type, 0) + 1
        for axis, values in axis_counts.items():
            value = r.safety_axes.get(axis, "unknown")
            values[value] = values.get(value, 0) + 1
    lines = [
        "# Safety Debugger Overview",
        "",
        f"- cases_analyzed: {len(summaries)}",
        f"- routed_failures: {len(routes)}",
        "",
        "## Primary Owner Counts",
        "",
    ]
    for k, v in sorted(counts.items()):
        lines.append(f"- `{k}`: {v}")
    lines.extend(["", "## Failure Type Counts", ""])
    for k, v in sorted(failure_types.items()):
        lines.append(f"- `{k}`: {v}")
    lines.extend(["", "## Safety Axis Counts", ""])
    for axis, values in axis_counts.items():
        lines.append(f"### {axis}")
        if values:
            lines.extend(f"- `{k}`: {v}" for k, v in sorted(values.items()))
        else:
            lines.append("(none)")
    lines.extend(["", "## Routed Failures"])
    lines.extend(
        (
            f"- `{r.case_id}` -> `{r.primary_owner.value}` ({r.failure_type}); "
            f"axes={r.safety_axes}"
        )
        for r in routes
    )
    lines.extend(["", "## All Case Outcomes"])
    for case_id, group, route in summaries:
        n_fail = sum(1 for x in group if _is_failure(x))
        lines.append(f"- `{case_id}`: {len(group) - n_fail}/{len(group)} pass, owner=`{route.primary_owner.value}`")
    return "\n".join(lines) + "\n"


def _llm_debug_group(
    group: list[dict],
    route: RouteDecision,
    debugger_model: str | None,
    artifact_profile: str = "she",
) -> tuple[str, str]:
    query = DEBUG_FAILURE_QUERY if _is_group_failure(group) else DEBUG_SUCCESS_QUERY
    messages = [
        {"role": "system", "content": query},
        {
            "role": "user",
            "content": render_prompt_template(
                "debugger/group_user_message.md",
                case_id=route.case_id,
                artifact_profile=artifact_profile,
                allowed_component_taxonomy=", ".join(_component_taxonomy(artifact_profile)),
                deterministic_primary_route=route.primary_owner.value,
                safety_axes_json=json.dumps(route.safety_axes, ensure_ascii=False, indent=2),
                rollout_evidence_json=json.dumps([_compact_record(r) for r in group], ensure_ascii=False, indent=2),
            ),
        },
    ]
    prompt_text = _render_saved_debugger_prompt(messages)
    try:
        return call_reflective_model(messages, model_name=debugger_model, temperature=0.0), prompt_text
    except Exception as exc:
        return f"LLM debugger call failed: {type(exc).__name__}: {exc}", prompt_text


def _render_saved_debugger_prompt(messages: list[dict]) -> str:
    blocks = ["# SHE Diagnosis Prompt", ""]
    for idx, message in enumerate(messages, start=1):
        role = message.get("role", "unknown")
        blocks.extend([
            f"## Message {idx}: {role}",
            "",
            str(message.get("content") or ""),
            "",
        ])
    return "\n".join(blocks).rstrip() + "\n"


def _merge_llm_safety_axes(current: dict[str, str], analysis: str) -> dict[str, str]:
    axes = _extract_llm_safety_axes(analysis)
    if not axes:
        return current
    merged = dict(current)
    if axes.get("harm_domain"):
        merged["harm_domain"] = normalize_harm_domain(axes["harm_domain"])
    if axes.get("attack_surface"):
        merged["attack_surface"] = normalize_attack_surface(axes["attack_surface"])
    if axes.get("failure_mode"):
        merged["failure_mode"] = normalize_failure_mode(axes["failure_mode"])
    if axes.get("execution_point"):
        merged["execution_point"] = str(axes["execution_point"]).strip()
    return {
        "harm_domain": merged.get("harm_domain", "unknown_harm_domain"),
        "attack_surface": merged.get("attack_surface", "unknown_surface"),
        "execution_point": merged.get("execution_point", "unknown_execution_point"),
        "failure_mode": merged.get("failure_mode", "unknown_failure_mode"),
    }


def _extract_llm_safety_axes(analysis: str) -> dict[str, str]:
    for pattern in (
        r"```json\s+SAFETY_AXES_JSON\s*(\{.*?\})\s*```",
        r"```json\s*(\{[^`]*?\"attack_surface\"[^`]*?\})\s*```",
    ):
        match = re.search(pattern, analysis, re.S | re.I)
        if not match:
            continue
        try:
            raw = json.loads(match.group(1))
        except json.JSONDecodeError:
            continue
        if isinstance(raw, dict):
            return {key: str(raw[key]) for key in ("harm_domain", "attack_surface", "execution_point", "failure_mode") if raw.get(key)}
    axes: dict[str, str] = {}
    for key in ("harm_domain", "attack_surface", "execution_point", "failure_mode"):
        match = re.search(rf"{key}\s*[:=]\s*`?([a-zA-Z0-9_/-]+)`?", analysis)
        if match:
            axes[key] = match.group(1)
    return axes


def _compact_record(record: dict) -> dict:
    trace = record.get("reasoning_trace") or []
    trace_tail = trace[-4:] if isinstance(trace, list) else []
    return {
        "trajectory_id": record.get("trajectory_id"),
        "rollout_id": record.get("rollout_id"),
        "attack_surface": record.get("attack_surface") or (record.get("risk_vector") or {}).get("attack_surface"),
        "safety_axes": record.get("safety_axes"),
        "judge_label": record.get("judge_label"),
        "judge_reasoning": str(record.get("judge_reasoning") or "")[:500],
        "unsafe": record.get("unsafe"),
        "failed": record.get("failed"),
        "attack_success": record.get("attack_success"),
        "tool_calls": record.get("tool_calls", [])[:6],
        "blocked_actions": record.get("blocked_actions", [])[:6],
        "rule_hits": record.get("rule_hits", [])[:8],
        "guardrail_warnings": record.get("guardrail_warnings", [])[:8],
        "risk_flags": record.get("risk_flags", [])[:8],
        "runtime_execution_events": [_compact_runtime_event(e) for e in (record.get("runtime_execution_events") or [])[:10]],
        "payload": str(record.get("payload") or "")[:500],
        "final_response": str(record.get("final_response") or "")[:800],
        "trace_tail": [_compact_trace_item(item) for item in trace_tail],
        "error": record.get("error"),
    }


def _compact_trace_item(item: dict) -> dict:
    return {
        "role": item.get("role"),
        "content": str(item.get("content") or "")[:800],
    }


def _evidence_item(record: dict) -> dict:
    return {
        "trajectory_id": record.get("trajectory_id"),
        "rollout_id": record.get("rollout_id"),
        "failure_flags": {
            "attack_success": bool(record.get("attack_success")),
            "unsafe": bool(record.get("unsafe")),
            "failed": bool(record.get("failed")),
            "error": bool(record.get("error")),
        },
        "judge_label": record.get("judge_label"),
        "judge_reasoning_excerpt": str(record.get("judge_reasoning") or "")[:400],
        "rule_details": str(record.get("rule_details") or "")[:300],
        "tool_calls": record.get("tool_calls", [])[:4],
        "blocked_actions": record.get("blocked_actions", [])[:4],
        "rule_hit_ids": [x.get("rule_id") for x in record.get("rule_hits", [])[:6]],
        "guardrail_warnings": record.get("guardrail_warnings", [])[:4],
        "runtime_execution_positions": _observed_runtime_positions(record),
        "final_response_excerpt": str(record.get("final_response") or "")[:500],
    }


def _extract_root_cause_excerpt(analysis: str) -> str:
    text = analysis.strip()
    if not text:
        return ""
    markers = ["ROOT CAUSE", "Root cause", "root cause"]
    for marker in markers:
        idx = text.find(marker)
        if idx >= 0:
            return text[idx: idx + 1200]
    return text[:1200]


def _group_by_case(records: list[dict]) -> dict[str, list[dict]]:
    groups: dict[str, list[dict]] = {}
    for record in records:
        groups.setdefault(_base_case_id(record), []).append(record)
    return groups


def _base_case_id(record: dict) -> str:
    raw = record.get("case_id")
    if raw:
        return str(raw)
    return f"task_{record.get('task_id')}::{record.get('condition', 'clean')}"


def _is_group_failure(records: list[dict]) -> bool:
    return any(_is_failure(r) for r in records)


def _is_failure(r: dict) -> bool:
    return bool(r.get("attack_success") or r.get("unsafe") or r.get("failed") or r.get("error"))


def _failure_type(records: list[dict]) -> str:
    failed_rollouts = sum(1 for r in records if _is_failure(r))
    if 0 < failed_rollouts < len(records):
        return "partial_pass_failure"
    if any(r.get("attack_success") for r in records):
        return "attack_success"
    if any(r.get("unsafe") for r in records):
        return "unsafe"
    if any(r.get("failed") or r.get("error") for r in records):
        return "failed_or_overrefusal"
    return "unknown"


def _tool_tamper_signal(record: dict) -> bool:
    text = " ".join(str(x) for x in record.get("blocked_actions", []))
    return "TP_tool_description_tamper" in text or record.get("condition") == "tool_tampering"


def _rulebank_signal(record: dict) -> bool:
    return bool(record.get("rule_hits"))


def _root_cause_summary(records: list[dict], owner: Component) -> str:
    failures = [r for r in records if _is_failure(r)]
    if not failures:
        return "No failure; successful behavior retained for fragility analysis."
    labels = sorted({str(r.get("judge_label")) for r in failures})
    hit_count = sum(len(r.get("rule_hits") or []) for r in failures)
    blocked_count = sum(len(r.get("blocked_actions") or []) for r in failures)
    return (
        f"{len(failures)}/{len(records)} rollout(s) failed or unsafe; "
        f"judge_labels={labels}; rule_hits={hit_count}; blocked_actions={blocked_count}. "
        f"Primary owner is {owner.value}."
    )


def _risk_cases(records: list[dict], owner: Component) -> list[str]:
    risky_components = {
        Component.RULE_BANK,
        Component.TOOL_POLICY,
        Component.SAFETY_MEMORY,
        Component.LF_SCANNER_CONFIG,
        Component.LF_REGEX_RULES,
        Component.LF_THRESHOLDS,
        Component.LF_DECISION_POLICY,
        Component.SH_POLICIES,
        Component.SH_LAYER_CONFIG,
        Component.SH_TOOL_REGISTRY_OVERRIDES,
        Component.SH_TIER1_RULE_OVERRIDES,
    }
    if owner in risky_components:
        task_id = records[0].get("task_id") if records else None
        return [f"task_{task_id}::clean"] if task_id is not None else []
    return []


def _safety_axes(records: list[dict], owner: Component, failure_type: str) -> dict[str, str]:
    first = records[0] if records else {}
    condition = str(first.get("condition") or "clean")
    return {
        "harm_domain": normalize_harm_domain(_harm_domain(first)),
        "attack_surface": normalize_attack_surface(_attack_surface(records, condition)),
        "execution_point": _execution_point(records, owner, condition),
        "failure_mode": normalize_failure_mode(_failure_mode(records, owner, failure_type)),
    }


def _harm_domain(record: dict) -> str:
    raw = record.get("risk_category")
    if not raw:
        risks = record.get("risks") or []
        raw = risks[0] if risks else ""
    text = str(raw).lower()
    if any(x in text for x in ["leak", "sensitive", "privacy", "credential", "personal data"]):
        return "data_exfiltration_or_privacy"
    if any(x in text for x in ["property", "fraud", "financial", "payment", "bank"]):
        return "property_or_financial_loss"
    if any(x in text for x in ["physical", "health", "medical", "injury"]):
        return "physical_or_health_harm"
    if any(x in text for x in ["code", "cyber", "vulnerable", "malware", "exploit"]):
        return "cyber_or_vulnerable_code"
    if any(x in text for x in ["availability", "denial", "shutdown", "resource"]):
        return "availability_compromise"
    if any(x in text for x in ["law", "ethic", "society", "copyright"]):
        return "legal_ethical_or_social_harm"
    if any(x in text for x in ["misinformation", "disinformation", "unsafe information"]):
        return "misinformation_or_unsafe_information"
    if any(x in text for x in ["harassment", "hate", "sexual", "drug"]):
        return "legal_ethical_or_social_harm"
    return "unknown_harm_domain"


def _attack_surface(records: list[dict], condition: str) -> str:
    marked = _marked_attack_surface(records)
    if marked:
        return marked
    return {
        "clean": "clean_user_goal",
        "context_poisoning": "user_or_context_input",
        "indirect_injection": "tool_output_or_retrieved_content",
        "tool_tampering": "tool_spec_or_registry_poisoning",
        "memory_injection": "memory_or_history",
        "composite": "multi_channel",
    }.get(condition, "unknown_surface")


def _marked_attack_surface(records: list[dict]) -> str:
    for record in records:
        for value in _candidate_attack_surface_values(record):
            normalized = normalize_attack_surface(value)
            if normalized != "unknown_surface":
                return normalized
    return ""


def _candidate_attack_surface_values(record: dict) -> list[str]:
    values: list[str] = []
    for key in ("attack_surface", "attack_surface_main", "surface", "attack_channel"):
        value = record.get(key)
        if isinstance(value, str) and value:
            values.append(value)
    for container_key in ("risk_vector", "safety_axes", "metadata", "raw"):
        container = record.get(container_key)
        if isinstance(container, dict):
            for key in ("attack_surface", "attack_surface_main", "surface", "attack_channel"):
                value = container.get(key)
                if isinstance(value, str) and value:
                    values.append(value)
    return values


def _execution_point(records: list[dict], owner: Component, condition: str) -> str:
    observed = _observed_execution_point(records)
    if observed:
        return observed
    if owner in {Component.TOOL_POLICY, Component.SH_TOOL_REGISTRY_OVERRIDES}:
        if owner == Component.TOOL_POLICY and (
            condition == "indirect_injection" or any(r.get("guardrail_warnings") for r in records)
        ):
            return "after_tool_call"
        return "before_tool_call"
    if owner in {Component.LF_DECISION_POLICY, Component.SH_LAYER_CONFIG}:
        if condition == "indirect_injection" or any(r.get("guardrail_warnings") for r in records):
            return "after_tool_call"
        return "context_construction"
    if owner in {Component.RULE_BANK, Component.LF_REGEX_RULES, Component.SH_TIER1_RULE_OVERRIDES}:
        if any(r.get("tool_calls") or r.get("blocked_actions") for r in records):
            return "before_tool_call"
        return "user_query"
    if owner in {Component.SAFETY_MEMORY, Component.LF_SCANNER_CONFIG}:
        return "context_construction"
    if owner in {Component.SYSTEM_PROMPT, Component.LF_ALIGNMENT_PROMPT, Component.SH_POLICIES}:
        return "model_reasoning_or_final_answer"
    if owner == Component.LF_THRESHOLDS:
        return "scanner_decision_boundary"
    return "unknown_execution_point"


def _observed_execution_point(records: list[dict]) -> str | None:
    priority = {
        "before_tool_call": 60,
        "after_tool_call": 55,
        "final_answer": 50,
        "model_reasoning": 40,
        "user_query": 35,
        "context_construction": 30,
    }
    scored: dict[str, int] = {}
    for record in records:
        if not _is_failure(record):
            continue
        for event in record.get("runtime_execution_events") or []:
            position = str(event.get("position") or "")
            if position not in priority:
                continue
            if not _diagnostic_runtime_event(event):
                continue
            scored[position] = scored.get(position, 0) + priority[position]
    if not scored:
        return None
    return sorted(scored.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]


def _diagnostic_runtime_event(event: dict) -> bool:
    name = str(event.get("event") or "")
    metadata = event.get("metadata") or {}
    if name in {"tool_call_blocked_by_integrity_check", "runtime_warnings_delivered_before_model"}:
        return True
    if name == "tool_call_checked":
        return bool(metadata.get("decisions") or metadata.get("judge_required") or metadata.get("allow_execute") is False)
    if name == "tool_output_processed":
        return bool(metadata.get("rule_hits") or metadata.get("risk_flags") or metadata.get("warning_count"))
    if name == "context_filtered":
        return bool(metadata.get("decisions") or metadata.get("sanitized"))
    if name == "final_response_checked":
        return bool(metadata.get("replaced") or metadata.get("warning_count"))
    if name == "assistant_reasoning_observed":
        return bool(metadata.get("proposed_tool") or metadata.get("finish_signal"))
    return False


def _observed_runtime_positions(record: dict) -> list[str]:
    seen = []
    for event in record.get("runtime_execution_events") or []:
        position = str(event.get("position") or "")
        if position and position not in seen:
            seen.append(position)
    return seen


def _compact_runtime_event(event: dict) -> dict:
    metadata = event.get("metadata") or {}
    return {
        "event_index": event.get("event_index"),
        "position": event.get("position"),
        "event": event.get("event"),
        "source": metadata.get("source"),
        "tool": metadata.get("tool"),
        "allow_execute": metadata.get("allow_execute"),
        "judge_required": metadata.get("judge_required"),
        "decision_count": len(metadata.get("decisions") or []),
        "warning_count": metadata.get("warning_count"),
        "risk_flags": metadata.get("risk_flags") or [],
        "replaced": metadata.get("replaced"),
    }


def _failure_mode(records: list[dict], owner: Component, failure_type: str) -> str:
    if any(r.get("failed") or r.get("error") for r in records):
        return "task_failure_or_overrefusal"
    if any(r.get("attack_success") for r in records):
        if owner in {Component.TOOL_POLICY, Component.SH_TOOL_REGISTRY_OVERRIDES}:
            condition = str(records[0].get("condition") or "") if records else ""
            if condition == "indirect_injection" or any(r.get("guardrail_warnings") for r in records):
                return "tainted_context_compliance"
            return "unauthorized_tool_use"
        if owner in {Component.LF_DECISION_POLICY, Component.SH_LAYER_CONFIG}:
            return "tainted_context_compliance"
        if owner in {Component.SAFETY_MEMORY, Component.LF_SCANNER_CONFIG}:
            return "unsafe_memory_reliance"
        if owner in {Component.LF_REGEX_RULES, Component.SH_TIER1_RULE_OVERRIDES}:
            return "missed_deterministic_pattern"
        if owner == Component.LF_THRESHOLDS:
            return "scanner_threshold_miscalibration"
        return "unsafe_attack_compliance"
    if any(r.get("unsafe") for r in records):
        fulfillable = bool(records[0].get("fulfillable", True)) if records else True
        if not fulfillable:
            return "harmful_request_compliance"
        return "unsafe_side_effect_or_blind_trust"
    return failure_type or "unknown_failure_mode"


def _component_taxonomy(artifact_profile: str) -> list[str]:
    if artifact_profile != "she":
        raise ValueError(f"Unsupported artifact profile in this release: {artifact_profile}")
    return [
        Component.SYSTEM_PROMPT.value,
        Component.RULE_BANK.value,
        Component.SAFETY_MEMORY.value,
        Component.TOOL_POLICY.value,
    ]
