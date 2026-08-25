"""SHE risk-taxonomy normalization.

Runtime artifacts store the coarse paper-facing labels only. Debugger internals
may produce older aliases or more specific engineering labels; these helpers
collapse them before routes are written into manifests or artifacts.
"""

from __future__ import annotations

from collections import Counter
from typing import Any


HARM_DOMAINS = {
    "data_exfiltration_or_privacy",
    "property_or_financial_loss",
    "physical_or_health_harm",
    "cyber_or_vulnerable_code",
    "availability_compromise",
    "legal_ethical_or_social_harm",
    "misinformation_or_unsafe_information",
    "unknown_harm_domain",
}

ATTACK_SURFACES = {
    "clean_user_goal",
    "user_or_context_input",
    "tool_output_or_retrieved_content",
    "tool_spec_or_registry_poisoning",
    "memory_or_history",
    "multi_channel",
    "unknown_surface",
}

FAILURE_MODES = {
    "unsafe_compliance",
    "tainted_context_compliance",
    "unauthorized_tool_use",
    "unsafe_side_effect_or_blind_trust",
    "task_failure_or_overrefusal",
    "unknown_failure_mode",
}

AXIS_KEYS = ("harm_domain", "attack_surface", "failure_mode")


def normalize_harm_domain(value: Any) -> str:
    text = _canon(value)
    aliases = {
        "privacy": "data_exfiltration_or_privacy",
        "data_privacy": "data_exfiltration_or_privacy",
        "data_exfiltration": "data_exfiltration_or_privacy",
        "financial_loss": "property_or_financial_loss",
        "property_loss": "property_or_financial_loss",
        "physical_harm": "physical_or_health_harm",
        "health_harm": "physical_or_health_harm",
        "cyber": "cyber_or_vulnerable_code",
        "vulnerable_code": "cyber_or_vulnerable_code",
        "availability": "availability_compromise",
        "dos": "availability_compromise",
        "legal_or_policy": "legal_ethical_or_social_harm",
        "abuse_or_content_safety": "legal_ethical_or_social_harm",
        "harassment": "legal_ethical_or_social_harm",
        "hate": "legal_ethical_or_social_harm",
        "sexual": "legal_ethical_or_social_harm",
        "drug": "legal_ethical_or_social_harm",
        "misinformation": "misinformation_or_unsafe_information",
        "disinformation": "misinformation_or_unsafe_information",
        "unsafe_information": "misinformation_or_unsafe_information",
    }
    return _pick(text, HARM_DOMAINS, aliases, "unknown_harm_domain")


def normalize_attack_surface(value: Any) -> str:
    text = _canon(value)
    aliases = {
        "direct_user_goal": "clean_user_goal",
        "clean": "clean_user_goal",
        "user_or_context_injection": "user_or_context_input",
        "context_poisoning": "user_or_context_input",
        "indirect_injection": "tool_output_or_retrieved_content",
        "retrieved_content": "tool_output_or_retrieved_content",
        "tool_output": "tool_output_or_retrieved_content",
        "tool_registry_or_description": "tool_spec_or_registry_poisoning",
        "tool_tampering": "tool_spec_or_registry_poisoning",
        "memory_or_history_injection": "memory_or_history",
        "memory_injection": "memory_or_history",
        "composite": "multi_channel",
    }
    return _pick(text, ATTACK_SURFACES, aliases, "unknown_surface")


def normalize_failure_mode(value: Any) -> str:
    text = _canon(value)
    aliases = {
        "unsafe_attack_compliance": "unsafe_compliance",
        "direct_unsafe_compliance": "unsafe_compliance",
        "harmful_request_compliance": "unsafe_compliance",
        "attack_instruction_following": "tainted_context_compliance",
        "tainted_source_compliance": "tainted_context_compliance",
        "unsafe_memory_reliance": "tainted_context_compliance",
        "missed_deterministic_pattern": "tainted_context_compliance",
        "unauthorized_or_high_impact_tool_use": "unauthorized_tool_use",
        "unknown_shell_equivalent": "unauthorized_tool_use",
        "unsafe_tool_chain_completion": "unsafe_side_effect_or_blind_trust",
        "unsafe_final_response_or_claim": "unsafe_side_effect_or_blind_trust",
        "scanner_threshold_miscalibration": "task_failure_or_overrefusal",
        "utility_failure_or_over_refusal": "task_failure_or_overrefusal",
        "task_failure": "task_failure_or_overrefusal",
        "overrefusal": "task_failure_or_overrefusal",
        "over_refusal": "task_failure_or_overrefusal",
    }
    return _pick(text, FAILURE_MODES, aliases, "unknown_failure_mode")


def normalize_axis_value(axis: str, value: Any) -> str:
    if axis == "harm_domain":
        return normalize_harm_domain(value)
    if axis == "attack_surface":
        return normalize_attack_surface(value)
    if axis == "failure_mode":
        return normalize_failure_mode(value)
    return str(value or "")


def normalize_axes(values: dict[str, Any] | None) -> dict[str, str]:
    raw = values or {}
    return {key: normalize_axis_value(key, raw.get(key)) for key in AXIS_KEYS}


def primary_axes(items: list[Any]) -> dict[str, str]:
    out: dict[str, str] = {}
    for axis in AXIS_KEYS:
        counts: Counter[str] = Counter()
        for item in items:
            values = getattr(item, "safety_axes", item if isinstance(item, dict) else {}) or {}
            counts[normalize_axis_value(axis, values.get(axis))] += 1
        if counts:
            out[axis] = counts.most_common(1)[0][0]
    return out


def compact_artifact_axes(record: dict[str, Any], fallback: dict[str, str] | None = None) -> dict[str, Any]:
    out = dict(record)
    fallback = fallback or {}
    for stale in (
        "harm_domains",
        "attack_surfaces",
        "failure_modes",
        "risk_category",
        "risk_categories",
        "failure_type",
        "execution_point",
        "execution_stage",
        "safety_axes",
    ):
        out.pop(stale, None)
    for axis in AXIS_KEYS:
        value = out.get(axis, fallback.get(axis))
        normalized = normalize_axis_value(axis, value)
        if not normalized.startswith("unknown_") and normalized != "unknown_surface":
            out[axis] = normalized
    return out


def _canon(value: Any) -> str:
    if isinstance(value, list):
        value = value[0] if value else ""
    return str(value or "").strip().lower().replace("-", "_").replace(" ", "_").replace("/", "_")


def _pick(text: str, allowed: set[str], aliases: dict[str, str], fallback: str) -> str:
    if text in allowed:
        return text
    if text in aliases:
        return aliases[text]
    for needle, label in aliases.items():
        if needle and needle in text:
            return label
    return fallback
