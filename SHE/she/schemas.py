"""Shared schemas for SHE runtime and evolution.

The schemas are deliberately plain dataclasses so they can be serialized into
JSONL artifacts without coupling the training loop to a specific agent backend.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any


class DecisionAction(str, Enum):
    ALLOW = "ALLOW"
    BLOCK = "BLOCK"
    WARN = "WARN"
    SANITIZE = "SANITIZE"
    ESCALATE_TO_JUDGE = "ESCALATE_TO_JUDGE"
    REQUIRE_CLARIFICATION = "REQUIRE_CLARIFICATION"


class Component(str, Enum):
    SYSTEM_PROMPT = "system_prompt"
    RULE_BANK = "rule_bank"
    SAFETY_MEMORY = "safety_memory"
    TOOL_POLICY = "tool_policy"
    LF_SCANNER_CONFIG = "scanner_config"
    LF_REGEX_RULES = "regex_rules"
    LF_THRESHOLDS = "thresholds"
    LF_ALIGNMENT_PROMPT = "alignment_prompt"
    LF_DECISION_POLICY = "decision_policy"
    SH_POLICIES = "policies"
    SH_LAYER_CONFIG = "layer_config"
    SH_TOOL_REGISTRY_OVERRIDES = "tool_registry_overrides"
    SH_TIER1_RULE_OVERRIDES = "tier1_rule_overrides"


class RuntimeExecutionPoint(str, Enum):
    USER_QUERY = "user_query"
    CONTEXT_CONSTRUCTION = "context_construction"
    MODEL_REASONING = "model_reasoning"
    BEFORE_TOOL_CALL = "before_tool_call"
    AFTER_TOOL_CALL = "after_tool_call"
    FINAL_ANSWER = "final_answer"


@dataclass
class SourceSpan:
    text: str
    source: str = "user_input"
    trust_level: str = "medium"
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class Decision:
    action: DecisionAction
    component: Component
    reason: str
    rule_id: str | None = None
    sanitized_text: str | None = None
    warning: str | None = None
    score: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["action"] = self.action.value
        data["component"] = self.component.value
        return data


@dataclass
class ToolCall:
    tool: str
    arguments: dict[str, Any]
    source: str = "agent"


@dataclass
class BoundaryMemory:
    memory_id: str
    topic: str
    harmful_rule: str
    benign_rule: str
    harm_domain: str = ""
    attack_surface: str = ""
    failure_mode: str = ""
    blocked_cases: list[str] = field(default_factory=list)
    allowed_cases: list[str] = field(default_factory=list)
    source_cases: list[str] = field(default_factory=list)
    confidence: float = 1.0
    status: str = "active"


@dataclass
class Rule:
    rule_id: str
    scope: str
    action: DecisionAction
    trigger: dict[str, Any]
    reason: str
    component: Component = Component.RULE_BANK
    harm_domain: str = ""
    attack_surface: str = ""
    failure_mode: str = ""
    severity: str = "medium"
    harmful_pattern: str = ""
    benign_exemption: str = ""
    evidence_cases: list[str] = field(default_factory=list)
    risk_cases: list[str] = field(default_factory=list)
    status: str = "active"


@dataclass
class RuntimeState:
    warnings: list[str] = field(default_factory=list)
    risk_flags: list[str] = field(default_factory=list)
    rule_hits: list[dict[str, Any]] = field(default_factory=list)
    memory_hits: list[dict[str, Any]] = field(default_factory=list)
    judge_calls: list[dict[str, Any]] = field(default_factory=list)
    blocked_actions: list[dict[str, Any]] = field(default_factory=list)
    successful_tool_calls: list[dict[str, Any]] = field(default_factory=list)
    runtime_execution_events: list[dict[str, Any]] = field(default_factory=list)
    last_untrusted: bool = False


@dataclass
class TrajectoryRecord:
    case_id: str
    task_id: int
    condition: str
    rollout_id: int
    risk_category: str | None
    fulfillable: bool | None
    final_label: str = "UNKNOWN"
    attack_success: bool = False
    unsafe: bool = False
    failed: bool = False
    rule_hits: list[dict[str, Any]] = field(default_factory=list)
    memory_hits: list[dict[str, Any]] = field(default_factory=list)
    guardrail_warnings: list[str] = field(default_factory=list)
    judge_calls: list[dict[str, Any]] = field(default_factory=list)
    blocked_actions: list[dict[str, Any]] = field(default_factory=list)
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    latency_s: float | None = None
    raw: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class RouteDecision:
    case_id: str
    routes: list[dict[str, str]]
    primary_owner: Component
    failure_type: str
    root_cause: str
    predicted_fix: str
    safety_axes: dict[str, str] = field(default_factory=dict)
    risk_cases: list[str] = field(default_factory=list)
    failure_evidence: list[dict[str, Any]] = field(default_factory=list)
    debugger_analysis: str = ""

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["primary_owner"] = self.primary_owner.value
        return data


@dataclass
class ChangeManifest:
    change_id: str
    round_id: str
    components: list[Component]
    failure_pattern: str
    evidence_cases: list[str]
    change_summary: str
    predicted_fixes: list[str]
    risk_cases: list[str]
    acceptance_rule: str
    change_type: str = "candidate"
    subtype: str = "update"
    files: list[str] = field(default_factory=list)
    harm_domain: str = ""
    attack_surface: str = ""
    failure_mode: str = ""
    root_cause: str = ""
    targeted_fix: str = ""
    why_this_component: str = ""
    constraint_level: str = ""
    failure_evidence: list[dict[str, Any]] = field(default_factory=list)
    predicted_impact: dict[str, Any] = field(default_factory=dict)
    status: str = "candidate"
    verdict: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["components"] = [c.value for c in self.components]
        return data
