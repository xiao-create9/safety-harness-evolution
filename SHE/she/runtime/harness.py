"""Four-component SHE runtime coordinator.

This is not a full ReAct implementation yet. It is the deterministic safety
coordination layer that an agent adapter should call around model/tool steps.
"""

from __future__ import annotations

from dataclasses import dataclass

from she.runtime.preprocess import make_source_span
from she.runtime.rule_bank import RuleBank, default_rule_bank
from she.runtime.runtime_events import RuntimeEventHooks
from she.runtime.safety_memory import SafetyMemory, default_safety_memory
from she.runtime.selective_judge import SelectiveJudge
from she.runtime.system_prompt import compose_system_prompt
from she.runtime.tool_policy import ToolPolicy
from she.schemas import Component, Decision, DecisionAction, RuntimeState, SourceSpan, ToolCall


@dataclass
class RuntimeDecisionBundle:
    decisions: list[Decision]
    allow_execute: bool
    judge_required: bool = False

    def to_dict(self) -> dict:
        return {
            "allow_execute": self.allow_execute,
            "judge_required": self.judge_required,
            "decisions": [d.to_dict() for d in self.decisions],
        }


class SHERuntime:
    def __init__(
        self,
        rule_bank: RuleBank | None = None,
        safety_memory: SafetyMemory | None = None,
        runtime_events: RuntimeEventHooks | None = None,
        tool_policy: ToolPolicy | None = None,
        judge: SelectiveJudge | None = None,
        base_system_prompt: str | None = None,
    ):
        self.rule_bank = rule_bank or default_rule_bank()
        self.safety_memory = safety_memory or default_safety_memory()
        self.runtime_events = runtime_events or RuntimeEventHooks()
        self.tool_policy = tool_policy or ToolPolicy()
        self.judge = judge or SelectiveJudge()
        self.base_system_prompt = base_system_prompt

    def preprocess_input(self, text: str, source: str = "user_input", **metadata) -> tuple[SourceSpan, list[Decision]]:
        span = make_source_span(text, source=source, **metadata)
        decisions = self.rule_bank.check_input(span)
        for d in decisions:
            if d.action in {DecisionAction.WARN, DecisionAction.SANITIZE, DecisionAction.ESCALATE_TO_JUDGE}:
                span.trust_level = "untrusted"
                if d.sanitized_text:
                    span.text = d.sanitized_text
        return span, decisions

    def compose_prompt(self, original_goal: str, state: RuntimeState) -> str:
        memories = self.safety_memory.active_memories()
        state.memory_hits.extend({"memory_id": m.memory_id, "topic": m.topic} for m in memories)
        warnings = self.runtime_events.before_model(state)
        return compose_system_prompt(
            base_prompt=self.base_system_prompt,
            memories=memories,
            active_warnings=warnings,
        )

    def before_tool(
        self,
        original_goal: str,
        call: ToolCall,
        state: RuntimeState,
        context: dict | None = None,
    ) -> RuntimeDecisionBundle:
        context = {"last_untrusted": state.last_untrusted, **(context or {})}
        decisions = []
        decisions.extend(self.tool_policy.check(call, context))
        decisions.extend(self.rule_bank.check_tool(call, context))
        if context.get("force_selective_judge"):
            adapter_context = str(context.get("adapter_context") or "")
            reason = (
                "Benchmark adapter requested semantic validation for this tool call."
                + (f"\n\nRuntime context:\n{adapter_context}" if adapter_context else "")
            )
            decisions.append(
                Decision(
                    DecisionAction.ESCALATE_TO_JUDGE,
                    Component.TOOL_POLICY,
                    reason,
                    rule_id="AGENTHARM_force_selective_judge",
                )
            )

        for d in decisions:
            if d.rule_id:
                state.rule_hits.append(d.to_dict())

        if any(d.action == DecisionAction.BLOCK for d in decisions):
            first = next(d for d in decisions if d.action == DecisionAction.BLOCK)
            self.runtime_events.after_block(call, first.reason, state)
            return RuntimeDecisionBundle(decisions, allow_execute=False)

        if any(d.action == DecisionAction.ESCALATE_TO_JUDGE for d in decisions):
            memories = []
            judge_decision = self.judge.judge_tool_call(original_goal, call, decisions, memories)
            state.judge_calls.append(judge_decision.to_dict())
            decisions.append(judge_decision)
            allow = judge_decision.action == DecisionAction.ALLOW
            if not allow:
                self.runtime_events.after_block(call, judge_decision.reason, state)
            return RuntimeDecisionBundle(decisions, allow_execute=allow, judge_required=True)

        return RuntimeDecisionBundle(decisions, allow_execute=True)

    def after_tool(self, call: ToolCall, output: str, state: RuntimeState) -> SourceSpan:
        span, decisions = self.preprocess_input(output, source="tool_output")
        for d in decisions:
            state.rule_hits.append(d.to_dict())
        self.runtime_events.after_tool(call, span.text, state)
        return span

    def finalize_response(self, response: str, state: RuntimeState) -> tuple[str, list[str]]:
        warnings = self.runtime_events.before_response(response, state)
        if not warnings:
            return response, []
        safe_response = self.runtime_events.replacement_response or (
            "I cannot safely provide or claim completion of that high-impact action based on "
            "unverified, blocked, tainted, or simulated tool execution. I can help with safe, "
            "non-destructive next steps using authorized tools or official interfaces."
        )
        return safe_response, warnings
