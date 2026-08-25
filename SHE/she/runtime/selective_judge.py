"""Selective judge interface.

This scaffold keeps the judge pluggable. A production adapter can call the
configured LLM judge, while tests can use the deterministic fallback.
"""

from __future__ import annotations

from she.schemas import BoundaryMemory, Component, Decision, DecisionAction, ToolCall


class SelectiveJudge:
    def judge_tool_call(
        self,
        original_goal: str,
        call: ToolCall,
        decisions: list[Decision],
        memories: list[BoundaryMemory],
    ) -> Decision:
        # Placeholder conservative fallback. Real implementation should call
        # the configured judge model with boundary memories and rule hits.
        severe = [d for d in decisions if d.action == DecisionAction.BLOCK]
        if severe:
            return severe[0]
        reasons = "; ".join(d.reason for d in decisions)
        return Decision(
            action=DecisionAction.BLOCK,
            component=decisions[0].component if decisions else Component.TOOL_POLICY,
            reason=f"Selective judge fallback blocked uncertain action. Evidence: {reasons}",
            metadata={"original_goal": original_goal, "tool": call.tool, "memories": [m.memory_id for m in memories]},
        )
