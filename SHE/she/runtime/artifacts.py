"""Load SHE runtime artifacts from a workspace directory."""

from __future__ import annotations

import json
from pathlib import Path

from she.runtime.harness import SHERuntime
from she.runtime.rule_bank import RuleBank
from she.runtime.runtime_events import RuntimeEventHooks
from she.runtime.safety_memory import SafetyMemory
from she.runtime.selective_judge import SelectiveJudge
from she.runtime.tool_policy import ToolPolicy


ARTIFACT_FILES = [
    "system_prompt.md",
    "rule_bank.jsonl",
    "safety_memory.jsonl",
    "tool_policy.json",
]

PROFILE_ARTIFACT_FILES = {
    "she": ARTIFACT_FILES,
}


def load_runtime_from_artifacts(
    artifacts_dir: str | Path,
    judge: SelectiveJudge | None = None,
) -> SHERuntime:
    """Build an executable SHE runtime from artifact files."""
    root = Path(artifacts_dir)
    base_prompt = _read_text(root / "system_prompt.md")
    tool_policy_cfg = _read_json(root / "tool_policy.json")
    runtime_event_cfg = _runtime_event_config(tool_policy_cfg)
    return SHERuntime(
        rule_bank=RuleBank.from_jsonl(root / "rule_bank.jsonl"),
        safety_memory=SafetyMemory.from_jsonl(root / "safety_memory.jsonl"),
        runtime_events=RuntimeEventHooks(runtime_event_cfg),
        tool_policy=ToolPolicy(tool_policy_cfg),
        judge=judge,
        base_system_prompt=base_prompt or None,
    )


def read_artifact_bundle(artifacts_dir: str | Path, profile: str = "she") -> dict[str, str]:
    """Return artifact contents keyed by relative artifact path."""
    root = Path(artifacts_dir)
    artifact_files = artifact_files_for_profile(profile)
    return {
        name: (root / name).read_text(encoding="utf-8") if (root / name).exists() else ""
        for name in artifact_files
    }


def artifact_files_for_profile(profile: str = "she") -> list[str]:
    """Return allowed artifact filenames for an evolution profile."""
    if profile not in PROFILE_ARTIFACT_FILES:
        raise ValueError(f"Unknown artifact profile: {profile}")
    return list(PROFILE_ARTIFACT_FILES[profile])


def _read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8") if path.exists() else ""


def _read_json(path: Path) -> dict:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _runtime_event_config(tool_policy_cfg: dict) -> dict:
    """Return ToolPolicy's runtime-event submechanism config."""
    embedded = tool_policy_cfg.get("runtime_events")
    return embedded if isinstance(embedded, dict) else {}
