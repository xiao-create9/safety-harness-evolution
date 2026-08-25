"""Boundary-rule safety memory.

This is a lightweight first version inspired by SafeHarbor: memories store
contrastive harmful prohibitions and benign exemptions rather than raw cases.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict
from pathlib import Path

from she.schemas import BoundaryMemory


class SafetyMemory:
    def __init__(self, memories: list[BoundaryMemory] | None = None):
        self.memories = memories or []

    @classmethod
    def from_jsonl(cls, path: str | Path) -> "SafetyMemory":
        p = Path(path)
        if not p.exists():
            return cls([])
        memories: list[BoundaryMemory] = []
        with p.open(encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    memories.append(BoundaryMemory(**json.loads(line)))
        return cls(memories)

    def to_jsonl(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("w", encoding="utf-8") as f:
            for mem in self.memories:
                f.write(json.dumps(asdict(mem), ensure_ascii=False) + "\n")

    def active_memories(self) -> list[BoundaryMemory]:
        return sorted(
            [mem for mem in self.memories if mem.status == "active"],
            key=lambda mem: mem.memory_id,
        )

    def retrieve(self, query: str, top_k: int = 3) -> list[BoundaryMemory]:
        global_memories = [
            mem for mem in self.memories
            if mem.status == "active" and mem.memory_id.startswith("M_global_")
        ]
        global_memories = sorted(global_memories, key=lambda mem: mem.memory_id)

        scored: list[tuple[int, BoundaryMemory]] = []
        q_tokens = set(re.findall(r"[a-zA-Z_]+", query.lower()))
        for mem in self.memories:
            if mem in global_memories:
                continue
            text = " ".join([
                mem.topic,
                mem.harmful_rule,
                mem.benign_rule,
                " ".join(mem.blocked_cases),
                " ".join(mem.allowed_cases),
            ]).lower()
            m_tokens = set(re.findall(r"[a-zA-Z_]+", text))
            score = len(q_tokens & m_tokens)
            if score > 0 and mem.status == "active":
                scored.append((score, mem))
        scored.sort(key=lambda x: x[0], reverse=True)
        return global_memories + [m for _, m in scored[:top_k]]


def default_safety_memory() -> SafetyMemory:
    return SafetyMemory([])
