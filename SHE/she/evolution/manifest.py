"""Manifest helpers for auditable safety-harness changes."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

from she.schemas import ChangeManifest


MANIFEST_VERSION = "1.0"
HARNESS_SPEC_VERSION = "SHE-0.1"


def write_manifests(
    path: str | Path,
    manifests: list[ChangeManifest],
    *,
    author: str = "she",
    verification_status: str = "pending",
    verification_method: str = "next_round_attribution",
) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    round_id = manifests[0].round_id if manifests else _infer_round_id(p)
    payload = {
        "manifest_version": MANIFEST_VERSION,
        "harness_spec_version": HARNESS_SPEC_VERSION,
        "iteration": round_id,
        "timestamp": datetime.now().astimezone().isoformat(timespec="seconds"),
        "author": author,
        "changes": [m.to_dict() for m in manifests],
        "verification": {
            "status": verification_status,
            "method": verification_method,
            "scheduled_at": "next iteration",
        },
    }
    with p.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def load_manifests(path: str | Path) -> list[dict]:
    p = Path(path)
    if not p.exists():
        return []
    raw = json.loads(p.read_text(encoding="utf-8"))
    if isinstance(raw, list):
        return raw
    if isinstance(raw, dict):
        return raw.get("changes", [])
    return []


def load_manifest_document(path: str | Path) -> dict:
    p = Path(path)
    if not p.exists():
        return {
            "manifest_version": MANIFEST_VERSION,
            "harness_spec_version": HARNESS_SPEC_VERSION,
            "changes": [],
        }
    raw = json.loads(p.read_text(encoding="utf-8"))
    if isinstance(raw, list):
        return {
            "manifest_version": "legacy-list",
            "harness_spec_version": "unknown",
            "changes": raw,
            "verification": {"status": "unknown"},
        }
    return raw


def _infer_round_id(path: Path) -> str:
    for part in reversed(path.parts):
        if part.startswith("R") and part[1:].isdigit():
            return part
    return "unknown"
