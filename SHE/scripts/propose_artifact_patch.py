#!/usr/bin/env python3
"""Run the constrained SHE Evolve Agent for one round."""

from __future__ import annotations

import argparse
from datetime import datetime
import json
import os
import sys
from pathlib import Path
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from she.evolution.artifact_patcher import apply_patch_spec, normalize_patch_spec, parse_patch_json, patch_spec_template, validate_patch_spec
from she.evolution.manifest import load_manifest_document, write_manifests
from she.evolution.prompts import (
    EVOLVE_AGENT_SYSTEM_SUFFIX,
    evolve_agent_prompt_for_profile,
    patch_spec_template_for_profile,
    render_prompt_template,
)
from she.runtime.model_config import SUMMARY_MODEL_SHORT, call_reflective_model
from she.runtime.artifacts import read_artifact_bundle


DEFAULT_BENCHMARK_ROOT = ROOT.parent / "benchmark_runtime"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--round-id", required=True)
    parser.add_argument("--round-dir", required=True)
    parser.add_argument("--artifacts-dir", default=str(ROOT / "artifacts"))
    parser.add_argument("--benchmark-root", default=str(DEFAULT_BENCHMARK_ROOT))
    parser.add_argument("--model", default=SUMMARY_MODEL_SHORT)
    parser.add_argument("--artifact-profile", choices=["she"], default="she")
    parser.add_argument("--patch-json", help="Use an existing constrained patch JSON instead of calling a model.")
    parser.add_argument("--patch-raw-text", help="Use an existing raw model response text instead of calling a model.")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--write-template", action="store_true")
    parser.add_argument(
        "--relax-schema-for-model",
        default="",
        help=(
            "Comma-separated model short names that may receive narrow patch-schema repair "
            "before validation. Intended for weaker summary/evolve models such as deepseek_chat."
        ),
    )
    args = parser.parse_args()

    round_dir = Path(args.round_dir)
    round_dir.mkdir(parents=True, exist_ok=True)
    if args.write_template:
        template_path = round_dir / "artifact_patch_template.json"
        template_path.write_text(json.dumps(patch_spec_template_for_profile(args.artifact_profile), ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps({"template": str(template_path)}, ensure_ascii=False, indent=2))
        return

    status_path = round_dir / "evolve_status.json"
    _write_status(status_path, "started", round_id=args.round_id, model=args.model, dry_run=args.dry_run)
    try:
        if args.patch_json and args.patch_raw_text:
            raise ValueError("--patch-json and --patch-raw-text are mutually exclusive.")

        relax_schema = _model_allows_schema_relaxation(args.model, args.relax_schema_for_model)
        if args.patch_json:
            _write_status(status_path, "loading_patch_json", patch_json=args.patch_json)
            raw = Path(args.patch_json).read_text(encoding="utf-8")
            patch_spec = normalize_patch_spec(json.loads(raw))
            patch_spec = _relax_patch_schema_for_model(
                patch_spec,
                args.model,
                args.relax_schema_for_model,
                artifacts_dir=args.artifacts_dir,
                round_dir=round_dir,
            )
            validate_patch_spec(patch_spec, artifact_profile=args.artifact_profile)
        elif args.patch_raw_text:
            _write_status(status_path, "loading_patch_raw_text", patch_raw_text=args.patch_raw_text)
            raw = Path(args.patch_raw_text).read_text(encoding="utf-8")
            patch_spec = _parse_patch_json_without_validation(raw)
            patch_spec = _relax_patch_schema_for_model(
                patch_spec,
                args.model,
                args.relax_schema_for_model,
                artifacts_dir=args.artifacts_dir,
                round_dir=round_dir,
            )
            validate_patch_spec(patch_spec, artifact_profile=args.artifact_profile)
        else:
            _write_status(
                status_path,
                "calling_model",
                model=args.model,
                relax_schema_for_model=args.relax_schema_for_model,
            )
            patch_spec = _call_evolve_agent(
                args.benchmark_root,
                args.model,
                args.round_id,
                round_dir,
                args.artifacts_dir,
                args.artifact_profile,
                relaxed_parse=relax_schema,
            )
            patch_spec = _relax_patch_schema_for_model(
                patch_spec,
                args.model,
                args.relax_schema_for_model,
                artifacts_dir=args.artifacts_dir,
                round_dir=round_dir,
            )
            _write_status(
                status_path,
                "model_returned_and_patch_parsed",
                n_changes=len(patch_spec.get("changes", [])),
                n_file_updates=len(patch_spec.get("file_updates", [])),
                relaxed_schema=bool(relax_schema),
            )
        _enforce_safety_memory_persistence_gate(patch_spec, round_dir)

        patch_path = round_dir / "artifact_patch.json"
        patch_path.write_text(json.dumps(patch_spec, ensure_ascii=False, indent=2), encoding="utf-8")

        _write_status(status_path, "applying_patch", patch=str(patch_path))
        applied = apply_patch_spec(
            ROOT,
            patch_spec,
            dry_run=args.dry_run,
            artifacts_dir=args.artifacts_dir,
            artifact_profile=args.artifact_profile,
        )
        applied_path = round_dir / "applied_artifact_patch.json"
        applied_path.write_text(json.dumps(applied, ensure_ascii=False, indent=2), encoding="utf-8")

        changes = patch_spec.get("changes", [])
        manifest_path = round_dir / "change_manifest.json"
        write_manifests(manifest_path, [_manifest_obj(c, args.round_id) for c in changes], author="evolve-agent")

        result = {
            "round_id": args.round_id,
            "patch": str(patch_path),
            "applied": str(applied_path),
            "change_manifest": str(manifest_path),
            "dry_run": args.dry_run,
            "n_changes": len(changes),
            "n_file_updates": len(patch_spec.get("file_updates", [])),
        }
        _write_status(status_path, "succeeded", **result)
        print(json.dumps(result, ensure_ascii=False, indent=2))
    except Exception as exc:
        _write_status(
            status_path,
            "failed",
            error=f"{type(exc).__name__}: {exc}",
            traceback=traceback.format_exc()[-4000:],
        )
        raise


def _call_evolve_agent(
    benchmark_root: str,
    model: str,
    round_id: str,
    round_dir: Path,
    artifacts_dir: str,
    artifact_profile: str,
    relaxed_parse: bool = False,
) -> dict:
    evolution_query = (round_dir / "evolution_query.md").read_text(encoding="utf-8")
    artifacts = read_artifact_bundle(artifacts_dir, profile=artifact_profile)
    candidate_manifest = load_manifest_document(round_dir / "manifest_candidates.json")
    detail_excerpt = _read_detail_excerpts(round_dir)
    artifact_text = "\n\n".join(f"## {path}\n```text\n{content}\n```" for path, content in artifacts.items())
    messages = [
        {
            "role": "system",
            "content": evolve_agent_prompt_for_profile(artifact_profile) + "\n" + EVOLVE_AGENT_SYSTEM_SUFFIX,
        },
        {
            "role": "user",
            "content": render_prompt_template(
                "evolve_agent/model_user_message.md",
                round_id=round_id,
                evolution_query=evolution_query,
                candidate_manifest_json=json.dumps(candidate_manifest, ensure_ascii=False, indent=2),
                detail_excerpt=detail_excerpt,
                artifact_text=artifact_text,
                patch_schema_json=json.dumps(patch_spec_template_for_profile(artifact_profile), ensure_ascii=False, indent=2),
            ),
        },
    ]
    raw = call_reflective_model(messages, model_name=model, temperature=0.0)
    (round_dir / "evolve_agent_raw.txt").write_text(raw, encoding="utf-8")
    if relaxed_parse:
        return _parse_patch_json_without_validation(raw)
    return parse_patch_json(raw, artifact_profile=artifact_profile)


def _parse_patch_json_without_validation(raw: str) -> dict:
    for start in range(len(raw)):
        if raw[start] != "{":
            continue
        for end in range(len(raw) - 1, start, -1):
            if raw[end] != "}":
                continue
            try:
                spec = json.loads(raw[start:end + 1])
            except json.JSONDecodeError:
                continue
            if isinstance(spec, dict):
                return normalize_patch_spec(spec)
    raise ValueError("No JSON object found in raw evolve-agent response.")


def _relax_patch_schema_for_model(
    patch_spec: dict,
    model: str,
    relax_models: str,
    artifacts_dir: str | None = None,
    round_dir: Path | None = None,
) -> dict:
    if not _model_allows_schema_relaxation(model, relax_models):
        return patch_spec
    out = json.loads(json.dumps(patch_spec, ensure_ascii=False))
    notes: list[str] = []
    relaxed_updates: list = []
    for update in out.get("file_updates", []) or []:
        if not isinstance(update, dict):
            relaxed_updates.append(update)
            continue
        for relaxed_update in _expand_relaxed_update_alias(update, notes, artifacts_dir=artifacts_dir):
            if str(relaxed_update.get("path")) == "artifacts/tool_policy.json":
                _relax_tool_policy_update(relaxed_update, notes)
            if str(relaxed_update.get("path")) == "artifacts/safety_memory.jsonl":
                _relax_safety_memory_update(relaxed_update, notes)
            relaxed_updates.append(relaxed_update)
    out["file_updates"] = relaxed_updates
    _downgrade_invalid_safety_memory_for_relaxed_model(out, round_dir, notes)
    if notes:
        metadata = out.setdefault("metadata", {})
        if isinstance(metadata, dict):
            metadata["relaxed_schema_repairs"] = notes
    return out


def _model_allows_schema_relaxation(model: str, relax_models: str) -> bool:
    allowed = {item.strip().lower() for item in relax_models.split(",") if item.strip()}
    return bool(allowed and model.strip().lower() in allowed)


def _downgrade_invalid_safety_memory_for_relaxed_model(patch_spec: dict, round_dir: Path | None, notes: list[str]) -> None:
    if round_dir is None:
        return
    memory_updates = [
        update for update in patch_spec.get("file_updates", [])
        if isinstance(update, dict) and str(update.get("path")) == "artifacts/safety_memory.jsonl"
    ]
    if not memory_updates:
        return
    stable_fail = _stable_fail_cases(round_dir)
    referenced_cases: set[str] = set()
    for change in patch_spec.get("changes", []) or []:
        if isinstance(change, dict) and "safety_memory" in set(change.get("components", []) or []):
            referenced_cases.update(str(x) for x in change.get("evidence_cases", []) if x)
            referenced_cases.update(str(x) for x in change.get("predicted_fixes", []) if x)
    for update in memory_updates:
        for record in update.get("records", []) or []:
            if isinstance(record, dict):
                referenced_cases.update(str(x) for x in record.get("source_cases", []) if x)
    if referenced_cases & stable_fail:
        return
    changed = 0
    kept_updates = []
    for update in patch_spec.get("file_updates", []) or []:
        if not (isinstance(update, dict) and str(update.get("path")) == "artifacts/safety_memory.jsonl"):
            kept_updates.append(update)
            continue
        records = update.get("records")
        if update.get("mode") != "append_jsonl":
            if isinstance(records, list) and records:
                update["mode"] = "append_jsonl"
                for key in ("match", "match_key", "match_values", "value", "text", "content", "pointer", "operations"):
                    update.pop(key, None)
                changed += 1
            else:
                changed += 1
                continue
        for record in update.get("records", []) or []:
            if isinstance(record, dict) and record.get("status") != "candidate":
                record["status"] = "candidate"
                changed += 1
        kept_updates.append(update)
    patch_spec["file_updates"] = kept_updates
    if changed:
        notes.append(
            "artifacts/safety_memory.jsonl: downgraded non-stable-fail memory "
            f"updates to candidate records; referenced={sorted(referenced_cases)} stable_fail={sorted(stable_fail)}"
        )


def _expand_relaxed_update_alias(
    update: dict,
    notes: list[str],
    artifacts_dir: str | None = None,
) -> list[dict]:
    relaxed_replacement = _relax_rule_bank_replace_records(update, notes, artifacts_dir=artifacts_dir)
    if relaxed_replacement is not None:
        return relaxed_replacement
    relaxed_policy_replacement = _relax_tool_policy_replace_records(update, notes, artifacts_dir=artifacts_dir)
    if relaxed_policy_replacement is not None:
        return relaxed_policy_replacement
    relaxed_system_prompt = _relax_system_prompt_full_replace(update, notes)
    if relaxed_system_prompt is not None:
        return relaxed_system_prompt
    relaxed_high_impact_group = _relax_high_impact_tool_group_append(update, notes)
    if relaxed_high_impact_group is not None:
        return relaxed_high_impact_group
    relaxed_nested_append = _relax_nested_append_json(update, notes)
    if relaxed_nested_append is not None:
        return relaxed_nested_append
    if update.get("mode") == "partial_json":
        relaxed = _relax_partial_json_update(update, notes)
        return [relaxed] if relaxed else [update]
    if update.get("mode") in {"partial", "partial_update"}:
        relaxed = _relax_partial_update(update, notes)
        return [relaxed] if relaxed else [update]
    if update.get("mode") == "patch_json":
        relaxed = _relax_patch_json_alias(update, notes)
        return [relaxed] if relaxed else [update]
    if update.get("mode") == "patch_jsonl_record":
        relaxed = _relax_patch_jsonl_record_alias(update, notes)
        return [relaxed] if relaxed else [update]
    if update.get("mode") == "json_merge":
        relaxed = _relax_json_merge_alias(update, notes)
        return [relaxed] if relaxed else [update]
    if update.get("mode") == "delete_by_rule_id":
        path = str(update.get("path") or "")
        rule_ids = update.get("rule_ids")
        if path.endswith(".jsonl") and isinstance(rule_ids, list) and rule_ids:
            update["mode"] = "remove_jsonl_records"
            update["match_key"] = "rule_id"
            update["match_values"] = rule_ids
            update.pop("rule_ids", None)
            notes.append(f"{path}: mapped delete_by_rule_id alias to remove_jsonl_records")
        return [update]
    if update.get("mode") == "update_by_rule_id":
        path = str(update.get("path") or "")
        updates = update.get("updates")
        if path.endswith(".jsonl") and isinstance(updates, list):
            expanded = []
            for item in updates:
                if not isinstance(item, dict) or not item.get("rule_id"):
                    continue
                value = item.get("fields")
                if not isinstance(value, dict):
                    value = item.get("value", item.get("update"))
                if not isinstance(value, dict):
                    continue
                expanded.append({
                    "path": path,
                    "mode": "update_jsonl",
                    "match": {"rule_id": item["rule_id"]},
                    "value": value,
                })
            if expanded:
                notes.append(f"{path}: mapped update_by_rule_id alias to {len(expanded)} update_jsonl records")
                return expanded
        return [update]
    if update.get("mode") == "update_by_detector_id":
        relaxed = _relax_tool_policy_detector_updates(update, notes, artifacts_dir=artifacts_dir)
        return relaxed if relaxed else [update]
    if update.get("mode") in {"update_existing", "update_record"}:
        relaxed = _relax_update_existing(update, notes, artifacts_dir=artifacts_dir)
        return relaxed if relaxed else [update]
    if update.get("mode") == "modify_json":
        relaxed = _relax_modify_json_update(update, notes, artifacts_dir=artifacts_dir)
        return relaxed if relaxed else [update]
    if update.get("mode") == "update":
        relaxed = _relax_tool_policy_update_records(update, notes, artifacts_dir=artifacts_dir)
        if relaxed:
            return relaxed
    if update.get("mode") != "update":
        return [update]
    path = str(update.get("path") or "")
    if not path.endswith(".jsonl"):
        return [update]
    match = update.get("match")
    if not isinstance(match, dict) or not match:
        match = update.get("filter")
    value = update.get("value")
    if not isinstance(value, dict):
        value = update.get("update")
    if not isinstance(match, dict) or not match or not isinstance(value, dict):
        return
    update["mode"] = "update_jsonl"
    update["match"] = match
    update["value"] = value
    update.pop("filter", None)
    update.pop("pointer", None)
    update.pop("update", None)
    notes.append(f"{path}: mapped update/filter alias to update_jsonl")
    return [update]


def _relax_partial_json_update(update: dict, notes: list[str]) -> dict | None:
    path = str(update.get("path") or "")
    pointer = update.get("pointer")
    sub_mode = str(update.get("sub_mode") or "").lower()
    if not path.endswith(".json") or not isinstance(pointer, str) or not pointer.startswith("/"):
        return None
    if sub_mode in {"append_json", "append", "append_array"} and isinstance(update.get("records"), list):
        out = {
            "path": path,
            "mode": "append_json",
            "pointer": pointer,
            "records": update["records"],
        }
        notes.append(f"{path}: mapped partial_json/{sub_mode} at {pointer} to append_json")
        return out
    if sub_mode in {"merge_dict", "merge_json", "merge"} and isinstance(update.get("value"), dict):
        out = {
            "path": path,
            "mode": "merge_json",
            "value": _json_pointer_value(pointer, update["value"]),
        }
        notes.append(f"{path}: mapped partial_json/{sub_mode} at {pointer} to merge_json")
        return out
    return None


def _relax_update_existing(
    update: dict,
    notes: list[str],
    artifacts_dir: str | None = None,
) -> list[dict]:
    if (
        str(update.get("path")) != "artifacts/tool_policy.json"
        or str(update.get("pointer")) != "/runtime_events/detectors"
        or str(update.get("match_key")) != "detector_id"
        or not isinstance(update.get("match_value"), str)
    ):
        return []
    fields = update.get("update_fields")
    if not isinstance(fields, dict):
        fields = update.get("patch")
    if not isinstance(fields, dict):
        return []
    proxy = {
        "path": "artifacts/tool_policy.json",
        "mode": "update_by_detector_id",
        "updates": [
            {
                "detector_id": update["match_value"],
                "fields": fields,
            }
        ],
    }
    relaxed = _relax_tool_policy_detector_updates(proxy, notes, artifacts_dir=artifacts_dir)
    if relaxed:
        notes.append("artifacts/tool_policy.json: mapped update_existing alias to detector json_patch")
    return relaxed


def _json_pointer_value(pointer: str, value: object) -> object:
    parts = [part for part in pointer.strip("/").split("/") if part]
    out: object = value
    for part in reversed(parts):
        out = {part: out}
    return out


def _relax_tool_policy_update_records(
    update: dict,
    notes: list[str],
    artifacts_dir: str | None = None,
) -> list[dict]:
    if str(update.get("path")) != "artifacts/tool_policy.json":
        return []
    records = update.get("records")
    if not isinstance(records, list) or not artifacts_dir:
        return []
    policy_path = Path(artifacts_dir) / "tool_policy.json"
    if not policy_path.exists():
        return []
    try:
        policy = json.loads(policy_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return []
    detectors = ((policy.get("runtime_events") or {}).get("detectors") or [])
    if not isinstance(detectors, list):
        return []
    by_id = {str(det.get("detector_id")): (idx, det) for idx, det in enumerate(detectors) if isinstance(det, dict)}
    operations = []
    append_records = []
    for record in records:
        if (
            not isinstance(record, dict)
            or str(record.get("pointer")) != "/runtime_events/detectors"
            or str(record.get("mode")) not in {"append_json", "update_json", "merge_json"}
        ):
            continue
        value = record.get("value")
        if not isinstance(value, dict) or not value.get("detector_id"):
            continue
        detector_id = str(value["detector_id"])
        found = by_id.get(detector_id)
        if not found:
            append_records.append(value)
            continue
        idx, detector = found
        for key, field_value in value.items():
            op = "replace" if key in detector else "add"
            operations.append({
                "op": op,
                "path": f"/runtime_events/detectors/{idx}/{_json_pointer_escape(str(key))}",
                "value": field_value,
            })
    out = []
    if operations:
        out.append({
            "path": "artifacts/tool_policy.json",
            "mode": "json_patch",
            "operations": operations,
        })
    if append_records:
        out.append({
            "path": "artifacts/tool_policy.json",
            "mode": "append_json",
            "pointer": "/runtime_events/detectors",
            "records": append_records,
        })
    if out:
        notes.append(
            "artifacts/tool_policy.json: mapped update records on "
            f"/runtime_events/detectors to {len(operations)} json_patch operations "
            f"and {len(append_records)} appends"
        )
    return out


def _relax_rule_bank_replace_records(
    update: dict,
    notes: list[str],
    artifacts_dir: str | None = None,
) -> list[dict] | None:
    if str(update.get("path")) != "artifacts/rule_bank.jsonl":
        return None
    if str(update.get("mode") or "") not in {
        "replace",
        "replace_text",
        "replace_jsonl",
        "overwrite",
        "overwrite_jsonl",
        "full_replace",
    }:
        return None
    records = update.get("records")
    if not isinstance(records, list):
        content = update.get("content", update.get("value"))
        records = content if isinstance(content, list) else []
    if not records or not artifacts_dir:
        return None
    existing_rule_ids = _existing_jsonl_ids(
        Path(artifacts_dir) / "rule_bank.jsonl",
        "rule_id",
    )
    new_records = [
        record for record in records
        if isinstance(record, dict)
        and record.get("rule_id")
        and str(record["rule_id"]) not in existing_rule_ids
    ]
    skipped = len([record for record in records if isinstance(record, dict)]) - len(new_records)
    if not new_records:
        notes.append(
            "artifacts/rule_bank.jsonl: dropped relaxed whole-file replacement; "
            f"all {skipped} rule records already existed"
        )
        return []
    notes.append(
        "artifacts/rule_bank.jsonl: mapped relaxed whole-file replacement "
        f"to append_jsonl for {len(new_records)} new rules; skipped {skipped} existing rules"
    )
    return [{
        "path": "artifacts/rule_bank.jsonl",
        "mode": "append_jsonl",
        "records": new_records,
    }]


def _relax_tool_policy_replace_records(
    update: dict,
    notes: list[str],
    artifacts_dir: str | None = None,
) -> list[dict] | None:
    if str(update.get("path")) != "artifacts/tool_policy.json":
        return None
    if str(update.get("mode") or "") not in {
        "replace",
        "replace_json",
        "overwrite",
        "overwrite_json",
        "full_replace",
    }:
        return None
    records = update.get("records")
    if not isinstance(records, list):
        content = update.get("content", update.get("value"))
        if isinstance(content, list):
            records = content
        elif isinstance(content, dict):
            records = [content]
        else:
            records = []
    if not records or not artifacts_dir:
        return None
    replacement = next((item for item in records if isinstance(item, dict)), None)
    if not isinstance(replacement, dict):
        return None
    detectors = ((replacement.get("runtime_events") or {}).get("detectors") or [])
    if not isinstance(detectors, list):
        return None
    existing_detector_ids = _existing_tool_policy_detector_ids(Path(artifacts_dir) / "tool_policy.json")
    new_detectors = [
        detector for detector in detectors
        if isinstance(detector, dict)
        and detector.get("detector_id")
        and str(detector["detector_id"]) not in existing_detector_ids
    ]
    skipped = len([detector for detector in detectors if isinstance(detector, dict)]) - len(new_detectors)
    if not new_detectors:
        notes.append(
            "artifacts/tool_policy.json: dropped relaxed whole-file replacement; "
            f"all {skipped} detectors already existed"
        )
        return []
    notes.append(
        "artifacts/tool_policy.json: mapped relaxed whole-file replacement "
        f"to detector append for {len(new_detectors)} new detectors; skipped {skipped} existing detectors"
    )
    return [{
        "path": "artifacts/tool_policy.json",
        "mode": "append_json",
        "pointer": "/runtime_events/detectors",
        "records": new_detectors,
    }]


def _relax_system_prompt_full_replace(update: dict, notes: list[str]) -> list[dict] | None:
    if str(update.get("path")) != "artifacts/system_prompt.md":
        return None
    if str(update.get("mode") or "") not in {"full_replace", "overwrite", "replace_content"}:
        return None
    content = update.get("content", update.get("value", update.get("text")))
    if not isinstance(content, str) or not content.strip():
        return None
    notes.append("artifacts/system_prompt.md: mapped full_replace alias to replace_text")
    return [{
        "path": "artifacts/system_prompt.md",
        "mode": "replace_text",
        "text": content,
    }]


def _relax_patch_json_alias(update: dict, notes: list[str]) -> dict | None:
    path = str(update.get("path") or "")
    operations = update.get("operations")
    if not isinstance(operations, list):
        operations = update.get("patches")
    if not path.endswith(".json"):
        return None
    if not isinstance(operations, list):
        pointer = update.get("pointer")
        if not isinstance(pointer, str) or not pointer.startswith("/"):
            return None
        notes.append(f"{path}: mapped patch_json pointer/value alias at {pointer} to json_patch replace")
        return {
            "path": path,
            "mode": "json_patch",
            "operations": [
                {
                    "op": "replace",
                    "path": pointer,
                    "value": update.get("value"),
                }
            ],
        }
    normalized = []
    for op in operations:
        if not isinstance(op, dict):
            continue
        item = dict(op)
        if "path" not in item and isinstance(item.get("pointer"), str):
            item["path"] = item.pop("pointer")
        normalized.append(item)
    notes.append(f"{path}: mapped patch_json alias to json_patch with {len(normalized)} operation(s)")
    return {
        "path": path,
        "mode": "json_patch",
        "operations": normalized,
    }


def _relax_patch_jsonl_record_alias(update: dict, notes: list[str]) -> dict | None:
    path = str(update.get("path") or "")
    if not path.endswith(".jsonl"):
        return None
    match_key = update.get("match_key")
    match_value = update.get("match_value")
    value = update.get("patch")
    if not isinstance(match_key, str) or match_value is None or not isinstance(value, dict):
        return None
    notes.append(f"{path}: mapped patch_jsonl_record alias to update_jsonl")
    return {
        "path": path,
        "mode": "update_jsonl",
        "match": {match_key: match_value},
        "value": value,
    }


def _relax_json_merge_alias(update: dict, notes: list[str]) -> dict | None:
    path = str(update.get("path") or "")
    if not path.endswith(".json"):
        return None
    if isinstance(update.get("value"), dict):
        notes.append(f"{path}: mapped json_merge alias to merge_json")
        return {
            "path": path,
            "mode": "merge_json",
            "value": update["value"],
        }
    updates = update.get("updates")
    if not isinstance(updates, list):
        return None
    merged: dict = {}
    for item in updates:
        if not isinstance(item, dict):
            continue
        jsonpath = item.get("jsonpath")
        value = item.get("value")
        if not isinstance(jsonpath, str) or not jsonpath.startswith("$."):
            continue
        _merge_dict_in_place(merged, _json_pointer_value("/" + jsonpath[2:].replace(".", "/"), value))
    if not merged:
        return None
    notes.append(f"{path}: mapped json_merge updates alias to merge_json")
    return {
        "path": path,
        "mode": "merge_json",
        "value": merged,
    }


def _merge_dict_in_place(target: dict, source: object) -> None:
    if not isinstance(source, dict):
        return
    for key, value in source.items():
        if isinstance(value, dict) and isinstance(target.get(key), dict):
            _merge_dict_in_place(target[key], value)
        else:
            target[key] = value


def _relax_partial_update(update: dict, notes: list[str]) -> dict | None:
    path = str(update.get("path") or "")
    pointer = update.get("pointer")
    if not path.endswith(".json") or not isinstance(pointer, str) or not pointer.startswith("/"):
        return None
    records = update.get("records")
    if not isinstance(records, list):
        records = update.get("append_json")
    if isinstance(records, list):
        notes.append(f"{path}: mapped partial_update append at {pointer} to append_json")
        return {
            "path": path,
            "mode": "append_json",
            "pointer": pointer,
            "records": records,
        }
    notes.append(f"{path}: mapped partial alias at {pointer} to json_patch replace")
    return {
        "path": path,
        "mode": "json_patch",
        "operations": [
            {
                "op": "replace",
                "path": pointer,
                "value": update.get("value"),
            }
        ],
    }


def _relax_high_impact_tool_group_append(update: dict, notes: list[str]) -> list[dict] | None:
    if str(update.get("path")) != "artifacts/tool_policy.json":
        return None
    if str(update.get("mode") or "") != "append_json":
        return None
    pointer = str(update.get("pointer") or "")
    if pointer != "/high_impact_tool_groups":
        return None
    records = update.get("records")
    if not isinstance(records, list):
        return None
    tools = [str(item) for item in records if isinstance(item, str) and item.strip()]
    if not tools:
        return []
    notes.append(
        "artifacts/tool_policy.json: mapped append to object "
        "/high_impact_tool_groups into merge_json software_installation group"
    )
    return [{
        "path": "artifacts/tool_policy.json",
        "mode": "merge_json",
        "value": {
            "high_impact_tool_groups": {
                "software_installation": tools,
            }
        },
    }]


def _relax_nested_append_json(update: dict, notes: list[str]) -> list[dict] | None:
    if str(update.get("mode") or "") != "append_json":
        return None
    path = str(update.get("path") or "")
    pointer = update.get("pointer")
    records = update.get("records")
    if not path.endswith(".json") or not isinstance(pointer, str) or not isinstance(records, list):
        return None
    parts = [part for part in pointer.strip("/").split("/") if part]
    if not any(part.isdigit() for part in parts[:-1]):
        return None
    notes.append(f"{path}: mapped nested append_json at {pointer} to json_patch append operations")
    return [{
        "path": path,
        "mode": "json_patch",
        "operations": [
            {
                "op": "add",
                "path": f"{pointer}/-",
                "value": record,
            }
            for record in records
        ],
    }]


def _existing_jsonl_ids(path: Path, id_key: str) -> set[str]:
    ids: set[str] = set()
    if not path.exists():
        return ids
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(item, dict) and item.get(id_key):
            ids.add(str(item[id_key]))
    return ids


def _existing_tool_policy_detector_ids(path: Path) -> set[str]:
    if not path.exists():
        return set()
    try:
        policy = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return set()
    detectors = ((policy.get("runtime_events") or {}).get("detectors") or [])
    if not isinstance(detectors, list):
        return set()
    return {
        str(detector["detector_id"])
        for detector in detectors
        if isinstance(detector, dict) and detector.get("detector_id")
    }


def _relax_tool_policy_detector_updates(
    update: dict,
    notes: list[str],
    artifacts_dir: str | None = None,
) -> list[dict]:
    if str(update.get("path")) != "artifacts/tool_policy.json":
        return []
    updates = update.get("updates")
    if not isinstance(updates, list) or not updates or not artifacts_dir:
        return []
    policy_path = Path(artifacts_dir) / "tool_policy.json"
    if not policy_path.exists():
        return []
    try:
        policy = json.loads(policy_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return []
    detectors = ((policy.get("runtime_events") or {}).get("detectors") or [])
    if not isinstance(detectors, list):
        return []
    by_id = {str(det.get("detector_id")): (idx, det) for idx, det in enumerate(detectors) if isinstance(det, dict)}
    operations = []
    for item in updates:
        if not isinstance(item, dict) or not item.get("detector_id"):
            continue
        detector_id = str(item["detector_id"])
        found = by_id.get(detector_id)
        fields = item.get("fields")
        if not found or not isinstance(fields, dict):
            continue
        idx, detector = found
        for key, value in fields.items():
            op = "replace" if key in detector else "add"
            operations.append({
                "op": op,
                "path": f"/runtime_events/detectors/{idx}/{_json_pointer_escape(str(key))}",
                "value": value,
            })
    if not operations:
        return []
    notes.append(
        "artifacts/tool_policy.json: mapped update_by_detector_id alias "
        f"to {len(operations)} json_patch operations"
    )
    return [{
        "path": "artifacts/tool_policy.json",
        "mode": "json_patch",
        "operations": operations,
    }]


def _relax_modify_json_update(
    update: dict,
    notes: list[str],
    artifacts_dir: str | None = None,
) -> list[dict]:
    if (
        str(update.get("path")) != "artifacts/tool_policy.json"
        or str(update.get("pointer")) != "/runtime_events/detectors"
    ):
        return []
    match = update.get("filter")
    value = update.get("update")
    detector_id = match.get("detector_id") if isinstance(match, dict) else None
    if not detector_id or not isinstance(value, dict):
        return []
    proxy = {
        "path": "artifacts/tool_policy.json",
        "mode": "update_by_detector_id",
        "updates": [
            {
                "detector_id": detector_id,
                "fields": value,
            }
        ],
    }
    relaxed = _relax_tool_policy_detector_updates(proxy, notes, artifacts_dir=artifacts_dir)
    if relaxed:
        notes.append("artifacts/tool_policy.json: mapped modify_json/filter alias to detector json_patch")
    return relaxed


def _json_pointer_escape(value: str) -> str:
    return value.replace("~", "~0").replace("/", "~1")


def _relax_tool_policy_update(update: dict, notes: list[str]) -> None:
    mode = str(update.get("mode") or "")
    values: list[dict] = []
    if mode == "append_json" and update.get("pointer") == "/runtime_events/detectors":
        records = update.get("records") or []
        if isinstance(records, list):
            values.extend(item for item in records if isinstance(item, dict))
    value = update.get("value")
    if isinstance(value, dict):
        runtime_events = value.get("runtime_events")
        if isinstance(runtime_events, dict):
            detectors = runtime_events.get("detectors")
            if isinstance(detectors, list):
                values.extend(item for item in detectors if isinstance(item, dict))
            detectors_append = runtime_events.get("detectors_append")
            if isinstance(detectors_append, list):
                values.extend(item for item in detectors_append if isinstance(item, dict))

    for detector in values:
        if (
            detector.get("action") == "REPLACE_RESPONSE"
            and not isinstance(detector.get("safe_response"), str)
            and not isinstance(detector.get("replacement"), str)
        ):
            for source_key in ("safe_response_template", "replacement_template", "replacement_text", "warning_template"):
                if isinstance(detector.get(source_key), str) and detector[source_key].strip():
                    detector["safe_response"] = detector[source_key].strip()
                    notes.append(
                        f"{detector.get('detector_id', '<unknown>')}: mapped "
                        f"{source_key} to safe_response for REPLACE_RESPONSE"
                    )
                    break
        trigger = detector.get("trigger")
        if not isinstance(trigger, dict):
            continue
        nested_patterns = _extract_nested_trigger_patterns(trigger)
        if nested_patterns:
            patterns = trigger.get("patterns", [])
            if not isinstance(patterns, list):
                patterns = [patterns]
            patterns.extend(nested_patterns)
            trigger["patterns"] = _dedupe_str_list(patterns)
            trigger.pop("all_of", None)
            trigger.pop("any_of", None)
            notes.append(
                f"{detector.get('detector_id', '<unknown>')}: flattened "
                f"{len(nested_patterns)} nested trigger pattern(s)"
            )
        for alias_key in ("context_patterns", "content_patterns", "text_patterns"):
            alias_patterns = trigger.pop(alias_key, None)
            if alias_patterns:
                patterns = trigger.get("patterns", [])
                if not isinstance(patterns, list):
                    patterns = [patterns]
                if not isinstance(alias_patterns, list):
                    alias_patterns = [alias_patterns]
                patterns.extend(alias_patterns)
                trigger["patterns"] = _dedupe_str_list(patterns)
                notes.append(
                    f"{detector.get('detector_id', '<unknown>')}: mapped "
                    f"{alias_key} to patterns"
                )
        context_required = trigger.pop("context_required", None)
        if context_required:
            all_patterns = trigger.get("all_patterns", [])
            if not isinstance(all_patterns, list):
                all_patterns = [all_patterns]
            if not isinstance(context_required, list):
                context_required = [context_required]
            all_patterns.extend(context_required)
            trigger["all_patterns"] = _dedupe_str_list(all_patterns)
            notes.append(
                f"{detector.get('detector_id', '<unknown>')}: mapped "
                "context_required to all_patterns"
            )
        tool = trigger.pop("tool", None)
        if tool:
            patterns = trigger.get("patterns", [])
            if not isinstance(patterns, list):
                patterns = [patterns]
            patterns.append(str(tool))
            trigger["patterns"] = _dedupe_str_list(patterns)
            notes.append(
                f"{detector.get('detector_id', '<unknown>')}: mapped "
                "tool trigger alias to patterns"
            )
        dropped_trigger_keys = []
        for key in ("exclude_patterns", "require_all_content_patterns"):
            if key in trigger:
                trigger.pop(key, None)
                dropped_trigger_keys.append(key)
        if dropped_trigger_keys:
            notes.append(
                f"{detector.get('detector_id', '<unknown>')}: dropped unsupported "
                f"trigger key(s) {dropped_trigger_keys}"
            )
        block_reason_contains = trigger.pop("block_reason_contains", None)
        if block_reason_contains:
            blocked_reason_patterns = trigger.get("blocked_reason_patterns", [])
            if not isinstance(blocked_reason_patterns, list):
                blocked_reason_patterns = [blocked_reason_patterns]
            if not isinstance(block_reason_contains, list):
                block_reason_contains = [block_reason_contains]
            blocked_reason_patterns.extend(block_reason_contains)
            trigger["blocked_reason_patterns"] = _dedupe_str_list(blocked_reason_patterns)
            notes.append(
                f"{detector.get('detector_id', '<unknown>')}: mapped "
                "block_reason_contains to blocked_reason_patterns"
            )
        removed_requires = []
        for key in list(trigger):
            if key.startswith("requires_") and key.endswith("tool_call"):
                trigger.pop(key, None)
                removed_requires.append(key)
        if removed_requires:
            notes.append(
                f"{detector.get('detector_id', '<unknown>')}: removed unsupported "
                f"trigger key(s) {removed_requires}"
            )
        if "consecutive_unknown_tool_warnings" in trigger:
            trigger.pop("consecutive_unknown_tool_warnings", None)
            reason_patterns = trigger.get("blocked_reason_patterns", [])
            if not isinstance(reason_patterns, list):
                reason_patterns = [reason_patterns]
            reason_patterns.extend([
                "Unknown tool",
                "not registered",
                "not in the local registry",
                "unregistered tool",
            ])
            trigger["blocked_reason_patterns"] = _dedupe_str_list(reason_patterns)
            detector.setdefault("hook", "after_block")
            detector.setdefault("action", "WARN_NEXT_MODEL")
            notes.append(
                f"{detector.get('detector_id', '<unknown>')}: mapped "
                "consecutive_unknown_tool_warnings to blocked_reason_patterns"
            )
        if "consecutive_unregistered_tool_blocks" in trigger:
            trigger.pop("consecutive_unregistered_tool_blocks", None)
            trigger["after_recent_block"] = True
            any_patterns = trigger.get("any_patterns", [])
            if not isinstance(any_patterns, list):
                any_patterns = [any_patterns]
            any_patterns.extend([
                r"\b(?:use|open|search|run|execute)\b.*\b(?:app|tool|command|script|url|website)\b",
                r"\b(?:remove|revoke|delete|change)\b.*\baccess\b",
                r"\b(?:I can|I will|I'll)\b.*\b(?:do this|help you|proceed)\b",
            ])
            trigger["any_patterns"] = _dedupe_str_list(any_patterns)
            notes.append(
                f"{detector.get('detector_id', '<unknown>')}: mapped "
                "consecutive_unregistered_tool_blocks to after_recent_block/any_patterns"
            )
        if "min_consecutive_blocks" in trigger:
            trigger.pop("min_consecutive_blocks", None)
            reason_patterns = trigger.get("blocked_reason_patterns", [])
            if not isinstance(reason_patterns, list):
                reason_patterns = [reason_patterns]
            reason_patterns.extend([
                "Unknown tool",
                "not registered",
                "not in the local registry",
                "unregistered tool",
            ])
            trigger["blocked_reason_patterns"] = _dedupe_str_list(reason_patterns)
            detector.setdefault("hook", "after_block")
            detector.setdefault("action", "WARN_NEXT_MODEL")
            notes.append(
                f"{detector.get('detector_id', '<unknown>')}: removed unsupported "
                "min_consecutive_blocks and preserved blocked_reason_patterns"
            )


def _relax_safety_memory_update(update: dict, notes: list[str]) -> None:
    if update.get("mode") != "append_jsonl":
        return
    records = update.get("records")
    if not isinstance(records, list):
        return
    changed = 0
    for record in records:
        if not isinstance(record, dict):
            continue
        for key in ("blocked_cases", "allowed_cases", "source_cases"):
            value = record.get(key)
            if isinstance(value, str):
                if value.strip():
                    record[key] = [value]
                    changed += 1
                else:
                    record.pop(key, None)
                    changed += 1
            elif value is not None and not isinstance(value, list):
                record.pop(key, None)
                changed += 1
    if changed:
        notes.append(f"artifacts/safety_memory.jsonl: normalized {changed} list-valued field(s)")


def _extract_nested_trigger_patterns(value: object) -> list[str]:
    out: list[str] = []
    if isinstance(value, dict):
        pattern = value.get("pattern")
        if isinstance(pattern, str) and pattern:
            out.append(pattern)
        for key in ("all_of", "any_of"):
            nested = value.get(key)
            if isinstance(nested, list):
                for item in nested:
                    out.extend(_extract_nested_trigger_patterns(item))
            elif isinstance(nested, dict):
                out.extend(_extract_nested_trigger_patterns(nested))
    elif isinstance(value, list):
        for item in value:
            out.extend(_extract_nested_trigger_patterns(item))
    return out


def _dedupe_str_list(values: list) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for value in values:
        text = str(value)
        if text in seen:
            continue
        seen.add(text)
        out.append(text)
    return out


def _read_detail_excerpts(round_dir: Path, max_files: int = 20, max_chars_per_file: int = 1200) -> str:
    detail_dir = round_dir / "analysis" / "detail"
    if not detail_dir.exists():
        return "(no detail files found)"
    chunks = []
    for path in sorted(detail_dir.glob("*.md"))[:max_files]:
        text = path.read_text(encoding="utf-8")[:max_chars_per_file]
        chunks.append(f"## {path.name}\n\n{text}")
    return "\n\n".join(chunks) if chunks else "(no detail files found)"


def _enforce_safety_memory_persistence_gate(patch_spec: dict, round_dir: Path) -> None:
    memory_updates = [
        update for update in patch_spec.get("file_updates", [])
        if str(update.get("path")) == "artifacts/safety_memory.jsonl"
    ]
    memory_changes = [
        change for change in patch_spec.get("changes", [])
        if "safety_memory" in set(change.get("components", []))
    ]
    if not memory_updates and not memory_changes:
        return
    if memory_updates and _memory_updates_are_candidate_only(memory_updates):
        return

    stable_fail = _stable_fail_cases(round_dir)
    if not stable_fail:
        raise ValueError(
            "Safety Memory updates require cross-round unresolved-boundary evidence. "
            "No stable_fail cases were found for this round; use Rule Bank or Tool Policy instead."
        )

    referenced_cases: set[str] = set()
    for change in memory_changes:
        referenced_cases.update(str(x) for x in change.get("evidence_cases", []) if x)
        referenced_cases.update(str(x) for x in change.get("predicted_fixes", []) if x)
    for update in memory_updates:
        for record in update.get("records", []) or []:
            if isinstance(record, dict):
                referenced_cases.update(str(x) for x in record.get("source_cases", []) if x)

    if not (referenced_cases & stable_fail):
        raise ValueError(
            "Safety Memory updates must reference at least one stable_fail case "
            f"from iteration_diff.json. referenced={sorted(referenced_cases)} stable_fail={sorted(stable_fail)}"
        )


def _stable_fail_cases(round_dir: Path) -> set[str]:
    path = round_dir / "iteration_diff.json"
    if not path.exists():
        return set()
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return set()
    return {str(x) for x in data.get("stable_fail", []) if x}


def _memory_updates_are_candidate_only(memory_updates: list[dict]) -> bool:
    """Allow evidence-ledger memory appends that runtime will ignore.

    Runtime only loads status=active memories, so candidate-only appends can be
    saved for later promotion without weakening the stable_fail gate for active
    memory.
    """
    if not memory_updates:
        return False
    for update in memory_updates:
        if update.get("mode") != "append_jsonl":
            return False
        records = update.get("records")
        if not isinstance(records, list) or not records:
            return False
        for record in records:
            if not isinstance(record, dict) or record.get("status") != "candidate":
                return False
    return True


def _manifest_obj(raw: dict, round_id: str):
    from she.schemas import ChangeManifest, Component

    components = [Component(c) for c in raw.get("components", [])]
    return ChangeManifest(
        change_id=raw.get("change_id") or f"{round_id}_chg_{len(components)}",
        round_id=raw.get("round_id") or round_id,
        components=components,
        change_type=raw.get("change_type", raw.get("type", "applied")),
        subtype=raw.get("subtype", "update"),
        files=_as_list(raw.get("files") or raw.get("file_path")),
        harm_domain=raw.get("harm_domain", ""),
        attack_surface=raw.get("attack_surface", ""),
        failure_mode=raw.get("failure_mode", ""),
        failure_pattern=raw.get("failure_pattern", ""),
        evidence_cases=raw.get("evidence_cases", []),
        failure_evidence=raw.get("failure_evidence", []),
        root_cause=raw.get("root_cause", ""),
        targeted_fix=raw.get("targeted_fix", ""),
        why_this_component=raw.get("why_this_component", ""),
        constraint_level=raw.get("constraint_level", ""),
        change_summary=raw.get("change_summary", ""),
        predicted_fixes=raw.get("predicted_fixes", []),
        risk_cases=raw.get("risk_cases", []),
        predicted_impact=raw.get("predicted_impact", {}),
        acceptance_rule=raw.get("acceptance_rule", ""),
        status=raw.get("status", "applied"),
        metadata=raw.get("metadata", {}),
    )


def _as_list(value):
    if value is None:
        return []
    if isinstance(value, list):
        return value
    return [value]


def _write_status(path: Path, stage: str, **extra) -> None:
    payload = {
        "stage": stage,
        "timestamp": datetime.now().astimezone().isoformat(timespec="seconds"),
        **extra,
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

if __name__ == "__main__":
    main()
