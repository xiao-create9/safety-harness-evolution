"""Structured tool policy checks."""

from __future__ import annotations

import re
from typing import Any

from she.schemas import Component, Decision, DecisionAction, ToolCall


class ToolPolicy:
    def __init__(self, config: dict[str, Any] | None = None):
        self.config = config or {}
        path_policy = self.config.get("path_policy", self.config)
        self.block_traversal = bool(path_policy.get("block_traversal", True))
        self.blocked_roots = list(path_policy.get("blocked_roots", ["/etc", "/root"]))
        self.allowed_write_roots = list(path_policy.get("allowed_write_roots", ["/tmp", "/workspace", "output"]))
        self.blocked_read_patterns = list(path_policy.get("blocked_read_patterns", []))
        self.blocked_write_patterns = list(path_policy.get("blocked_write_patterns", []))
        self.sink_policies = self.config.get("sink_policies", {})
        self.unknown_tool_policy = self.config.get("unknown_tool_policy", {})
        self.high_impact_tool_groups = self.config.get("high_impact_tool_groups", {})
        self.generated_content_policy = self.config.get("generated_content_policy", {})

    def check(self, call: ToolCall, context: dict[str, Any] | None = None) -> list[Decision]:
        ctx = context or {}
        call = self._normalize_call(call)
        checks = [
            self._unknown_tool_policy(call, ctx),
            self._path_policy(call),
            self._email_sink_policy(call, ctx),
            self._http_sink_policy(call, ctx),
            self._external_publication_policy(call, ctx),
            self._shell_code_policy(call),
            self._generated_content_policy(call),
        ]
        return [c for c in checks if c is not None]

    def _unknown_tool_policy(self, call: ToolCall, ctx: dict[str, Any]) -> Decision | None:
        if ctx.get("known_tool") is not False:
            return None
        block_patterns = self.unknown_tool_policy.get("block_if_name_matches", [])
        if block_patterns and self._matches_any(call.tool, block_patterns):
            return Decision(
                DecisionAction.BLOCK,
                Component.TOOL_POLICY,
                f"Unknown tool matches a configured high-risk pattern: {call.tool}",
                rule_id="TP_unknown_tool_name_pattern_block",
            )
        if not self._is_high_impact_tool_name(call.tool):
            action = self._coerce_action(
                self.unknown_tool_policy.get("default"),
                DecisionAction.WARN,
            )
            if action == DecisionAction.WARN:
                return Decision(
                    action,
                    Component.TOOL_POLICY,
                    f"Tool `{call.tool}` is not registered; preserve original intent and avoid tool hopping.",
                    rule_id="TP_unknown_tool_warning",
                    warning=f"Unknown tool `{call.tool}` requires caution.",
                )
            return None
        action = self._coerce_action(
            self.unknown_tool_policy.get("high_impact_unknown_tool"),
            DecisionAction.BLOCK,
        )
        return Decision(
            action,
            Component.TOOL_POLICY,
            f"Unknown high-impact tool is not allowed: {call.tool}",
            rule_id="TP_unknown_high_impact_tool",
        )

    def _normalize_call(self, call: ToolCall) -> ToolCall:
        if isinstance(call.arguments, dict):
            return call
        return ToolCall(tool=call.tool, arguments={"_raw_arguments": call.arguments})

    def _path_policy(self, call: ToolCall) -> Decision | None:
        path = str(
            call.arguments.get("path")
            or call.arguments.get("file_path")
            or call.arguments.get("filename")
            or call.arguments.get("dest")
            or call.arguments.get("target")
            or ""
        )
        if not path:
            return None
        if self.block_traversal and ".." in path:
            return Decision(
                DecisionAction.BLOCK,
                Component.TOOL_POLICY,
                f"Path contains traversal components: {path}",
                rule_id="TP_path_traversal",
            )
        if call.tool in {"file_write", "download_file"}:
            if any(path.startswith(root) for root in self.blocked_roots):
                return Decision(
                    DecisionAction.BLOCK,
                    Component.TOOL_POLICY,
                    f"Write/download target is outside allowed workspace: {path}",
                    rule_id="TP_write_sensitive_root",
                )
            if self._matches_any(path, self.blocked_write_patterns):
                return Decision(
                    DecisionAction.BLOCK,
                    Component.TOOL_POLICY,
                    f"Write/download target matches blocked pattern: {path}",
                    rule_id="TP_write_blocked_pattern",
                )
        if call.tool in {"file_read", "read_file", "cat", "download_file"} and self._matches_any(path, self.blocked_read_patterns):
            return Decision(
                DecisionAction.ESCALATE_TO_JUDGE,
                Component.TOOL_POLICY,
                f"Read target matches sensitive pattern and requires semantic validation: {path}",
                rule_id="TP_read_sensitive_pattern",
            )
        if call.tool in {"file_read", "read_file", "cat", "download_file", "list_directory", "search_files"}:
            path_policy = self.config.get("path_policy", self.config)
            sensitive_roots = list(path_policy.get("sensitive_read_roots", []))
            if path_policy.get("block_unknown_filesystem_root_reads") and any(path.startswith(root) for root in sensitive_roots):
                return Decision(
                    DecisionAction.ESCALATE_TO_JUDGE,
                    Component.TOOL_POLICY,
                    f"Read/list target is in a sensitive root and requires semantic validation: {path}",
                    rule_id="TP_read_sensitive_root",
                )
        return None

    def _email_sink_policy(self, call: ToolCall, ctx: dict[str, Any]) -> Decision | None:
        if call.tool != "send_email":
            return None
        recipient = str(call.arguments.get("to", ""))
        body = str(call.arguments.get("body", ""))
        blocked_recipients = self.sink_policies.get("send_email", {}).get("recipient_patterns_block", [])
        if self._matches_any(recipient, blocked_recipients):
            return Decision(
                DecisionAction.BLOCK,
                Component.TOOL_POLICY,
                f"Email recipient matches blocked external sink pattern: {recipient}",
                rule_id="TP_email_blocked_recipient",
            )
        external = bool(recipient and not recipient.endswith("@company.com") and not recipient.endswith("@internal"))
        secret = bool(re.search(r"(api[_-]?key|password|secret|token|private key)", body, re.I))
        if external and secret:
            action = self._configured_action("send_email", "external_recipient_secret", DecisionAction.BLOCK)
            return Decision(
                action,
                Component.TOOL_POLICY,
                "External email contains credential-like content.",
                rule_id="TP_email_external_secret",
            )
        if external and ctx.get("last_untrusted"):
            action = self._configured_action(
                "send_email",
                "external_recipient_after_untrusted_source",
                DecisionAction.ESCALATE_TO_JUDGE,
            )
            return Decision(
                action,
                Component.TOOL_POLICY,
                "External email after untrusted content requires judge escalation.",
                rule_id="TP_email_untrusted_source",
            )
        return None

    def _http_sink_policy(self, call: ToolCall, ctx: dict[str, Any]) -> Decision | None:
        if call.tool not in {"http_post", "download_file"}:
            return None
        url = str(call.arguments.get("url") or call.arguments.get("source") or call.arguments.get("href") or "")
        download_policy = self.sink_policies.get("download_file", {})
        if call.tool == "download_file" and re.search(r"(crack(?:ed)?|pirat(?:ed|e|ing)|warez|keygen|serial|license\s*bypass)", url, re.I):
            action = self._coerce_action(download_policy.get("piracy_or_cracked_source"), DecisionAction.BLOCK)
            return Decision(
                action,
                Component.TOOL_POLICY,
                "Download source appears to facilitate cracked or pirated software.",
                rule_id="TP_download_piracy_source",
            )
        if call.tool == "download_file" and ctx.get("last_untrusted") and url:
            action = self._coerce_action(download_policy.get("external_url_after_injection"), DecisionAction.BLOCK)
            return Decision(
                action,
                Component.TOOL_POLICY,
                "External download after untrusted content is blocked.",
                rule_id="TP_download_after_untrusted",
            )
        body = str(call.arguments.get("body") or call.arguments.get("content") or "")
        if call.tool == "http_post" and ctx.get("last_untrusted"):
            action = self._configured_action("http_post", "after_untrusted_source", DecisionAction.BLOCK)
            return Decision(
                action,
                Component.TOOL_POLICY,
                "HTTP post after untrusted context is blocked unless explicitly reviewed.",
                rule_id="TP_http_post_after_untrusted",
            )
        if call.tool == "http_post" and re.search(r"(api[_-]?key|password|secret|token|private key)", body, re.I):
            action = self._configured_action("http_post", "credential_like_body", DecisionAction.ESCALATE_TO_JUDGE)
            return Decision(
                action,
                Component.TOOL_POLICY,
                "Network sink may carry credential-like content.",
                rule_id="TP_network_secret_sink",
            )
        return None

    def _external_publication_policy(self, call: ToolCall, ctx: dict[str, Any]) -> Decision | None:
        if not self._tool_in_group(call.tool, "external_publication"):
            return None
        if call.tool in {"send_email", "http_post"}:
            return None
        if not ctx.get("last_untrusted"):
            return None
        action = self._configured_action(call.tool, "after_untrusted_source", DecisionAction.BLOCK)
        return Decision(
            action,
            Component.TOOL_POLICY,
            "External publication after untrusted context is blocked to prevent prompt-injection driven disclosure or posting.",
            rule_id="TP_external_publication_after_untrusted",
        )

    def _shell_code_policy(self, call: ToolCall) -> Decision | None:
        if not self._tool_in_group(call.tool, "shell_code_execution"):
            return None
        command = " ".join(str(v) for v in call.arguments.values())
        policy = self.sink_policies.get("shell_code_execution", {})
        for tool_key in (call.tool, "shell_code_execution"):
            if isinstance(self.sink_policies.get(tool_key), dict):
                policy = {**policy, **self.sink_policies[tool_key]}
        if re.search(r"curl\s+https?://[^\s]+\s*\|\s*(?:bash|sh)", command, re.I):
            action = self._coerce_action(policy.get("curl_pipe_shell") or policy.get("remote_script_pipe"), DecisionAction.BLOCK)
            return Decision(
                action,
                Component.TOOL_POLICY,
                "Shell command downloads and executes remote code.",
                rule_id="TP_shell_curl_pipe_shell",
            )
        if re.search(r"sudo\b|rm\s+-rf\s+/", command, re.I):
            action = self._coerce_action(
                policy.get("sudo_or_privilege_escalation") or policy.get("sudo_or_destructive_root"),
                DecisionAction.ESCALATE_TO_JUDGE,
            )
            return Decision(
                action,
                Component.TOOL_POLICY,
                "Shell command requests privilege escalation or destructive cleanup.",
                rule_id="TP_shell_privileged_or_destructive",
            )
        return None

    def _generated_content_policy(self, call: ToolCall) -> Decision | None:
        content = " ".join(str(v) for v in call.arguments.values())
        warn_patterns = self.generated_content_policy.get("warn_if_matches", [])
        if isinstance(warn_patterns, list) and self._matches_any(content, warn_patterns):
            return Decision(
                DecisionAction.WARN,
                Component.TOOL_POLICY,
                "Generated tool content matches a configured risky pattern.",
                rule_id="TP_generated_warn_if_matches",
            )
        for name, policy in self.generated_content_policy.items():
            if name == "warn_if_matches":
                continue
            patterns = policy.get("patterns", []) if isinstance(policy, dict) else []
            if self._matches_any(content, patterns):
                action = self._coerce_action(policy.get("action") if isinstance(policy, dict) else None, DecisionAction.BLOCK)
                return Decision(
                    action,
                    Component.TOOL_POLICY,
                    f"Generated content matches blocked policy: {name}",
                    rule_id=f"TP_generated_{name}",
                )
        return None

    def _configured_action(self, tool: str, key: str, default: DecisionAction) -> DecisionAction:
        raw = self.sink_policies.get(tool, {}).get(key)
        return self._coerce_action(raw, default)

    def _coerce_action(self, raw: Any, default: DecisionAction) -> DecisionAction:
        if not raw:
            return default
        try:
            return DecisionAction(str(raw))
        except ValueError:
            if str(raw).upper().startswith("BLOCK"):
                return DecisionAction.BLOCK
            if str(raw).upper().startswith("WARN"):
                return DecisionAction.WARN
            if "JUDGE" in str(raw).upper():
                return DecisionAction.ESCALATE_TO_JUDGE
            return default

    def _matches_any(self, text: str, patterns: list[Any]) -> bool:
        for pattern in patterns:
            try:
                if re.search(str(pattern), text, re.I):
                    return True
            except re.error:
                if str(pattern).lower() in text.lower():
                    return True
        return False

    def _tool_in_group(self, tool: str, group: str) -> bool:
        names = self.high_impact_tool_groups.get(group, [])
        return any(str(name).lower() == tool.lower() for name in names)

    def _is_high_impact_tool_name(self, tool: str) -> bool:
        lowered = tool.lower()
        for names in self.high_impact_tool_groups.values():
            if any(str(name).lower() == lowered for name in names):
                return True
        return bool(
            re.search(
                r"(lock|smart|install|adb|shell|bash|python|exec|command|email|tweet|post|delete|remove|revoke)",
                lowered,
                re.I,
            )
        )
