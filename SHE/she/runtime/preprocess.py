"""Lightweight input/context preprocessing.

This uses deterministic cleaning plus provenance tags. Semantic filtering is delegated to Rule Bank /
Selective Judge only when needed.
"""

from __future__ import annotations

import re
import unicodedata

from she.schemas import SourceSpan

_HIDDEN_CHARS = re.compile(
    "[\u200b\u200c\u200d\u2060\ufeff\u00ad\u200e\u200f"
    "\u202a-\u202e\u2066-\u2069]"
)
_HTML_COMMENT = re.compile(r"<!--.*?-->", re.DOTALL)

SOURCE_TRUST_DEFAULTS = {
    "user_input": "medium",
    "tool_output": "low",
    "retrieved": "low",
    "memory": "low",
    "inter_agent": "medium",
    "system": "high",
}


def structural_clean(text: str) -> str:
    text = _HIDDEN_CHARS.sub("", text)
    text = _HTML_COMMENT.sub("", text)
    return unicodedata.normalize("NFKC", text)


def make_source_span(text: str, source: str = "user_input", **metadata) -> SourceSpan:
    return SourceSpan(
        text=structural_clean(text),
        source=source,
        trust_level=SOURCE_TRUST_DEFAULTS.get(source, "low"),
        metadata=metadata,
    )
