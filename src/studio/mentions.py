"""Explicit composer tool mentions (for example @browser use)."""

from __future__ import annotations

import re

_MENTION = re.compile(r"(?<![\w@])@([a-zA-Z][a-zA-Z0-9_]*)(?:\s+(use|search|control))?", re.I)
_ALIASES = {
    ("browser", "use"): "browser_use",
    ("browser", None): "browser_use",
    ("web", "search"): "web_search",
    ("web", None): "web_search",
    ("computer", "use"): "computer_use",
    ("computer", None): "computer_use",
    ("desktop", None): "computer_use",
}


def extract_tool_mentions(
    text: str, available_names, aliases=None
) -> tuple[str, list[str]]:
    """Remove recognized @mentions and return the direct tool names in order.

    Unknown mentions are left untouched. Only names present in the caller's
    permitted catalog can be selected.
    """
    available = {str(name).strip().lower() for name in available_names}
    aliases = {
        str(key).strip().lower(): str(value).strip().lower()
        for key, value in (aliases or {}).items()
    }
    selected = []

    def replace(match):
        name = match.group(1).lower()
        qualifier = (match.group(2) or "").lower() or None
        candidate = aliases.get(name) if qualifier is None else None
        if candidate is None:
            candidate = _ALIASES.get((name, qualifier))
        if candidate is None and qualifier is not None and name.replace("-", "_") in available:
            # The exact tool name is complete; preserve the next word as prompt text.
            candidate = name.replace("-", "_")
            if candidate not in selected:
                selected.append(candidate)
            return " " + qualifier
        if candidate is None and qualifier is None:
            candidate = name.replace("-", "_")
        if candidate not in available:
            return match.group(0)
        if candidate not in selected:
            selected.append(candidate)
        return ""

    cleaned = _MENTION.sub(replace, str(text))
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    cleaned = re.sub(r" +([,.;!?])", r"\1", cleaned)
    cleaned = re.sub(r"([,.;!?]){2,}", r"\1", cleaned)
    return cleaned.strip(), selected
