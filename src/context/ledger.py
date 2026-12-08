"""Exact facts about earlier actions, read from tool receipts only.

An LLM-written history summary can drop or misstate what was changed, which makes
the agent redo work or retry a failed approach. The ledger is built without a
model: it records the effects tools themselves reported (files written or
modified), the commands that ran and every failure. It is stored after the
narrative summary, survives the same checkpointing, and is never rewritten by
the summarizer.
"""

from __future__ import annotations

import json
from typing import Any

MARKER = "\n\n[Action ledger: exact facts from tool receipts, not model-written]\n"

# Effects that merely mean "a tool looked at this"; reads have their own ledger.
_NON_MUTATING = {"inspect", "read"}
_ARGUMENT_KEYS = (
    "path",
    "file_path",
    "paths",
    "query",
    "pattern",
    "url",
    "action",
    "command",
)


def split_summary(summary: str) -> tuple[str, list[str]]:
    """Return the narrative and the ledger lines stored in ``summary``."""
    narrative, found, tail = str(summary or "").partition(MARKER)
    if not found:
        return narrative, []
    return narrative, [line for line in tail.splitlines() if line.startswith("- ")]


def join_summary(narrative: str, lines: list[str]) -> str:
    return narrative + (MARKER + "\n".join(lines) if lines else "")


def _clip(value: Any, limit: int) -> str:
    text = " ".join(str(value).split())
    return text if len(text) <= limit else text[: limit - 1] + "…"


def _call_parts(call: Any) -> tuple[str, dict[str, Any]]:
    function = call.get("function") if isinstance(call, dict) else None
    if not isinstance(function, dict):
        return "", {}
    arguments = function.get("arguments")
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except ValueError:
            arguments = {}
    name = str(function.get("name") or "").strip().lower()
    return name, arguments if isinstance(arguments, dict) else {}


def _short_arguments(arguments: dict[str, Any]) -> str:
    for key in _ARGUMENT_KEYS:
        value = arguments.get(key)
        if value in (None, "", [], {}):
            continue
        if isinstance(value, (list, tuple)):
            value = ",".join(str(item) for item in value[:3])
        return _clip(value, 110)
    return ""


def receipt_lines(groups: list[list[dict[str, Any]]]) -> list[str]:
    """Ledger lines for complete assistant-call/tool-result groups, oldest first."""
    lines: list[str] = []
    for group in groups:
        calls: dict[str, tuple[str, dict[str, Any]]] = {}
        for message in group:
            if message.get("role") == "assistant":
                for call in message.get("tool_calls") or []:
                    if isinstance(call, dict):
                        calls[str(call.get("id") or "")] = _call_parts(call)
                continue
            if message.get("role") != "tool":
                continue
            try:
                payload = json.loads(str(message.get("content") or ""))
            except ValueError:
                continue
            if not isinstance(payload, dict):
                continue
            name, arguments = calls.get(str(message.get("tool_call_id") or ""), ("", {}))
            name = name or str(message.get("tool_name") or "").strip().lower()
            success = payload.get("success") is True
            summary = _clip(payload.get("summary") or "", 140)
            if success:
                for effect in payload.get("effects") or []:
                    if not isinstance(effect, dict):
                        continue
                    action = str(effect.get("action") or "").strip()
                    target = str(effect.get("target") or "").strip()
                    if action and action not in _NON_MUTATING and target:
                        lines.append(f"- {action} {_clip(target, 160)}")
                if name == "command_exec":
                    evidence = payload.get("evidence")
                    code = evidence.get("exit_code") if isinstance(evidence, dict) else None
                    detail = f" exit_code={code}" if code is not None else ""
                    lines.append(
                        f"- ran `{_clip(arguments.get('command', ''), 110)}`: ok{detail}"
                    )
            else:
                target = _short_arguments(arguments)
                head = f"{name}({target})" if target else name or "tool"
                lines.append(f"- FAILED {head}: {summary}".rstrip(": "))
    return lines


def merge(previous: list[str], new: list[str], max_chars: int) -> list[str]:
    """Keep the newest distinct lines that fit in ``max_chars``.

    A repeated line moves to its newest position, so the ledger shows the last
    time a path was modified or a command failed. Older lines drop first.
    """
    latest: dict[str, int] = {}
    ordered = [*previous, *new]
    for position, line in enumerate(ordered):
        latest[line] = position
    distinct = [line for position, line in enumerate(ordered) if latest[line] == position]
    kept: list[str] = []
    used = 0
    for line in reversed(distinct):
        cost = len(line) + 1
        if used + cost > max_chars:
            break
        kept.append(line)
        used += cost
    kept.reverse()
    return kept


def fair_cap(lengths: list[int], total: int) -> int | None:
    """Largest per-item cap with ``sum(min(length, cap)) <= total``.

    ``None`` means everything already fits. Short items are never cut; the
    long ones share what remains, so each exchange stays represented.
    """
    if sum(lengths) <= total:
        return None
    low, high = 0, max(lengths)
    while low < high:
        middle = (low + high + 1) // 2
        if sum(min(length, middle) for length in lengths) <= total:
            low = middle
        else:
            high = middle - 1
    return low
