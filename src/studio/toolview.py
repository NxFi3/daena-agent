"""Text shaping for the chat transcript. No Qt here, so it is easy to test."""

from __future__ import annotations

import difflib
import json
import re
import shlex
import unicodedata
from pathlib import PurePath

MAX_BLOCK_CHARS = 20000
MAX_STRING_CHARS = 4000

# name -> (verb while running, verb when done, argument keys naming the target)
_TOOLS = {
    "read_file": ("Reading", "Read", ("file_path", "path")),
    "write_file": ("Writing", "Wrote", ("file_path", "path")),
    "edit_file": ("Editing", "Edited", ("file_path", "path")),
    "apply_patch": ("Applying patch", "Applied patch", ()),
    "command_exec": ("Running", "Ran", ("command",)),
    "process_poll": ("Checking process", "Checked process", ("process_id",)),
    "process_write": ("Writing to process", "Wrote to process", ("process_id",)),
    "process_stop": ("Stopping process", "Stopped process", ("process_id",)),
    "grep": ("Searching", "Searched", ("pattern", "query")),
    "glob": ("Finding files", "Found files", ("pattern",)),
    "list_dir": ("Listing", "Listed", ("path", "directory")),
    "make_directory": ("Creating folder", "Created folder", ("path",)),
    "explore": ("Exploring", "Explored", ("query", "task", "path")),
    "context_search": ("Searching context", "Searched context", ("query",)),
    "tool_search": ("Looking up tools", "Looked up tools", ("query",)),
    "web_search": ("Searching the web", "Searched the web", ("query",)),
    "web_fetch": ("Fetching", "Fetched", ("url",)),
    "browser_use": ("Using browser", "Used browser", ("action", "url")),
    "computer_use": ("Using computer", "Used computer", ("action",)),
    "plan": ("Updating plan", "Updated plan", ("action",)),
    "subagent": ("Delegating", "Delegated", ("name", "action", "task")),
    "skill_list": ("Listing skills", "Listed skills", ()),
    "skill_read": ("Loading skill", "Loaded skill", ("name",)),
    "task_finish": ("Finishing", "Finished task", ()),
}

# name -> (group verb, singular, plural)
_GROUPS = {
    "read_file": ("read", "file", "files"),
    "write_file": ("wrote", "file", "files"),
    "edit_file": ("edited", "file", "files"),
    "apply_patch": ("applied", "patch", "patches"),
    "command_exec": ("ran", "command", "commands"),
    "grep": ("ran", "search", "searches"),
    "glob": ("ran", "file search", "file searches"),
    "web_search": ("ran", "web search", "web searches"),
    "web_fetch": ("fetched", "page", "pages"),
    "browser_use": ("took", "browser step", "browser steps"),
    "computer_use": ("took", "computer step", "computer steps"),
}

_PATH_KEYS = {"file_path", "path", "directory"}


def clip(text, limit=MAX_BLOCK_CHARS):
    text = str(text)
    if len(text) <= limit:
        return text
    half = limit // 2
    return f"{text[:half]}\n… {len(text) - limit:,} characters hidden …\n{text[-half:]}"


def _scrub(value, depth=0):
    """Keep screenshots and other huge payloads out of the UI."""
    if isinstance(value, str):
        if len(value) > 512 and re.fullmatch(r"(data:[^,]+,)?[A-Za-z0-9+/=\r\n]+", value):
            return f"<binary data · {len(value):,} characters>"
        return clip(value, MAX_STRING_CHARS)
    if depth > 6:
        return "…"
    if isinstance(value, dict):
        return {key: _scrub(item, depth + 1) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        items = [_scrub(item, depth + 1) for item in value[:100]]
        if len(value) > 100:
            items.append(f"… {len(value) - 100} more")
        return items
    return value


def pretty(value):
    try:
        return clip(json.dumps(_scrub(value), ensure_ascii=False, indent=2, default=str))
    except (TypeError, ValueError):
        return clip(str(value))


def command_line(command):
    if isinstance(command, (list, tuple)):
        return shlex.join(str(part) for part in command)
    return str(command or "")


def _patch_text(args):
    return next(
        (str(args[k]) for k in ("patch", "input", "diff") if args.get(k)), ""
    )


def tool_target(name, args):
    if not isinstance(args, dict):
        return ""
    if name == "apply_patch":
        files = re.findall(
            r"^\*\*\* (?:Add|Update|Delete) File: (.+)$", _patch_text(args), re.M
        )
        return ", ".join(PurePath(f.strip()).name for f in files[:3]) + (
            f" +{len(files) - 3}" if len(files) > 3 else ""
        )
    keys = _TOOLS.get(name, ("", "", ("file_path", "path", "query", "url")))[2]
    if name in {"browser_use", "computer_use"}:
        return " ".join(str(args[k]) for k in keys if args.get(k))[:160]
    for key in keys:
        value = args.get(key)
        if value in (None, "", [], {}):
            continue
        if key == "command":
            lines = command_line(value).strip().splitlines() or [""]
            return lines[0][:160] + (" …" if len(lines) > 1 else "")
        if key in _PATH_KEYS:
            return PurePath(str(value)).name or str(value)
        return str(value).replace("\n", " ")[:160]
    return ""


def tool_title(name, running):
    entry = _TOOLS.get(name)
    if entry:
        return entry[0] if running else entry[1]
    label = str(name).replace("_", " ")
    return f"{'Using' if running else 'Used'} {label}"


def group_summary(names):
    """'Read 3 files, ran 2 commands' for a run of consecutive calls."""
    counts = {}
    for name in names:
        key = _GROUPS.get(name, ("used", str(name).replace("_", " "), None))
        counts[key] = counts.get(key, 0) + 1
    parts = []
    for (verb, singular, plural), count in counts.items():
        if plural is None:
            parts.append(f"{verb} {singular}" + (f" ×{count}" if count > 1 else ""))
        else:
            parts.append(f"{verb} {count} {singular if count == 1 else plural}")
    text = ", ".join(parts[:3]) + (f" +{len(parts) - 3} more" if len(parts) > 3 else "")
    return text[:1].upper() + text[1:]


def input_blocks(name, args):
    """[(label, language, text)] describing what the tool was asked to do."""
    if not args:
        return []
    if not isinstance(args, dict):
        return [("Input", "", clip(args))]
    if name == "command_exec" and args.get("command"):
        blocks = [("Command", "bash", clip(command_line(args["command"])))]
        if args.get("workdir"):
            blocks.append(("Directory", "", str(args["workdir"])))
        return blocks
    if name == "edit_file" and "old_string" in args:
        diff = difflib.unified_diff(
            str(args.get("old_string", "")).splitlines(),
            str(args.get("new_string", "")).splitlines(),
            lineterm="",
            n=3,
        )
        body = "\n".join(line for line in diff if not line.startswith(("---", "+++")))
        return [("Changes", "diff", clip(body))]
    if name == "write_file" and "content" in args:
        suffix = PurePath(str(args.get("file_path", ""))).suffix.lstrip(".")
        return [("Content", suffix, clip(args["content"]))]
    if name == "apply_patch" and _patch_text(args):
        return [("Patch", "diff", clip(_patch_text(args)))]
    return [("Input", "json", pretty(args))]


def output_blocks(name, content, summary=""):
    """[(label, language, text)] describing what came back."""
    if isinstance(content, dict):
        error = content.get("error")
        if error:
            message = error.get("message") if isinstance(error, dict) else error
            if message:
                return [("Error", "", clip(message))]
        if name == "command_exec" or "stdout" in content or "stderr" in content:
            blocks = [
                (label, "", clip(content[key]))
                for label, key in (("Output", "stdout"), ("Errors", "stderr"))
                if content.get(key)
            ]
            if content.get("exit_code") not in (None, 0):
                blocks.append(("Exit code", "", str(content["exit_code"])))
            if blocks:
                return blocks
        if name == "read_file" and isinstance(content.get("content"), str):
            suffix = PurePath(str(content.get("path", ""))).suffix.lstrip(".")
            return [("Content", suffix, clip(content["content"]))]
        if content:
            return [("Result", "json", pretty(content))]
    if summary:
        return [("Result", "", clip(summary))]
    return []


_FENCE = re.compile(r"^( {0,3})(`{3,}|~{3,})\s*([^`]*)$")


def split_markdown(text):
    """Split into ('text', '', body) and ('code', language, body) segments.

    An unclosed fence is treated as code so a streaming block renders at once.
    """
    segments, prose, code = [], [], []
    fence, indent, language = "", 0, ""

    def flush_prose():
        body = "\n".join(prose).strip("\n")
        if body.strip():
            segments.append(("text", "", body))
        prose.clear()

    for line in str(text).split("\n"):
        match = _FENCE.match(line)
        if not fence:
            if match:
                flush_prose()
                indent, fence = len(match[1]), match[2]
                language = (match[3].split() or [""])[0]
            else:
                prose.append(line)
        elif (
            match
            and match[2][0] == fence[0]
            and len(match[2]) >= len(fence)
            and not match[3].strip()
        ):
            segments.append(("code", language, "\n".join(code)))
            code.clear()
            fence = ""
        else:
            strip = min(indent, len(line) - len(line.lstrip(" ")))
            code.append(line[strip:])
    if fence:
        segments.append(("code", language, "\n".join(code)))
    flush_prose()
    return segments


def is_rtl(text):
    """True for Persian/Arabic/Hebrew paragraphs, even with English terms in them."""
    right = left = 0
    for char in str(text)[:120]:
        direction = unicodedata.bidirectional(char)
        if direction in ("R", "AL"):
            right += 1
        elif direction == "L":
            left += 1
    return right > 0 and right >= 0.3 * (right + left)


def tool_call_text(call):
    """One tool call as Markdown, so a whole turn can be copied."""
    running = call["status"] == "running"
    mark = {"complete": "✓", "failed": "✕", "unfinished": "!", "running": "…"}.get(
        call["status"], ""
    )
    target = tool_target(call["name"], call["arguments"])
    lines = [f"{mark} {tool_title(call['name'], running)} {target}".strip()]
    blocks = input_blocks(call["name"], call["arguments"])
    if not running:
        blocks += output_blocks(call["name"], call.get("content"), call.get("summary", ""))
    for label, language, text in blocks:
        fence = "```"
        while fence in text:
            fence += "`"
        lines.append(f"{label}:\n{fence}{language}\n{text}\n{fence}")
    return "\n".join(lines)


def normalize_reasoning(held, delta):
    """Join streamed reasoning tokens: single newlines become spaces.

    Returns (text_to_show, held). Trailing newlines are held back until the
    next token shows whether they are a paragraph break or a stray wrap.
    """
    text = held + delta
    stripped = text.rstrip("\n")
    held = text[len(stripped):]
    if len(held) >= 2:
        stripped, held = stripped + "\n\n", ""
    return re.sub(r"(?<!\n)\n(?!\n)", " ", stripped), held
