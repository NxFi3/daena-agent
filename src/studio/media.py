"""Qt-free helpers: chat attachments, generated media and the context meter."""

from __future__ import annotations

import re
import shutil
import uuid
from pathlib import Path

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp"}
TEXT_EXTS = {
    ".txt", ".md", ".py", ".js", ".ts", ".tsx", ".jsx", ".json", ".yaml", ".yml",
    ".toml", ".ini", ".cfg", ".csv", ".html", ".css", ".xml", ".sh", ".rs", ".go",
    ".java", ".c", ".h", ".cpp", ".sql", ".log", ".rst", ".tex", ".bat", ".ps1",
}  # fmt: skip
MAX_IMAGES = 4
MAX_IMAGE_BYTES = 8_000_000
INLINE_FILE_CHARS = 12_000
INLINE_TOTAL_CHARS = 30_000
ATTACH_DIR = Path(".daena") / "attachments"
WRITE_TOOLS = {"write_file", "edit_file", "apply_patch"}


def is_image(path) -> bool:
    return Path(str(path)).suffix.lower() in IMAGE_EXTS


def human_size(size: int) -> str:
    value = float(size)
    for unit in ("B", "KB", "MB"):
        if value < 1024 or unit == "MB":
            return f"{int(value)} B" if unit == "B" else f"{value:.1f} {unit}"
        value /= 1024
    return f"{value:.1f} MB"


def safe_name(name: str) -> str:
    cleaned = re.sub(r"[^\w.\- ]+", "_", str(name)).strip(" .")
    return cleaned[:80] or "file"


def classify(path) -> str:
    path = Path(path)
    if is_image(path):
        return "image"
    if path.suffix.lower() in TEXT_EXTS:
        return "text"
    try:
        head = path.read_bytes()[:2048]
        if b"\x00" not in head:
            head.decode("utf-8")
            return "text"
    except (OSError, UnicodeDecodeError):
        pass
    return "file"


def stage_attachments(workspace, paths):
    """Copy chosen files into <workspace>/.daena/attachments and describe them."""
    root = Path(workspace).resolve()
    base = root / ATTACH_DIR
    staged, images = [], 0
    for raw in paths:
        source = Path(str(raw))
        try:
            if not source.is_file():
                continue
            size = source.stat().st_size
            kind = classify(source)
            if kind == "image":
                if images >= MAX_IMAGES or size > MAX_IMAGE_BYTES:
                    kind = "file"
                else:
                    images += 1
            base.mkdir(parents=True, exist_ok=True)
            dest = base / f"{uuid.uuid4().hex[:8]}-{safe_name(source.name)}"
            shutil.copy2(source, dest)
        except OSError:
            continue
        staged.append(
            {
                "name": source.name,
                "path": dest.relative_to(root).as_posix(),
                "kind": kind,
                "size": size,
            }
        )
    return staged


def image_paths(staged):
    return [item["path"] for item in staged if item.get("kind") == "image"][:MAX_IMAGES]


def _fence(text: str) -> str:
    longest = max((len(m) for m in re.findall(r"`+", text)), default=0)
    return "`" * max(3, longest + 1)


def build_prompt(text, staged, workspace):
    """The user's words plus a compact description (and small text) of each file."""
    if not staged:
        return text
    root = Path(workspace).resolve()
    lines = ["", "", "[Attached files, copied into the workspace]"]
    blocks, budget = [], INLINE_TOTAL_CHARS
    for item in staged:
        label = f"- {item['name']} ({item['kind']}, {human_size(item['size'])}) → {item['path']}"
        if item["kind"] == "image":
            label += " · image is attached to this message"
        lines.append(label)
        if item["kind"] != "text" or budget <= 0:
            continue
        try:
            body = (root / item["path"]).read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        limit = min(INLINE_FILE_CHARS, budget)
        clipped = len(body) > limit
        body, budget = body[:limit], budget - min(len(body), limit)
        fence = _fence(body)
        suffix = "\n… (truncated; read the file for the rest)" if clipped else ""
        blocks.append(f"\n{item['name']}:\n{fence}\n{body}{suffix}\n{fence}")
    return text + "\n".join(lines) + "".join(blocks)


_MD_IMAGE = re.compile(r"!\[[^\]]*\]\(([^)\s]+)\)")
_BARE_IMAGE = re.compile(
    r"(?<![\w/:.-])((?:~|\.{1,2}|/)?[\w.\-/]*?[\w.\-]+\.(?:png|jpe?g|gif|webp|bmp))\b",
    re.IGNORECASE,
)


def extract_images(text, base_dir, limit=6):
    """Existing local image files mentioned in text, in order, without duplicates."""
    if not text or base_dir is None:
        return []
    base = Path(base_dir).resolve()
    found, seen = [], set()
    candidates = _MD_IMAGE.findall(text) + _BARE_IMAGE.findall(text)
    for raw in candidates:
        raw = raw.strip().strip("'\"")
        if not raw or "://" in raw or raw.startswith("data:"):
            continue
        try:
            path = Path(raw.removeprefix("file://")).expanduser()
            path = (path if path.is_absolute() else base / path).resolve()
            if path in seen or not path.is_file() or not is_image(path):
                continue
            if path.stat().st_size > 20_000_000:
                continue
        except (OSError, ValueError):
            continue
        seen.add(path)
        found.append(path)
        if len(found) >= limit:
            break
    return found


def format_tokens(value) -> str:
    n = int(value or 0)
    if n < 1000:
        return str(n)
    text = f"{n / 1000:.1f}" if n < 100_000 else f"{round(n / 1000)}"
    return text.removesuffix(".0") + "k"


def meter_level(used, budget) -> str:
    ratio = used / max(1, budget)
    return "high" if ratio >= 0.9 else "warn" if ratio >= 0.7 else "ok"


def meter_text(used, budget) -> str:
    percent = min(999, round(100 * used / max(1, budget)))
    return f"{percent}% · {format_tokens(used)} / {format_tokens(budget)}"


def written_paths(name, args):
    """Files a write-type tool call is about to create or change."""
    if name not in WRITE_TOOLS:
        return []
    if isinstance(args, str):
        import json

        try:
            args = json.loads(args)
        except ValueError:
            return []
    if not isinstance(args, dict):
        return []
    if name == "apply_patch":
        text = next(
            (str(args[k]) for k in ("patch", "input", "diff") if args.get(k)), ""
        )
        found = re.findall(r"^\*\*\* (?:Add|Update) File: (.+)$", text, re.M)
        return [item.strip() for item in found][:4]
    value = args.get("file_path") or args.get("path")
    return [str(value)] if value else []


def resolve_local(raw, base_dir):
    """An existing file under raw (absolute or relative to base_dir), else None."""
    if base_dir is None:
        return None
    try:
        path = Path(str(raw)).expanduser()
        path = (path if path.is_absolute() else Path(base_dir) / path).resolve()
        return path if path.is_file() else None
    except (OSError, ValueError):
        return None
