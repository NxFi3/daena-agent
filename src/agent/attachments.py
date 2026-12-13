"""Turn image files named on the current user message into provider-shaped input."""

from __future__ import annotations

import base64
from pathlib import Path

from src.engine.runtime_config import provider_name

MAX_IMAGES = 4
MAX_BYTES = 8_000_000
_MIME = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".gif": "image/gif",
    ".webp": "image/webp",
    ".bmp": "image/bmp",
}


def attachment_messages(loop, user_task):
    metadata = getattr(user_task, "metadata", None)
    names = metadata.get("image_paths") if isinstance(metadata, dict) else None
    root = getattr(loop, "_workspace_root", None)
    if not names or root is None:
        return []
    base = (Path(root) / ".daena" / "attachments").resolve()
    images = []
    for name in list(names)[:MAX_IMAGES]:
        try:
            path = (Path(root) / str(name)).resolve()
            mime = _MIME.get(path.suffix.lower())
            if (
                mime is None
                or not path.is_relative_to(base)
                or path.stat().st_size > MAX_BYTES
            ):
                continue
            encoded = base64.b64encode(path.read_bytes()).decode("ascii")
        except (OSError, ValueError):
            continue
        images.append((mime, encoded))
    if not images:
        return []
    text = (
        "Images attached to the user's current message (runtime-provided, "
        "not a new request)."
    )
    provider = provider_name(getattr(loop, "llm", None), loop.config)
    if provider == "ollama":
        return [{"role": "user", "content": text, "images": [b for _, b in images]}]
    if provider in {"openrouter", "openai", "groq"}:
        parts = [{"type": "text", "text": text}]
        parts += [
            {"type": "image_url", "image_url": {"url": f"data:{m};base64,{b}"}}
            for m, b in images
        ]
        return [{"role": "user", "content": parts}]
    if provider == "gemini" and images[0][0] == "image/png":
        return [{"role": "user", "content": text, "computer_image": images[0][1]}]
    return []
