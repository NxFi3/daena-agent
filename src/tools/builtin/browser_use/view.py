"""Model-facing projection of a browser observation.

The engine's observation is a complete, explicit record. Most of its bytes are
flags that carry no information on a typical page (``visible: true``,
``disabled: false`` ...) and values that are already implied by the page URL.
This module removes only that redundancy for the pinned model message. A flag
that differs from its default is always kept, so nothing the model could act
on is lost, and the engine contract (and its tests) stay unchanged.
"""

import json
from urllib.parse import urlsplit

# Per-control flags and the value they take on an ordinary control.
CONTROL_DEFAULTS = {
    "visible": True,
    "disabled": False,
    "focused": False,
    "in_viewport": True,
    "occluded": False,
}

# Runtime telemetry the model cannot act on.
DROPPED_OBSERVATION_KEYS = ("observation_metrics", "observed_at")

LEGEND = (
    "Absent flags are ordinary (visible, enabled, unfocused, in viewport, not occluded); "
    "no frame_id means frame_0; no tag means tag equals role; empty value/placeholder omitted; "
    "href without host is relative to this page."
)


def _origin(url):
    parts = urlsplit(url or "")
    return f"{parts.scheme}://{parts.netloc}" if parts.scheme and parts.netloc else ""


def compact_control(control, origin=""):
    """Return ``control`` without defaulted, empty or derivable fields."""
    result = {}
    for key, value in control.items():
        if key in CONTROL_DEFAULTS and value == CONTROL_DEFAULTS[key]:
            continue
        if key == "frame_id" and value == "frame_0":
            continue
        if key == "tag" and value == control.get("role"):
            continue
        if key in ("value", "placeholder") and value == "":
            continue
        if key == "href" and origin and isinstance(value, str):
            if value.startswith(origin + "/"):
                value = value[len(origin) :]
            elif value == origin:
                value = "/"
        result[key] = value
    return result


def compact_observation(observation):
    """Return a new, smaller observation dict; the input is never modified."""
    origin = _origin(observation.get("url", ""))
    result = {}
    for key, value in observation.items():
        if key in DROPPED_OBSERVATION_KEYS:
            continue
        if key == "elements" and isinstance(value, list):
            value = [
                compact_control(item, origin) if isinstance(item, dict) else item
                for item in value
            ]
        elif key == "frames" and isinstance(value, list):
            frames = []
            for frame in value:
                if isinstance(frame, dict) and frame.get("frame_id") == "frame_0":
                    # The main frame text is a prefix of the page text below.
                    frame = {k: v for k, v in frame.items() if k != "text"}
                frames.append(frame)
            value = frames
        result[key] = value
    return result


def dumps(value):
    """Compact JSON; separators carry no meaning for a JSON consumer."""
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), default=str)
