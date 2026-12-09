"""The model-facing browser view removes redundancy, never information."""

from copy import deepcopy
import json
from types import SimpleNamespace

import pytest

from src.context.payloads import fit_json
from src.tools.builtin.browser_use.integration import browser_messages
from src.tools.builtin.browser_use.view import (
    CONTROL_DEFAULTS,
    compact_control,
    compact_observation,
)


def control(**overrides):
    base = dict(
        frame_id="frame_0",
        role="button",
        name="Save",
        tag="button",
        visible=True,
        disabled=False,
        focused=False,
        in_viewport=True,
        occluded=False,
        ref="web_abc_0",
    )
    base.update(overrides)
    return base


def test_ordinary_control_keeps_only_identity():
    assert compact_control(control()) == {
        "role": "button",
        "name": "Save",
        "ref": "web_abc_0",
    }


@pytest.mark.parametrize(
    "flag,value",
    [
        ("visible", False),
        ("disabled", True),
        ("focused", True),
        ("in_viewport", False),
        ("occluded", True),
    ],
)
def test_every_non_default_flag_is_kept(flag, value):
    assert value != CONTROL_DEFAULTS[flag]
    assert compact_control(control(**{flag: value}))[flag] == value


def test_frame_id_tag_and_empty_fields():
    assert compact_control(control(frame_id="frame_2"))["frame_id"] == "frame_2"
    assert compact_control(control(tag="a", role="link"))["tag"] == "a"
    assert "tag" not in compact_control(control(tag="a", role="a"))
    assert "value" not in compact_control(control(value=""))
    assert "placeholder" not in compact_control(control(placeholder=""))
    assert compact_control(control(value="0912"))["value"] == "0912"


def test_state_that_is_false_but_meaningful_is_kept():
    # An unchecked box is information; only the five ordinary-state flags default.
    assert compact_control(control(role="checkbox", checked=False))["checked"] is False
    assert compact_control(control(value="[redacted]"))["value"] == "[redacted]"


def test_href_is_relative_only_for_the_page_origin():
    origin = "http://127.0.0.1:8000"
    same = compact_control(control(href=origin + "/a/b?q=1"), origin)
    root = compact_control(control(href=origin), origin)
    other = compact_control(control(href="https://example.org/x"), origin)
    lookalike = compact_control(control(href=origin + ".evil.test/x"), origin)
    assert same["href"] == "/a/b?q=1"
    assert root["href"] == "/"
    assert other["href"] == "https://example.org/x"
    assert lookalike["href"] == origin + ".evil.test/x"


def make_observation(count=3):
    return {
        "snapshot_id": "web_abc",
        "tab_id": "tab_0",
        "url": "http://127.0.0.1:8000/index.html",
        "observed_at": 1234.5,
        "observation_metrics": {"duration_ms": 9.0, "element_handles": 3},
        "frames": [
            {"frame_id": "frame_0", "url": "u", "text": "main text"},
            {"frame_id": "frame_1", "url": "v", "text": "frame text"},
        ],
        "elements": [
            control(
                name=f"Item {i}",
                ref=f"web_abc_{i}",
                href=f"http://127.0.0.1:8000/item/{i}",
            )
            for i in range(count)
        ],
        "text": "main text and more",
    }


def test_observation_projection_is_pure_and_keeps_every_ref():
    observation = make_observation()
    original = deepcopy(observation)
    compact = compact_observation(observation)
    assert observation == original
    assert [e["ref"] for e in compact["elements"]] == [
        e["ref"] for e in observation["elements"]
    ]
    assert [e["name"] for e in compact["elements"]] == [
        e["name"] for e in observation["elements"]
    ]
    assert "observation_metrics" not in compact and "observed_at" not in compact
    assert "text" not in compact["frames"][0]
    assert compact["frames"][1]["text"] == "frame text"
    assert compact["text"] == observation["text"]


def pinned(observation):
    tool = SimpleNamespace(
        workspace_root=None, current_observation=lambda: deepcopy(observation)
    )
    loop = SimpleNamespace(tool=SimpleNamespace(get_tool=lambda _: tool), config={})
    return browser_messages(loop, {"browser_use"})[0]["content"]


def test_pinned_message_has_one_header_line_then_json():
    observation = make_observation(40)
    header, body = pinned(observation).split("\n", 1)
    assert header.startswith("Current browser observation")
    assert "frame_0" in header  # the encoding legend is present
    state = json.loads(body)
    assert len(state["elements"]) == 40
    assert state["text"] == observation["text"]
    assert not state.get("truncated")


def test_pinned_message_is_smaller_than_the_raw_rendition():
    observation = make_observation(40)
    raw = len(fit_json(observation, 12000))
    body = pinned(observation).split("\n", 1)[1]
    assert len(body) < raw * 0.7


def test_oversized_observation_still_stays_bounded_and_valid():
    observation = make_observation(40)
    observation["text"] = "x" * 20000
    body = pinned(observation).split("\n", 1)[1]
    assert len(body) <= 12000
    json.loads(body)
