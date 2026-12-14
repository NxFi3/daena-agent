"""Pure-Python tests for Studio text shaping (no Qt needed)."""

from src.studio.toolview import (
    group_summary,
    is_rtl,
    split_markdown,
    tool_call_text,
    tool_target,
    tool_title,
)


def test_split_markdown_separates_code_and_handles_unclosed_fence():
    parts = split_markdown("Intro\n```py\nx = 1\n```\nOutro")
    assert parts == [("text", "", "Intro"), ("code", "py", "x = 1"), ("text", "", "Outro")]
    streaming = split_markdown("Intro\n```bash\nls -la")
    assert streaming[-1] == ("code", "bash", "ls -la")


def test_group_summary_and_titles():
    assert group_summary(["read_file", "read_file", "command_exec"]) == "Read 2 files, ran 1 command"
    assert tool_title("read_file", True) == "Reading"
    assert tool_title("read_file", False) == "Read"
    assert tool_title("custom_tool", False) == "Used custom tool"


def test_tool_target_uses_names_and_first_command_line():
    assert tool_target("read_file", {"file_path": "/a/b/c.py"}) == "c.py"
    assert tool_target("command_exec", {"command": "pytest -q\nls"}) == "pytest -q …"


def test_is_rtl_for_persian_with_english_terms():
    assert is_rtl("GUI رو درست کن")
    assert not is_rtl("hello world")


def test_tool_call_text_contains_input_and_output():
    call = {
        "name": "command_exec",
        "status": "complete",
        "arguments": {"command": "echo hi"},
        "content": {"stdout": "hi", "exit_code": 0},
        "summary": "",
    }
    text = tool_call_text(call)
    assert text.startswith("✓ Ran echo hi")
    assert "echo hi" in text and "Output:" in text and "hi" in text


def test_tool_call_text_survives_fences_inside_output():
    call = {
        "name": "read_file",
        "status": "complete",
        "arguments": {"file_path": "a.md"},
        "content": {"content": "```\ncode\n```", "path": "a.md"},
        "summary": "",
    }
    assert "````" in tool_call_text(call)


def test_normalize_reasoning_joins_wrapped_lines():
    from src.studio.toolview import normalize_reasoning

    shown, held = normalize_reasoning("", "Let\n")
    assert (shown, held) == ("Let", "\n")
    shown, held = normalize_reasoning(held, "me do\n\nNext")
    assert shown == " me do\n\nNext"
    assert held == ""
