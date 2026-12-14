"""Offline regression tests for Studio chat experience."""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import pytest

pytest.importorskip("PySide6")
from PySide6.QtWidgets import QApplication
from src.studio.window import StudioWindow
from src.studio.widgets import MessageCard


@pytest.fixture(scope="module")
def app(qt_app):
    return qt_app


def test_activity_link_requires_actual_events(app):
    card = MessageCard("Daena", "Answer")
    assert card.previous_activity.isHidden()
    card.add_activity("Read README.md")
    assert not card.previous_activity.isHidden()
    assert card.activity_log.isHidden()
    card._toggle_activity()
    assert not card.activity_log.isHidden()
    card._toggle_activity()
    assert card.activity_log.isHidden()


def test_one_stop_control_and_subagent_timeline(app, tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "user-data"))
    window = StudioWindow(tmp_path / "project")
    try:
        assert window.stop_button.parentWidget() is not None
        assert window.stop_button not in [window.send_button]
        assert window.stop_button.isHidden()
        window.graph.upsert("parent", "Daena", "Coordinator", "running")
        window.on_child_event(
            {
                "agent_id": "research",
                "name": "Researcher",
                "mode": "read_only",
                "event": {"type": "spawned", "task": "Analyze requirements"},
            }
        )
        window.inspect_child("research")
        assert "Started" in window.child_events.toPlainText()
        assert "Analyze requirements" in window.agent_summary.toPlainText()
        assert "{" not in window.child_events.toPlainText()
    finally:
        window.close()


def test_history_survives_workspace_changes(app, tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "user-data"))
    from src.studio.state import StudioStore
    from uuid import uuid4

    first = StudioStore(tmp_path / "project-a")
    session = uuid4()
    first.save_run(
        session,
        "A chat from project A",
        [
            {"type": "user_message", "text": "Hello"},
            {"type": "final_response", "text": "Hi"},
        ],
        {"completed": True},
    )
    second = StudioStore(tmp_path / "project-b")
    archives = [run for _, run in second.runs()]
    assert any(run["session_id"] == str(session) for run in archives)
    assert any(
        run.get("workspace") == str((tmp_path / "project-a").resolve())
        for run in archives
    )


def test_reasoning_and_tools_are_inline_disclosures(app):
    card = MessageCard("Daena", "Answer")
    assert card.reasoning_button.isHidden()
    assert card.tools.isHidden()

    card.append_reasoning("Thinking about the task")
    assert not card.reasoning_button.isHidden()
    # Reasoning is visible while it streams and folds away once the answer starts.
    assert not card.reasoning_body.isHidden()
    assert "Thinking about the task" in card.reasoning_body.toPlainText()
    card.append_stream("Answer")
    assert card.reasoning_body.isHidden()
    card._toggle_reasoning()
    assert not card.reasoning_body.isHidden()

    card.add_tool_call("read_file", {"file_path": "README.md"})
    assert not card.tools.isHidden()
    row = card.tools.details.rows[0]
    assert not card.tools.details.isHidden()
    assert row.body.isHidden()
    row.toggle()
    assert not row.body.isHidden()
    card.add_tool_result("read_file", True, "Read README.md")
    assert "README.md" in card.tools.details.toPlainText()


def test_intermediate_agent_text_remains_in_conversation_order(
    app, tmp_path, monkeypatch
):
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "user-data-stream"))
    window = StudioWindow(tmp_path / "stream-project")
    try:
        window.transcript.begin_turn()
        window.transcript.append_stream("I will inspect the project first.")
        assert "I will inspect the project first." in window.transcript.live.text
        window.on_event({"type": "generation_start"})
        assert (
            window.transcript.live.phases[0][0] == "I will inspect the project first."
        )
        assert not window.transcript.live.phases[0][1].isHidden()
        window.transcript.append_stream("Final answer begins.")
        window.transcript.finish("", "Completed")
        assert "Final answer begins." in window.transcript.live.text
    finally:
        window.close()


def test_copy_includes_narration_tools_and_answer_in_order(app):
    card = MessageCard("Daena", "")
    card.append_reasoning("Plan the change")
    card.append_stream("Looking at the file.")
    card.add_tool_call("read_file", {"file_path": "src/a.py"}, "1")
    card.add_tool_result(
        "read_file", True, "Read a.py", "1", {"content": "x = 1", "path": "src/a.py"}
    )
    card.set_text("All done.")
    text = card.copy_text()
    assert text.index("Plan the change") < text.index("Looking at the file.")
    assert text.index("Looking at the file.") < text.index("Read a.py")
    assert text.index("Read a.py") < text.index("x = 1") < text.index("All done.")


def test_stray_newline_does_not_split_thinking(app):
    from src.studio.widgets import ThinkingBlock

    card = MessageCard("Daena")
    card.append_reasoning("Let me")
    card.append_stream("\n")
    card.append_reasoning(" do that.")
    blocks = [
        card.work_layout.itemAt(i).widget()
        for i in range(card.work_layout.count())
        if isinstance(card.work_layout.itemAt(i).widget(), ThinkingBlock)
    ]
    assert len(blocks) == 1
    assert blocks[0].text == "Let me do that."


def test_card_shows_generated_files_and_images(app, tmp_path):
    (tmp_path / "chart.png").write_bytes(
        __import__("base64").b64decode(
            "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR4nGP4//8/AwAI/AL+"
            "p1a9+gAAAABJRU5ErkJggg=="
        )
    )
    card = MessageCard("Daena")
    card.base_dir = tmp_path
    card.add_tool_call("write_file", {"file_path": "report.md"}, "c1")
    (tmp_path / "report.md").write_text("# hi")
    card.add_tool_result("write_file", True, "", "c1", "wrote report.md")
    card.add_tool_call("command_exec", {"command": "plot"}, "c2")
    card.add_tool_result("command_exec", True, "", "c2", "saved chart.png")
    assert len(card.media._keys) == 2


def test_attachment_bar_collects_and_removes(app, tmp_path):
    from src.studio.mediawidgets import AttachmentBar

    note = tmp_path / "a.txt"
    note.write_text("x")
    bar = AttachmentBar()
    bar.add_paths([note, tmp_path / "missing.txt"])
    assert bar.paths == [note]
    assert bar.take() == [note]
    assert bar.paths == []


def test_context_meter_levels(app):
    from src.studio.mediawidgets import ContextMeter

    meter = ContextMeter()
    meter.update_event({"estimated_tokens": 900, "budget": 1000})
    assert meter.property("level") == "high" and "90%" in meter.text()
    meter.reset()
    assert meter.text() == "Context —"
