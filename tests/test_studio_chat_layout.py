"""Studio conversation UI regression tests."""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest

pytest.importorskip("PySide6")
from PySide6.QtWidgets import QApplication

from src.studio.widgets import MessageCard, ToolActivity


def test_tool_receipts_are_correlated_and_previewed():
    app = QApplication.instance() or QApplication([])
    assert app is not None
    panel = ToolActivity()
    panel.add_call("read_file", {"file_path": "a.py"}, "a")
    panel.add_call("read_file", {"file_path": "b.py"}, "b")
    panel.finish_call("read_file", True, "ok", "b")
    assert panel.calls[0]["status"] == "running"
    assert panel.calls[1]["status"] == "complete"
    assert "a.py" in panel.preview.text()
    assert "b.py" in panel.preview.text()
    panel.close()


def test_markdown_is_rendered_during_streaming():
    app = QApplication.instance() or QApplication([])
    card = MessageCard("Daena")
    card.append_stream("**bold**")
    card._render_stream_markdown()
    assert card.body.toPlainText() == "bold"
    card.close()


def test_activity_keeps_narration_and_parallel_receipts_in_order(qt_app):
    from src.studio.widgets import ConversationView

    view = ConversationView()
    view.begin_turn()
    card = view.live
    view.append_stream("Inspect first.")
    card.add_tool_call("read_file", {"path": "a.py"}, "a")
    card.add_tool_call("read_file", {"path": "b.py"}, "b")
    card.add_tool_result("read_file", True, "Read B", "b")
    card.add_tool_result("read_file", False, "Missing A", "a")
    view.append_stream("Now verify.")
    card.add_tool_call("command_exec", {"command": ["pytest"]}, "c")
    card.add_tool_result("command_exec", True, "Passed", "c")
    view.append_stream("**Finished.**")
    view.finish("**Finished.**")
    assert len(card.tool_groups) == 2
    blocks = [
        card.work_layout.itemAt(i).widget() for i in range(card.work_layout.count())
    ]
    assert blocks.index(card.phases[0][1]) < blocks.index(card.tool_groups[0])
    assert blocks.index(card.tool_groups[0]) < blocks.index(card.phases[1][1])
    assert blocks.index(card.phases[1][1]) < blocks.index(card.tool_groups[1])
    assert not card.work.isHidden()
    assert card.body.toPlainText() == "Finished."
    first = card.tool_groups[0]
    assert "1 failed" in first.summary_label.text()
    assert [row.call["status"] for row in first.details.rows] == ["failed", "complete"]
    assert all(row.body.isHidden() for row in first.details.rows)
    assert "Read B" in first.details.toPlainText()
    view.close()


def test_replay_uses_ordered_activity_and_preserves_interrupted_draft(qt_app):
    from src.studio.widgets import ConversationView

    view = ConversationView()
    events = [
        {"type": "user_message", "text": "Inspect"},
        {"type": "content_delta", "text": "First update"},
        {"type": "tool_call", "name": "read_file", "call_id": "r"},
        {"type": "tool_result", "name": "read_file", "call_id": "r", "success": True},
        {"type": "generation_start"},
        {"type": "content_delta", "text": "Second update"},
        {"type": "tool_call", "name": "command_exec", "call_id": "c"},
        {"type": "generation_start"},
        {"type": "content_delta", "text": "Partial draft"},
    ]
    view.restore_turn(events)
    card = view.cards[-1]
    assert [text for text, _ in card.phases] == ["First update", "Second update"]
    assert card.text == "Partial draft"
    assert len(card.tool_groups) == 2
    assert card.tool_groups[-1].calls[0]["status"] == "unfinished"
    assert not card.work.isHidden()
    assert view.live is None
    view.close()


def test_missing_window_module_has_actionable_startup_error(monkeypatch, capsys):
    import builtins
    from src.studio.app import main

    original = builtins.__import__

    def missing(name, *args, **kwargs):
        if name == "src.studio.window":
            raise ModuleNotFoundError("missing window", name=name)
        return original(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", missing)
    import pytest

    with pytest.raises(SystemExit) as exc:
        main([])
    assert exc.value.code == 1
    assert "git restore --source=HEAD" in capsys.readouterr().err


def test_launcher_constructs_and_shows_studio(qt_app, tmp_path, monkeypatch):
    from PySide6.QtWidgets import QApplication
    from src.studio.app import main
    from src.studio.window import StudioWindow

    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    shown = []

    def run(self):
        windows = [
            w
            for w in self.topLevelWidgets()
            if isinstance(w, StudioWindow) and w.isVisible()
        ]
        shown.extend(windows)
        for window in windows:
            window.close()
        return 0

    monkeypatch.setattr(QApplication, "exec", run)
    assert main(["--cwd", str(tmp_path)]) == 0
    assert len(shown) == 1


def test_persian_composer_keeps_editor_shell_ltr_and_document_rtl(qt_app):
    from PySide6.QtCore import Qt
    from src.studio.widgets import Composer

    composer = Composer()
    composer.setPlainText("سلام Daena، مسیر /home/test رو بررسی کن")
    assert composer.layoutDirection() == Qt.LeftToRight
    assert composer.document().defaultTextOption().alignment() & Qt.AlignRight
    composer.setPlainText("Please inspect /home/test")
    assert composer.layoutDirection() == Qt.LeftToRight
    assert composer.document().defaultTextOption().alignment() & Qt.AlignLeft
    composer.close()


def test_user_message_bubble_is_visible_and_painted_after_insertion(qt_app):
    from PySide6.QtTest import QTest
    from src.studio.theme import palette_for_theme, style_for_theme
    from src.studio.widgets import ConversationView

    view = ConversationView("dark")
    view.setStyleSheet(style_for_theme("dark"))
    view.resize(900, 600)
    view.show()
    card = view.add_message("You", "A visible user message")
    QTest.qWait(80)
    qt_app.processEvents()

    assert card.isVisible()
    assert card.body.isVisible()
    assert card.parentWidget().isVisible()
    assert card.height() < 100

    image = card.grab().toImage()
    expected = palette_for_theme("dark")["user"]
    assert image.pixelColor(4, 4).name() == expected
    # The message-body widget must not paint over the rounded user-card fill.
    x = card.width() - 24
    y = card.body.y() + card.body.height() - 3
    assert image.pixelColor(x, y).name() == expected
    view.close()


def test_persian_composer_preserves_text_cursor_when_mixing_scripts(qt_app):
    from PySide6.QtCore import Qt
    from PySide6.QtGui import QTextCursor
    from src.studio.widgets import Composer

    composer = Composer()
    composer.resize(420, 56)
    composer.show()
    composer.setPlainText("سلام، مسیر /home/test را بررسی کن")
    cursor = composer.textCursor()
    cursor.movePosition(QTextCursor.End)
    cursor.insertText(" — then continue in English")
    composer.setTextCursor(cursor)
    qt_app.processEvents()

    assert composer.layoutDirection() == Qt.LeftToRight
    assert composer.textCursor().position() == len(composer.toPlainText())
    assert composer.toPlainText().endswith("then continue in English")
    assert composer.document().defaultTextOption().alignment() & Qt.AlignRight
    composer.close()


def test_persian_markdown_blocks_are_right_aligned_and_mixed_text_stays_safe(qt_app):
    from PySide6.QtCore import Qt
    from src.studio.widgets import MarkdownBody

    body = MarkdownBody()
    body.setMarkdown("سلام Daena، لینک https://example.com و عدد 123\n\nEnglish paragraph")
    block = body.document().begin()
    while block.isValid() and not block.text().strip():
        block = block.next()
    first = block.blockFormat()
    block = block.next()
    while block.isValid() and not block.text().strip():
        block = block.next()
    second = block.blockFormat()
    assert first.layoutDirection() == Qt.RightToLeft
    assert first.alignment() & Qt.AlignRight
    assert second.layoutDirection() == Qt.LeftToRight
    body.close()



def test_user_bubble_stays_inside_ltr_transcript_bounds(qt_app):
    from PySide6.QtCore import Qt
    from src.studio.widgets import ConversationView

    view = ConversationView()
    view.resize(900, 600)
    view.show()
    card = view.add_message("You", "سلام " + ("متن فارسی و English mixed " * 24))
    qt_app.processEvents()
    row = card.parentWidget()
    assert view.layoutDirection() == Qt.LeftToRight
    assert row.layoutDirection() == Qt.LeftToRight
    assert card.width() <= view._bubble_limit()
    assert card.geometry().right() <= row.width()
    view.close()


def test_composer_expands_for_long_messages_then_scrolls(qt_app):
    from PySide6.QtTest import QTest
    from src.studio.widgets import Composer

    composer = Composer()
    composer.resize(360, 56)
    composer.show()
    qt_app.processEvents()
    composer.setPlainText("این یک متن طولانی است که باید چندین خط شود. " * 50)
    QTest.qWait(30)
    qt_app.processEvents()
    assert composer.height() > composer.MIN_HEIGHT
    assert composer.height() <= composer.MAX_HEIGHT

    composer.setPlainText("متن خیلی طولانی. " * 500)
    QTest.qWait(30)
    qt_app.processEvents()
    assert composer.height() == composer.MAX_HEIGHT
    assert composer.verticalScrollBar().maximum() > 0

    composer.clear()
    QTest.qWait(30)
    qt_app.processEvents()
    assert composer.height() == composer.MIN_HEIGHT
    composer.close()


def test_user_bubbles_fit_multiple_window_widths(qt_app):
    from PySide6.QtTest import QTest
    from src.studio.widgets import ConversationView

    view = ConversationView()
    view.setMinimumSize(0, 0)
    view.show()
    card = view.add_message(
        "You",
        "سلام و متن ترکیبی English " * 90
        + "\nhttps://example.com/a/very/long/path/that/should/wrap "
        + "x" * 180,
    )
    for width in (320, 420, 640, 900, 1280):
        view.resize(width, 560)
        QTest.qWait(80)
        qt_app.processEvents()
        row = card.parentWidget()
        assert card.width() <= view._bubble_limit()
        assert card.width() <= row.width()
        assert card.geometry().left() >= 0
        assert card.geometry().right() < row.width()
    view.close()


def test_studio_chat_column_uses_most_of_the_available_width(qt_app, tmp_path):
    from src.studio.window import StudioWindow

    window = StudioWindow(tmp_path)
    window.resize(1360, 900)
    window.show()
    qt_app.processEvents()

    assert window.chat_column.width() >= int(window.pages.width() * 0.85)
    assert window.chat_column.maximumWidth() >= 1600
    window.close()


def test_transcript_uses_responsive_gutters_instead_of_fixed_850px_content(qt_app):
    from PySide6.QtTest import QTest
    from src.studio.widgets import ConversationView

    view = ConversationView()
    view.resize(1800, 620)
    view.show()
    for width in (640, 900, 1280, 1800):
        view.resize(width, 620)
        QTest.qWait(70)
        qt_app.processEvents()
        margins = view.layout.contentsMargins()
        available = view.viewport().width()
        content = available - margins.left() - margins.right()
        assert content >= int(available * 0.90)
        assert margins.left() <= 48
        assert margins.right() <= 48
    view.close()



def test_markdown_wraps_unbroken_urls_and_long_tokens(qt_app):
    from PySide6.QtWidgets import QApplication
    from src.studio.widgets import MarkdownBody

    body = MarkdownBody()
    body.resize(280, 180)
    body.show()
    body.setMarkdown("x" * 800)
    QApplication.processEvents()
    block = body.document().begin()
    assert block.layout().lineCount() > 1
    assert body.horizontalScrollBar().maximum() == 0
    body.close()
