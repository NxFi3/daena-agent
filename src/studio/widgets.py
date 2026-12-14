"""Conversation widgets with explicit keyboard and streaming behavior."""

from __future__ import annotations

from html import escape
import re
import time

from PySide6.QtCore import Qt, Signal, QTimer
from PySide6.QtGui import (
    QTextCursor,
    QTextBlockFormat,
    QTextCharFormat,
    QSyntaxHighlighter,
    QColor,
    QDesktopServices,
    QFontMetrics,
    QTextOption,
)
from PySide6.QtWidgets import (
    QApplication,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPlainTextEdit,
    QScrollArea,
    QSizePolicy,
    QTextBrowser,
    QToolButton,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from src.studio.media import extract_images, resolve_local, written_paths
from src.studio.mediawidgets import MediaStrip
from src.studio.theme import markdown_css, palette_for_theme
from src.studio.toolview import (
    group_summary,
    input_blocks,
    is_rtl,
    normalize_reasoning,
    output_blocks,
    split_markdown,
    tool_call_text,
    tool_target,
    tool_title,
)


class Composer(QPlainTextEdit):
    submitted = Signal()
    files_dropped = Signal(list)
    image_pasted = Signal(object)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._composing = False
        self.setObjectName("composer")
        self.setPlaceholderText("Message Daena")
        self.MIN_HEIGHT = 56
        self.MAX_HEIGHT = 176
        self.setMinimumHeight(self.MIN_HEIGHT)
        self.setMaximumHeight(self.MAX_HEIGHT)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.setLineWrapMode(QPlainTextEdit.WidgetWidth)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self._height_timer = QTimer(self)
        self._height_timer.setSingleShot(True)
        self._height_timer.timeout.connect(self._apply_auto_height)
        # Qt's auto bidi resolver handles mixed Persian/English runs; the
        # widget alignment follows the first strong script for a natural caret.
        option = self.document().defaultTextOption()
        option.setTextDirection(Qt.LayoutDirectionAuto)
        self.document().setDefaultTextOption(option)
        self.textChanged.connect(self._update_direction)
        self.textChanged.connect(self._schedule_auto_height)
        self._update_direction()
        self.document().documentLayout().documentSizeChanged.connect(
            self._schedule_auto_height
        )
        self._schedule_auto_height()

    def _update_direction(self):
        text = self.toPlainText()
        rtl = is_rtl(text)
        # Keep the editor widget itself LTR. Changing QWidget layoutDirection
        # while typing mirrors Qt's internal viewport/IME handling and can make
        # the caret, selection and input-method commits jump in mixed-script text.
        # Paragraph direction and alignment belong to QTextDocument instead.
        self.setLayoutDirection(Qt.LeftToRight)
        option = self.document().defaultTextOption()
        option.setAlignment(Qt.AlignRight if rtl else Qt.AlignLeft)
        option.setTextDirection(Qt.LayoutDirectionAuto)
        self.document().setDefaultTextOption(option)

    def inputMethodEvent(self, event):
        self._composing = bool(event.preeditString())
        super().inputMethodEvent(event)

    @staticmethod
    def _local_files(source):
        return [
            url.toLocalFile()
            for url in (source.urls() if source.hasUrls() else [])
            if url.isLocalFile()
        ]

    def canInsertFromMimeData(self, source):
        return (
            source.hasImage()
            or bool(self._local_files(source))
            or super().canInsertFromMimeData(source)
        )

    def insertFromMimeData(self, source):
        files = self._local_files(source)
        if files:
            self.files_dropped.emit(files)
        elif source.hasImage():
            self.image_pasted.emit(source.imageData())
        else:
            super().insertFromMimeData(source)

    def keyPressEvent(self, event):
        if event.key() in (Qt.Key_Return, Qt.Key_Enter):
            if self._composing:
                super().keyPressEvent(event)
                return
            if not event.modifiers() & (Qt.ShiftModifier | Qt.AltModifier):
                if not event.isAutoRepeat():
                    self.submitted.emit()
                event.accept()
                return
        super().keyPressEvent(event)

    def _schedule_auto_height(self, *args):
        if not self._height_timer.isActive():
            self._height_timer.start(0)

    def _apply_auto_height(self):
        # QTextDocument reports the wrapped visual height in pixels. The
        # composer expands to fit it, then uses its own vertical scrollbar.
        # QPlainTextEdit exposes only the visible page height through
        # documentSize(); wrapped visual lines are on each QTextBlock layout.
        visual_lines = 0
        block = self.document().begin()
        while block.isValid():
            visual_lines += max(1, block.layout().lineCount())
            block = block.next()
        frame = self.frameWidth() * 2
        margins = self.contentsMargins()
        desired = int(
            visual_lines * self.fontMetrics().lineSpacing()
            + frame + margins.top() + margins.bottom() + 14
        )
        height = max(self.MIN_HEIGHT, min(self.MAX_HEIGHT, desired))
        if self.height() != height:
            self.setFixedHeight(height)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._schedule_auto_height()


class MarkdownBody(QTextBrowser):
    """One run of prose, sized to its contents, with per-paragraph direction."""

    def __init__(self, theme="dark"):
        super().__init__()
        self._theme = theme
        self.setFrameShape(QFrame.NoFrame)
        self.setOpenLinks(False)
        self.anchorClicked.connect(self._open_link)
        self.setWordWrapMode(QTextOption.WrapAtWordBoundaryOrAnywhere)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.document().setDefaultStyleSheet(markdown_css(theme))
        self.document().setDocumentMargin(0)
        option = self.document().defaultTextOption()
        option.setTextDirection(Qt.LayoutDirectionAuto)
        self.document().setDefaultTextOption(option)
        self._resize_timer = QTimer(self)
        self._resize_timer.setSingleShot(True)
        self._resize_timer.timeout.connect(self._apply_reflow)
        self.document().documentLayout().documentSizeChanged.connect(self.reflow)
        self.setMinimumHeight(20)

    def setMarkdown(self, text, force=False):
        if not force and getattr(self, "_markdown_text", None) == text:
            return
        self._markdown_text = text
        super().setMarkdown(text)
        # Qt's Markdown importer does not apply paragraph CSS consistently.
        # Set document metrics explicitly for live and restored messages alike.
        block = self.document().begin()
        cursor = QTextCursor(self.document())
        cursor.beginEditBlock()
        while block.isValid():
            cursor.setPosition(block.position())
            fmt = block.blockFormat()
            fmt.setLineHeight(145, QTextBlockFormat.ProportionalHeight.value)
            fmt.setTopMargin(12 if fmt.headingLevel() else 2)
            fmt.setBottomMargin(8 if block.next().isValid() else 0)
            # Align RTL prose to the right while keeping mixed LTR snippets
            # under Qt's Unicode bidi algorithm (URLs, numbers, code terms).
            if is_rtl(block.text()):
                fmt.setLayoutDirection(Qt.RightToLeft)
                fmt.setAlignment(Qt.AlignRight)
            else:
                fmt.setLayoutDirection(Qt.LeftToRight)
                fmt.setAlignment(Qt.AlignLeft)
            cursor.setBlockFormat(fmt)
            block = block.next()
        cursor.endEditBlock()
        self.reflow()

    def set_theme(self, theme):
        self._theme = theme
        self.document().setDefaultStyleSheet(markdown_css(theme))
        if hasattr(self, "_markdown_text"):
            self.setMarkdown(self._markdown_text, force=True)

    def _open_link(self, url):
        if url.scheme() in {"https", "http"}:
            QDesktopServices.openUrl(url)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.reflow()

    def wheelEvent(self, event):
        # The conversation scrolls, never a single paragraph.
        event.ignore()

    def reflow(self, *args):
        if hasattr(self, "_resize_timer") and not self._resize_timer.isActive():
            self._resize_timer.start(0)

    def _apply_reflow(self):
        width = max(80, self.viewport().width())
        if abs(self.document().textWidth() - width) > 1:
            self.document().setTextWidth(width)
        height = max(20, int(self.document().size().height()) + 4)
        if self.height() != height:
            self.setFixedHeight(height)


_KEYWORDS = (
    "and|as|assert|async|await|break|case|catch|class|const|continue|def|del|do|"
    "elif|else|enum|except|export|extends|False|false|finally|fn|for|from|func|"
    "function|global|if|impl|import|in|interface|is|lambda|let|match|mut|new|None|"
    "nonlocal|not|null|or|pass|pub|raise|return|self|static|struct|switch|this|"
    "throw|True|true|try|type|use|var|void|while|with|yield|then|fi|done|esac"
)
_TOKENS = (
    ("syn_keyword", re.compile(rf"\b(?:{_KEYWORDS})\b")),
    ("syn_number", re.compile(r"\b\d+(?:\.\d+)?\b")),
    ("syn_string", re.compile(r""""(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'""")),
)
_HASH_COMMENTS = {"py", "python", "bash", "sh", "shell", "yaml", "yml", "toml", "ruby"}
_SLASH_COMMENTS = {
    "js",
    "jsx",
    "ts",
    "tsx",
    "javascript",
    "typescript",
    "c",
    "cpp",
    "java",
    "go",
    "rust",
    "rs",
    "kotlin",
    "swift",
    "css",
}


class CodeHighlighter(QSyntaxHighlighter):
    def __init__(self, document, language, theme):
        super().__init__(document)
        self.language = str(language).lower()
        self.theme = theme

    def _paint(self, start, length, token):
        fmt = QTextCharFormat()
        fmt.setForeground(QColor(palette_for_theme(self.theme)[token]))
        self.setFormat(start, length, fmt)

    def highlightBlock(self, text):
        if len(text) > 2000:
            return
        if self.language in {"diff", "patch"}:
            if text.startswith("+"):
                self._paint(0, len(text), "diff_add")
            elif text.startswith("-"):
                self._paint(0, len(text), "diff_del")
            elif text.startswith(("@@", "***")):
                self._paint(0, len(text), "dim")
            return
        if self.language in {"", "text", "txt"}:
            return
        strings = []
        for token, pattern in _TOKENS:
            for match in pattern.finditer(text):
                self._paint(match.start(), match.end() - match.start(), token)
                if token == "syn_string":
                    strings.append(match.span())
        marker = (
            "#"
            if self.language in _HASH_COMMENTS
            else "//"
            if self.language in _SLASH_COMMENTS
            else ""
        )
        position = text.find(marker) if marker else -1
        while position >= 0:
            if not any(a <= position < b for a, b in strings):
                self._paint(position, len(text) - position, "dim")
                break
            position = text.find(marker, position + 1)


class CodeBlock(QFrame):
    """Language header, copy button and a horizontally scrollable code view."""

    def __init__(self, language, code, theme="dark", *, label="", max_height=420):
        super().__init__()
        self.setObjectName("codeBlock")
        self.setLayoutDirection(Qt.LeftToRight)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.language, self.code, self.label = language, "", label
        self.max_height = max_height
        outer = QVBoxLayout(self)
        outer.setContentsMargins(1, 1, 1, 6)
        outer.setSpacing(0)
        header = QHBoxLayout()
        header.setContentsMargins(12, 4, 6, 0)
        self.title = QLabel()
        self.title.setObjectName("codeLanguage")
        self.title.setTextFormat(Qt.PlainText)
        header.addWidget(self.title)
        header.addStretch(1)
        self.copy = QToolButton()
        self.copy.setObjectName("codeCopy")
        self.copy.setText("Copy")
        self.copy.setCursor(Qt.PointingHandCursor)
        self.copy.clicked.connect(self._copy)
        header.addWidget(self.copy)
        outer.addLayout(header)
        self.editor = QPlainTextEdit()
        self.editor.setObjectName("codeEditor")
        self.editor.setReadOnly(True)
        self.editor.setUndoRedoEnabled(False)
        self.editor.setLineWrapMode(QPlainTextEdit.NoWrap)
        outer.addWidget(self.editor)
        self.highlighter = CodeHighlighter(self.editor.document(), language, theme)
        self.update_code(language, code)

    def update_code(self, language, code):
        self.title.setText(self.label or language or "text")
        if code == self.code and language == self.language:
            return
        previous = self.code
        grew = (
            language == self.language and bool(previous) and code.startswith(previous)
        )
        self.language, self.code = language, code
        self.highlighter.language = str(language).lower()
        if grew:
            # Streaming: append the new tail instead of re-highlighting everything.
            cursor = self.editor.textCursor()
            cursor.movePosition(QTextCursor.End)
            cursor.insertText(code[len(previous) :])
        else:
            self.editor.setPlainText(code)
        self.editor.ensurePolished()
        line = QFontMetrics(self.editor.font()).lineSpacing()
        # + room for the margins and a horizontal scrollbar.
        height = (code.count("\n") + 1) * line + 28
        self.editor.setFixedHeight(min(self.max_height, height))

    def set_theme(self, theme):
        self.highlighter.theme = theme
        self.highlighter.rehighlight()

    def _copy(self, *args):
        QApplication.clipboard().setText(self.code)
        self.copy.setText("Copied ✓")
        QTimer.singleShot(1500, self, lambda: self.copy.setText("Copy"))


class MessageBody(QWidget):
    """Markdown prose interleaved with real code blocks."""

    def __init__(self, theme="dark"):
        super().__init__()
        self._theme = theme
        self.segments = []  # (kind, widget, source)
        self.source = ""
        self.setObjectName("messageBody")
        self.setAttribute(Qt.WA_TranslucentBackground, True)
        self.setAutoFillBackground(False)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Maximum)
        self._layout = QVBoxLayout(self)
        self._layout.setContentsMargins(0, 0, 0, 0)
        self._layout.setSpacing(8)

    def setMarkdown(self, text):
        text = str(text)
        if text == self.source:
            return
        self.source = text
        self._render(split_markdown(text))

    def setPlainText(self, text):
        self.setMarkdown(text)

    def _render(self, parts):
        # Streaming re-renders often, so only touch segments that changed.
        keep = 0
        while (
            keep < min(len(parts), len(self.segments))
            and self.segments[keep][0] == parts[keep][0]
        ):
            keep += 1
        while len(self.segments) > keep:
            _, widget, _ = self.segments.pop()
            self._layout.removeWidget(widget)
            widget.hide()
            widget.deleteLater()
        for index, (kind, language, source) in enumerate(parts):
            if index < len(self.segments):
                _, widget, previous = self.segments[index]
                if previous != (language, source):
                    if kind == "code":
                        widget.update_code(language, source)
                    else:
                        widget.setMarkdown(source)
                    self.segments[index] = (kind, widget, (language, source))
                continue
            if kind == "code":
                widget = CodeBlock(language, source, self._theme)
            else:
                widget = MarkdownBody(self._theme)
                widget.setMarkdown(source)
            self._layout.addWidget(widget)
            self.segments.append((kind, widget, (language, source)))

    def set_theme(self, theme):
        self._theme = theme
        for _, widget, _ in self.segments:
            widget.set_theme(theme)

    def reflow(self):
        for kind, widget, _ in self.segments:
            if kind == "text":
                widget.reflow()

    def toPlainText(self):
        return "\n".join(
            widget.code if kind == "code" else widget.toPlainText()
            for kind, widget, _ in self.segments
        )


class ClickableRow(QFrame):
    """A full-width header that opens with the mouse, Enter or Space."""

    clicked = Signal()

    def __init__(self, name):
        super().__init__()
        self.setObjectName(name)
        self.setCursor(Qt.PointingHandCursor)
        self.setFocusPolicy(Qt.TabFocus)

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.LeftButton and self.rect().contains(
            event.position().toPoint()
        ):
            self.clicked.emit()
        super().mouseReleaseEvent(event)

    def keyPressEvent(self, event):
        if event.key() in (Qt.Key_Return, Qt.Key_Enter, Qt.Key_Space):
            self.clicked.emit()
            return
        super().keyPressEvent(event)


def _label(name, text=""):
    label = QLabel(text)
    label.setObjectName(name)
    label.setTextFormat(Qt.PlainText)
    return label


class ToolRow(QFrame):
    """One tool call: status, what it did, and its input and output on demand."""

    SPINNER = "◐◓◑◒"
    SYMBOLS = {"complete": "✓", "failed": "✕", "unfinished": "!"}

    def __init__(self, call, theme="dark"):
        super().__init__()
        self.setObjectName("toolRow")
        self.call, self.theme = call, theme
        self.expanded = False
        self._frame = 0
        outer = QVBoxLayout(self)
        outer.setContentsMargins(1, 1, 1, 1)
        outer.setSpacing(0)
        self.header = ClickableRow("toolHeader")
        line = QHBoxLayout(self.header)
        line.setContentsMargins(12, 8, 12, 8)
        line.setSpacing(9)
        self.icon = _label("toolIcon")
        self.icon.setFixedWidth(16)
        line.addWidget(self.icon)
        self.title = _label("toolTitle")
        line.addWidget(self.title)
        self.target = _label("toolTarget")
        self.target.setLayoutDirection(Qt.LeftToRight)
        self.target.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        line.addWidget(self.target, 1)
        self.meta = _label("toolMeta")
        line.addWidget(self.meta)
        self.chevron = _label("toolMeta", "›")
        line.addWidget(self.chevron)
        self.header.clicked.connect(self.toggle)
        outer.addWidget(self.header)
        self.body = QWidget()
        self.body.setObjectName("toolBody")
        self.body_layout = QVBoxLayout(self.body)
        self.body_layout.setContentsMargins(10, 2, 10, 10)
        self.body_layout.setSpacing(8)
        self.body.hide()
        outer.addWidget(self.body)
        self._spin = QTimer(self)
        self._spin.setInterval(140)
        self._spin.timeout.connect(self._tick)
        self.refresh()

    def _tick(self):
        self._frame = (self._frame + 1) % len(self.SPINNER)
        self.icon.setText(self.SPINNER[self._frame])

    def refresh(self):
        call = self.call
        running = call["status"] == "running"
        if running:
            self.icon.setText(self.SPINNER[self._frame])
            self._spin.start()
        else:
            self._spin.stop()
            self.icon.setText(self.SYMBOLS[call["status"]])
        self.icon.setProperty("state", call["status"])
        self.icon.style().unpolish(self.icon)
        self.icon.style().polish(self.icon)
        self.title.setText(tool_title(call["name"], running))
        target = tool_target(call["name"], call["arguments"])
        self.target.setText(target)
        self.target.setToolTip(target)
        meta = []
        if call["status"] == "failed":
            meta.append("Failed")
        elif call["status"] == "unfinished":
            meta.append("No result")
        if call.get("duration") is not None and call["duration"] >= 0.1:
            meta.append(f"{call['duration']:.1f}s")
        self.meta.setText(" · ".join(meta))
        if self.expanded:
            self._build_body()

    def toggle(self):
        self.set_expanded(not self.expanded)

    def set_expanded(self, expanded):
        self.expanded = expanded
        if expanded:
            self._build_body()
        self.body.setVisible(expanded)
        self.chevron.setText("⌄" if expanded else "›")

    def _build_body(self):
        # Built lazily: most receipts are never opened.
        while self.body_layout.count():
            widget = self.body_layout.takeAt(0).widget()
            if widget is not None:
                widget.hide()
                widget.deleteLater()
        call = self.call
        blocks = input_blocks(call["name"], call["arguments"])
        if call["status"] != "running":
            blocks += output_blocks(call["name"], call.get("content"), call["summary"])
        for label, language, text in blocks:
            self.body_layout.addWidget(
                CodeBlock(language, text, self.theme, label=label, max_height=300)
            )
        if not blocks:
            self.body_layout.addWidget(_label("toolMeta", "Waiting for the result…"))

    def set_theme(self, theme):
        self.theme = theme
        if self.expanded:
            self._build_body()

    def plain_text(self):
        call = self.call
        parts = [f"{call['name']} · {call['status']}"]
        if call["arguments"]:
            parts += [
                text for _, _, text in input_blocks(call["name"], call["arguments"])
            ]
            parts.append(str(call["arguments"])[:1200])
        if call["summary"]:
            parts.append(call["summary"][:1200])
        return "\n".join(parts)


class _RowList(QWidget):
    def __init__(self):
        super().__init__()
        self.rows = []
        self.box = QVBoxLayout(self)
        self.box.setContentsMargins(0, 0, 0, 0)
        self.box.setSpacing(6)

    def toPlainText(self):
        return "\n".join(row.plain_text() for row in self.rows)


class ToolActivity(QFrame):
    """Consecutive tool calls, with a summary line when there are several."""

    AUTO_COLLAPSE = 4

    def __init__(self, theme="dark"):
        super().__init__()
        self.setObjectName("toolActivity")
        self.theme = theme
        self.calls = []
        self._expanded = True
        self._user_toggled = False
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(6)
        self.toggle = ClickableRow("toolSummary")
        line = QHBoxLayout(self.toggle)
        line.setContentsMargins(2, 3, 2, 3)
        self.summary_label = _label("activityLink")
        line.addWidget(self.summary_label)
        line.addStretch(1)
        self.toggle.clicked.connect(self._toggle)
        self.toggle.hide()
        outer.addWidget(self.toggle)
        self.details = _RowList()
        outer.addWidget(self.details)
        self.preview = QLabel(self)
        self.preview.setTextFormat(Qt.PlainText)
        self.preview.hide()
        self.hide()

    def _toggle(self, *args):
        self._user_toggled = True
        self.set_expanded(not self._expanded)

    def set_expanded(self, expanded):
        self._expanded = expanded
        self.details.setVisible(expanded)
        self._refresh()

    def settle(self):
        """Fold a long finished run, unless the reader chose otherwise."""
        done = all(call["status"] != "running" for call in self.calls)
        if done and not self._user_toggled and len(self.calls) >= self.AUTO_COLLAPSE:
            self.set_expanded(False)

    def _label(self):
        failed = sum(call["status"] == "failed" for call in self.calls)
        unfinished = sum(call["status"] == "unfinished" for call in self.calls)
        return (
            group_summary([call["name"] for call in self.calls])
            + (f" · {failed} failed" if failed else "")
            + (f" · {unfinished} unfinished" if unfinished else "")
        )

    def add_call(self, name, arguments=None, call_id=None, at=None):
        call = {
            "name": str(name),
            "call_id": call_id,
            "arguments": arguments,
            "status": "running",
            "summary": "",
            "content": None,
            "started": at,
            "duration": None,
        }
        self.calls.append(call)
        row = ToolRow(call, self.theme)
        self.details.rows.append(row)
        self.details.box.addWidget(row)
        self.show()
        self._refresh()

    def finish_call(
        self, name, success, summary="", call_id=None, content=None, at=None
    ):
        for call, row in zip(self.calls, self.details.rows):
            if call["status"] == "running" and (
                call["call_id"] == call_id
                if call_id
                else (not name or call["name"] == name)
            ):
                call["status"] = "complete" if success else "failed"
                call["summary"] = str(summary)
                call["content"] = content
                if at is not None and call["started"] is not None:
                    call["duration"] = max(0.0, at - call["started"])
                row.refresh()
                break
        self._refresh()

    def finalize(self):
        for call, row in zip(self.calls, self.details.rows):
            if call["status"] == "running":
                call["status"] = "unfinished"
                call["summary"] = "No result receipt before the run ended"
                row.refresh()
        if self.calls:
            self._refresh()
            self.settle()

    def set_theme(self, theme):
        self.theme = theme
        for row in self.details.rows:
            row.set_theme(theme)

    def _refresh(self):
        if not self.calls:
            return
        self.toggle.setVisible(len(self.calls) > 1)
        arrow = "⌄" if self._expanded else "›"
        self.summary_label.setText(f"{self._label()}  {arrow}")
        self.preview.setText(
            "   ·   ".join(
                tool_target(call["name"], call["arguments"]) or call["name"]
                for call in self.calls[-5:]
            )
        )


class ThinkingText(QTextBrowser):
    """Streaming reasoning text: grows with its content, then scrolls."""

    MAX_HEIGHT = 220

    def __init__(self):
        super().__init__()
        self.setObjectName("thinkingText")
        self.setFrameShape(QFrame.NoFrame)
        self.setOpenLinks(False)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.document().setDocumentMargin(0)
        option = self.document().defaultTextOption()
        option.setTextDirection(Qt.LayoutDirectionAuto)
        self.document().setDefaultTextOption(option)
        self.document().documentLayout().documentSizeChanged.connect(self._fit)
        self.setFixedHeight(28)

    def _fit(self, *args):
        width = max(80, self.viewport().width())
        if abs(self.document().textWidth() - width) > 1:
            self.document().setTextWidth(width)
        height = max(
            28, min(self.MAX_HEIGHT, int(self.document().size().height()) + 10)
        )
        if self.height() != height:
            self.setFixedHeight(height)
        bar = self.verticalScrollBar()
        bar.setValue(bar.maximum())

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._fit()

    def wheelEvent(self, event):
        if self.verticalScrollBar().maximum() <= 0:
            event.ignore()
            return
        super().wheelEvent(event)


class ThinkingBlock(QFrame):
    """Reasoning for one model step: open while it streams, folded afterwards."""

    def __init__(self):
        super().__init__()
        self.setObjectName("thinkingBlock")
        self.expanded = False
        self.text = ""
        self.title = "Thinking…"
        self._started = None
        self._user_toggled = False
        self._held = ""
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(6)
        self.button = QLabel()
        self.button.setObjectName("activityLink")
        self.button.setTextFormat(Qt.RichText)
        self.button.setOpenExternalLinks(False)
        self.button.linkActivated.connect(self.toggle)
        outer.addWidget(self.button, alignment=Qt.AlignLeft)
        self.body = ThinkingText()
        self.body.hide()
        outer.addWidget(self.body)
        self.set_title(self.title)
        self.button.hide()
        self.hide()

    def set_title(self, title):
        self.title = title
        arrow = "⌄" if self.expanded else "›"
        self.button.setText(
            '<a href="toggle" style="color: #8d8d85; text-decoration: none;">'
            f"{escape(title)} &nbsp;{arrow}</a>"
        )

    def _set_expanded(self, expanded):
        self.expanded = expanded
        self.body.setVisible(expanded)
        self.set_title(self.title)

    def toggle(self, *args):
        self._user_toggled = True
        self._set_expanded(not self.expanded)

    def begin(self):
        """Resume streaming into this block after a short interruption."""
        self.set_title("Thinking…")
        if not self._user_toggled:
            self._set_expanded(True)

    def append(self, text):
        text, self._held = normalize_reasoning(self._held, text)
        if not text:
            return
        if self._started is None:
            self._started = time.monotonic()
            if not self._user_toggled:
                self._set_expanded(True)
        self.text = (self.text + text)[-100000:]
        cursor = self.body.textCursor()
        cursor.movePosition(QTextCursor.End)
        cursor.insertText(text)
        if self.body.document().characterCount() > 110000:
            self.body.setPlainText(self.text)
        self.button.show()
        self.show()

    def finish(self):
        self._held = ""
        seconds = 0 if self._started is None else int(time.monotonic() - self._started)
        self.set_title(f"Thought for {seconds}s" if seconds >= 2 else "Thought process")
        if not self._user_toggled:
            self._set_expanded(False)


class MessageCard(QFrame):
    """One message. An assistant turn reads top to bottom in the order it happened."""

    def __init__(self, speaker, text="", *, user=False, theme="dark"):
        super().__init__()
        self.speaker, self.text, self.reasoning = speaker, str(text), ""
        self.phases = []
        self.theme = theme
        self._user = user
        self._status_base = ""
        self._status_text = None
        self._dots = 0
        self._work_finished = False
        self._tools_open = False
        self._thinking_open = False
        self._resumable = False
        self.setObjectName("userMessage" if user else "assistantMessage")
        self.setAttribute(Qt.WA_StyledBackground, True)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Maximum)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(
            16 if user else 0, 10 if user else 2, 16 if user else 0, 10 if user else 2
        )
        layout.setSpacing(8)

        self.previous_activity = QLabel(self)
        self.previous_activity.setObjectName("activityLink")
        self.previous_activity.setTextFormat(Qt.RichText)
        self.previous_activity.setOpenExternalLinks(False)
        self.previous_activity.hide()
        self.previous_activity.linkActivated.connect(self._toggle_activity)
        layout.addWidget(self.previous_activity)
        self._activity_expanded = False
        self.activity_log = QPlainTextEdit(self)
        self.activity_log.setReadOnly(True)
        self.activity_log.setMaximumHeight(170)
        self.activity_log.document().setMaximumBlockCount(150)
        self.activity_log.hide()
        layout.addWidget(self.activity_log)
        self._update_activity_label()

        self.work = QFrame()
        self.work.setObjectName("workTimeline")
        self.work_layout = QVBoxLayout(self.work)
        self.work_layout.setContentsMargins(0, 0, 0, 0)
        self.work_layout.setSpacing(10)
        self.work.hide()
        layout.addWidget(self.work)
        self.body = MessageBody(theme)
        layout.addWidget(self.body)
        self.base_dir = None
        self._written = {}
        self.media = MediaStrip(220 if not user else 160)
        layout.addWidget(self.media)

        self.status = QLabel()
        self.status.setObjectName("thinkingDots")
        self.status.hide()
        layout.addWidget(self.status)
        self._dots_timer = QTimer(self)
        self._dots_timer.setInterval(300)
        self._dots_timer.timeout.connect(self._tick_status)

        actions = QHBoxLayout()
        actions.setContentsMargins(0, 0, 0, 0)
        self.copy_button = QToolButton()
        self.copy_button.setObjectName("messageCopy")
        self.copy_button.setText("⧉  Copy")
        self.copy_button.setToolTip("Copy message")
        self.copy_button.setCursor(Qt.PointingHandCursor)
        self.copy_button.clicked.connect(self._copy)
        actions.addWidget(self.copy_button)
        actions.addStretch(1)
        if user:
            self.copy_button.hide()
        else:
            layout.addLayout(actions)

        self.tool_groups = []
        self._new_thinking()
        self._new_tools()
        self.details_button = QToolButton(self)
        self.details_button.setCheckable(True)
        self.details_button.setText("▸ Execution details")
        self.details_button.hide()
        self.details = QPlainTextEdit(self)
        self.details.setReadOnly(True)
        self.details.setMaximumHeight(180)
        self.details.document().setMaximumBlockCount(300)
        self.details.hide()
        self.details_button.toggled.connect(self.details.setVisible)
        self._render_timer = QTimer(self)
        self._render_timer.setSingleShot(True)
        self._render_timer.timeout.connect(self._render_stream_markdown)
        self.set_text(text)

    # -- timeline pieces -------------------------------------------------
    def _new_thinking(self):
        self.thinking = ThinkingBlock()
        self.reasoning_button = self.thinking.button
        self.reasoning_body = self.thinking.body
        self.work_layout.addWidget(self.thinking)

    def _new_tools(self):
        self.tools = ToolActivity(self.theme)
        self.tool_groups.append(self.tools)
        self.work_layout.addWidget(self.tools)

    def _move_to_end(self, widget):
        self.work_layout.removeWidget(widget)
        self.work_layout.addWidget(widget)

    def _close_thinking(self):
        if self._thinking_open:
            self._thinking_open = False
            self.thinking.finish()
            self._resumable = not self.text.strip()

    def archive_phase(self):
        """Keep completed narration in its original position during streaming."""
        self._render_timer.stop()
        self._close_thinking()
        self._resumable = False
        if not self.text.strip():
            return
        phase = MessageBody(self.theme)
        phase.setMarkdown(self.text)
        self.work_layout.addWidget(phase)
        self.work.show()
        self.phases.append((self.text, phase))
        self._tools_open = False
        self.set_text("")

    def discard_attempt(self):
        """Drop the partial prose and reasoning of a generation being retried."""
        self.set_text("")
        self._resumable = False
        if not self._thinking_open:
            return
        self._thinking_open = False
        self.reasoning = self.reasoning[: -len(self.thinking.text) or None]
        self.work_layout.removeWidget(self.thinking)
        self.thinking.hide()
        self.thinking.deleteLater()
        self._new_thinking()

    def copy_text(self):
        """Everything in this turn, in the order it happened."""
        parts = []
        for index in range(self.work_layout.count()):
            widget = self.work_layout.itemAt(index).widget()
            if isinstance(widget, MessageBody):
                parts.append(widget.source)
            elif isinstance(widget, ToolActivity):
                parts.extend(tool_call_text(call) for call in widget.calls)
            elif isinstance(widget, ThinkingBlock) and widget.text.strip():
                parts.append("Thinking:\n" + widget.text.strip())
        parts.append(self.text)
        return "\n\n".join(part for part in parts if part and part.strip())

    def _copy(self, *args):
        QApplication.clipboard().setText(self.copy_text())
        self.copy_button.setText("✓  Copied")
        QTimer.singleShot(1500, self, lambda: self.copy_button.setText("⧉  Copy"))

    def set_theme(self, theme):
        self.theme = theme
        for _, phase in self.phases:
            phase.set_theme(theme)
        for group in self.tool_groups:
            group.set_theme(theme)
        self.body.set_theme(theme)

    def fit_width(self, limit):
        """Shrink a user bubble to its longest line."""
        limit = max(120, int(limit))
        self.setMaximumWidth(limit)
        self.body.ensurePolished()
        font = self.body.font()
        font.setPixelSize(16)
        metrics = QFontMetrics(font)
        longest = max(
            (metrics.horizontalAdvance(line) for line in self.text.split("\n")[:200]),
            default=0,
        )
        if "```" in self.text or self.media._keys:
            longest = limit
        self.setFixedWidth(max(56, min(limit, longest + 44)))

    # -- status and activity ---------------------------------------------
    def _tick_status(self):
        self._dots = (self._dots + 1) % 4
        self.status.setText(f"{'✳✴✵✶'[self._dots]}  {self._status_base}…")

    def _toggle_activity(self, *args):
        self._activity_expanded = not self._activity_expanded
        self.activity_log.setVisible(self._activity_expanded)
        self._update_activity_label()

    def _update_activity_label(self):
        arrow = "⌄" if self._activity_expanded else "›"
        self.previous_activity.setText(
            '<a href="toggle" style="color: #8d8d85; text-decoration: none;">'
            f"Agent activity &nbsp;{arrow}</a>"
        )

    def finish_work(self):
        self._render_timer.stop()
        self._render_stream_markdown()
        if self.base_dir is not None and self.text and not self._user:
            self.add_media(extract_images(self.text[:20000], self.base_dir, limit=4))
        self._close_thinking()
        self._work_finished = True
        for group in self.tool_groups:
            group.finalize()

    def add_activity(self, label):
        if not label:
            return
        self.activity_log.appendPlainText(str(label)[:550])
        self.previous_activity.show()

    def _toggle_reasoning(self, *args):
        self.thinking.toggle()

    # -- content ---------------------------------------------------------
    def set_text(self, text, *, markdown=True):
        self._render_timer.stop()
        self.text = str(text)
        self.body.setMarkdown(self.text)
        self.body.setVisible(bool(self.text))
        self.body.reflow()

    def append_stream(self, text):
        if not text.strip() and not self.text.strip():
            return  # stray newline between reasoning chunks must not split it
        self._close_thinking()
        self._resumable = False
        if self._tools_open:
            self.tools.settle()
            self._tools_open = False
        self.text += text
        self.body.show()
        if not self._render_timer.isActive():
            self._render_timer.start(min(450, 80 + len(self.text) // 12))

    def _render_stream_markdown(self):
        self.body.setMarkdown(self.text)
        self.body.reflow()

    def append_reasoning(self, text):
        if not self._thinking_open:
            if self.thinking.text and self._resumable:
                self._move_to_end(self.thinking)
                self.thinking.begin()
            elif self.thinking.text:
                self._new_thinking()
            else:
                self._move_to_end(self.thinking)
            self.thinking.set_title("Thinking…")
            self._thinking_open = True
            self._tools_open = False
        # UI preview is bounded; canonical history belongs to the runtime.
        self.reasoning = (self.reasoning + text)[-100000:]
        self.thinking.append(text)
        self.work.show()

    def set_status(self, text):
        if text == self._status_text:
            return
        self._status_text = text
        working = str(text).startswith("●")
        self._status_base = str(text).lstrip("● ").rstrip(".… ") if working else ""
        show_outcome = bool(text) and str(text).lower() not in {"completed", "complete"}
        if working:
            self.status.setText(f"{'✳✴✵✶'[self._dots]}  {self._status_base}…")
            self._dots_timer.start()
        else:
            self.status.setText(str(text) if show_outcome else "")
            self._dots_timer.stop()
        self.status.setVisible(working or show_outcome)

    def add_detail(self, text):
        self.details.appendPlainText(text)

    def add_media(self, paths):
        for path in paths:
            self.media.add(path)

    def add_attachments(self, items):
        """Show files that were sent with a user message."""
        for item in items or []:
            path = resolve_local(item.get("path", ""), self.base_dir)
            if path is not None:
                self.media.add(path)

    def _collect_media(self, name, success, summary, content, call_id):
        written = self._written.pop(call_id or name, [])
        if not success or self.base_dir is None:
            return
        for raw in written:
            path = resolve_local(raw, self.base_dir)
            if path is not None:
                self.media.add(path)
        blob = f"{summary}\n{content if isinstance(content, str) else content!r}"
        self.add_media(extract_images(blob[:20000], self.base_dir, limit=4))

    def add_tool_call(self, name, arguments=None, call_id=None, at=None):
        paths = written_paths(name, arguments)
        if paths:
            self._written[call_id or name] = paths
        self.archive_phase()
        if not self._tools_open:
            if self.tools.calls:
                self.tools.settle()
                self._new_tools()
            else:
                self._move_to_end(self.tools)
            self._tools_open = True
        self.tools.add_call(name, arguments, call_id, at)
        self.work.show()

    def add_tool_result(
        self, name, success, summary="", call_id=None, content=None, at=None
    ):
        try:
            self._collect_media(name, success, summary, content, call_id)
        except Exception:  # media preview is best-effort
            pass
        for group in self.tool_groups:
            if any(
                call["status"] == "running"
                and (
                    call["call_id"] == call_id
                    if call_id
                    else (not name or call["name"] == name)
                )
                for call in group.calls
            ):
                group.finish_call(name, success, summary, call_id, content, at)
                break


class ConversationView(QScrollArea):
    suggestedPrompt = Signal(str)

    def __init__(self, theme="dark"):
        super().__init__()
        self.setLayoutDirection(Qt.LeftToRight)
        self.theme = theme
        self.setObjectName("conversation")
        self.setWidgetResizable(True)
        self.setFrameShape(QFrame.NoFrame)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.container = QWidget()
        self.container.setObjectName("conversationCanvas")
        self.layout = QVBoxLayout(self.container)
        self.layout.setContentsMargins(24, 12, 24, 32)
        self.layout.setSpacing(26)
        self.welcome = self._make_welcome()
        self.layout.addWidget(self.welcome, 1)
        self.layout.addStretch()
        self.setWidget(self.container)
        self.cards = []
        self.live = None
        # Reserve a distinct assistant card for guidance sent during a run.
        # The active card remains live until the runtime consumes that guidance.
        self.pending_live = None
        self.base_dir_provider = None
        self._follow = True
        self._scroll_pending = False
        self._fit_timer = QTimer(self)
        self._fit_timer.setSingleShot(True)
        self._fit_timer.timeout.connect(self._refit_bubbles)
        self.verticalScrollBar().valueChanged.connect(self._track_scroll)
        self.verticalScrollBar().rangeChanged.connect(lambda *_: self.scroll_to_end())
        self.jump_button = QToolButton(self)
        self.jump_button.setObjectName("jumpLatest")
        self.jump_button.setText("↓")
        self.jump_button.setToolTip("Jump to the latest message")
        self.jump_button.setCursor(Qt.PointingHandCursor)
        self.jump_button.setFixedSize(34, 34)
        self.jump_button.clicked.connect(self._jump_to_end)
        self.jump_button.hide()

    def _bubble_limit(self):
        margins = self.layout.contentsMargins()
        available = max(
            120,
            self.viewport().width() - margins.left() - margins.right() - 12,
        )
        # Keep the familiar chat bubble proportion on wide screens, but never
        # exceed the real content width on compact windows or HiDPI layouts.
        return max(120, min(1040, int(available * 0.78), available))

    def _refit_bubbles(self):
        limit = self._bubble_limit()
        for card in self.cards:
            if card.objectName() == "userMessage":
                card.fit_width(limit)

    def _jump_to_end(self):
        self._follow = True
        self.scroll_to_end()

    def _make_welcome(self):
        host = QWidget()
        host.setObjectName("welcomeHost")
        root = QVBoxLayout(host)
        root.setContentsMargins(12, 8, 12, 8)
        root.addStretch(1)
        hero = QWidget()
        self.welcome_hero = hero
        hero.setMaximumWidth(600)
        hero.setMinimumWidth(300)
        panel = QVBoxLayout(hero)
        panel.setSpacing(12)
        symbol = QLabel("✳")
        symbol.setObjectName("welcomeSymbol")
        symbol.setAlignment(Qt.AlignCenter)
        panel.addWidget(symbol)
        title = QLabel("How can I help today?")
        title.setObjectName("welcomeTitle")
        title.setWordWrap(True)
        title.setMinimumHeight(48)
        title.setAlignment(Qt.AlignCenter)
        panel.addWidget(title)
        subtitle = QLabel(
            "Ask Daena to explore, build or fix things in your workspace."
        )
        subtitle.setObjectName("welcomeSub")
        subtitle.setWordWrap(True)
        subtitle.setAlignment(Qt.AlignCenter)
        panel.addWidget(subtitle)
        self.welcome_buttons = []
        for heading, prompt in [
            (
                "Explore my codebase  ↗",
                "Explore this workspace and explain its architecture, entry points, and important files.",
            ),
            (
                "Build a new feature  ↗",
                "Help me plan and implement a useful feature in this project. Start by inspecting the codebase.",
            ),
            (
                "Find and fix a bug  ↗",
                "Inspect this project for a high-impact bug, fix it, and run relevant tests.",
            ),
        ]:
            button = QPushButton(heading)
            button.setObjectName("suggestion")
            button.setCursor(Qt.PointingHandCursor)
            button.setToolTip(prompt)
            button.clicked.connect(
                lambda checked=False, text=prompt: self.suggestedPrompt.emit(text)
            )
            panel.addWidget(button)
            self.welcome_buttons.append(button)
        root.addWidget(hero, 0, Qt.AlignHCenter)
        root.addStretch(1)
        return host

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if hasattr(self, "layout"):
            # Avoid a fixed 850px transcript column on wide screens. That old
            # rule turned every extra display pixel into empty side margins,
            # even after the chat shell itself had grown. Use small responsive
            # gutters instead, capped so large monitors can use their width.
            margin = min(48, max(20, int(self.viewport().width() * 0.025)))
            self.layout.setContentsMargins(margin, 20, margin, 36)
        if hasattr(self, "jump_button"):
            self.jump_button.move((self.width() - 34) // 2, self.height() - 46)
        if hasattr(self, "_fit_timer"):
            self._fit_timer.start(60)
        if hasattr(self, "welcome_hero"):
            self.welcome_hero.setFixedWidth(
                max(300, min(600, self.viewport().width() - 76))
            )
            available = self.viewport().height()
            for index, button in enumerate(self.welcome_buttons):
                button.setVisible(
                    index == 0 or available >= (385 if index == 1 else 445)
                )

    def apply_theme(self, theme):
        self.theme = theme
        for card in self.cards:
            card.set_theme(theme)

    def _track_scroll(self, value):
        bar = self.verticalScrollBar()
        self._follow = bar.maximum() - value < 70
        if hasattr(self, "jump_button"):
            self.jump_button.setVisible(not self._follow)

    def scroll_to_end(self):
        if self._follow and not self._scroll_pending:
            self._scroll_pending = True
            QTimer.singleShot(0, self._do_scroll)

    def _do_scroll(self):
        self._scroll_pending = False
        if self._follow:
            bar = self.verticalScrollBar()
            bar.setValue(bar.maximum())

    def add_message(self, speaker, text, attachments=None):
        self._follow = True
        self.welcome.hide()
        card = MessageCard(
            speaker,
            text,
            user=speaker.startswith("You") or speaker == "Queued",
            theme=self.theme,
        )
        if callable(self.base_dir_provider):
            card.base_dir = self.base_dir_provider()
        if attachments:
            card.add_attachments(attachments)
        if card.objectName() == "userMessage":
            card.setMinimumWidth(0)
            card.fit_width(self._bubble_limit())
        row = QWidget()
        row.setObjectName("messageRow")
        row.setLayoutDirection(Qt.LeftToRight)
        row.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Maximum)
        row.setMinimumWidth(0)
        line = QHBoxLayout(row)
        line.setDirection(QHBoxLayout.LeftToRight)
        line.setContentsMargins(0, 0, 0, 0)
        line.setSpacing(14)
        if card.objectName() == "userMessage":
            line.addStretch(1)
            line.addWidget(card, 0)
        else:
            line.addWidget(card, 1)
        self.layout.insertWidget(self.layout.count() - 1, row)
        self.cards.append(card)
        # The transcript is live while messages are appended. Explicitly show
        # the new row so a previously hidden welcome/empty state cannot leave
        # the first submitted user bubble hidden until another layout pass.
        row.show()
        card.show()
        self.scroll_to_end()
        return card

    def begin_turn(self):
        self.live = self.add_message("Daena", "")
        self.live.set_status("● Working")
        return self.live

    def reserve_reply(self, status="● Waiting for previous task"):
        """Create a visible assistant reply card before its turn starts."""
        card = self.add_message("Daena", "")
        card.set_status(status)
        return card

    def activate_reserved_reply(self, card, previous_status=None):
        """Activate a previously displayed reply card without duplicating it."""
        if self.live is not None:
            if previous_status:
                self.live.set_status(previous_status)
            self.live.finish_work()
        self.live = card
        if self.live is None:
            return self.begin_turn()
        self.live.set_status("● Working")
        self.scroll_to_end()
        return self.live

    def prepare_steering_turn(self):
        """Show a pending assistant card immediately after a steering message.

        The current card remains live while an in-flight model/tool operation
        finishes. Once the runtime confirms that it consumed the guidance, the
        pending card is promoted to the active response. Repeated messages move
        the same pending card below the newest user message.
        """
        if self.pending_live is None:
            self.pending_live = self.reserve_reply("● Waiting for current step")
        row = self.pending_live.parentWidget()
        if row is not None:
            self.layout.removeWidget(row)
            self.layout.insertWidget(self.layout.count() - 1, row)
            if self.pending_live in self.cards:
                self.cards.remove(self.pending_live)
                self.cards.append(self.pending_live)
        self.pending_live.set_status("● Waiting for current step")
        self.scroll_to_end()
        return self.pending_live

    def continue_after_steering(self):
        """Close the prior assistant segment and promote its reserved reply card."""
        card = self.pending_live
        self.pending_live = None
        if card is None:
            if self.live is not None:
                self.live.set_status("Continued with your instruction")
                self.live.finish_work()
                self.live = None
            return self.begin_turn()
        return self.activate_reserved_reply(
            card, previous_status="Continued with your instruction"
        )

    def promote_pending_after_completion(self):
        """Start the reserved reply after the previous run completed normally."""
        card = self.pending_live
        self.pending_live = None
        if card is None:
            return self.begin_turn()
        return self.activate_reserved_reply(card)

    def discard_reserved_replies(self, cards, status="Cancelled"):
        """Finish queued reply cards that will not be executed."""
        for card in cards:
            if card is not None:
                card.set_status(status)
                card.finish_work()

    def discard_pending_turn(self, status="Cancelled"):
        """Close a reserved reply card when its submitted turn is cancelled."""
        if self.pending_live is None:
            return
        self.pending_live.set_status(status)
        self.pending_live.finish_work()
        self.pending_live = None

    def append_stream(self, text):
        if self.live is None:
            self.begin_turn()
        self.live.append_stream(text)
        self.scroll_to_end()

    def append_reasoning(self, text):
        if self.live is None:
            self.begin_turn()
        self.live.append_reasoning(text)

    def set_status(self, text):
        if self.live is not None:
            self.live.set_status(text)

    def add_detail(self, text):
        if self.live is not None:
            self.live.add_detail(text)

    def finish(self, text, status="Completed"):
        final_text = str(text or "")
        if self.live is None:
            self.live = self.add_message("Daena", final_text)
        elif final_text:
            # Never erase visible streamed content with an empty final payload.
            # Canonical non-empty final text may replace the live draft.
            self.live.set_text(final_text)
        self.live.set_status(status)
        self.live.finish_work()
        self.scroll_to_end()

    def restore_turn(self, events):
        """Replay the journal in order, using the same cards as live streaming."""
        self.end_turn()
        completed = False
        fallback = None
        pending_steering = False
        for event in events:
            kind = event.get("type")
            if kind == "user_message":
                self.add_message("You", event.get("text", ""), event.get("attachments"))
                pending_steering = pending_steering or bool(event.get("steering"))
                continue
            if kind == "steering":
                if pending_steering:
                    self.continue_after_steering()
                    pending_steering = False
                continue
            if kind == "studio_result":
                fallback = event.get("text", "")
                continue
            if kind not in {
                "generation_start",
                "generation_retry",
                "content_delta",
                "assistant_message",
                "thinking_delta",
                "tool_call",
                "tool_result",
                "final_response",
            }:
                continue
            if self.live is None:
                self.begin_turn()
            card = self.live
            if kind == "generation_start":
                card.archive_phase()
            elif kind == "generation_retry":
                card.discard_attempt()
            elif kind == "content_delta":
                card.append_stream(event.get("text", ""))
            elif kind == "assistant_message":
                card.set_text(event.get("text", ""))
            elif kind == "thinking_delta":
                card.append_reasoning(event.get("text", ""))
            elif kind == "tool_call":
                card.add_tool_call(
                    event.get("name", "tool"),
                    event.get("arguments"),
                    event.get("call_id"),
                    event.get("timestamp"),
                )
            elif kind == "tool_result":
                card.add_tool_result(
                    event.get("name", ""),
                    bool(event.get("success")),
                    event.get("summary", ""),
                    event.get("call_id"),
                    event.get("content"),
                    event.get("timestamp"),
                )
            elif kind == "final_response":
                self.finish(
                    event.get("text", ""),
                    event.get("outcome", "Completed").replace("_", " ").title(),
                )
                completed = True
        if not completed and (self.live is not None or fallback is not None):
            self.finish(fallback or "", "Stopped")
        self.end_turn()

    def end_turn(self):
        self.live = None

    def clear(self):
        for card in self.cards:
            row = card.parentWidget()
            self.layout.removeWidget(row)
            row.deleteLater()
        self.cards = []
        self.live = None
        self.pending_live = None
        self.welcome.show()

    def toPlainText(self):
        return "\n\n".join(f"{card.speaker}\n{card.text}" for card in self.cards)
