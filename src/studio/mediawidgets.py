"""Attachment chips, generated-media strip, image viewer and the context meter."""

from __future__ import annotations

from pathlib import Path
import tempfile
import uuid

from PySide6.QtCore import Qt, Signal, QSize, QUrl
from PySide6.QtGui import QDesktopServices, QImage, QPixmap
from PySide6.QtWidgets import (
    QDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QScrollArea,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from src.studio.media import (
    MAX_IMAGES,
    format_tokens,
    human_size,
    is_image,
    meter_level,
    meter_text,
)

MAX_SIDE = 1568
MAX_CHIPS = 8


def prepare_image(source):
    """Downscale (if large) and re-encode as PNG in a private temp folder."""
    if isinstance(source, QPixmap):
        source = source.toImage()
    image = source if isinstance(source, QImage) else QImage(str(source))
    if image.isNull():
        return None
    if max(image.width(), image.height()) > MAX_SIDE:
        image = image.scaled(
            MAX_SIDE, MAX_SIDE, Qt.KeepAspectRatio, Qt.SmoothTransformation
        )
    stem = "pasted-image" if isinstance(source, QImage) else Path(str(source)).stem
    folder = Path(tempfile.gettempdir()) / "daena-attach" / uuid.uuid4().hex[:8]
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / f"{stem[:60]}.png"
    return target if image.save(str(target), "PNG") else None


def open_file(path):
    QDesktopServices.openUrl(QUrl.fromLocalFile(str(path)))


class ImageViewer(QDialog):
    def __init__(self, path, parent=None):
        super().__init__(parent)
        self.setWindowTitle(Path(str(path)).name)
        layout = QVBoxLayout(self)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        label = QLabel()
        label.setAlignment(Qt.AlignCenter)
        pixmap = QPixmap(str(path))
        if max(pixmap.width(), pixmap.height()) > 1400:
            pixmap = pixmap.scaled(
                QSize(1400, 1400), Qt.KeepAspectRatio, Qt.SmoothTransformation
            )
        label.setPixmap(pixmap)
        scroll.setWidget(label)
        layout.addWidget(scroll)
        open_button = QToolButton()
        open_button.setText("Open original")
        open_button.clicked.connect(lambda: open_file(path))
        layout.addWidget(open_button, alignment=Qt.AlignRight)
        self.resize(min(1000, pixmap.width() + 60), min(760, pixmap.height() + 110))


class ThumbLabel(QLabel):
    clicked = Signal()

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.LeftButton:
            self.clicked.emit()
        super().mouseReleaseEvent(event)


def _thumb(path, height):
    label = ThumbLabel()
    label.setObjectName("mediaThumb")
    pixmap = QPixmap(str(path))
    if not pixmap.isNull():
        label.setPixmap(
            pixmap.scaledToHeight(height, Qt.SmoothTransformation)
            if pixmap.height() > height
            else pixmap
        )
    label.setCursor(Qt.PointingHandCursor)
    label.setToolTip(str(path))
    label.clicked.connect(lambda p=path, w=label: ImageViewer(p, w.window()).exec())
    return label


class MediaStrip(QWidget):
    """Images and files that belong to one message (sent or generated)."""

    def __init__(self, height=140):
        super().__init__()
        self._height, self._keys = height, set()
        self._layout = QHBoxLayout(self)
        self._layout.setContentsMargins(0, 2, 0, 2)
        self._layout.setSpacing(8)
        self._layout.addStretch(1)
        self.hide()

    def add(self, path):
        path = Path(str(path))
        if path in self._keys or len(self._keys) >= MAX_CHIPS:
            return
        self._keys.add(path)
        if is_image(path):
            widget = _thumb(path, self._height)
        else:
            try:
                size = human_size(path.stat().st_size)
            except OSError:
                size = ""
            widget = QToolButton()
            widget.setObjectName("fileChip")
            widget.setText(f"📄  {path.name}" + (f"  ·  {size}" if size else ""))
            widget.setToolTip(f"Open {path}")
            widget.setCursor(Qt.PointingHandCursor)
            widget.clicked.connect(lambda checked=False, p=path: open_file(p))
        self._layout.insertWidget(self._layout.count() - 1, widget)
        self.show()


class AttachmentBar(QWidget):
    """Files and images chosen for the next message."""

    changed = Signal()

    def __init__(self):
        super().__init__()
        self.paths = []
        self._layout = QHBoxLayout(self)
        self._layout.setContentsMargins(0, 0, 0, 6)
        self._layout.setSpacing(8)
        self._layout.addStretch(1)
        self.hide()

    def add_paths(self, paths):
        for raw in paths:
            path = Path(str(raw))
            if len(self.paths) >= MAX_CHIPS or not path.is_file():
                continue
            if is_image(path):
                prepared = prepare_image(path)
                path = prepared or path
            self._add(path)

    def add_image(self, image):
        prepared = prepare_image(image)
        if prepared is not None and len(self.paths) < MAX_CHIPS:
            self._add(prepared)

    def _add(self, path):
        if path in self.paths:
            return
        self.paths.append(path)
        chip = QFrame()
        chip.setObjectName("attachChip")
        row = QHBoxLayout(chip)
        row.setContentsMargins(6, 4, 4, 4)
        row.setSpacing(6)
        if is_image(path):
            row.addWidget(_thumb(path, 36))
        label = QLabel(path.name if len(path.name) < 28 else path.name[:25] + "…")
        label.setToolTip(str(path))
        row.addWidget(label)
        remove = QToolButton()
        remove.setObjectName("chipRemove")
        remove.setText("✕")
        remove.setCursor(Qt.PointingHandCursor)
        remove.clicked.connect(lambda checked=False, c=chip, p=path: self._remove(c, p))
        row.addWidget(remove)
        self._layout.insertWidget(self._layout.count() - 1, chip)
        self.show()
        self.changed.emit()

    def _remove(self, chip, path):
        if path in self.paths:
            self.paths.remove(path)
        self._layout.removeWidget(chip)
        chip.deleteLater()
        self.setVisible(bool(self.paths))
        self.changed.emit()

    def take(self):
        paths = list(self.paths)
        self.clear()
        return paths

    def clear(self):
        while self._layout.count() > 1:
            item = self._layout.takeAt(0)
            if item.widget() is not None:
                item.widget().deleteLater()
        self.paths = []
        self.hide()
        self.changed.emit()


class ContextMeter(QLabel):
    """'38% · 12.4k / 32.8k' with a colour that warns before the budget runs out."""

    def __init__(self):
        super().__init__("Context —")
        self.setObjectName("contextMeter")
        self.setProperty("level", "ok")
        self.setToolTip("Tokens in the last request / context budget")

    def update_event(self, event):
        used = int(event.get("estimated_tokens", 0) or 0)
        budget = int(event.get("budget", 1) or 1)
        self.setText("Context " + meter_text(used, budget))
        level = meter_level(used, budget)
        if self.property("level") != level:
            self.setProperty("level", level)
            self.style().unpolish(self)
            self.style().polish(self)
        rows = [
            ("Messages", event.get("messages")),
            ("Tool results", event.get("tool_results")),
            ("Tool schemas", event.get("tool_schema_tokens")),
            ("Image tokens", event.get("image_tokens")),
        ]
        detail = "\n".join(
            f"{name}: {format_tokens(value) if name.endswith(('schemas', 'tokens')) else value}"
            for name, value in rows
            if value is not None
        )
        self.setToolTip(
            f"{used:,} of {budget:,} tokens in the last request"
            + (f"\n{detail}" if detail else "")
        )

    def reset(self):
        self.setText("Context —")
        self.setProperty("level", "ok")
        self.style().unpolish(self)
        self.style().polish(self)
        self.setToolTip("Tokens in the last request / context budget")


__all__ = [
    "AttachmentBar",
    "ContextMeter",
    "ImageViewer",
    "MAX_IMAGES",
    "MediaStrip",
    "prepare_image",
]
