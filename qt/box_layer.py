# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The layer the window's held boxes are drawn in: over the image and both side panels, the window dimmed behind them, as Kivy's popups.

A box that holds the window (``qt.modality.hold``) is a child of this
layer, not a window of its own, so its order against the window and the
other boxes is Qt's sibling order alone: the window system cannot put the
main window over it, and a box cannot go behind its window. The layer is
shown from the first box it holds coming on the screen until the last
leaves it. A text box of the window that a person was in keeps its
highlight and its entry meanwhile, and commits nothing.

A dialog drawn in the layer has no title bar, so its title is drawn at its
top, as Kivy's popup draws its own; a message box's heading is its text
(``qt.questions.headed``).

Its shape leaves out each control kept live behind a box (STOP), so that
control is drawn undimmed and its press reaches it. A box is centered in
the layer, again whenever the box or the layer changes size: a box grows
as its words change.
"""

from __future__ import annotations

from collections.abc import Iterable

from PySide6.QtCore import QEvent, QObject, QPoint, QRect, QRectF, Qt, Signal
from PySide6.QtGui import (
    QColor,
    QFont,
    QFontMetrics,
    QPainter,
    QPaintEvent,
    QRegion,
    QResizeEvent,
)
from PySide6.QtWidgets import QMessageBox, QStyle, QWidget

from qt.style import MESSAGE_GROUND, MESSAGE_OUTLINE, MESSAGE_RADIUS_PX

# Kivy's popup dims the window behind it with its ``overlay_color`` default.
_DIM = QColor(0, 0, 0, round(0.7 * 255))
# Kivy's popup title: ``title_size`` 14sp over a 2dp ``separator_color`` line.
_TITLE_PX = 14
_SEPARATOR_PX = 2
_SEPARATOR = QColor(47, 167, 212)
_TITLE_GAP_PX = 6


class _Heading(QWidget):
    """A dialog's title drawn across its top over Kivy's separator line, in room the dialog's contents leave.

    Painted, not a label, so a dialog's record reads its words, not its
    title twice (``qt.dialog_records``), and not in the dialog's layout, so
    the room is the dialog's from the moment it is held, before it sizes
    itself: a widget inside a window does not grow to its layout as a
    window does.
    """

    def __init__(self, dialog: QWidget) -> None:
        super().__init__(dialog)
        self._dialog = dialog
        font = QFont(dialog.font())
        font.setPixelSize(_TITLE_PX)
        self.setFont(font)
        # In line with the contents under it: the dialog's own padding.
        self._inset = dialog.style().pixelMetric(
            QStyle.PixelMetric.PM_LayoutLeftMargin, None, dialog
        )
        margins = dialog.contentsMargins()
        margins.setTop(margins.top() + self.height_needed())
        dialog.setContentsMargins(margins)
        self._place()
        dialog.installEventFilter(self)

    def height_needed(self) -> int:
        return QFontMetrics(self.font()).height() + 2 * _TITLE_GAP_PX + _SEPARATOR_PX

    def _place(self) -> None:
        self.setGeometry(0, 0, self._dialog.width(), self.height_needed())

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:
        if event.type() == QEvent.Type.Resize:
            self._place()
        elif event.type() == QEvent.Type.WindowTitleChange:
            self.update()
        return False

    def paintEvent(self, event: QPaintEvent) -> None:
        painter = QPainter(self)
        text_height = QFontMetrics(self.font()).height()
        painter.drawText(
            QRect(self._inset, _TITLE_GAP_PX, self.width() - 2 * self._inset, text_height),
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
            self._dialog.windowTitle(),
        )
        painter.fillRect(
            QRect(
                self._inset,
                self.height() - _SEPARATOR_PX,
                self.width() - 2 * self._inset,
                _SEPARATOR_PX,
            ),
            _SEPARATOR,
        )
        painter.end()


def _head(box: QWidget) -> None:
    """Draw ``box``'s title at its top, unless it is a message box, headed by its text, or untitled when held."""
    if isinstance(box, QMessageBox) or not box.windowTitle():
        return
    _Heading(box)


class BoxLayer(QWidget):
    """A window's layer of held boxes; ``qt.modality`` gives it each box and reads their order from it.

    ``holding_changed`` is emitted as the layer starts and stops holding the
    window (``holds``): a control the window's input never reaches (the
    macOS application menu) is grayed by it.
    """

    holding_changed = Signal()

    def __init__(self, parent: QWidget) -> None:
        super().__init__(parent)
        # Whose keyboard focus the first box took, given back as the last leaves.
        self.focus_before: QWidget | None = None
        self.setGeometry(parent.rect())
        parent.installEventFilter(self)
        self.hide()

    def holds(self) -> bool:
        """Whether a box holds the window: the layer is shown from the first box it holds to the last.

        Its own hidden state, not its visibility, so a minimised window is still held.
        """
        return not self.isHidden()

    def setVisible(self, visible: bool) -> None:
        # Where its hidden state changes, shown or hidden, whether or not
        # the window is on the screen to send a show or hide event.
        held = self.holds()
        super().setVisible(visible)
        if self.holds() != held:
            self.holding_changed.emit()

    def boxes(self) -> list[QWidget]:
        """The boxes it holds, bottom first, as Qt stacks and draws them."""
        return [child for child in self.children() if isinstance(child, QWidget)]

    def take(self, box: QWidget) -> None:
        """Make ``box`` a child of the layer, off the screen until it is shown."""
        box.setParent(self, Qt.WindowType.Widget)
        # Hidden explicitly: a child never shown or hidden is shown with its
        # parent, so the layer's showing would show every box it holds.
        box.hide()
        # Placed by the layer: a dialog not yet moved places itself as it
        # shows, by its parent's place on the screen, which a child is not.
        box.setAttribute(Qt.WidgetAttribute.WA_Moved)
        # Headed now, before the box sizes itself to what it holds.
        _head(box)
        # Its ground is rounded, drawn as it paints (``_ground``), so it fills no rectangle of its own.
        box.setAutoFillBackground(False)
        box.installEventFilter(self)

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:
        if watched is self.parentWidget():
            if event.type() == QEvent.Type.Resize:
                self.setGeometry(self.parentWidget().rect())
            return False
        if event.type() == QEvent.Type.ShowToParent and not self.isVisible():
            # The window's own focus, whether or not the window is active,
            # taken before a box shows and takes it. The keyboard waits on the
            # window meanwhile, moved there as for a popup: Qt gives a box's
            # button the keyboard inside the show below, for a reason a text
            # box takes for being left, its highlight dropped and its entry
            # committed.
            self.focus_before = self.window().focusWidget()
            self.window().setFocus(Qt.FocusReason.PopupFocusReason)
            # A child of a hidden widget is not shown until the widget is.
            self.show()
        elif event.type() in (QEvent.Type.Show, QEvent.Type.Resize) and isinstance(
            watched, QWidget
        ):
            self._center(watched)
        elif event.type() == QEvent.Type.Paint and isinstance(watched, QWidget):
            # Its ground is drawn with it, before it paints its words and
            # buttons over it, so it covers every box beneath it.
            _ground(watched)
        return False

    def resizeEvent(self, event: QResizeEvent) -> None:
        super().resizeEvent(event)
        for box in self.boxes():
            self._center(box)

    def _center(self, box: QWidget) -> None:
        placed = QRect(QPoint(0, 0), box.size())
        placed.moveCenter(self.rect().center())
        if placed.topLeft() != box.pos():
            box.move(placed.topLeft())

    def reshape(self, live: Iterable[QWidget]) -> None:
        """Leave each of ``live`` on the screen out of the layer's shape, so it is drawn undimmed and pressed through."""
        shape = QRegion(self.rect())
        for control in live:
            if control.isVisible() and control.window() is self.window():
                corner = self.mapFromGlobal(control.mapToGlobal(QPoint(0, 0)))
                shape -= QRegion(QRect(corner, control.size()))
        self.setMask(shape)

    def paintEvent(self, event: QPaintEvent) -> None:
        painter = QPainter(self)
        painter.fillRect(self.rect(), _DIM)
        painter.end()


def _ground(box: QWidget) -> None:
    """Draw ``box``'s ground and outline, rounded as a strip line's, across the whole box."""
    painter = QPainter(box)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.setPen(MESSAGE_OUTLINE)
    painter.setBrush(MESSAGE_GROUND)
    painter.drawRoundedRect(
        QRectF(box.rect()).adjusted(0.5, 0.5, -0.5, -0.5),
        MESSAGE_RADIUS_PX,
        MESSAGE_RADIUS_PX,
    )
    painter.end()
