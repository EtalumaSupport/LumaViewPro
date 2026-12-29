# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The window's progress popup, as Kivy's ``CustomPopup`` (``ui/progress_popup.py``).

Modal over the whole application while the work runs, so no second piece
of work can be pressed behind it: a title, the words, a bar and a button.
Work that can be stopped (a post-processing build) is given its stop, and
the button says Stop while the work runs: pressed, it asks the work to end
and is grayed, and the popup stays until the work's end takes it away.
Other work's button is a Close, which only takes the popup off the screen;
the work runs on to its end, and what it says after is never shown, so
that button is not called Cancel. Escape is always that Close, Stop never:
drawn inside the window, the popup has no title bar, as Kivy's has none,
so Escape is the way out while stopped work finishes its unit. A Close is
recorded as the popup's response, ``CANCEL``, the word Kivy's record
keeps, and a Stop as ``STOP``. It
is logged as a dialog opening and closing, as the window's questions
are. The record follows the popup's time
on the screen in Kivy's words: ``PROGRESS_POPUP`` names it as it opens,
``PROGRESS_POPUP_WORDS`` carries each change of its words while open,
staged ``<title> | done`` once they are the outcome, and both are cleared
as it leaves.
"""

from __future__ import annotations

from collections.abc import Callable

from PySide6.QtCore import QEvent, QObject, QRect, Qt, QTimer
from PySide6.QtGui import QKeySequence
from PySide6.QtWidgets import (
    QDialog,
    QLabel,
    QProgressBar,
    QVBoxLayout,
    QWidget,
)

from _lumascope.lvp_logger import logger
from _lumascope.modules import gui_logger
from qt import modality
from qt.style import POPUP_SHARE_OF_THE_WINDOW
from qt.widths import WordsButton


class _OnlyItsWorkClosesIt(QObject):
    """Refuses the ways the window system, and when told the cancel key, close the box it watches.

    A close event, and when ``escape_closes`` is False the cancel key
    (Escape, and Command+period on macOS), which a dialog answers with
    ``reject()``. The key reaches the box's filter as it passes up from
    the focused button.
    """

    def __init__(self, parent: QObject, *, escape_closes: bool) -> None:
        super().__init__(parent)
        self._escape_closes = escape_closes

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:
        if event.type() == QEvent.Type.Close:
            # Ignored, not only swallowed: the sender reads the event's
            # acceptance to decide whether the box left the screen.
            event.ignore()
            return True
        return (
            not self._escape_closes
            and event.type() == QEvent.Type.KeyPress
            and event.matches(QKeySequence.StandardKey.Cancel)
        )


def hold_the_window(dialog: QDialog, *, escape_closes: bool, stays_on_top: bool = False) -> None:
    """Make ``dialog`` hold the whole application until its own work takes it away, as Kivy's blocking popups do.

    Holding the window (``modality.hold``), drawn inside it with no title
    bar, STOP alone live behind it, and deaf to a close event, so only the
    dialog's own buttons, its work's end (``done``, ``accept``, ``hide``)
    and, when ``escape_closes``, Escape (the dialog's ``reject()``) take it
    off the screen. Each caller says what Escape does: a box with a button
    that takes it away answers Escape as that button, one that only its
    work ends refuses it. ``stays_on_top`` is ``modality.hold``'s. Called
    before the dialog is shown.
    """
    modality.hold(dialog, stays_on_top=stays_on_top)
    dialog.installEventFilter(_OnlyItsWorkClosesIt(dialog, escape_closes=escape_closes))


def _main_window(widget: QWidget) -> QWidget:
    # The popup is sized by the main window, as Kivy's by its one window,
    # also when it opens over a dialog such as Object Analysis's.
    window = widget.window()
    while window.parentWidget() is not None:
        window = window.parentWidget().window()
    return window


class ProgressDialog(QDialog):
    """One piece of work's progress, then its outcome; every write is on the UI thread."""

    def __init__(
        self,
        parent: QWidget,
        title: str,
        words: str,
        *,
        stop: Callable[[], None] | None = None,
    ) -> None:
        """Open the popup over ``parent``'s window.

        Args:
            parent: The widget it opens over.
            title: The work's name, its title.
            words: Its words until the work says its own.
            stop: Ends the work, for work that can be stopped: the button
                says Stop and calls it; None, the button is a Close.
        """
        super().__init__(parent)
        self._title = title
        self._showing_outcome = False
        self.setWindowTitle(title)
        hold_the_window(self, escape_closes=True)
        # Whether it is on the screen. A plain attribute, read safely after
        # Qt has deleted the popup, since the work may write to it later.
        self._open = True
        self._words = QLabel(words)
        # A build's words are shown as written, never read as markup.
        self._words.setTextFormat(Qt.TextFormat.PlainText)
        self._words.setWordWrap(True)
        self._words.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._bar = QProgressBar()
        self._bar.setRange(0, 100)
        self._bar.setValue(0)
        self._stop = stop
        self._button = WordsButton('Close') if stop is None else WordsButton('Stop', 'Close')
        self._button.clicked.connect(lambda checked=False: self._pressed())
        layout = QVBoxLayout(self)
        layout.addWidget(self._words)
        layout.addWidget(self._bar)
        layout.addWidget(self._button, 0, Qt.AlignmentFlag.AlignHCenter)
        self._share = round(_main_window(parent).width() * POPUP_SHARE_OF_THE_WINDOW)
        self._fit()
        self.finished.connect(self._left)
        logger.info(f'[Popup    ] progress popup opened for {title}')
        gui_logger.display('PROGRESS_POPUP', title)
        self._record_words()
        self.show()

    def progress(self, percent: float) -> None:
        """Move the bar to ``percent``."""
        if self._open:
            self._bar.setValue(int(percent))

    def say(self, text: str) -> None:
        """Show the work's newest words."""
        if self._open and text != self._words.text():
            self._words.setText(text)
            self._fit()
            self._record_words()

    def show_outcome(self, message: str) -> None:
        """Show the work's own words for what it made, recorded as its outcome."""
        if not self._open:
            return
        self._showing_outcome = True
        # The work has ended: nothing is left to stop.
        self._stop = None
        self._button.setText('Close')
        self._button.setEnabled(True)
        self._bar.setValue(100)
        self._words.setText(message)
        self._fit()
        self._record_words()

    def dismiss(self) -> None:
        """Take the popup off the screen, unless it has gone already."""
        if self._open:
            self.accept()

    def dismiss_after(self, seconds: float) -> None:
        """Take the popup off the screen ``seconds`` from now, unless it has gone already."""
        # A popup the person cancelled may be deleted already, and a timer
        # cannot be given a deleted popup.
        if self._open:
            timer = QTimer(self)
            timer.setSingleShot(True)
            # Qt's default timer may fire a twentieth of the time early.
            timer.setTimerType(Qt.TimerType.PreciseTimer)
            timer.timeout.connect(self.dismiss)
            timer.start(round(seconds * 1000))

    def _pressed(self) -> None:
        if self._stop is None:
            self.reject()
            return
        logger.info('[Popup    ] progress popup stopped by user')
        gui_logger.popup_response(self._title, 'STOP')
        self._button.setEnabled(False)
        self._stop()

    def reject(self) -> None:
        """Close: the popup goes, the work runs on; a Close button and Escape both come here."""
        logger.info('[Popup    ] progress popup closed by user')
        gui_logger.popup_response(self._title, 'CANCEL')
        self.done(QDialog.DialogCode.Rejected)

    def _fit(self) -> None:
        """Size the popup to its words, about its center once it is on the screen.

        As wide as its share of the main window, as Kivy's, or as its longest
        word when that cannot wrap within it (a Windows path), and as tall as
        its layout at that width: Kivy's fixed share of the height is not
        copied, since its bar and button then stood far taller than Qt draws
        them, around one line. ``adjustSize`` is not used: it reads a wrapped
        label's height at the dialog's preferred width, far narrower, and
        gives prose blank lines.
        """
        layout = self.layout()
        layout.activate()
        width = max(self._share, layout.totalMinimumSize().width())
        height = self.heightForWidth(width)
        shown = self.geometry() if self.isVisible() else None
        if shown is None:
            self.resize(width, height)
            return
        fitted = QRect(0, 0, width, height)
        fitted.moveCenter(shown.center())
        self.setGeometry(fitted)

    def _record_words(self) -> None:
        text = self._words.text()
        if not text:
            return
        stage = f'{self._title} | done' if self._showing_outcome else self._title
        gui_logger.display('PROGRESS_POPUP_WORDS', f'{self._title} | {text}', stage=stage)

    def _left(self, _result: int) -> None:
        self._open = False
        logger.info(f'[Popup    ] progress popup dismissed for {self._title}')
        gui_logger.dialog_closed(self._title)
        gui_logger.display('PROGRESS_POPUP', None)
        gui_logger.display('PROGRESS_POPUP_WORDS', None)
        self.deleteLater()
