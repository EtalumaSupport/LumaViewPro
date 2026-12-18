# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The outcome listener: every notification the API says is shown, as a box or a notice line, on the UI thread.

Given to ``ScopeSession.create`` as ``outcome_listener``, so it hears
bring-up too. It decides nothing: whether a notification is shown is the
center's ``shown``; its heading and words are the outcome's own
(``Notification.heading``, ``detail``), and it draws no icon, as Kivy's
draws none. A notification carrying a remedy is an offer, whose confirm
asks the Session to apply it (``ScopeSession.apply_remedy``); a
notification with an ``operation_key`` replaces the box still open for the
same operation, the newer by the notifications' own timestamps, and an
older one arriving late opens nothing, even once the newer box is closed.

Whether a box holds the window is the API's ``Notification.interrupts``.
One that interrupts holds it until read, STOP alone live behind it
(``qt.modality``), and stays above any box opened after it; an offer is a
question, asked through ``qt.questions`` as every question is. One that
does not interrupt is no box: it is a line in the window's notice strip
(``qt.notice_strip``), holding nothing, so a person keeps using the window
while it is up. No box or line closes on a press outside it.
"""

from __future__ import annotations

from collections.abc import Callable

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QMessageBox, QWidget

from _lumascope.modules import gui_logger, gui_request
from _lumascope.modules.notification_center import Notification
from _lumascope.modules.scope_session import ScopeSession
from qt import modality, questions
from qt.notice_strip import NoticeStrip


class OutcomePresenter:
    """Shows each shown notification over ``window``; ``listener`` is what the session hears through.

    ``window`` is the one its boxes are drawn in (``qt.modality.box_layer``)
    and holds its notice strip.
    ``with_the_session`` is the host's: it hands a call the session on the
    UI thread, once bring-up has brought it up, so a box opened during
    bring-up, whose remedy is confirmed before the session exists, applies
    it once the session is up, the template fallback's when it replaced the
    first.

    Raises:
        LookupError: ``window`` holds no notice strip.
    """

    def __init__(
        self,
        window: QWidget,
        with_the_session: Callable[[Callable[[ScopeSession], None]], None],
    ) -> None:
        self._window = window
        strip = window.findChild(NoticeStrip)
        if strip is None:
            raise LookupError(f'{type(window).__name__} has no notice strip')
        self._strip = strip
        self._with_the_session = with_the_session
        # Both touched only on the UI thread. When each named operation's
        # newest shown outcome was posted (its monotonic_s), kept after its
        # box is closed, so an older outcome arriving late does not reopen
        # what a person closed:
        self._newest_s: dict[str, float] = {}
        # and the box or line still open for it.
        self._open_by_operation: dict[str, QWidget] = {}
        # Every open box and line, so none is collected while it is on screen.
        self._open: set[QWidget] = set()

    def listener(self, n: Notification) -> None:
        """The outcome listener, on whichever thread posted ``n``."""
        if not n.shown:
            return
        ScopeSession.post_to_ui(lambda: self._show_superseding(n))

    @property
    def open_boxes(self) -> tuple[QWidget, ...]:
        """The boxes and notice lines on screen now, oldest first is not promised; for a test or a walk."""
        return tuple(self._open)

    def _show_superseding(self, n: Notification) -> None:
        key = n.operation_key
        if not key:
            self._open_box(n)
            return
        if self._newest_s.get(key, n.monotonic_s) > n.monotonic_s:
            return
        self._newest_s[key] = n.monotonic_s
        open_box = self._open_by_operation.get(key)
        if open_box is not None:
            # The close runs _closed, which drops the old box's entry.
            open_box.close()
        self._open_by_operation[key] = self._open_box(n)

    def _open_box(self, n: Notification) -> QWidget:
        heading = n.heading
        remedy = n.remedy
        if remedy is not None:
            # An offer is a question, asked as every question is: it holds the window.
            box = questions.ask(
                self._window,
                heading,
                n.detail,
                remedy.confirm_text,
                remedy.cancel_text,
                on_confirm=lambda: self._apply_remedy(remedy),
            )
        elif n.interrupts:
            box = questions.headed(QMessageBox(self._window), heading, n.detail)
            # Gone once closed, as a question's box is, so the hold forgets it.
            box.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
            modality.hold(box, stays_on_top=True)
            box.setStandardButtons(QMessageBox.StandardButton.Ok)
            # The person's OK (or Escape, which presses it) from the button
            # itself: a replacement closes the box without it, so the
            # record tells a person's dismissal from a newer outcome's.
            box.buttonClicked.connect(lambda _button: gui_logger.popup_response(heading, 'OK'))
            box.show()
        else:
            box = self._strip.add(heading, n.detail)
        box.finished.connect(lambda _result: self._closed(box, n))
        self._open.add(box)
        return box

    def _apply_remedy(self, remedy) -> None:
        def _apply(session: ScopeSession) -> None:
            gui_request.submit_reported(
                lambda: session.apply_remedy(remedy.name),
                None,
                'APPLY_REMEDY',
                lane=session.executor_bundle.worker_pool,
            )

        self._with_the_session(_apply)

    def _closed(self, box: QWidget, n: Notification) -> None:
        self._open.discard(box)
        key = n.operation_key
        if key and self._open_by_operation.get(key) is box:
            del self._open_by_operation[key]
        if n.remedy is None:
            # An offer's close is recorded by the question routine.
            gui_logger.dialog_closed(n.heading)
