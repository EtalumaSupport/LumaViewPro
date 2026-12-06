# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The Settings panel's support buttons: Generate Support Report and Zip Logs Only.

As Kivy's buttons at the foot of its Microscope Settings panel. A support
report or logs zip runs on the session's diagnostics lane, so a Stop never
waits behind it, under the window's progress popup, as Kivy's; its own
failure is reported as the person's request, and the popup closes whatever
happened.
"""

from __future__ import annotations

import typing
from collections.abc import Callable

from PySide6.QtCore import QObject, Qt
from PySide6.QtWidgets import QMessageBox, QWidget

from _lumascope.modules import gui_logger, gui_request, path_utils
from _lumascope.modules.ui_queue import schedule_ui_latest
from qt import questions
from qt.progress_dialog import ProgressDialog

if typing.TYPE_CHECKING:
    from _lumascope.modules.scope_session import ScopeSession

_SUPPORT_REPORT_TITLE = 'Tech Support Report'


class SupportActions(QObject):
    """The two zips behind the panel's buttons, and the boxes they show over ``owner``'s window."""

    def __init__(self, session: ScopeSession, owner: QWidget) -> None:
        super().__init__(owner)
        self._session = session
        self._owner = owner
        # Every box on screen, so none is collected while shown.
        self._open: set[QWidget] = set()

    def close_boxes(self) -> None:
        """Close every box still on screen; as the panel closes."""
        for widget in list(self._open):
            widget.close()

    def generate_support_report(self) -> None:
        """Ask before a support report: it homes and moves the stage on a scope with axes."""
        gui_logger.button('GENERATE_SUPPORT_REPORT')
        moves = (
            'The stage will be homed and moved during testing.\n'
            'Please remove any samples from the stage.\n\n'
            if self._session.scope.capabilities.axes
            else ''
        )
        body = (
            'This will create a diagnostic report to send to Etaluma Tech Support.\n\n'
            f'{moves}This may take a few minutes.'
        )
        questions.ask(
            self._owner.window(),
            _SUPPORT_REPORT_TITLE,
            body,
            'Generate',
            'Cancel',
            on_confirm=self._start_support_report,
        )

    def _start_support_report(self) -> None:
        session = self._session
        self._make_zip(
            'Generating Support Report...',
            'GENERATE_SUPPORT_REPORT',
            lambda progress: session.make_support_report(
                output_dir=path_utils.desktop_folder(), on_progress=progress
            ),
            budget_of=session.make_support_report,
        )

    def zip_logs_only(self) -> None:
        """Zip the logs, data and recent protocols to the desktop; no hardware is touched."""
        gui_logger.button('ZIP_LOGS')
        session = self._session
        self._make_zip(
            'Zipping Logs...',
            'ZIP_LOGS',
            lambda progress: session.make_logs_zip(
                output_dir=path_utils.desktop_folder(), on_progress=progress
            ),
        )

    def _make_zip(
        self, title: str, label: str, make: Callable, budget_of: Callable | None = None
    ) -> None:
        """Run one of the session's zips under the progress popup, as Kivy's, then show where it went.

        Cancel only takes the popup off the screen; the zip runs on to its
        end and its box still shows where it went.
        """
        popup = ProgressDialog(self._owner, title, '')
        produced: dict[str, object] = {}

        def progress(percent: float, message: str) -> None:
            def shown(dt: float) -> None:
                popup.progress(percent)
                popup.say(message)

            schedule_ui_latest((popup, 'progress'), shown)

        def made() -> None:
            produced['saved'] = make(progress)

        def finished() -> None:
            popup.dismiss()
            saved = produced.get('saved')
            if saved is not None:
                self._box(saved.title, saved.message)

        gui_request.submit_reported(
            made,
            finished,
            label,
            lane=self._session.executor_bundle.diagnostics_executor,
            budget_of=budget_of,
        )

    def _box(self, title: str, body: str) -> None:
        box = QMessageBox(self._owner.window())
        box.setWindowTitle(title)
        box.setText(body)
        box.setIcon(QMessageBox.Icon.Information)
        box.setStandardButtons(QMessageBox.StandardButton.Ok)
        self._show(box, title, body)

    def _show(self, widget: QWidget, title: str, body: str) -> None:
        """Show a box without blocking the loop, recorded as it opens and closes."""
        widget.setWindowModality(Qt.WindowModality.NonModal)
        gui_logger.dialog(title, body)
        self._open.add(widget)

        def closed(*_args) -> None:
            if widget in self._open:
                self._open.discard(widget)
                gui_logger.dialog_closed(title)

        widget.finished.connect(closed)
        widget.show()
