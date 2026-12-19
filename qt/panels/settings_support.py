# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The Settings panel's support buttons, Generate Support Report and Zip Logs Only, and the About box.

As Kivy's buttons at the foot of its Microscope Settings panel. The About
box is the macOS application menu's (``MicroscopeSettingsPanel``): what
support asks first, the version, how it was launched and the platform. A support
report or logs zip runs on the session's diagnostics lane, so a Stop never
waits behind it, under the window's progress popup, as Kivy's; its own
failure is reported as the person's request, and the popup closes whatever
happened.
"""

from __future__ import annotations

import platform
from collections.abc import Callable

import PySide6
from PySide6.QtCore import QObject, Qt, qVersion
from PySide6.QtWidgets import QMessageBox, QWidget

from _lumascope.modules import gui_logger, gui_request, path_utils
from _lumascope.modules.scope_session import ScopeSession
from qt import modality, questions
from qt.progress_dialog import ProgressDialog


_SUPPORT_REPORT_TITLE = 'Tech Support Report'
_ABOUT_TITLE = 'About LumaViewPro'


class SupportActions(QObject):
    """The two zips behind the panel's buttons and the About box, and the boxes they show over ``owner``'s window."""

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
        """Ask before a support report, telling a person to clear the stage only when the report will move it."""
        gui_logger.button('GENERATE_SUPPORT_REPORT')
        moves = (
            'The stage will be homed and moved during testing.\n'
            'Please remove any samples from the stage.\n\n'
            if self._session.support_report_moves_the_stage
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
            def shown() -> None:
                popup.progress(percent)
                popup.say(message)

            ScopeSession.post_state_to_ui((popup, 'progress'), shown)

        def made() -> None:
            produced['saved'] = make(progress)

        def finished() -> None:
            popup.dismiss()
            saved = produced.get('saved')
            if saved is not None:
                # The answer to the person's press: it holds the window, as a notice does.
                self._box(saved.title, saved.message, holds=True)

        gui_request.submit_reported(
            made,
            finished,
            label,
            lane=self._session.executor_bundle.diagnostics_executor,
            budget_of=budget_of,
        )

    def about(self) -> None:
        """Show the version, how it was launched and the platform it runs on."""
        gui_logger.button('ABOUT')
        session = self._session
        body = (
            f'LumaViewPro {session.app_version or "(no version)"}\n'
            f'Launched from: {session.app_runtime}\n\n'
            f'Qt window: PySide6 {PySide6.__version__}, Qt {qVersion()}\n'
            f'Python {platform.python_version()} on {platform.platform()}'
        )
        # A desktop app's About is a window of its own, holding nothing.
        self._box(_ABOUT_TITLE, body, holds=False)

    def _box(self, title: str, body: str, *, holds: bool) -> None:
        box = questions.headed(QMessageBox(self._owner.window()), title, body)
        box.setStandardButtons(QMessageBox.StandardButton.Ok)
        # Neither blocks the loop. Held, it is a child of the window, and a
        # modality set on a child makes it a window again: the hold sets it.
        if holds:
            modality.hold(box, stays_on_top=True)
        else:
            box.setWindowModality(Qt.WindowModality.NonModal)
        self._show(box, title)

    def _show(self, widget: QWidget, title: str) -> None:
        """Show a box, its close recorded here, its opening as every dialog's (``qt.dialog_records``)."""
        self._open.add(widget)

        def closed(*_args) -> None:
            if widget in self._open:
                self._open.discard(widget)
                gui_logger.dialog_closed(title)

        widget.finished.connect(closed)
        widget.show()
