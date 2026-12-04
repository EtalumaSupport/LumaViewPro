# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The window's own actions: the Settings and Help menus, the support report and logs zip, About, and the control banner.

The Kivy window puts the support report, the logs zip and Advanced
Settings at the foot of its Microscope Settings panel, its version in the
window title, and a banner over the live image while a client holds the
control session. Here the same actions are also in the window's menu bar,
and the banner is a tool bar over the window, shown only while a control
session is held. The settings panel owns these (``WindowActions``) and
mounts them on its main window once it is docked.

A support report or logs zip runs on the session's diagnostics lane, so a
Stop never waits behind it, under a progress dialog; its own failure is
reported by the executor, and the dialog closes whatever happened.
"""

from __future__ import annotations

import platform
import typing
from collections.abc import Callable

import PySide6
from PySide6.QtCore import QObject, Qt, qVersion
from PySide6.QtGui import QAction
from PySide6.QtWidgets import (
    QLabel,
    QMainWindow,
    QMenu,
    QMessageBox,
    QProgressDialog,
    QPushButton,
    QToolBar,
    QWidget,
)

from _lumascope.modules import gui_logger, gui_request, path_utils
from _lumascope.modules.ui_queue import schedule_ui_latest

if typing.TYPE_CHECKING:
    from _lumascope.modules.scope_session import ScopeSession

_SUPPORT_REPORT_TITLE = 'Tech Support Report'


class WindowActions(QObject):
    """The menus, the banner and the actions behind them, mounted on the owner's main window."""

    def __init__(
        self, session: ScopeSession, owner: QWidget, open_advanced: Callable[[], None]
    ) -> None:
        super().__init__(owner)
        self._session = session
        self._owner = owner
        self._open_advanced = open_advanced
        self._window: QMainWindow | None = None
        self._menus: list[QMenu] = []
        self._banner: QToolBar | None = None
        self._banner_text = QLabel()
        self.take_back_button: QPushButton | None = None
        self._advanced_action: QAction | None = None
        # Every box and progress dialog on screen, so none is collected while shown.
        self._open: set[QWidget] = set()

    # ---- mounting ----

    def mount(self) -> None:
        """Add the menus and the banner to the owner's main window; once, on the UI thread."""
        window = self._owner.window()
        if not isinstance(window, QMainWindow) or self._window is not None:
            return
        self._window = window
        bar = window.menuBar()

        settings_menu = bar.addMenu('&Settings')
        self._advanced_action = settings_menu.addAction('Advanced Settings...')
        self._advanced_action.triggered.connect(self._open_advanced)

        help_menu = bar.addMenu('&Help')
        about = help_menu.addAction('About LumaViewPro')
        about.setMenuRole(QAction.MenuRole.AboutRole)
        about.triggered.connect(self.about)
        help_menu.addSeparator()
        help_menu.addAction('Generate Support Report...').triggered.connect(
            self.generate_support_report
        )
        help_menu.addAction('Zip Logs Only').triggered.connect(self.zip_logs_only)
        self._menus = [settings_menu, help_menu]

        banner = QToolBar('Control session', window)
        banner.setObjectName('control_session_banner')
        banner.setMovable(False)
        banner.setStyleSheet(
            'QToolBar { background: #2a2a2a; } QLabel { color: white; padding: 4px 12px; }'
        )
        banner.addWidget(self._banner_text)
        self.take_back_button = QPushButton('Take back control')
        self.take_back_button.clicked.connect(self._take_back_control)
        banner.addWidget(self.take_back_button)
        window.addToolBar(Qt.ToolBarArea.TopToolBarArea, banner)
        self._banner = banner
        self._session.add_status_listener(self._status_edge)

    def unmount(self) -> None:
        """Take the menus and the banner off the window, and stop hearing the session."""
        if self._window is None:
            return
        self._session.remove_status_listener(self._status_edge)
        bar = self._window.menuBar()
        for menu in self._menus:
            bar.removeAction(menu.menuAction())
        self._menus.clear()
        if self._banner is not None:
            self._window.removeToolBar(self._banner)
            self._banner = None
        for widget in list(self._open):
            widget.close()
        self._window = None

    def _status_edge(self) -> None:
        schedule_ui_latest((self, 'status'), lambda dt: self.redraw())

    def redraw(self) -> None:
        """Show the banner while a control session is held, and grey what the lock greys."""
        if self._window is None:
            return
        control = self._session.control
        assert self._banner is not None and self._advanced_action is not None
        self._banner.setVisible(control is not None)
        self._banner_text.setText(
            f'Under remote control: {control.name}' if control is not None else ''
        )
        self._advanced_action.setEnabled(not self._session.controls_lock.controls_locked)

    # ---- the actions ----

    def _take_back_control(self) -> None:
        gui_logger.button('TAKE_BACK_CONTROL')
        session = self._session
        gui_request.submit_reported(
            session.take_back_control,
            self.redraw,
            'TAKE_BACK_CONTROL',
            lane=session.executor_bundle.worker_pool,
        )

    def about(self) -> None:
        """Show the version, how it was launched, the scope it drives and the toolkit."""
        gui_logger.button('ABOUT')
        session = self._session
        body = (
            f'LumaViewPro {session.app_version or "(no version)"}\n'
            f'Launched from: {session.app_runtime}\n'
            f'Microscope: {session.scope.channel_identity.model}\n\n'
            f'Qt window (experimental): PySide6 {PySide6.__version__}, Qt {qVersion()}\n'
            f'Python {platform.python_version()} on {platform.platform()}'
        )
        self._box('About LumaViewPro', body)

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
        box = QMessageBox(self._parent())
        box.setWindowTitle(_SUPPORT_REPORT_TITLE)
        box.setText(body)
        box.setIcon(QMessageBox.Icon.Question)
        generate = box.addButton('Generate', QMessageBox.ButtonRole.AcceptRole)
        box.addButton('Cancel', QMessageBox.ButtonRole.RejectRole)

        def answered(button) -> None:
            confirmed = button is generate
            gui_logger.popup_response(_SUPPORT_REPORT_TITLE, 'Generate' if confirmed else 'Cancel')
            if confirmed:
                self._start_support_report()

        box.buttonClicked.connect(answered)
        self._show(box, _SUPPORT_REPORT_TITLE, body)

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
        """Run one of the session's zips under a progress dialog, then show where it went."""
        dialog = QProgressDialog(title, '', 0, 100, self._parent())
        dialog.setWindowTitle(title)
        # A zip has no stop: once started it runs to its end.
        dialog.setCancelButton(None)
        dialog.setMinimumDuration(0)
        dialog.setAutoClose(False)
        dialog.setAutoReset(False)
        self._show(dialog, title, title)
        produced: dict[str, object] = {}

        def progress(percent: float, message: str) -> None:
            def shown(dt: float) -> None:
                dialog.setValue(int(percent))
                dialog.setLabelText(message)

            schedule_ui_latest((dialog, 'progress'), shown)

        def made() -> None:
            produced['saved'] = make(progress)

        def finished() -> None:
            dialog.close()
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

    # ---- boxes ----

    def _parent(self) -> QWidget:
        return self._window if self._window is not None else self._owner

    def _box(self, title: str, body: str) -> None:
        box = QMessageBox(self._parent())
        box.setWindowTitle(title)
        box.setText(body)
        box.setIcon(QMessageBox.Icon.Information)
        box.setStandardButtons(QMessageBox.StandardButton.Ok)
        self._show(box, title, body)

    def _show(self, widget: QWidget, title: str, body: str) -> None:
        """Show a box or progress dialog without blocking the loop, recorded as it opens and closes."""
        widget.setWindowModality(Qt.WindowModality.NonModal)
        gui_logger.dialog(title, body)
        self._open.add(widget)

        def closed(*_args) -> None:
            if widget in self._open:
                self._open.discard(widget)
                gui_logger.dialog_closed(title)

        widget.finished.connect(closed)
        widget.show()
