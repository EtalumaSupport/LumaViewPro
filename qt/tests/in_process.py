# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""What an in-process Qt check shares: its started session, panels over it with no window's live view, and the loop run.

Imports nothing from the API at import, so a check module may import it
before it enters its installation (``qt.testing.enter``). Each module that
enters an installation at import runs in a pytest process of its own,
started by ``test_in_process_checks``.
"""

from __future__ import annotations

import contextlib
import time
from collections.abc import Callable, Iterator

from PySide6.QtCore import QObject, Signal


class LiveViewStandIn(QObject):
    """A stand-in by design: the subject of each check is a panel's request or lock, not the image."""

    def show_held(self, *args, **kwargs) -> None:
        pass

    def fit(self) -> None:
        pass

    crosshairsChanged = Signal(bool)
    crosshairs_shown = False
    bullseye_shown = False

    def set_crosshairs(self, shown: bool) -> None:
        if shown == self.crosshairs_shown:
            return
        self.crosshairs_shown = shown
        self.crosshairsChanged.emit(shown)

    frozen = False

    def set_frozen(self, frozen: bool) -> None:
        self.frozen = frozen


# Every window ``box_window`` made, kept so none is collected while its boxes are up.
_BOX_WINDOWS: list = []


def box_window(window=None):
    """``window``, or a new plain one, made able to hold boxes as the main window is (``qt.modality.box_layer``) and shown."""
    from PySide6.QtWidgets import QWidget

    from qt import modality

    if window is None:
        window = QWidget()
        window.resize(1200, 800)
        _BOX_WINDOWS.append(window)
    modality.box_layer(window)
    window.show()
    return window


@contextlib.contextmanager
def the_windows_style(app) -> Iterator[None]:
    """The application drawn in the window's own style, sheet and font, as the launch sets them; put back after."""
    from qt.style import APPLICATION_SHEET, WINDOW_FONT_PX, KivyLayoutStyle, kivy_font

    style_before, sheet_before, font_before = app.style().name(), app.styleSheet(), app.font()
    app.setStyle(KivyLayoutStyle())
    app.setStyleSheet(APPLICATION_SHEET)
    app.setFont(kivy_font(WINDOW_FONT_PX))
    try:
        yield
    finally:
        app.setStyleSheet(sheet_before)
        app.setStyle(style_before)
        app.setFont(font_before)


def inside_by(box) -> int:
    """How far inside ``box``'s left, right and bottom edges its words and buttons on the screen lie, the nearest of them, in px."""
    from PySide6.QtCore import QPoint
    from PySide6.QtWidgets import QLabel, QPushButton

    shown = [w for w in box.findChildren(QLabel) + box.findChildren(QPushButton) if w.isVisible()]
    assert shown, 'the box shows no words and no button'
    gaps = []
    for widget in shown:
        corner = widget.mapTo(box, QPoint(0, 0))
        gaps += [
            corner.x(),
            box.width() - corner.x() - widget.width(),
            box.height() - corner.y() - widget.height(),
        ]
    return min(gaps)


def panel_context(session):
    """The context a panel is built with, its live view the stand-in and its objective question asked in a window of its own."""
    from qt.dispatch import QtScheduler
    from qt.objective_question import ObjectiveAsker
    from qt.panels.motion_stage_map import StageMap
    from _lumascope.rest.served import ServedBeside
    from qt.panels import PanelContext

    return PanelContext(
        session=session,
        live_view=LiveViewStandIn(),
        scheduler=QtScheduler(),
        objective=ObjectiveAsker(session, box_window()),
        calibration_steps=None,
        stage_map=StageMap(session),
        open_channel_panel=lambda: None,
        protocol_editor=lambda: None,
        rest=ServedBeside(lambda session: session.shutdown()),
    )


@contextlib.contextmanager
def started_session(installation, *, faults_injected: bool = False) -> Iterator[tuple]:
    """The application and a simulated session on ``installation``, its callbacks run on Qt's loop; the folder removed after.

    The application is the one this process has, else an offscreen one; a
    check whose subject is the native platform makes its own first
    (``qt.testing.window_application``). On leaving, the session is shut down,
    nothing it logged is at ERROR or CRITICAL (a refusal a check asks for is
    a warning), and the installation is removed.

    Args:
        faults_injected: The check makes the API raise on purpose (a spy, a
            stop that raises), and each raise is reported as an internal
            fault, at ERROR; nothing logged is judged.
    """
    from PySide6.QtWidgets import QApplication

    import qt.testing as testing
    from qt.dispatch import install_ui_dispatcher

    app = QApplication.instance() or QApplication(['test', '-platform', 'offscreen'])
    from _lumascope.modules.scope_session import ScopeSession

    try:
        with testing.isolated_session(installation) as session:
            install_ui_dispatcher()
            try:
                yield app, session
            finally:
                ScopeSession.set_ui_dispatcher(None)
        if not faults_injected:
            failed = [
                line
                for line in installation.errors_log().splitlines()
                if '[ERROR]' in line or '[CRITICAL]' in line
            ]
            assert not failed, '\n'.join(failed)
    finally:
        installation.remove()


@contextlib.contextmanager
def advanced_settings(installation, settings: dict, **create) -> Iterator[tuple]:
    """The application, a simulated session on ``installation``, and the Advanced Settings dialog over it, not yet shown.

    Args:
        settings: The session's settings, as ``ScopeSession.load_user_settings``
            answers them, with what the check changes.
        create: What else ``ScopeSession.create`` is handed.
    """
    import shiboken6
    from PySide6.QtWidgets import QApplication, QWidget

    from _lumascope.modules.scope_session import ScopeSession
    from _lumascope.rest.served import ServedBeside
    from qt.dispatch import install_ui_dispatcher
    from qt.panels.settings_advanced import AdvancedSettingsDialog

    app = QApplication.instance() or QApplication(['test', '-platform', 'offscreen'])
    session = ScopeSession.create(settings, installation.root, simulate=True, **create)
    install_ui_dispatcher()
    parent = QWidget()
    dialog = AdvancedSettingsDialog(
        session, ServedBeside(lambda session: session.shutdown()), parent
    )
    try:
        yield app, session, dialog
    finally:
        dialog.close()
        drain_redraws(app)
        shiboken6.delete(parent)
        session.shutdown()
        ScopeSession.set_ui_dispatcher(None)


def requests_answered() -> Callable[[], bool]:
    """A question for a wait: True while every request the window has sent a worker since this call is answered.

    Counted where every panel sends one (``gui_request.submit_reported``), for
    the rest of the process: from its send until its redraw begins, so a
    request that redraw sends in turn is waited for too.
    """
    from _lumascope.modules import gui_request

    submit = gui_request.submit_reported
    waiting = [0]

    def counted(call, redraw, *args, **kwargs):
        waiting[0] += 1

        def answered() -> None:
            waiting[0] -= 1
            if redraw is not None:
                redraw()

        return submit(call, answered, *args, **kwargs)

    gui_request.submit_reported = counted
    return lambda: waiting[0] == 0


def pump_for(app, seconds: float) -> None:
    """Run the loop for ``seconds``: for a check that something does not happen in that time."""
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        app.processEvents()
        time.sleep(0.01)


def drain_redraws(app) -> None:
    """Run the loop until the UI queue is empty: before a check drops the widgets its closed panels drew.

    A redraw a panel posted before its ``close_panel`` still runs, as in the
    window, where the panels close before the session and the widgets are
    deleted only after the loop returns (``QtHost.dispose``). A check's loop
    runs on past its widgets, so one dropped first would leave that redraw to
    run on deleted widgets.
    """
    from _lumascope.modules.ui_queue import ui_backlog

    pump_until(app, lambda: ui_backlog() == 0)


def pump_until(app, done, seconds: float = 20.0) -> None:
    """Run the loop until ``done()`` is true; fail when it is not within ``seconds``."""
    deadline = time.monotonic() + seconds
    while not done():
        assert time.monotonic() < deadline, 'condition not met in time'
        app.processEvents()
        time.sleep(0.01)
