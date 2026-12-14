# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The camera row hides while the mouse rests, as Kivy's toolbar does, so the picture's bottom is clear.

The row is drawn over the picture's bottom, where the scale bar and its
label are. Its controls show while the mouse moves over the window and hide
once it rests, never while the mouse is on the row or a recording runs; a
lit STOP shows on its own; a press where the hidden row is shows it and
presses nothing; the zoom keys work with it hidden. The panel is built over
a simulated session in a window of its own, offscreen, the mouse and keys
sent to the window as the platform sends them.

The module enters an installation at import, so it runs in a pytest process
of its own, started by ``test_camera_row_hides``.
"""

import qt.testing as testing  # before the API's first import, so its logs go to the installation

_INSTALLATION = testing.make_installation(prefix='lvp_qt_camera_row_hides_')
testing.enter(_INSTALLATION)

import dataclasses  # noqa: E402
import time  # noqa: E402

import pytest  # noqa: E402
from PySide6.QtCore import QPoint, Qt  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QAbstractButton, QApplication, QMainWindow, QWidget  # noqa: E402

import qt.panels.capture as capture  # noqa: E402
from qt.dispatch import install_ui_dispatcher  # noqa: E402
from qt.tests.in_process import LiveViewStandIn, panel_context, pump_until  # noqa: E402

# Short, so a hide is seen without waiting Kivy's 3 s; the panel reads it as it is built.
IDLE_S = 0.15


class _CountingLiveView(LiveViewStandIn):
    """A stand-in by design: the subject is the row's showing and its presses, not the image."""

    def __init__(self) -> None:
        self.fits = 0

    def fit(self) -> None:
        self.fits += 1


@pytest.fixture(scope='module')
def row():
    app = QApplication.instance() or QApplication(['test', '-platform', 'offscreen'])
    from _lumascope.modules.scope_session import ScopeSession

    try:
        with testing.isolated_session(_INSTALLATION) as session:
            install_ui_dispatcher()
            capture.ROW_IDLE_S = IDLE_S
            live_view = _CountingLiveView()
            context = dataclasses.replace(panel_context(session), live_view=live_view)
            window = QMainWindow()
            canvas = QWidget()
            window.setCentralWidget(canvas)
            window.resize(1000, 700)
            panel = capture.CapturePanel(context)
            panel.setParent(canvas)
            window.show()
            hint = panel.sizeHint()
            panel.setGeometry(
                (canvas.width() - hint.width()) // 2,
                canvas.height() - hint.height(),
                hint.width(),
                hint.height(),
            )
            panel.show()
            window.activateWindow()
            app.processEvents()
            try:
                yield app, session, window, panel, live_view
            finally:
                panel.close_panel()
                window.close()
                ScopeSession.set_ui_dispatcher(None)
    finally:
        _INSTALLATION.remove()


def _stop(panel) -> QAbstractButton:
    return next(b for b in panel.findChildren(QAbstractButton) if b.text() == 'STOP')


def _controls(panel) -> list[QAbstractButton]:
    """The row's controls that hide as the mouse rests: every one but STOP."""
    controls = [b for b in panel.findChildren(QAbstractButton) if b.text() != 'STOP']
    assert len(controls) == 8
    return controls


def _control(panel, tooltip: str) -> QAbstractButton:
    return next(b for b in _controls(panel) if b.toolTip() == tooltip)


def _row_shown(panel) -> bool:
    return all(control.isVisible() for control in _controls(panel))


def _row_hidden(panel) -> bool:
    return not any(control.isVisible() for control in _controls(panel))


def _at(window, widget) -> QPoint:
    """``widget``'s centre in the window's own coordinates, where the platform's mouse lands."""
    return widget.mapTo(window, widget.rect().center())


def _move(app, window, point: QPoint) -> None:
    QTest.mouseMove(window.windowHandle(), point)
    app.processEvents()


def _rest_until_hidden(app, window, panel) -> None:
    """Move the mouse onto the picture, away from the row, and let it rest until the row hides."""
    _move(app, window, QPoint(window.width() // 2, 40))
    pump_until(app, lambda: _row_hidden(panel), 10)


def _held_for(app, seconds: float) -> None:
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        app.processEvents()
        time.sleep(0.01)


def test_the_row_hides_once_the_mouse_rests_and_a_move_brings_it_back(row):
    app, _session, window, panel, _live_view = row
    _rest_until_hidden(app, window, panel)
    assert _row_hidden(panel)
    # Nothing to stop: STOP hides with the row.
    assert not _stop(panel).isVisible()

    _move(app, window, QPoint(window.width() // 2, 80))
    assert _row_shown(panel)
    assert _stop(panel).isVisible()


def test_the_row_stays_while_the_mouse_is_on_it(row):
    app, _session, window, panel, _live_view = row
    _move(app, window, _at(window, _control(panel, 'Snap live image')))
    _held_for(app, IDLE_S * 5)
    assert _row_shown(panel)

    _rest_until_hidden(app, window, panel)


def test_the_row_stays_while_a_recording_runs(row):
    app, session, window, panel, _live_view = row
    recording = session.manual_recording
    recording.start()
    try:
        pump_until(app, lambda: recording.is_recording, 20)
        # A move away from the row, to a spot the mouse is not already on:
        # the platform sends no move to the position the mouse holds.
        _move(app, window, QPoint(window.width() // 2, 60))
        _held_for(app, IDLE_S * 5)
        assert _row_shown(panel)
    finally:
        recording.stop()
    pump_until(app, lambda: not recording.is_busy, 60)
    pump_until(app, lambda: _row_hidden(panel), 10)


def _tap(app, window, screen, point: QPoint) -> None:
    """A finger's tap at ``point``, which the window gets as a move to its spot, then a press."""
    QTest.touchEvent(window.windowHandle(), screen).press(0, point)
    QTest.touchEvent(window.windowHandle(), screen).release(0, point)
    app.processEvents()


def test_a_press_on_the_hidden_row_shows_it_and_presses_nothing(row):
    app, _session, window, panel, live_view = row
    screen = QTest.createTouchDevice()
    _rest_until_hidden(app, window, panel)
    fit = _at(window, _control(panel, 'Fit live image to window'))
    fits = live_view.fits

    _tap(app, window, screen, fit)
    assert _row_shown(panel)
    assert live_view.fits == fits

    # Shown, the same tap is Fit's.
    _tap(app, window, screen, fit)
    assert live_view.fits == fits + 1


def test_a_lit_stop_shows_on_its_own_while_the_row_hides(row):
    app, session, window, panel, _live_view = row
    home = session.scope.motion.start_home()
    try:
        pump_until(app, lambda: session.something_to_stop, 10)
        _rest_until_hidden(app, window, panel)
        pump_until(app, _stop(panel).isVisible, 5)
        assert _stop(panel).isEnabled()
        assert _row_hidden(panel)
    finally:
        pump_until(app, home.done, 60)
    pump_until(app, lambda: not _stop(panel).isVisible(), 10)


def test_the_fit_key_fits_the_picture_while_the_row_is_hidden(row):
    app, _session, window, panel, live_view = row
    _rest_until_hidden(app, window, panel)
    fits = live_view.fits
    QTest.keyClick(window, Qt.Key.Key_0, Qt.KeyboardModifier.ControlModifier)
    app.processEvents()
    assert live_view.fits == fits + 1
