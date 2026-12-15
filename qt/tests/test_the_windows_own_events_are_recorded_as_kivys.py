# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The window's own events are recorded in the GUI log as Kivy's: the keys of interest, its state, the focus, its settled geometry, the close.

Pins ``qt.window_records`` and the host's close request. The geometry, the
live image's place and the close are read from the GUI log of the real
window on the simulator (the GL live view draws only on the platform's own
windows); the keys, the window's state and the focus are pinned on a main
window alone, on the offscreen platform.
"""

from __future__ import annotations

import re

import pytest
from PySide6.QtCore import QEvent, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QLineEdit

from _lumascope.modules import gui_logger
from qt.main_window import MainWindow
from qt.testing import make_installation

_GEOMETRY = re.compile(
    r'WINDOW geometry pos=-?\d+,-?\d+ size=\d+x\d+px density=[\d.]+ live_view=(\d+)x(\d+)px'
)
_VIEW = re.compile(r'VIEW zoom=1\.00 image=(-?\d+),(-?\d+) (\d+)x(\d+)px')


@pytest.mark.slow
@pytest.mark.native_windows
def test_the_windows_geometry_the_live_image_and_the_close_are_recorded():
    """The settled geometry names the live view's size and the fitted image's place in it; the close request and the close follow."""
    installation = make_installation(prefix='lvp_qt_window_records_')
    try:
        done = installation.run_host('--simulate', '--light', '--quit-after=3', background=True)
        assert done.returncode == 0, done.stderr[-4000:]
        lines = (installation.log_dir / 'gui_interactions.log').read_text().splitlines()
    finally:
        installation.remove()

    geometry = [m for line in lines if (m := _GEOMETRY.search(line))]
    views = [m for line in lines if (m := _VIEW.search(line))]
    assert geometry, 'no settled geometry was recorded'
    assert views, 'no live image place was recorded'
    view_w, view_h = (int(n) for n in geometry[-1].groups())
    _left, _top, image_w, image_h = (int(n) for n in views[-1].groups())
    # Fitted whole: the image spans the live view's width or its height.
    assert abs(image_w - view_w) <= 1 or abs(image_h - view_h) <= 1, (geometry[-1][0], views[-1][0])
    closing = [line.split('WINDOW ', 1)[1] for line in lines if 'WINDOW close' in line]
    assert len(closing) == 2, closing
    assert closing[0].startswith('close-requested locked_by='), closing
    assert closing[1] == 'close', closing


def test_the_keys_of_interest_the_windows_state_and_the_focus_are_recorded_once(monkeypatch):
    app = QApplication.instance() or QApplication(['test', '-platform', 'offscreen'])
    events: list[tuple[str, str]] = []
    monkeypatch.setattr(
        gui_logger, 'window_event', lambda name, detail='': events.append((name, detail))
    )
    window = MainWindow('LumaViewPro', lambda: None)
    try:
        window.show()
        app.processEvents()
        # Whether the show reports focus depends on the application's state
        # before it (a fresh one becomes active; one already active says nothing).
        events.clear()
        QTest.keyClick(window, Qt.Key.Key_Escape)
        # A key the focused field does not use is offered to each parent in
        # turn: recorded once. A key of no interest is not recorded.
        field = QLineEdit(window)
        field.show()
        field.setFocus()
        app.processEvents()
        QTest.keyClick(field, Qt.Key.Key_Q, Qt.KeyboardModifier.ControlModifier)
        QTest.keyClick(field, Qt.Key.Key_A)
        for state in (
            Qt.WindowState.WindowMinimized,
            Qt.WindowState.WindowMaximized,
            Qt.WindowState.WindowNoState,
        ):
            window.setWindowState(state)
            # The window system's report of the change arrives through the loop.
            app.processEvents()
        # A stand-in by design: the offscreen platform states no application
        # activity, so the platform's two changes are sent as it sends them.
        app.applicationStateChanged.emit(Qt.ApplicationState.ApplicationInactive)
        app.applicationStateChanged.emit(Qt.ApplicationState.ApplicationActive)
        app.processEvents()

        assert events == [
            ('keyboard', 'key=Escape mods=()'),
            ('keyboard', "key=Ctrl-Q mods=('ctrl',)"),
            ('minimize', ''),
            ('maximize', ''),
            ('restore', ''),
            ('focus', 'focused=False'),
            ('focus', 'focused=True'),
        ]
    finally:
        window.deleteLater()
        QApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
