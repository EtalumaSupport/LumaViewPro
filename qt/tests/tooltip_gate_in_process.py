# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""Show tooltips governs every hint through the window's one gate (``qt.tooltips.TooltipGate``), on the offscreen platform.

Two panels are built over a simulated session and shown in one plain
window with the gate the main window installs; each control that has a
hint is asked for it, as the platform asks when the pointer rests on it.
While the setting is on, every hint shows; once a client turns it off,
none does, with nothing rebuilt. The real window's drive
(``tooltips_drive``) needs OpenGL, which the offscreen platform does not
have, so it runs only with ``--native-windows``; this check runs in a plain
run.

The module enters an installation at import, so it runs in a pytest
process of its own, started by ``test_tooltip_gate``.
"""

import qt.testing as testing  # before the API's first import, so its logs go to the installation

_INSTALLATION = testing.make_installation(prefix='lvp_qt_tooltip_gate_')
testing.enter(_INSTALLATION)

import time  # noqa: E402

import pytest  # noqa: E402
from PySide6.QtCore import QEvent  # noqa: E402
from PySide6.QtGui import QHelpEvent  # noqa: E402
from PySide6.QtWidgets import QApplication, QHBoxLayout, QToolTip, QWidget  # noqa: E402

from qt.tests.in_process import panel_context  # noqa: E402


@pytest.fixture(scope='module')
def window():
    """The two panels in one shown window, the gate installed over the session; the hinted controls."""
    app = QApplication.instance() or QApplication(['test', '-platform', 'offscreen'])
    from qt.panels.capture import CapturePanel
    from qt.panels.illumination import IlluminationPanel
    from qt.tooltips import TooltipGate

    try:
        with testing.isolated_session(_INSTALLATION) as session:
            gate = TooltipGate(session)
            shown = QWidget()
            row = QHBoxLayout(shown)
            panels = [
                IlluminationPanel(panel_context(session)),
                CapturePanel(panel_context(session)),
            ]
            for panel in panels:
                row.addWidget(panel)
            shown.resize(1600, 900)
            shown.show()
            app.processEvents()
            try:
                yield app, session, shown
            finally:
                gate.release()
                shown.close()
    finally:
        _INSTALLATION.remove()


def _hinted(shown: QWidget) -> list[QWidget]:
    return [
        widget for widget in shown.findChildren(QWidget) if widget.toolTip() and widget.isVisible()
    ]


def _hide(app) -> None:
    # Qt hides a shown hint on a timer of its own; the next ask waits it out.
    QToolTip.hideText()
    deadline = time.monotonic() + 5.0
    while QToolTip.isVisible():
        assert time.monotonic() < deadline, f'the hint {QToolTip.text()!r} did not hide'
        app.processEvents()
        time.sleep(0.01)


def _shown_hints(app, shown: QWidget) -> list[str]:
    """The hints that show when each hinted control is asked for its own."""
    hints = []
    for widget in _hinted(shown):
        _hide(app)
        at = widget.rect().center()
        QApplication.sendEvent(widget, QHelpEvent(QEvent.Type.ToolTip, at, widget.mapToGlobal(at)))
        if QToolTip.isVisible() and QToolTip.text() == widget.toolTip():
            hints.append(widget.toolTip())
    _hide(app)
    return sorted(hints)


def test_every_hint_shows_while_show_tooltips_is_on_and_none_once_a_client_turns_it_off(window):
    app, session, shown = window
    hinted = sorted(widget.toolTip() for widget in _hinted(shown))
    # Hints from both panels are asked for, not one control's.
    assert len(hinted) > 10, hinted

    session.set_setting('show_tooltips', True)
    assert _shown_hints(app, shown) == hinted

    session.set_setting('show_tooltips', False)
    assert _shown_hints(app, shown) == []
