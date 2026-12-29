# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The plate map's paint at a close and on a defect: a scope shutting down raises nothing, and a raise leaves no painter open.

The module enters an installation at import, so it runs in a pytest process
of its own, started by ``test_in_process_checks``.
"""

import qt.testing as testing  # before the API's first import, so its logs go to the installation

_INSTALLATION = testing.make_installation(microscope='LS850', prefix='lvp_qt_stage_map_')
testing.enter(_INSTALLATION)

import traceback  # noqa: E402

import pytest  # noqa: E402
from PySide6.QtGui import QPainter  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402


@pytest.fixture(scope='module', autouse=True)
def _the_installation_goes_with_the_module():
    yield
    _INSTALLATION.remove()


@pytest.fixture
def shown_map():
    """A session and its plate map on the screen."""
    from qt.panels.motion_stage_map import StageMap

    app = QApplication.instance() or QApplication(['test', '-platform', 'offscreen'])
    with testing.isolated_session(_INSTALLATION, run_startup=False) as session:
        stage_map = StageMap(session)
        stage_map.resize(600, 400)
        stage_map.show()
        app.processEvents()
        yield session, stage_map
        stage_map.close()


def test_a_map_repainted_while_the_scope_shuts_down_raises_nothing(shown_map, monkeypatch):
    """The shutdown refuses commands before it lets the motor board go; the map is repainted between the two."""
    from _lumascope.modules.exceptions import HardwareCommandRefusedError
    from _lumascope.modules.scope_parts import Board

    session, stage_map = shown_map
    scope = session.scope
    board = scope._led_driver
    leds_off = board.leds_off
    painted_with, raised = [], []

    # The shutdown darkens the LEDs between the two, on this thread, so the
    # LED board's write is where the repaint lands.
    def repaint_then_off():
        try:
            scope.motion.plate_reach('X')
        except HardwareCommandRefusedError as refused:
            painted_with.append((refused.reason, Board.MOTOR in scope.unconnected_parts))
        try:
            stage_map.repaint()
        except Exception as ex:
            raised.append(ex)
        return leds_off()

    monkeypatch.setattr(board, 'leds_off', repaint_then_off)
    session.shutdown()

    assert ('scope_disconnected', False) in painted_with
    assert raised == []


def test_a_paint_that_raises_leaves_no_painter_open(shown_map, monkeypatch):
    """A painter left open is destroyed whenever Python collects the raise, which ends the process."""
    session, stage_map = shown_map

    # a stand-in by design: any defect under the paint, which no simulated fault makes.
    def defect(*args, **kwargs):
        raise RuntimeError('a defect under the paint')

    monkeypatch.setattr(session.scope.motion, 'plate_reach', defect)
    with pytest.raises(RuntimeError, match='a defect under the paint') as held:
        stage_map.repaint()
    painters = [
        value
        for frame, _line in traceback.walk_tb(held.value.__traceback__)
        for value in frame.f_locals.values()
        if isinstance(value, QPainter)
    ]
    assert painters, 'the raise holds no painter: it was not raised under the paint'
    assert not any(painter.isActive() for painter in painters)
