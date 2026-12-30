# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""A fast roll of the focus wheel over the live image is one jog of Z, sent once the wheel rests.

Each notch sent as a move of its own would go on driving the objective after
the person's hand had stopped. So only the last notch's jog is sent: one fine
step of the objective's, or up to two for a notch that follows close on the
one before it.

The wheel is rolled over the real live view, which needs no picture drawn to
take it, and where Z was sent is read from the motion API. The module enters
an installation at import, so it runs in a pytest process of its own, started
by ``test_in_process_checks``.
"""

import json

import qt.testing as testing  # before the API's first import, so its logs go to the installation

_INSTALLATION = testing.make_installation(microscope='LS850', prefix='lvp_qt_wheel_focus_')
# The subject is what the window asks of the stage, not how long the stage takes: the quick simulator.
_SETTINGS = _INSTALLATION.root / 'data' / 'settings.json'
_SETTINGS.write_text(json.dumps(json.loads(_SETTINGS.read_text()) | {'simulator_tier': 'fast'}))
testing.enter(_INSTALLATION)

import threading  # noqa: E402

import pytest  # noqa: E402
from PySide6.QtCore import QPoint, QPointF, Qt  # noqa: E402
from PySide6.QtGui import QWheelEvent  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from qt.tests.in_process import drain_redraws, pump_until, started_session  # noqa: E402

_STOOD_UM = 300.0
_NOTCHES = 10


@pytest.fixture(scope='module')
def started():
    with started_session(_INSTALLATION) as started:
        yield started


def _roll(view, notches: int, modifiers) -> None:
    """Roll the wheel ``notches`` away from the person, faster than the window's loop runs."""
    center = QPointF(view.rect().center())
    for _ in range(notches):
        QApplication.sendEvent(
            view,
            QWheelEvent(
                center,
                QPointF(view.mapToGlobal(view.rect().center())),
                QPoint(),
                QPoint(0, 120),
                Qt.MouseButton.NoButton,
                modifiers,
                Qt.ScrollPhase.NoScrollPhase,
                False,
            ),
        )


def _motion_lane_drained(app, session) -> None:
    """Every move asked so far has run on the motion lane."""
    from _lumascope.modules.sequential_io_executor import IOTask

    done = threading.Event()
    session.motion_executor.put(IOTask(action=done.set))
    pump_until(app, done.is_set)
    drain_redraws(app)


def test_a_burst_of_notches_over_the_image_is_one_jog_not_one_per_notch(started):
    app, session = started
    from qt.live_view import FOCUS_MODIFIER, LiveView

    motion = session.scope.motion
    moved = motion.start_move_z(_STOOD_UM)
    pump_until(app, moved.done)
    fine_um = motion.jog_step_um('Z', coarse=False)
    view = LiveView(session)
    try:
        _roll(view, _NOTCHES, FOCUS_MODIFIER)
        pump_until(app, lambda: motion.target_positions['Z'] != _STOOD_UM)
        _motion_lane_drained(app, session)
        went_um = motion.target_positions['Z'] - _STOOD_UM
        # A target carries the board's rounding to a microstep, well under a tenth of a step.
        assert 0.9 * fine_um <= went_um <= 2.1 * fine_um, (
            f'{_NOTCHES} notches sent Z {went_um:.2f} um, {went_um / fine_um:.1f} fine steps'
        )
    finally:
        view.deleteLater()
        drain_redraws(app)
