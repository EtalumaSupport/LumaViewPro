# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""A move's arrival is read on the motion monitor's first round after its target write.

A move goes MOVING before its target is written and is armed once it is:
until then the board's reached bit is the previous target's, so a read of
the axis then cannot be judged. The monitor was woken by the MOVING write
and read the axis at once; its read waited behind the target write on the
board lock and was thrown away, and the arrival was judged a round later,
one more exchange pair and the 20 ms between rounds, on every small Z step
the board finishes before the first read (an autofocus step). A move
started while the monitor was already running, back to back with the last
or as the second axis of an X+Y move, lost its first read the same way.

A round now reads only armed axes, and the arming wakes the monitor, so
the first read of a move is judged. Observed on the firmware tier, whose
motors reach a target at once, so a move's first judged read always finds
it arrived: through the reads the monitor's thread sends the board between
the move's start and its return. The lost read is counted on the field
firmware only: the simulated 5.0 link answers in well under a millisecond,
so its target write is armed before the woken monitor reads; there the
lost round shows only as the wait between rounds.
"""

from __future__ import annotations

import threading

import pytest

from _lumascope.modules.scope_session import ScopeSession
from tests.settings_fixtures import complete_settings

_MONITOR = 'motion-monitor'
# Upward, so no Z move takes a backlash leg (a leg is a second target).
_Z_STEP_UM = 0.5


def _session(tmp_path, firmware: str) -> ScopeSession:
    session = ScopeSession.create(
        complete_settings(
            microscope='LS850',
            simulator_tier='firmware',
            simulator_firmware=firmware,
            live_folder=str(tmp_path),
        ),
        simulate=True,
    )
    session.startup_motion()
    return session


def _monitor_reads(session) -> list[str]:
    """Every command the motion monitor's thread sends the field board, in
    order, recorded at the driver's one exchange."""
    driver = session.scope.motion._driver
    real = driver.exchange_command
    sent: list[str] = []

    def recorded(command, *args, **kwargs):
        if threading.current_thread().name == _MONITOR:
            sent.append(command)
        return real(command, *args, **kwargs)

    driver.exchange_command = recorded
    return sent


def _reads_of(sent: list[str], command: str) -> int:
    count = sum(1 for c in sent if c == command)
    sent.clear()
    return count


@pytest.mark.slow
@pytest.mark.firmware_tier
def test_a_small_z_step_is_judged_on_the_first_round_after_its_write(tmp_path):
    """A Z step started with the monitor asleep is judged by its first read."""
    session = _session(tmp_path, 'field')
    try:
        motion = session.scope.motion
        z = motion.get_current_position('Z')
        sent = _monitor_reads(session)

        motion.move_z(z + _Z_STEP_UM)

        assert _reads_of(sent, 'STATUS_RZ') == 1
    finally:
        session.shutdown()


@pytest.mark.slow
@pytest.mark.firmware_tier
def test_a_move_begun_while_the_monitor_runs_is_judged_on_its_first_read(tmp_path):
    """Z steps back to back, and both axes of an X+Y move: one read each."""
    session = _session(tmp_path, 'field')
    try:
        motion = session.scope.motion
        z = motion.get_current_position('Z')
        x = motion.get_current_position('X')
        y = motion.get_current_position('Y')
        sent = _monitor_reads(session)

        back_to_back = []
        for i in range(1, 6):
            motion.move_z(z + i * _Z_STEP_UM)
            back_to_back.append(_reads_of(sent, 'STATUS_RZ'))
        motion.move_xy(x_um=x + 50.0, y_um=y + 50.0)
        both = sent.count('STATUS_RX'), sent.count('STATUS_RY')

        assert (back_to_back, both) == ([1] * 5, (1, 1))
    finally:
        session.shutdown()


@pytest.mark.slow
@pytest.mark.firmware_tier
@pytest.mark.parametrize('firmware', ['field', '5.0'])
def test_an_arming_between_rounds_starts_the_next_round(tmp_path, monkeypatch, firmware):
    """With the wait between rounds far longer than a move, a move armed
    while the monitor waits after the last verdict is judged at once, not
    when the wait ends."""
    session = _session(tmp_path, firmware)
    try:
        motion = session.scope.motion
        wait_s = 30.0
        monkeypatch.setattr(motion, '_MOTION_POLL_INTERVAL', wait_s)
        z = motion.get_current_position('Z')

        motion.start_move_z(z + _Z_STEP_UM).result(timeout=wait_s / 3)
        motion.start_move_z(z + 2 * _Z_STEP_UM).result(timeout=wait_s / 3)
    finally:
        session.shutdown()
