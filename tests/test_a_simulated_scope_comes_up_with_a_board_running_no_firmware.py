# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""A simulated scope comes up with a board that runs no firmware (``SimulatedScope.boards_without_firmware``).

The record names the EL-0940 boards that run their MicroPython and no
firmware at bring-up, as a new board, a cut install or a lost ``main.py``
does. On the firmware and realistic tiers such a session comes up as a real
scope does: the board's drivers try its port, the registry falls back
``no_firmware``, the part says so and the scope comes up without that board;
a fault aimed at it is refused, as one aimed at a board the scope lacks. An
emulator that never comes up still raises, never a scope with a board
missing. The record's boards are refused, before anything starts, where no
firmware would run anyway (the fast tier, a model whose board is not an
EL-0940) and beside what only a firmware reads (a unit config, a motor fan).

The LED board's update offer on such a scope is pinned with the offer
(``test_a_firmware_update_is_offered_and_asked_for_through_the_session.py``).
"""

import pytest
import serial

from _lumascope.drivers.registry import DriverNotLiveError
from _lumascope.drivers.sim_wire.backend import LED_DEVICE, SimWireBackend
from _lumascope.modules.exceptions import ArgumentRefusedError
from _lumascope.modules.lumascope_api.bring_up import PartReason
from _lumascope.modules.lumascope_api.simulation import SimulatedScope
from _lumascope.modules.scope_parts import Board
from _lumascope.modules.scope_session import ScopeSession
from tests.settings_fixtures import complete_settings


def _session(
    *boards: Board,
    microscope: str = 'LS850',
    tier: str = 'firmware',
    settings: dict | None = None,
    **record,
):
    return ScopeSession.create(
        complete_settings(microscope=microscope, simulator_tier=tier, **(settings or {})),
        simulate=True,
        simulated_scope=SimulatedScope(boards_without_firmware=frozenset(boards), **record),
    )


def _part(session: ScopeSession, board: Board):
    (status,) = (s for s in session.bring_up_record.parts if s.board == board)
    return status


@pytest.mark.slow
@pytest.mark.firmware_tier
def test_an_led_board_running_no_firmware_is_its_part_s_record_and_takes_no_fault():
    session = _session(Board.LED)
    try:
        led = _part(session, Board.LED)
        with pytest.raises(ArgumentRefusedError) as refused:
            session.scope.simulation.unplug(Board.LED)
    finally:
        session.shutdown()

    assert (led.up, led.reason, led.detail) == (False, PartReason.NO_FIRMWARE, '')
    assert refused.value.reason == 'fault_unknown'


@pytest.mark.slow
@pytest.mark.firmware_tier
def test_a_motor_board_running_no_firmware_brings_the_scope_up_with_no_stage():
    session = _session(Board.MOTOR)
    try:
        motor = _part(session, Board.MOTOR)
        axes = session.scope.capabilities.axes
        session.startup_motion()
        with pytest.raises(ArgumentRefusedError) as refused:
            session.scope.simulation.unplug(Board.MOTOR)
    finally:
        session.shutdown()

    assert (motor.up, motor.reason, motor.detail) == (False, PartReason.NO_FIRMWARE, '')
    assert axes == ()
    assert refused.value.reason == 'fault_unknown'


@pytest.mark.slow
@pytest.mark.firmware_tier
def test_an_emulator_that_does_not_come_up_raises_for_a_board_running_no_firmware(monkeypatch):
    """A dead emulator is never read as a board found with no firmware, nor
    as a board missing: the session does not come up."""
    open_board = SimWireBackend.open

    def refused_led_open(self, **kwargs):
        if kwargs.get('port') == LED_DEVICE:
            raise serial.SerialException('the emulator did not start')
        return open_board(self, **kwargs)

    monkeypatch.setattr(SimWireBackend, 'open', refused_led_open)
    with pytest.raises(DriverNotLiveError, match='port_in_use'):
        _session(Board.LED)


def test_the_record_s_boards_are_refused_where_no_firmware_would_run_or_one_is_read():
    """Each case, refused before anything starts, names the argument it
    refuses and the board that cannot take it."""
    cases = {
        'the fast tier': (
            {'boards': (Board.LED,), 'tier': 'fast'},
            'sim_boards_without_firmware',
        ),
        'an FX2 LED board': (
            {'boards': (Board.LED,), 'microscope': 'LS620'},
            'sim_boards_without_firmware',
        ),
        'no motor board': (
            {'boards': (Board.MOTOR,), 'microscope': 'LS620'},
            'sim_boards_without_firmware',
        ),
        'a unit config': (
            {'boards': (Board.MOTOR,), 'unit_config': {'Microscope': 'LS850'}},
            'sim_unit_config',
        ),
        # On the 5.0 motor firmware, the one setting that reads a fan.
        'a motor fan': (
            {
                'boards': (Board.MOTOR,),
                'motor_fan': {'HiLo': 'fitted', 'PWM': 'none'},
                'settings': {'simulator_firmware': '5.0'},
            },
            'sim_motor_fan',
        ),
    }
    wrong = []
    for case, (given, argument) in cases.items():
        given = dict(given)
        boards = given.pop('boards')
        try:
            _session(*boards, **given).shutdown()
        except ArgumentRefusedError as refused:
            if (refused.reason, refused.argument) != ('needs_simulated_firmware', argument):
                wrong.append(f'{case}: {refused.reason} {refused.argument}')
        else:
            wrong.append(f'{case}: not refused')
    assert not wrong, wrong


def test_the_record_refuses_a_part_that_is_not_an_el0940_board():
    with pytest.raises(ArgumentRefusedError) as refused:
        SimulatedScope(boards_without_firmware=frozenset({Board.CAMERA}))
    assert (refused.value.reason, refused.value.argument) == (
        'fault_bound',
        'boards_without_firmware',
    )
