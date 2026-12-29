"""Firmware P01: a board's update, asked for in one session and installed at the next start.

The update a person asks for in Settings (`firmware_offer`,
`request_firmware_update`), made here through two sessions as two starts of
LumaViewPro make it: the first reads the offer and records the request in
engineering mode; the second's scope installs the build as it is built,
before any board is opened, and reports the outcome
(`firmware_update_at_start`); its offer then states the build installed.

    python tests/capability/firmware_p01_a_board_update_at_the_next_start.py                          # a simulated LS850, each board in turn
    python tests/capability/firmware_p01_a_board_update_at_the_next_start.py --hardware --board led    # the connected scope's LED board
    python tests/capability/firmware_p01_a_board_update_at_the_next_start.py --hardware --board motor  # its motor board, MicroPython included

On the simulator no install can run: the LED board refuses a file session
(`backup_failed`) and the motor board is on no USB port (`board_absent`), so
the probe shows the two starts run. On the connected scope it is the install
itself, so the board is named, and its backup folder is in the verdict.

Neither session runs the startup motion: the update is taken before the
scope's boards open and asked for with nothing holding the scope, so it
needs no stage, and a home on a mainboard with no motors would only run
out its time. Nothing else here moves or lights anything.
"""

import argparse
import sys
import traceback

from harness import HARDWARE, banner, check, figure, make_session, report

from _lumascope.drivers.exceptions import FirmwareUpdateFailedError
from _lumascope.modules.exceptions import FirmwareUpdatedNotice, FirmwareUpdateRefusedError
from _lumascope.modules.lumascope_api import firmware
from _lumascope.modules.scope_parts import Board

# How the install of each board ends on the simulator, which can run none.
_SIMULATED_END = {
    Board.LED: (FirmwareUpdateFailedError, 'backup_failed'),
    Board.MOTOR: (FirmwareUpdateRefusedError, 'board_absent'),
}


def _boards():
    """The boards to update: the one named, or on the simulator each in turn."""
    parser = argparse.ArgumentParser()
    parser.add_argument('--hardware', action='store_true')
    parser.add_argument('--board', choices=[str(board) for board in _SIMULATED_END])
    asked = parser.parse_args().board
    if asked is not None:
        return [Board(asked)]
    if HARDWARE:
        parser.error('--hardware overwrites a board: name it with --board')
    return list(_SIMULATED_END)


def _offer(session, board, name):
    offer = session.firmware_offer(board)
    check(f'{board} {name}: the scope offers an update', offer is not None, offer)
    if offer is not None:
        figure(
            f'{board}_{name}',
            {
                'installed': offer.installed,
                'package_build': offer.package_build,
                'waiting': None if offer.waiting is None else str(offer.waiting),
                'update_at_start': repr(offer.update_at_start),
                'refusal': repr(offer.refusal),
            },
        )
    return offer


def _ask(session, board):
    before = _offer(session, board, 'offer_before')
    if before is None:
        return None
    request = session.request_firmware_update(board, confirmed_needs_lvp=before.needs_lvp)
    figure(f'{board}_request', str(request))
    check(
        f'{board}: the request names the build the offer would install',
        request.build == before.package_build,
        request,
    )
    return before


def _hardware_session():
    from _lumascope.modules.path_utils import get_source_root
    from _lumascope.modules.scope_session import ScopeSession

    root = get_source_root()
    current = root / 'data' / 'current.json'
    if not current.is_file():
        print(f'REFUSED: no {current}: start LumaViewPro once on this machine first.', flush=True)
        sys.exit(2)
    return ScopeSession.create(
        ScopeSession.load_user_settings(str(root)),
        installation_path=str(root),
        engineering_mode=True,
    )


def _simulated_session():
    session, _live = make_session(
        'probe_firmware_update',
        microscope='LS850',
        simulator_tier='firmware',
        simulator_firmware='5.0',
        simulator_led_firmware='5.0',
    )
    return session


def _updated(session, board, before):
    """The install on a real board: its outcome, and what the board states after it."""
    outcome = session.firmware_update_at_start(board)
    check(
        f'{board}: the install at the next start reports the build installed',
        isinstance(outcome, FirmwareUpdatedNotice) and outcome.build == before.package_build,
        outcome,
    )
    after = _offer(session, board, 'offer_after')
    check(
        f'{board}: the board states the build installed',
        after is not None and after.installed == before.package_build,
        after,
    )
    check(f'{board}: no update waits any more', after is not None and after.waiting is None, after)
    if board == Board.MOTOR:
        drivers = session.scope.diagnostics.motor_info.drivers
        figure('motor_drivers', {str(axis): str(found) for axis, found in (drivers or {}).items()})
        check(
            'motor: every motor driver is healthy after the update',
            bool(drivers) and not any(found.faults for found in drivers.values()),
            drivers,
        )


def _not_installed(session, board):
    """The simulator's end: the install ran at the start and could not reach a board."""
    outcome = session.firmware_update_at_start(board)
    failure, reason = _SIMULATED_END[board]
    check(
        f'{board}: the install at the next start ran, and the simulated board refused it',
        isinstance(outcome, failure) and outcome.reason == reason,
        outcome,
    )


def update(board):
    banner(f'the {board} board')
    open_session = _hardware_session if HARDWARE else _simulated_session
    first = open_session()
    try:
        if not HARDWARE:
            first.set_engineering_mode(True)
        before = _ask(first, board)
    finally:
        first.shutdown()
    if before is None:
        return
    # The outcome is held for the process until a session takes it.
    firmware.take_updates_at_start()

    second = open_session()
    try:
        figure(f'{board}_update_at_start', repr(second.firmware_update_at_start(board)))
        if HARDWARE:
            _updated(second, board, before)
        else:
            _not_installed(second, board)
    finally:
        second.shutdown()


if __name__ == '__main__':
    boards = _boards()
    try:
        for board in boards:
            update(board)
    except Exception:
        traceback.print_exc()
        check('probe completed without an unexpected raise', False)
    sys.exit(report())
