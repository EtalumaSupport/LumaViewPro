# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""Motion P25: LumaViewPro's start on a scope whose X and Y motor driver failed.

The 5.0 motor board checks its driver chips and refuses to drive an axis
whose chip failed. The startup motion then homes Z, is refused X and Y, and
tells the person once, naming the failed driver, the axes left unknown and
the one homed. After it Z knows its position, and every move is refused for
the axes that do not, Z's among them. A home asked for then raises
``HomingFaultError``, ``'driver_fault'``, naming the same axes.

    python tests/capability/motion_p25_a_scope_with_a_failed_motor_driver_starts.py             # simulated
    python tests/capability/motion_p25_a_scope_with_a_failed_motor_driver_starts.py --hardware  # the connected scope

On hardware the motor board's X and Y chip must really have failed. A unit
file that states the unit has no X or Y would hide the fault, so the probe
puts on one that states both, and puts the board's own back at the end, read
back equal. Z homes. Nothing is lit.
"""

import contextlib
import json
import sys
import traceback

from harness import HARDWARE, check, figure, hardware_session, make_session, report

from _lumascope.drivers.board_files import BoardFiles
from _lumascope.drivers.el0940_motorboard import El0940MotorBoard
from _lumascope.drivers.serial_backend import PYSERIAL
from _lumascope.modules.exceptions import AxisStateUnknownError, HomingFaultError
from _lumascope.modules.notification_center import Severity, notifications

UNIT_FILE = 'motorconfig2.json'
Z_UM = 2000.0


def _put(port, data):
    with BoardFiles(PYSERIAL, port, '[P25]') as files:
        files.write(UNIT_FILE, data)
        return files.read(UNIT_FILE) == data


@contextlib.contextmanager
def _a_unit_file_that_states_x_and_y():
    port = next(p.device for p in PYSERIAL.comports() if (p.vid, p.pid) == El0940MotorBoard.USB_ID)
    with BoardFiles(PYSERIAL, port, '[P25]') as files:
        own = files.read(UNIT_FILE)
    stated = json.loads(own)
    stated['Axis Present'].update(X=1, Y=1)
    # Whole numbers the file must state; nothing here drives X or Y by them.
    stated['Axis Offset'].update(X=0, Y=0)
    try:
        check(
            'the unit file stating X and Y is on the board', _put(port, json.dumps(stated).encode())
        )
        yield
    finally:
        check("the board's own unit file is back", _put(port, own))


def _start(session):
    motion = session.scope.motion
    figure('axes', list(session.scope.capabilities.axes))
    told = []
    notifications.add_listener(told.append, min_severity=Severity.WARNING)
    try:
        session.startup_motion()
    finally:
        notifications.remove_listener(told.append)
    figure('told at the start', [f'{t.title}: {t.detail}' for t in told])
    homing = [t for t in told if 'motor driver' in t.detail]
    if check('the start tells the failed driver once', len(homing) == 1, len(homing)):
        said = homing[0].detail
        check('it names X, Y and Z', all(axis in said for axis in ('X', 'Y', 'Z')), said)
    unknown = motion.axes_without_position
    figure('axes without a position', {str(a): str(s) for a, s in unknown.items()})
    check(
        'Z knows its position, X and Y do not', {'X', 'Y'} <= unknown.keys() and 'Z' not in unknown
    )
    try:
        motion.move_z(Z_UM)
        refused = None
    except AxisStateUnknownError as ex:
        refused = ex
    figure('a move of Z', str(refused))
    check(
        'a move of Z is refused, naming X and Y', refused is not None and 'X and Y' in str(refused)
    )
    try:
        motion.home('ALL', restore=False)
        raised = None
    except HomingFaultError as ex:
        raised = ex
    if check('a home asked for raises HomingFaultError', raised is not None):
        check(
            "it is 'driver_fault', X and Y unknown, Z homed",
            (raised.reason, set(raised.axes), set(raised.homed))
            == ('driver_fault', {'X', 'Y'}, {'Z'}),
            (raised.reason, raised.axes, raised.homed),
        )


def main():
    if HARDWARE:
        with _a_unit_file_that_states_x_and_y(), hardware_session(home=False) as (session, _runner):
            _start(session)
        return
    session, _live = make_session(
        'motion_p25', microscope='LS850', simulator_firmware='5.0', simulator_tier='firmware'
    )
    try:
        session.scope.simulation.fail_motor_driver('X', 'uv_cp')
        # The board checks its chips at its boot and when it is asked.
        session.scope.diagnostics.read_motor_drivers()
        _start(session)
    finally:
        session.shutdown()


if __name__ == '__main__':
    try:
        main()
    except Exception:
        traceback.print_exc()
        check('probe completed without an unexpected raise', False)
    sys.exit(report())
