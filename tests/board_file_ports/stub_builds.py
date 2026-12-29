# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""A 5.0 build a desktop MicroPython runs: the field LED build's own command
loop and trial marker, with a board module of the test's in place of the LED
board's or the motor board's, whose hardware no desktop runtime has. It
answers ``INFO`` as a 5.0 board does."""

from dataclasses import replace

from _lumascope.drivers import firmware_packages
from _lumascope.drivers.firmware_packages import FirmwarePackage

# The stub's build, and the uid the port's `machine` states for its board.
STUB_BUILD = '5ca1ab1e'
STUB_UID = 'e661410353494d01'

# The board module of the stub: it states, as the LED board's does, whether
# it took the calibration in cal.json.
STUB_LED = b"""import json
import commands
try:
    with open('cal.json') as f:
        json.load(f)
    _cal = 1
except (OSError, ValueError):
    _cal = 0
commands.board_info = lambda: 'cal=%d' % _cal
"""

# The board module of the motor stub: it states, as the motor board's does,
# what its check of its motor drivers found, here what the unit file's
# ``drivers`` says, and refuses ``CONFIG`` with its reason when it could not
# take its axes from the file.
STUB_MOTOR = b"""import json
import commands
import wire
try:
    with open('motorconfig2.json') as f:
        _unit = json.load(f)
except (OSError, ValueError):
    _unit = {}


def _config(arguments):
    if 'Axis Present' not in _unit:
        raise wire.Refused(wire.SAFETY, 'no axes')
    return ''


commands.board_info = lambda: 'drivers=' + _unit.get('drivers', 'ok')
commands.TABLE[b'CONFIG'] = _config
"""


def stub_package(board='led', **changed) -> FirmwarePackage:
    """The stub build for ``board``, ``led`` or ``motor``, its fields as
    ``changed`` names them; ``states`` is the build its ``build_id`` states,
    the package's own by default."""
    field = firmware_packages.read_package(firmware_packages.FIELD_LED_BUILD)
    states = changed.pop('states', changed.get('build', STUB_BUILD))
    files = {
        name: data
        for name, data in field.files.items()
        if name not in ('build_id.mpy', 'led.mpy', 'motor.mpy')
    }
    files['build_id.py'] = f"BOARD = '{board}'\nBUILD = '{states}'\n".encode()
    files[f'{board}.py'] = {'led': STUB_LED, 'motor': STUB_MOTOR}[board]
    # A motor build is installed on its own MicroPython alone, the one the
    # test port runs; the LED's on whichever loads its format.
    own = {'led': field, 'motor': firmware_packages.read_package(firmware_packages.MOTOR_BUILD)}
    package = FirmwarePackage(
        board=board,
        build=STUB_BUILD,
        micropython=own[board].micropython,
        mpy_version=field.mpy_version,
        files=files,
    )
    return replace(package, **changed)
