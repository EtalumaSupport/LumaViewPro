# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The firmware tool's bring-up and erase refuse what they cannot finish,
an image among it, before they touch a board (`tools.firmware_tools.bring_up`,
`tools.firmware_tools.erase`), its erase stops with nothing erased when no
backup could be taken unless told to go on, its INI push keeps a
backup of what it overwrites (`tools.firmware_tools.cmd_push_ini`), and
it refuses a board whose firmware reads no INI file, and
its ``info`` and ``homing-test`` reach the board through the scope a
Session brings up, whichever firmware the board runs."""

import argparse
import contextlib
import json

import pytest
import serial.tools.list_ports as list_ports
from serial.tools.list_ports_common import ListPortInfo

from _lumascope.drivers import firmware_updater
from _lumascope.drivers.exceptions import BoardBootloaderError, FirmwareUpdateFailedError
from _lumascope.drivers.serial_backend import EL0940_MOTOR_USB_ID, PYSERIAL
from _lumascope.drivers.firmware_packages import MOTOR_BUILD, read_package
from _lumascope.modules.scope_session import ScopeSession
from tests.board_file_ports.protocol_mpy import RuntimeBoard
from tests.board_file_ports.stub_builds import stub_package
from tests.settings_fixtures import complete_settings, installation_of_its_own
from tests.uf2_images import bootloader_drive, erase_image, runtime_image
from tools import firmware_tools

# A motor firmware enough for a file session's ends: it answers INFO.
ANSWERS_INFO = b"""import sys
while True:
    if sys.stdin.readline().strip() == 'INFO':
        print('Etaluma Motor Controller')
        print('Firmware: 2024-02-01')
"""


class _Untouched:
    """A backend that fails the test on any listing or open: a stand-in by
    design, the claim being that nothing reaches a port."""

    def comports(self):
        raise AssertionError('a port was listed')

    def open(self, **kwargs):
        raise AssertionError('a port was opened')

    def open_file_transport(self, port):
        raise AssertionError('a port was opened')


def test_a_unit_folder_without_its_unit_file_is_refused_before_any_board_is_touched(tmp_path):
    (tmp_path / 'unit').mkdir()
    (tmp_path / 'unit' / 'motorconfig.json').write_text('{}')
    said = []

    with pytest.raises(FirmwareUpdateFailedError) as told:
        firmware_tools.bring_up(
            _Untouched(),
            tmp_path / 'unit',
            tmp_path / 'runtime.uf2',
            tmp_path / 'b',
            said.append,
        )

    assert told.value.reason == 'no_unit_file'
    assert said == []
    assert not (tmp_path / 'b').exists()


def test_bring_up_given_the_erase_image_as_its_runtime_is_refused_before_any_board_is_touched(
    tmp_path,
):
    (tmp_path / 'unit').mkdir()
    (tmp_path / 'unit' / 'motorconfig2.json').write_text('{}')
    said = []

    with pytest.raises(BoardBootloaderError) as told:
        firmware_tools.bring_up(
            _Untouched(),
            tmp_path / 'unit',
            erase_image(tmp_path / 'flash_nuke.uf2'),
            tmp_path / 'b',
            said.append,
        )

    assert told.value.reason == 'runtime_not_the_builds'
    assert said == []
    assert not (tmp_path / 'b').exists()


def test_erase_given_a_runtime_as_its_erase_image_is_refused_before_any_board_is_touched(
    tmp_path,
):
    said = []

    with pytest.raises(BoardBootloaderError) as told:
        firmware_tools.erase(
            _Untouched(),
            runtime_image(tmp_path / 'runtime.uf2', read_package(MOTOR_BUILD).micropython),
            tmp_path / 'b',
            said.append,
        )

    assert told.value.reason == 'not_an_erase_image'
    assert said == []
    assert not (tmp_path / 'b').exists()


def _erase(tmp_path, *, without_backup):
    firmware_tools.cmd_erase(
        argparse.Namespace(
            erase_image=str(erase_image(tmp_path / 'nuke.uf2')),
            output=str(tmp_path / 'b'),
            without_backup=without_backup,
        )
    )


def test_erase_of_a_board_no_backup_could_be_taken_of_stops_with_nothing_erased(
    mounts, tmp_path, capsys
):
    # A board already in its bootloader: no session can back it up.
    drive = bootloader_drive(tmp_path / 'RPI-RP2')
    mounts.append(drive)

    with pytest.raises(SystemExit) as ended:
        _erase(tmp_path, without_backup=False)

    assert ended.value.code == 1
    assert not (drive / 'nuke.uf2').exists()
    out = capsys.readouterr().out.splitlines()
    assert any(line.startswith('Nothing was erased') for line in out)
    assert out[-1] == 'No backup was taken.'


def test_erase_without_backup_erases_and_says_none_was_taken(mounts, tmp_path, capsys):
    drive = bootloader_drive(tmp_path / 'RPI-RP2')
    gone = []

    def leaves_once_the_image_lands():
        # The bootrom leaves as it takes the image, and the erased board
        # comes back as its drive.
        if (drive / 'nuke.uf2').exists() and not gone:
            gone.append(True)
            return None
        return drive

    mounts.append(leaves_once_the_image_lands)

    _erase(tmp_path, without_backup=True)

    assert gone
    out = capsys.readouterr().out.splitlines()
    assert any(line.startswith('  erased, waiting in its bootloader') for line in out)
    assert out[-1] == 'No backup was taken.'


def test_an_erase_that_fails_still_ends_saying_whether_a_backup_exists(tmp_path, capsys):
    with pytest.raises(SystemExit):
        firmware_tools.cmd_erase(
            argparse.Namespace(
                erase_image=str(tmp_path / 'mistyped.uf2'),
                output=str(tmp_path / 'b'),
                without_backup=False,
            )
        )

    out = capsys.readouterr().out.splitlines()
    assert out[-2].startswith('ERROR: ')
    assert out[-1] == 'No backup was taken.'


@pytest.fixture
def listed_motor_board(file_ports, monkeypatch, tmp_path):
    """A real MicroPython listed under the motor board's USB identity: the
    listing a stand-in by design, a test port having none."""
    folder = tmp_path / 'board'
    folder.mkdir()
    (folder / 'main.py').write_bytes(ANSWERS_INFO)
    file_ports['motor'] = RuntimeBoard(folder)

    def comports(*args, **kwargs):
        info = ListPortInfo('mpy://motor', skip_link_detection=True)
        info.vid, info.pid = EL0940_MOTOR_USB_ID
        return [info]

    monkeypatch.setattr(list_ports, 'comports', comports)
    return folder


def _push_ini(tmp_path, *, dry_run=False):
    firmware_tools.cmd_push_ini(
        argparse.Namespace(files=['xymotorconfig.ini'], output=str(tmp_path / 'b'), dry_run=dry_run)
    )


@pytest.mark.slow
@pytest.mark.firmware_tier
def test_an_ini_push_backs_up_the_file_it_replaces(listed_motor_board, tmp_path):
    (listed_motor_board / 'xymotorconfig.ini').write_bytes(b"the unit's own settings")

    _push_ini(tmp_path)

    assert (tmp_path / 'b' / 'files' / 'xymotorconfig.ini').read_bytes() == (
        b"the unit's own settings"
    )
    assert (listed_motor_board / 'xymotorconfig.ini').read_bytes() == (
        firmware_tools._LVP_ROOT / 'data' / 'firmware' / 'xymotorconfig.ini'
    ).read_bytes()


def _held(folder) -> dict[str, bytes]:
    return {path.name: path.read_bytes() for path in sorted(folder.iterdir()) if path.is_file()}


@pytest.mark.slow
@pytest.mark.firmware_tier
def test_an_ini_push_to_a_5_0_board_is_refused_with_nothing_written(
    listed_motor_board, tmp_path, capsys
):
    (listed_motor_board / 'main.py').unlink()
    for name, data in stub_package('motor').files.items():
        (listed_motor_board / name).write_bytes(data)
    held = _held(listed_motor_board)

    with pytest.raises(SystemExit) as ended:
        _push_ini(tmp_path)

    assert ended.value.code == 1
    assert 'runs the 5.0 firmware, which reads no INI file' in capsys.readouterr().out
    assert _held(listed_motor_board) == held
    assert _held(tmp_path / 'b' / 'files') == held


# A field motor firmware that answers INFO at its first starts and is
# silent from its third: a board the backup's session found answering,
# still starting when the push's session opens.
SILENT_FROM_ITS_THIRD_START = b"""import sys
try:
    with open('starts') as f:
        starts = int(f.read())
except OSError:
    starts = 0
with open('starts', 'w') as f:
    f.write(str(starts + 1))
while True:
    if sys.stdin.readline().strip() == 'INFO' and starts < 2:
        print('Etaluma Motor Controller')
        print('Firmware: 2024-02-01')
"""


@pytest.mark.slow
@pytest.mark.firmware_tier
def test_an_ini_push_to_a_board_whose_firmware_did_not_answer_is_refused(
    listed_motor_board, tmp_path, capsys
):
    (listed_motor_board / 'main.py').write_bytes(SILENT_FROM_ITS_THIRD_START)

    with pytest.raises(SystemExit) as ended:
        _push_ini(tmp_path)

    assert ended.value.code == 1
    assert 'No firmware answered on the board' in capsys.readouterr().out
    assert not (listed_motor_board / 'xymotorconfig.ini').exists()


def test_an_ini_push_dry_run_says_what_it_would_write_and_lists_no_port(
    monkeypatch, tmp_path, capsys
):
    def comports(*args, **kwargs):
        raise AssertionError('a port was listed')

    monkeypatch.setattr(list_ports, 'comports', comports)

    _push_ini(tmp_path, dry_run=True)

    assert 'Would write xymotorconfig.ini' in capsys.readouterr().out
    assert not (tmp_path / 'b').exists()


@pytest.mark.slow
@pytest.mark.firmware_tier
def test_info_on_a_simulated_5_0_board_prints_its_build_and_moves_nothing(monkeypatch, capsys):
    root = installation_of_its_own()
    (root / 'data' / 'current.json').write_text(
        json.dumps(complete_settings(microscope='LS850T', lvp_lock_port=0))
    )
    monkeypatch.setattr(firmware_tools, 'get_source_root', lambda: root)

    firmware_tools.cmd_info(argparse.Namespace(simulate='5.0'))

    out = capsys.readouterr().out
    assert f'build: {read_package(MOTOR_BUILD).build}' in out
    # No home ran: every axis is still without a position.
    assert 'axes without a position: X, Y, Z, T' in out


@pytest.fixture
def scope_up(monkeypatch, tmp_path):
    """Bring up a simulated LS850T on the given motor firmware, homed, as
    the tool's session: a test's own session in place of the installation's,
    so the test can arm a fault after the startup home."""
    made = []

    def bring_up(firmware, **settings):
        session = ScopeSession.create(
            complete_settings(
                live_folder=str(tmp_path / 'live'),
                microscope='LS850T',
                simulator_tier='firmware',
                simulator_firmware=firmware,
                **settings,
            ),
            simulate=True,
        )
        made.append(session)
        session.startup_motion()

        @contextlib.contextmanager
        def session_on_this_scope(simulate, *, move):
            yield session

        monkeypatch.setattr(firmware_tools, '_session_on_this_scope', session_on_this_scope)
        return session

    yield bring_up
    for session in made:
        session.shutdown()


def _homing_test(axes, cycles=2):
    firmware_tools.cmd_homing_test(
        argparse.Namespace(simulate=None, axes=axes, cycles=cycles, move_between=True)
    )


# parametrize-justified: each firmware is spoken by its own driver.
@pytest.mark.slow
@pytest.mark.firmware_tier
@pytest.mark.parametrize('firmware', ['field', '5.0'])
def test_the_homing_test_moves_away_and_homes_through_the_api(scope_up, capsys, firmware):
    # Put back after a home would hide a home that did not end where it parks.
    scope_up(firmware, motion={'restore_after_home': True})

    _homing_test(['Z', 'T'])

    out = capsys.readouterr().out
    assert '[  1/2] OK' in out
    assert '[  2/2] OK' in out
    assert 'Pass rate: 100.0%' in out


@pytest.mark.slow
@pytest.mark.firmware_tier
def test_a_failed_home_or_move_away_fails_its_cycle_and_the_test_exits_1(scope_up, capsys):
    session = scope_up('5.0')
    session.scope.simulation.fail_home('Z', 'stall')

    with pytest.raises(SystemExit) as ended:
        _homing_test(['Z'], cycles=2)

    assert ended.value.code == 1
    out = capsys.readouterr().out.splitlines()
    first = next(line for line in out if line.startswith('[  1/2]'))
    second = next(line for line in out if line.startswith('[  2/2]'))
    assert 'FAIL' in first and 'Home failed' in first
    # The failed home left Z without a position, so its move-away is refused.
    assert 'FAIL' in second and 'Z move-away' in second


@pytest.mark.slow
@pytest.mark.firmware_tier
def test_the_tool_refuses_a_lone_x_or_y_home(scope_up, capsys):
    # Neither firmware has XHOME or YHOME; the tool used to send one anyway.
    scope_up('field')

    with pytest.raises(SystemExit):
        _homing_test(['X'])

    assert 'X and Y home only together' in capsys.readouterr().out


@pytest.mark.slow
@pytest.mark.firmware_tier
def test_the_boards_own_unit_file_is_the_one_it_holds_else_made_from_its_field_one(
    listed_motor_board,
):
    """A board with neither, or a field file no unit file can be made from,
    is refused, and the board holds what it held after each."""
    told = {}
    field = {
        'Serial Number': 'SN12074',
        'Axis Present': {'X': 0, 'Y': 0, 'Z': 1, 'T': 0},
        'Axis Microsteps per mm / Objective': {'Z': 80630},
    }
    for name, files in {
        'neither': {},
        'unusable': {'motorconfig.json': b'{'},
        'field': {'motorconfig.json': json.dumps(field).encode()},
        'both': {'motorconfig2.json': b'its own'},
    }.items():
        for file, data in files.items():
            (listed_motor_board / file).write_bytes(data)
        held = _held(listed_motor_board)
        try:
            told[name] = firmware_updater.board_unit_file(PYSERIAL, 'mpy://motor')[0]
        except FirmwareUpdateFailedError as refused:
            told[name] = refused.reason
        assert _held(listed_motor_board) == held

    made = json.loads(told.pop('field'))
    assert (made['Serial Number'], made['Z Module']) == ('12074', 'EL-1225')
    assert told == {
        'neither': 'no_unit_file',
        'unusable': 'unit_file_not_made',
        'both': b'its own',
    }
