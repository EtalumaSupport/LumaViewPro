# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""A build installed on a board is the build the board then runs, or the
caller is told the stage that failed (`firmware_updater.install_led_build`,
`firmware_updater.install_motor_build`); a board restored holds what its
backup held, or the caller is told the stage that failed
(`firmware_updater.restore_board`).

The install runs through mpremote's own code on a real MicroPython
(``mpy://``), which runs the folder's ``main.py`` at its start and after a
restart as a board does. The package installed is a stub: the field LED
build's own command loop and trial marker, with a board module of the
test's in place of the LED board's or the motor board's, whose hardware no
desktop runtime has.
A port that fails at its open is scripted (``scripted://``).
"""

import hashlib
import json
from dataclasses import replace

import pytest
import serial

from _lumascope.drivers import board_files
from _lumascope.drivers.board_files import BoardFiles, stated_by_a_5_0_board
from _lumascope.drivers.exceptions import FirmwareUpdateFailedError
from _lumascope.drivers.firmware_updater import (
    MOTOR_UNIT_FILE,
    TRIED,
    back_up,
    back_up_board,
    install_led_build,
    install_motor_build,
    read_unit_file,
    restore_board,
)
from _lumascope.drivers.serial_backend import PYSERIAL, PyserialBackend
from _lumascope.drivers.unit_file import unit_file_bytes
from tests.board_file_ports.protocol_mpy import RuntimeBoard
from tests.board_file_ports.protocol_scripted import ScriptedBoard
from tests.board_file_ports.stub_builds import STUB_BUILD, STUB_LED, STUB_UID, stub_package

# A unit's file the motor stub takes, as `read_unit_file` gives one.
UNIT = {
    'Axis Present': {'X': 0, 'Y': 0, 'Z': 1, 'T': 0},
    'Z Module': 'EL-1210',
    'Fan': {'HiLo': 'fitted', 'PWM': 'none'},
}
UNIT_FILE = unit_file_bytes(UNIT)


class _FilePorts(PyserialBackend):
    """The production backend, its ports opened by URL: the runtime's port is
    one, and ``serial.Serial`` opens only a device's name."""

    def open(self, **kwargs):
        return serial.serial_for_url(kwargs.pop('port'), **kwargs)


# A field LED firmware: it answers INFO as the field one does and leaves for
# the prompt only on Ctrl-C.
FIELD_MAIN = b"""import sys
while True:
    if sys.stdin.readline().strip() == 'INFO':
        print('Etaluma LED Controller')
        print('Firmware: 2024-02-01')
"""


@pytest.fixture
def board(file_ports, monkeypatch, tmp_path):
    """A real MicroPython with ``tmp_path / 'board'`` as its files, the
    opening's ask of a running firmware at its production bound: the port
    starts the runtime as the session opens it, so its firmware is still
    starting."""
    monkeypatch.setattr(board_files, 'OPENING_ASK_S', 2.0)
    folder = tmp_path / 'board'
    folder.mkdir()
    file_ports['led'] = RuntimeBoard(folder)
    return file_ports['led']


def _files(folder) -> dict[str, bytes]:
    return {path.name: path.read_bytes() for path in sorted(folder.iterdir()) if path.is_file()}


def _field_board(folder) -> dict[str, bytes]:
    """A field LED board as a bench may leave one: its firmware, a source
    copy of a module, a boot.py, a trial's leftovers, a unit's own
    ``main.py.bak``, under a name the install's writes once took for their
    spare, and the board's calibration; what it holds."""
    (folder / 'main.py').write_bytes(FIELD_MAIN)
    (folder / 'led.py').write_bytes(b'# a bench copy of the LED module\n')
    (folder / 'boot.py').write_bytes(b'pass\n')
    (folder / TRIED).write_bytes(b'')
    (folder / 'led.py.tmp').write_bytes(b'half a write')
    (folder / 'main.py.bak').write_bytes(b"the unit's own")
    (folder / 'cal.json').write_text(json.dumps({'1': [60.9, 890]}))
    return _files(folder)


def _install(package=None, *, uid=None, backup_to, port='mpy://led'):
    install_led_build(PYSERIAL, port, package or stub_package(), uid=uid, backup_to=backup_to)


# ---------------------------------------------------------------------------
# An install that ends with the build running
# ---------------------------------------------------------------------------


@pytest.mark.slow
@pytest.mark.firmware_tier
def test_a_field_board_ends_holding_the_build_and_its_own_files_with_everything_backed_up(
    board, tmp_path
):
    """The build's files are on the board and answering: every code file
    that is not the build's is gone, as are the trial's leftovers; the
    unit's own files, its main.py.bak among them, are as they were; and
    the backup holds every file the board held, with a manifest of each."""
    held = _field_board(board.folder)
    package = stub_package()

    _install(package, backup_to=tmp_path / 'backup')

    after = _files(board.folder)
    assert after == {
        **package.files,
        'cal.json': held['cal.json'],
        'main.py.bak': held['main.py.bak'],
    }
    assert _files(tmp_path / 'backup' / 'files') == held
    manifest = json.loads((tmp_path / 'backup' / 'MANIFEST.json').read_text())
    assert set(manifest['files']) == set(held)
    assert manifest['micropython'] == '1.29.0'


@pytest.mark.slow
@pytest.mark.firmware_tier
def test_a_board_on_the_build_is_installed_again_over_itself(board, tmp_path):
    """Reinstalling is how a damaged install is repaired: a 5.0 board
    stating the recorded uid takes the build again."""
    _install(backup_to=tmp_path / 'first')

    _install(uid=STUB_UID, backup_to=tmp_path / 'second')

    assert _files(board.folder) == dict(stub_package().files)


@pytest.mark.firmware_tier
def test_a_running_5_0_build_is_entered_by_mpremote_and_its_files_read(board):
    """mpremote's own entry, which failed on the bench with ``could not
    enter raw repl`` while the 5.0 loop caught Ctrl-C, takes a board whose
    build is running: the session keeps the build's answer to its INFO,
    lists the board's files and reads one whole."""
    package = stub_package()
    for name, data in package.files.items():
        (board.folder / name).write_bytes(data)

    with BoardFiles(PYSERIAL, 'mpy://led', '[Test]') as files:
        opened = stated_by_a_5_0_board(files.opened)
        names = files.names()
        read = files.read('build_id.py')

    assert opened['build'] == STUB_BUILD
    assert set(names) == set(package.files)
    assert read == package.files['build_id.py']


# ---------------------------------------------------------------------------
# Refused before anything on the board changes
# ---------------------------------------------------------------------------


@pytest.mark.slow
@pytest.mark.firmware_tier
@pytest.mark.parametrize(
    'recorded',
    ['0000000000000000', None],
    ids=['another-uid', 'recorded-as-field'],
)
def test_a_5_0_board_that_is_not_the_one_recorded_is_refused_with_nothing_changed(
    board, tmp_path, recorded
):
    _install(backup_to=tmp_path / 'first')
    before = _files(board.folder)

    with pytest.raises(FirmwareUpdateFailedError) as told:
        _install(uid=recorded, backup_to=tmp_path / 'second')

    assert told.value.reason == 'not_the_board_asked'
    assert _files(board.folder) == before
    assert not (tmp_path / 'second').exists()


@pytest.mark.firmware_tier
def test_a_runtime_of_another_mpy_format_is_refused_with_nothing_changed(board, tmp_path):
    held = _field_board(board.folder)
    package = stub_package()

    with pytest.raises(FirmwareUpdateFailedError) as told:
        _install(replace(package, mpy_version=package.mpy_version + 1), backup_to=tmp_path / 'b')

    assert told.value.reason == 'runtime_not_supported'
    assert _files(board.folder) == held


@pytest.mark.firmware_tier
def test_a_board_holding_a_folder_is_refused_with_nothing_changed(board, tmp_path):
    held = _field_board(board.folder)
    (board.folder / 'lib').mkdir()

    with pytest.raises(FirmwareUpdateFailedError) as told:
        _install(backup_to=tmp_path / 'b')

    assert told.value.reason == 'board_holds_a_folder'
    assert _files(board.folder) == held


@pytest.mark.firmware_tier
def test_a_file_that_reads_back_other_than_the_board_hashed_fails_the_backup_with_nothing_changed(
    board, tmp_path
):
    held = _field_board(board.folder)
    (board.folder / 'main.py.bak').write_bytes(b'CORRUPTME')
    held['main.py.bak'] = b'CORRUPTME'
    board.to_host = (b'CORRUPTME', b'CORRUPTMF')

    with pytest.raises(FirmwareUpdateFailedError) as told:
        _install(backup_to=tmp_path / 'b')

    assert told.value.reason == 'backup_failed'
    assert told.value.backup is None
    assert _files(board.folder) == held


@pytest.mark.firmware_tier
def test_a_backup_folder_the_system_will_not_make_fails_the_backup_in_the_systems_words(
    board, tmp_path
):
    """The refusal says what the system said, never Python's rendering of
    the errno and the full path."""
    held = _field_board(board.folder)
    (tmp_path / 'a file').write_bytes(b'')

    with pytest.raises(FirmwareUpdateFailedError) as told:
        _install(backup_to=tmp_path / 'a file' / 'b')

    assert told.value.reason == 'backup_failed'
    assert '(Not a directory)' in str(told.value)
    assert '[Errno' not in str(told.value)
    assert _files(board.folder) == held


def test_a_port_that_cannot_be_opened_fails_the_backup(file_ports, tmp_path):
    file_ports['held'] = ScriptedBoard(open_fault=serial.SerialException('port busy'))

    with pytest.raises(FirmwareUpdateFailedError) as told:
        _install(backup_to=tmp_path / 'b', port='scripted://held')

    assert told.value.reason == 'backup_failed'
    assert str(told.value).startswith("The LED board's firmware was not updated")
    assert not (tmp_path / 'b').exists()


# ---------------------------------------------------------------------------
# Failed once the install has begun
# ---------------------------------------------------------------------------


@pytest.mark.slow
@pytest.mark.firmware_tier
def test_a_write_the_board_receives_otherwise_fails_the_install_naming_the_backup(board, tmp_path):
    """The board's old main.py is gone before the first module is written,
    so the board starts at its prompt, where a second update reaches it."""
    _field_board(board.folder)
    package = stub_package()
    package = replace(package, files={**package.files, 'led.py': STUB_LED + b'# CORRUPTME\n'})
    board.to_board = (b'CORRUPTME', b'CORRUPTMF')

    with pytest.raises(FirmwareUpdateFailedError) as told:
        _install(package, backup_to=tmp_path / 'b')

    assert told.value.reason == 'install_failed'
    assert told.value.backup == tmp_path / 'b'
    assert str(tmp_path / 'b') in str(told.value)
    assert 'main.py' not in _files(board.folder)


@pytest.mark.slow
@pytest.mark.firmware_tier
def test_a_build_that_raises_as_it_starts_fails_as_not_started(board, tmp_path):
    _field_board(board.folder)
    package = stub_package()
    package = replace(package, files={**package.files, 'main.py': b'import no_such_module\n'})

    with pytest.raises(FirmwareUpdateFailedError) as told:
        _install(package, backup_to=tmp_path / 'b')

    assert told.value.reason == 'firmware_did_not_start'
    assert told.value.backup == tmp_path / 'b'


@pytest.mark.slow
@pytest.mark.firmware_tier
def test_a_build_that_never_answers_fails_as_not_answering(board, tmp_path, monkeypatch):
    monkeypatch.setattr(board_files, 'FIRMWARE_ANSWER_S', 1.0)
    _field_board(board.folder)
    package = stub_package()
    silent = b'import sys\nwhile True:\n    sys.stdin.readline()\n'
    package = replace(package, files={**package.files, 'main.py': silent})

    with pytest.raises(FirmwareUpdateFailedError) as told:
        _install(package, backup_to=tmp_path / 'b')

    assert told.value.reason == 'firmware_did_not_answer'


@pytest.mark.slow
@pytest.mark.firmware_tier
def test_a_firmware_stating_another_build_fails_as_not_the_build_installed(board, tmp_path):
    _field_board(board.folder)

    with pytest.raises(FirmwareUpdateFailedError) as told:
        _install(stub_package(states='0badc0de'), backup_to=tmp_path / 'b')

    assert told.value.reason == 'not_the_build_installed'


@pytest.mark.slow
@pytest.mark.firmware_tier
def test_a_calibration_the_new_firmware_does_not_take_fails_the_install(board, tmp_path):
    _field_board(board.folder)
    (board.folder / 'cal.json').write_bytes(b'not a calibration')

    with pytest.raises(FirmwareUpdateFailedError) as told:
        _install(backup_to=tmp_path / 'b')

    assert told.value.reason == 'calibration_not_taken'


# ---------------------------------------------------------------------------
# A motor board's bring-up: its backup before the erase, then its install
# ---------------------------------------------------------------------------


@pytest.mark.firmware_tier
def test_a_backup_before_an_erase_reads_every_file_in_a_folder_too(board, tmp_path):
    """An erase takes a board's folders with it, so the backup taken before
    it holds their files, each under its path from the root."""
    held = _field_board(board.folder)
    (board.folder / 'lib').mkdir()
    (board.folder / 'lib' / 'extra.py').write_bytes(b'# a library\n')

    with BoardFiles(PYSERIAL, 'mpy://led', '[Test]') as files:
        paths = back_up(files, 'mpy://led', 'motor', tmp_path / 'b')

    assert sorted(paths) == sorted([*held, 'lib/extra.py'])
    assert _files(tmp_path / 'b' / 'files') == held
    assert (tmp_path / 'b' / 'files' / 'lib' / 'extra.py').read_bytes() == b'# a library\n'
    manifest = json.loads((tmp_path / 'b' / 'MANIFEST.json').read_text())
    assert set(manifest['files']) == set(paths)


def test_a_unit_folder_without_its_unit_file_is_refused(tmp_path):
    (tmp_path / 'motorconfig.json').write_text('{}')

    with pytest.raises(FirmwareUpdateFailedError) as told:
        read_unit_file(tmp_path)

    assert told.value.reason == 'no_unit_file'
    assert str(told.value).startswith("The motor board's firmware was not updated")


def test_a_unit_folder_whose_unit_file_the_board_could_not_take_is_refused(tmp_path):
    (tmp_path / MOTOR_UNIT_FILE).write_text(json.dumps({**UNIT, 'Z Module': 'EL-1200'}))

    with pytest.raises(FirmwareUpdateFailedError) as told:
        read_unit_file(tmp_path)

    assert told.value.reason == 'unit_file_refused'
    assert 'EL-1200' in str(told.value)
    assert 'Nothing on the board was changed' in str(told.value)


@pytest.mark.slow
@pytest.mark.firmware_tier
def test_a_bare_motor_board_ends_holding_the_build_and_the_unit_file_alone(board, tmp_path):
    """The unit's folder is a backup's: of its code, markers, other unit
    files and .bak files, only the unit file reaches the board, and the
    running build takes its axes from it."""
    unit = tmp_path / 'unit'
    unit.mkdir()
    (unit / MOTOR_UNIT_FILE).write_bytes(UNIT_FILE)
    for name in ('main.py', 'motor.py', 'trial', 'motorconfig.json', 'motorconfig2.json.bak'):
        (unit / name).write_bytes(b'not for the board')
    package = stub_package('motor')

    install_motor_build(
        _FilePorts(),
        'mpy://led',
        package,
        unit_file=read_unit_file(unit),
        backed_up_to=tmp_path / 'b',
    )

    assert _files(board.folder) == {**package.files, MOTOR_UNIT_FILE: UNIT_FILE}


@pytest.mark.firmware_tier
def test_a_motor_install_that_cannot_begin_says_the_board_was_changed(board, tmp_path):
    """A motor board comes to its install with a MicroPython just copied on,
    so a refusal there never says the board is as it was: another
    MicroPython than the build's, which loads the same .mpy format, and a
    folder in its root. Nothing is written in either."""
    (board.folder / 'motorconfig.json').write_bytes(b'{}')
    package = stub_package('motor')
    refused = {}

    def install(package):
        with pytest.raises(FirmwareUpdateFailedError) as told:
            install_motor_build(
                _FilePorts(),
                'mpy://led',
                package,
                unit_file=UNIT_FILE,
                backed_up_to=tmp_path / 'b',
            )
        refused[told.value.reason] = str(told.value)
        assert told.value.backup == tmp_path / 'b'

    install(replace(package, micropython='v1.19.1'))
    (board.folder / 'lib').mkdir()
    install(package)

    assert set(refused) == {'runtime_not_changed', 'install_not_begun'}
    assert 'MicroPython 1.29.0' in refused['runtime_not_changed']
    assert 'lib' in refused['install_not_begun']
    assert not any('Nothing on the board was changed' in words for words in refused.values())
    assert _files(board.folder) == {'motorconfig.json': b'{}'}


@pytest.mark.slow
@pytest.mark.firmware_tier
def test_a_motor_board_that_runs_the_build_and_cannot_be_used_fails_the_install(board, tmp_path):
    """The build is on the board and answering, and the board drives
    nothing: its unit file was not taken, told in the board's own reason, or
    a motor driver failed its check, told by axis."""
    told = {}
    drivers_failed = json.dumps({**UNIT, 'drivers': 'X:uv_cp,Y:uv_cp'}).encode()
    for unit_file in (b'not a unit file', drivers_failed):
        with pytest.raises(FirmwareUpdateFailedError) as raised:
            install_motor_build(
                _FilePorts(),
                'mpy://led',
                stub_package('motor'),
                unit_file=unit_file,
                backed_up_to=tmp_path / 'b',
            )
        assert raised.value.backup == tmp_path / 'b'
        assert str(raised.value).startswith("The motor board's new firmware is running")
        told[raised.value.reason] = str(raised.value)

    assert set(told) == {'unit_file_not_taken', 'drivers_not_ok'}
    assert 'SAFETY: no axes' in told['unit_file_not_taken']
    assert 'drivers=X:uv_cp,Y:uv_cp' in told['drivers_not_ok']


@pytest.mark.firmware_tier
def test_a_boards_backup_holds_every_file_it_holds_the_unit_file_among_them(board, tmp_path):
    """The tool's backup reads whatever the board holds, where it once read
    a fixed list of names that missed the 5.0 build's unit file; the board
    is as it was after."""
    held = _field_board(board.folder)
    (board.folder / MOTOR_UNIT_FILE).write_bytes(UNIT_FILE)
    held[MOTOR_UNIT_FILE] = UNIT_FILE

    back_up_board(PYSERIAL, 'mpy://led', 'motor', tmp_path / 'b')

    assert _files(tmp_path / 'b' / 'files') == held
    assert _files(board.folder) == held


@pytest.mark.firmware_tier
def test_a_board_at_its_prompt_is_backed_up_and_left_at_its_prompt(board, tmp_path):
    """A board whose firmware is gone or raised sits at MicroPython's
    prompt: the backup reads it, records that nothing answered, and closes
    with the board as it found it, never as a firmware that failed to
    start."""
    (board.folder / 'cal.json').write_bytes(b'a calibration')

    back_up_board(PYSERIAL, 'mpy://led', 'led', tmp_path / 'b')

    assert _files(tmp_path / 'b' / 'files') == {'cal.json': b'a calibration'}
    assert json.loads((tmp_path / 'b' / 'MANIFEST.json').read_text())['answered'] == []
    assert _files(board.folder) == {'cal.json': b'a calibration'}


# ---------------------------------------------------------------------------
# A board put back from a backup, or from a plain folder of files
# ---------------------------------------------------------------------------


def _restore(folder, backup_to, port='mpy://led'):
    return restore_board(PYSERIAL, port, 'led', folder, backup_to)


def _rewrite_manifest(backup, **changed):
    """The backup's manifest with its fields ``changed``, each file's entry
    recomputed from the file as it now is."""
    manifest = json.loads((backup / 'MANIFEST.json').read_text())
    manifest.update(changed)
    manifest['files'] = {
        path.name: {'size': len(data), 'sha256': hashlib.sha256(data).hexdigest()}
        for path in sorted((backup / 'files').iterdir())
        for data in [path.read_bytes()]
    }
    (backup / 'MANIFEST.json').write_text(json.dumps(manifest))


@pytest.mark.slow
@pytest.mark.firmware_tier
def test_a_5_0_board_restored_from_its_updates_backup_holds_exactly_the_field_files(
    board, tmp_path
):
    """The bench's way back from 5.0 to the field firmware: the update's own
    backup put back leaves the board holding what it held before the update,
    and the field firmware the backup recorded answers."""
    held = _field_board(board.folder)
    _install(backup_to=tmp_path / 'update')

    restored = _restore(tmp_path / 'update', tmp_path / 'before_restore')

    assert _files(board.folder) == held
    assert restored.checked
    assert 'Firmware: 2024-02-01' in restored.answered
    assert _files(tmp_path / 'before_restore' / 'files') == dict(stub_package().files) | {
        'cal.json': held['cal.json'],
        'main.py.bak': held['main.py.bak'],
    }


@pytest.mark.firmware_tier
def test_a_backup_whose_file_differs_from_its_manifest_is_refused_with_the_board_untouched(
    board, tmp_path
):
    held = _field_board(board.folder)
    back_up_board(PYSERIAL, 'mpy://led', 'led', tmp_path / 'b')
    (tmp_path / 'b' / 'files' / 'cal.json').write_bytes(b'damaged')
    (board.folder / 'main.py').write_bytes(b'the firmware now')

    with pytest.raises(FirmwareUpdateFailedError) as told:
        _restore(tmp_path / 'b', tmp_path / 'before_restore')

    assert told.value.reason == 'backup_damaged'
    assert 'cal.json' in str(told.value)
    assert _files(board.folder) == held | {'main.py': b'the firmware now'}
    assert not (tmp_path / 'before_restore').exists()


def test_a_folder_holding_a_folder_is_refused_before_any_port_is_opened(file_ports, tmp_path):
    """No port named here exists: a restore that opened one would fail the
    backup instead."""
    (tmp_path / 'plain' / 'lib').mkdir(parents=True)
    (tmp_path / 'plain' / 'main.py').write_bytes(FIELD_MAIN)

    with pytest.raises(FirmwareUpdateFailedError) as told:
        _restore(tmp_path / 'plain', tmp_path / 'b', port='scripted://absent')

    assert told.value.reason == 'folders_not_restored'
    assert not (tmp_path / 'b').exists()


@pytest.mark.slow
@pytest.mark.firmware_tier
def test_a_backup_taken_on_another_micropython_is_refused_with_the_board_untouched(board, tmp_path):
    held = _field_board(board.folder)
    back_up_board(PYSERIAL, 'mpy://led', 'led', tmp_path / 'b')
    _rewrite_manifest(tmp_path / 'b', micropython='1.19.1')

    with pytest.raises(FirmwareUpdateFailedError) as told:
        _restore(tmp_path / 'b', tmp_path / 'before_restore')

    assert told.value.reason == 'runtime_differs'
    assert '1.19.1' in str(told.value)
    assert told.value.backup == tmp_path / 'before_restore'
    assert _files(board.folder) == held


@pytest.mark.slow
@pytest.mark.firmware_tier
def test_a_restored_5_0_board_stating_another_build_fails_as_not_the_firmware_restored(
    board, tmp_path
):
    """A backup whose files start another build than the one its manifest
    recorded answering."""
    _install(backup_to=tmp_path / 'first')
    back_up_board(PYSERIAL, 'mpy://led', 'led', tmp_path / 'b')
    (tmp_path / 'b' / 'files' / 'build_id.py').write_bytes(b"BOARD = 'led'\nBUILD = '0badc0de'\n")
    _rewrite_manifest(tmp_path / 'b')

    with pytest.raises(FirmwareUpdateFailedError) as told:
        _restore(tmp_path / 'b', tmp_path / 'before_restore')

    assert told.value.reason == 'not_the_firmware_restored'
    assert told.value.backup == tmp_path / 'before_restore'


@pytest.mark.slow
@pytest.mark.firmware_tier
def test_a_backup_that_recorded_no_answer_is_restored_and_says_nothing_was_compared(
    board, tmp_path
):
    held = _field_board(board.folder)
    back_up_board(PYSERIAL, 'mpy://led', 'led', tmp_path / 'b')
    _rewrite_manifest(tmp_path / 'b', answered=[])
    (board.folder / 'main.py').write_bytes(b'the firmware now')

    restored = _restore(tmp_path / 'b', tmp_path / 'before_restore')

    assert _files(board.folder) == held
    assert not restored.checked
    assert 'Firmware: 2024-02-01' in restored.answered


@pytest.mark.slow
@pytest.mark.firmware_tier
def test_a_plain_folder_replaces_the_code_and_markers_and_keeps_every_data_file(board, tmp_path):
    """The field LED main.py alone, onto a board on the 5.0 build: the
    build's modules and its trial marker go, the board's data files stay,
    and nothing is compared, a plain folder recording no firmware."""
    _install(backup_to=tmp_path / 'first')
    (board.folder / 'motorconfig.json').write_bytes(b'{"the unit": 1}')
    (board.folder / 'trial').write_bytes(b'')
    plain = tmp_path / 'plain'
    plain.mkdir()
    (plain / 'main.py').write_bytes(FIELD_MAIN)

    restored = _restore(plain, tmp_path / 'before_restore')

    assert _files(board.folder) == {'main.py': FIELD_MAIN, 'motorconfig.json': b'{"the unit": 1}'}
    assert not restored.checked
    assert 'Firmware: 2024-02-01' in restored.answered


@pytest.mark.firmware_tier
def test_a_backup_of_a_board_at_its_prompt_is_restored_to_its_prompt(board, tmp_path):
    """A backup that recorded nothing answering is put back as it was:
    the board ends at its prompt, which is the state asked for, not a
    firmware that failed to start."""
    (board.folder / 'cal.json').write_bytes(b'a calibration')
    back_up_board(PYSERIAL, 'mpy://led', 'led', tmp_path / 'b')
    (board.folder / 'main.py').write_bytes(FIELD_MAIN)

    restored = _restore(tmp_path / 'b', tmp_path / 'before_restore')

    assert _files(board.folder) == {'cal.json': b'a calibration'}
    assert restored.answered == ()
    assert not restored.checked
