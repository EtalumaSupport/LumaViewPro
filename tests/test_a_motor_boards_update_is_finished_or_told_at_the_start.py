# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""A motor board's firmware update is installed at the next start, and one cut short is told until it finishes.

The contract is the motor half of `FirmwareAPI`'s step in
`Lumascope.__init__`, and what the same start then does with its record. The
record stays through the install: it says the update was begun before the
board is looked for, and that the board was changed, and where its files
are, before anything on it is. It goes when the update succeeds, or fails
with the board as it was. A start that finds one begun installs nothing; it
is forgotten when the board itself states the recorded chip id and build,
and otherwise told, in place of a missing motor board's own words, until the
update is asked for again, which finishes it with what the first try kept.

The update's own work on a board is `tests/test_bootloader.py`'s, and the
LED board's step `tests/test_a_firmware_update_is_installed_at_the_next_start.py`'s.
"""

from dataclasses import replace

import pytest
from serial.tools.list_ports_common import ListPortInfo

from _lumascope.drivers import bootloader
from _lumascope.drivers.exceptions import BoardBootloaderError
from _lumascope.drivers.firmware_packages import FIELD_LED_BUILD, MOTOR_BUILD
from _lumascope.drivers.serial_backend import EL0940_LED_USB_ID, PYSERIAL
from _lumascope.modules.exceptions import (
    FirmwareUpdatedNotice,
    FirmwareUpdateRecordError,
)
from _lumascope.modules.lumascope_api import _lumascope, firmware
from _lumascope.modules.lumascope_api._constants import SimulatorFirmware
from _lumascope.modules.lumascope_api.bring_up import UPDATING_FIRMWARE
from _lumascope.modules.lumascope_api.firmware import FirmwareUpdateRequest
from _lumascope.modules.lumascope_api.simulation import SimulatedScope
from _lumascope.modules.notification_center import Severity, notifications
from _lumascope.modules.scope_init_config import ScopeInitConfig
from _lumascope.modules.scope_parts import Board
from _lumascope.modules.scope_session import ScopeSession
from tests.board_file_ports.motor_board import OTHER_UID, field_motor_board
from tests.board_file_ports.protocol_mpy import RuntimeBoard
from tests.board_file_ports.stub_builds import STUB_BUILD, STUB_UID, stub_package
from tests.scope_fakes import bind_settings_like_a_session, build_scope
from tests.settings_fixtures import complete_settings, installation_of_its_own
from tests.uf2_images import bootloader_drive, runtime_image

ASKED = FirmwareUpdateRequest(port=None, uid=STUB_UID, build=STUB_BUILD)

_UNFINISHED = 'firmware_update_unfinished'


class _PowerCut(BaseException):
    """The computer or the board losing its power: nothing in LumaViewPro
    catches it, so what is on the disk is all the next start has."""


@pytest.fixture
def heard():
    """Every outcome the reporter tells, from a notice up."""
    told = []
    notifications.add_listener(told.append, min_severity=Severity.NOTICE)
    yield told
    notifications.remove_listener(told.append)
    firmware.take_updates_at_start()


@pytest.fixture
def root():
    return installation_of_its_own()


@pytest.fixture
def board(file_ports, mounts, no_hardware, monkeypatch, tmp_path):
    """A field motor board on this computer's USB, and the stub build carried for it."""
    package = stub_package('motor')
    package = stub_package(
        'motor', image=runtime_image(tmp_path / 'runtime.uf2', package.micropython)
    )
    monkeypatch.setattr(firmware.firmware_packages, 'read_package', lambda build: package)
    on_usb = field_motor_board(file_ports, mounts, tmp_path)
    monkeypatch.setattr(_lumascope, 'PYSERIAL', on_usb)
    return on_usb


def _start(root, **kwargs):
    """A real scope's start on ``root``, and its end; the steps it told."""
    steps = []
    build_scope(
        installation_path=root, on_progress=lambda _pct, words: steps.append(words), **kwargs
    ).disconnect()
    return steps


def _record(root, request=None, *, board=Board.MOTOR):
    """``board``'s record on ``root`` for a real scope, once ``request``, if given, is written there."""
    scope = _scope_with_no_step(root)
    if request is not None:
        scope.firmware.record_request(board, request)
    return scope.firmware.waiting_request(board)


def _scope_with_no_step(root):
    """The API over ``root``'s records with no start run on them: what a
    session asks for an update through, without the bring-up."""

    class Scope:
        # A stand-in by design: a scope's start is the subject, and reading
        # a record through one would run it.
        installation_path = root
        _simulated = False

    scope = Scope()
    scope.firmware = firmware.FirmwareAPI(scope)
    return scope


def _reasons(heard):
    return [n.reason for n in heard if n.category == 'Firmware']


@pytest.mark.slow
@pytest.mark.firmware_tier
def test_a_waiting_request_updates_the_board_once_and_its_record_goes(board, root, heard):
    before = board.holds()
    _record(root, ASKED)

    steps = _start(root)

    held = firmware.take_updates_at_start()[Board.MOTOR]
    assert isinstance(held, FirmwareUpdatedNotice)
    assert (held.board, held.build) == (Board.MOTOR, STUB_BUILD)
    assert {p.name: p.read_bytes() for p in (held.backup / 'files').iterdir()} == before
    assert held.backup.is_relative_to(root)
    assert board.holds()['main.py'] == stub_package('motor').files['main.py']
    assert _reasons(heard) == ['firmware_updated']
    assert UPDATING_FIRMWARE[Board.MOTOR] in steps
    assert _record(root) is None

    heard.clear()
    assert UPDATING_FIRMWARE[Board.MOTOR] not in _start(root)
    assert (_reasons(heard), firmware.take_updates_at_start()) == ([], {})


@pytest.mark.firmware_tier
def test_a_cut_update_says_how_far_it_came_and_no_start_goes_on_with_it(
    board, root, heard, monkeypatch
):
    """Cut as the board is looked for, it is as it was; cut as the image is
    copied, it waits in its bootloader and its files are kept."""

    def cut(*args, **kwargs):
        raise _PowerCut

    came_to = {}
    for step in ('update_motor_board', 'copy_runtime'):
        _record(root, ASKED)
        with monkeypatch.context() as patch:
            patch.setattr(bootloader, step, cut)
            with pytest.raises(_PowerCut):
                _start(root)
        held = board.holds()
        came_to[step] = _record(root)

        _start(root)

        assert _record(root) == came_to[step]
        assert board.holds() == held
        assert not board.copied_to
    assert _reasons(heard) == []

    looked_for, copying = came_to['update_motor_board'], came_to['copy_runtime']
    assert (looked_for.begun, looked_for.changed, looked_for.backup) == (True, False, None)
    assert (copying.begun, copying.changed, copying.uid) == (True, True, STUB_UID)
    assert (copying.backup / 'motorconfig2.json').is_file()


@pytest.mark.slow
@pytest.mark.firmware_tier
def test_a_cut_update_asked_for_again_is_finished_with_what_its_first_try_kept(
    board, root, heard, monkeypatch
):
    """The cut left none of the board's own files, so only the unit's file
    the first try kept can bring the unit back."""

    def cut(*args, **kwargs):
        raise _PowerCut

    _record(root, ASKED)
    with monkeypatch.context() as patch:
        patch.setattr(bootloader, 'copy_runtime', cut)
        with pytest.raises(_PowerCut):
            _start(root)
    first = _record(root)
    kept = (first.backup / 'motorconfig2.json').read_bytes()
    for path in board.folder.iterdir():
        path.unlink()

    _record(root, replace(first, begun=False))
    _start(root)

    assert firmware.take_updates_at_start()[Board.MOTOR].backup == first.backup
    assert board.holds() == {**stub_package('motor').files, 'motorconfig2.json': kept}
    assert [path.name for path in first.backup.parent.iterdir()] == [first.backup.name]
    assert _record(root) is None


@pytest.mark.slow
@pytest.mark.firmware_tier
def test_a_failure_keeps_the_record_only_once_the_board_was_changed(
    board, root, heard, monkeypatch
):
    (board.folder / 'lib').mkdir()
    _record(root, ASKED)
    _start(root)
    assert _reasons(heard) == ['board_holds_a_folder']
    assert _record(root) is None

    (board.folder / 'lib').rmdir()
    monkeypatch.setattr(bootloader, 'BOOTLOADER_S', 0.5)
    board.answers_the_call = False
    heard.clear()
    _record(root, ASKED)
    _start(root)

    held = firmware.take_updates_at_start()[Board.MOTOR]
    assert isinstance(held, BoardBootloaderError)
    assert _reasons(heard) == [held.reason] == ['no_bootloader_drive']
    kept = _record(root)
    assert (kept.begun, kept.changed, kept.backup) == (True, True, held.backup)


def test_an_update_whose_board_is_gone_is_refused_and_one_already_changed_stays_unfinished(
    board, root, heard, monkeypatch
):
    monkeypatch.setattr(board, 'comports', lambda: [])
    changed = FirmwareUpdateRequest(
        port=None, uid=STUB_UID, build=STUB_BUILD, changed=True, backup=root / 'kept'
    )
    _record(root, ASKED)
    _start(root)
    gone = _record(root)
    _record(root, changed)
    _start(root)

    assert _reasons(heard) == ['board_absent', 'board_absent']
    assert gone is None
    assert _record(root) == replace(changed, begun=True)


def test_a_request_for_another_build_than_the_one_carried_is_refused_and_goes(board, root, heard):
    _record(root, FirmwareUpdateRequest(port=None, uid=STUB_UID, build='another'))

    _start(root)

    assert _reasons(heard) == ['package_changed']
    assert _record(root) is None


@pytest.mark.firmware_tier
def test_a_change_that_cannot_be_recorded_is_never_made(board, root, heard, monkeypatch):
    before = board.holds()
    _record(root, ASKED)
    write_whole = firmware.write_whole

    def disk_full_at_the_change(path, stated, **kwargs):
        # A stand-in by design: no test fills this computer's disk.
        if stated['changed']:
            raise OSError(28, 'No space left on device')
        write_whole(path, stated, **kwargs)

    monkeypatch.setattr(firmware, 'write_whole', disk_full_at_the_change)
    _start(root)

    held = firmware.take_updates_at_start()[Board.MOTOR]
    assert isinstance(held, FirmwareUpdateRecordError)
    assert held.board is Board.MOTOR
    assert board.holds() == before
    assert not board.sent_to_its_bootloader
    assert _record(root) is None


@pytest.mark.slow
@pytest.mark.firmware_tier
def test_an_led_and_a_motor_request_are_each_installed_and_each_outcome_held(board, root, heard):
    _record(root, ASKED)
    _record(
        root,
        FirmwareUpdateRequest(port='/dev/cu.gone', uid=None, build=STUB_BUILD),
        board=Board.LED,
    )

    _start(root)

    held = firmware.take_updates_at_start()
    assert {each: outcome.reason for each, outcome in held.items()} == {
        Board.LED: 'board_absent',
        Board.MOTOR: 'firmware_updated',
    }


@pytest.mark.slow
@pytest.mark.firmware_tier
def test_one_start_installs_the_led_boards_update_and_the_motor_boards(
    board, root, heard, file_ports, monkeypatch, tmp_path
):
    motor = firmware.read_update_package(Board.MOTOR)
    packages = {MOTOR_BUILD: motor, FIELD_LED_BUILD: stub_package('led')}
    monkeypatch.setattr(firmware.firmware_packages, 'read_package', packages.__getitem__)
    led_folder = tmp_path / 'led'
    led_folder.mkdir()
    (led_folder / 'main.py').write_bytes(b'pass\n')
    file_ports['led'] = RuntimeBoard(led_folder)
    led_port = ListPortInfo('mpy://led', skip_link_detection=True)
    led_port.vid, led_port.pid = EL0940_LED_USB_ID
    motors_listed = board.comports
    monkeypatch.setattr(board, 'comports', lambda: [led_port, *motors_listed()])
    _record(root, ASKED)
    _record(
        root,
        FirmwareUpdateRequest(port='mpy://led', uid=None, build=STUB_BUILD),
        board=Board.LED,
    )

    _start(root)

    held = firmware.take_updates_at_start()
    assert [type(held[each]) for each in (Board.LED, Board.MOTOR)] == [FirmwareUpdatedNotice] * 2
    assert _reasons(heard) == ['firmware_updated'] * 2
    assert (led_folder / 'main.py').read_bytes() == packages[FIELD_LED_BUILD].files['main.py']
    assert board.holds()['main.py'] == motor.files['main.py']


def test_a_simulated_request_never_takes_a_drive_of_this_computers(
    root, heard, mounts, tmp_path, monkeypatch
):
    drive = bootloader_drive(tmp_path / 'RPI-RP2')
    mounts.append(drive)
    monkeypatch.setattr(
        PYSERIAL, 'comports', lambda: pytest.fail('a port was listed'), raising=False
    )
    recorder = build_scope(simulate=True, installation_path=root)
    build = firmware.read_update_package(Board.MOTOR).build
    recorder.firmware.record_request(
        Board.MOTOR, FirmwareUpdateRequest(port=None, uid=None, build=build)
    )
    recorder.disconnect()

    scope = build_scope(simulate=True, installation_path=root)

    assert _reasons(heard) == ['board_absent']
    assert [path.name for path in drive.iterdir()] == ['INFO_UF2.TXT']
    assert scope.firmware.waiting_request(Board.MOTOR) is None


# ---------------------------------------------------------------------------
# What a start does with an update that has not finished
# ---------------------------------------------------------------------------


def _unfinished(backup, **over):
    return replace(ASKED, begun=True, changed=True, backup=backup, **over)


@pytest.mark.slow
@pytest.mark.firmware_tier
def test_an_unfinished_update_is_told_in_place_of_the_missing_motor_boards_words(root, heard):
    """Every start says it, until the update is asked for again or withdrawn.
    A record that cannot be read may name one, so it is told the same way,
    once, and left for a person to withdraw."""

    def session():
        return ScopeSession.create(
            complete_settings(microscope='LS850', simulator_tier='firmware'),
            simulate=True,
            simulated_scope=SimulatedScope(boards_without_firmware=frozenset({Board.MOTOR})),
            installation_path=str(root),
        )

    recorder = build_scope(simulate=True, installation_path=root)
    recorder.firmware.record_request(Board.MOTOR, _unfinished(root / 'kept'))
    recorder.disconnect()
    told = []
    for _ in range(2):
        heard.clear()
        up = session()
        told.append([(n.reason, str(root / 'kept') in n.detail) for n in heard])
        missing = [part.reason for part in up.bring_up_record.missing]
        up.shutdown()

    record = root / 'motor_firmware_update_request_simulated.json'
    record.write_text('{not json')
    heard.clear()
    session().shutdown()

    assert told == [[(_UNFINISHED, True)]] * 2
    assert [n.reason for n in heard] == ['firmware_update_record_unusable']
    assert record.read_text() == '{not json'
    assert missing == ['no_firmware']


def test_a_start_that_finds_nothing_connected_still_tells_the_unfinished_update(
    root, heard, no_hardware
):
    _record(root, _unfinished(None))

    ScopeSession.create(complete_settings(), installation_path=str(root)).shutdown()

    assert _reasons(heard) == [_UNFINISHED]
    assert [n.category for n in heard] == ['Firmware', 'Hardware']


def test_a_record_no_longer_readable_as_the_start_reports_is_told_and_the_start_goes_on(
    root, heard
):
    """The start read it as it was built, so what it holds was fine then."""
    scope = build_scope(simulate=True, sim_model='LS850', installation_path=root)
    settings = bind_settings_like_a_session(scope, **complete_settings(microscope='LS850'))
    scope.firmware.record_request(Board.MOTOR, _unfinished(None))
    record = root / 'motor_firmware_update_request_simulated.json'
    record.write_text('{not json')

    scope.initialize(ScopeInitConfig.from_settings(settings))

    assert _reasons(heard) == ['firmware_update_record_unusable']
    assert record.read_text() == '{not json'


@pytest.mark.slow
@pytest.mark.firmware_tier
def test_an_update_the_board_itself_shows_finished_is_forgotten_and_another_boards_is_not(
    root, heard
):
    def session():
        return ScopeSession.create(
            complete_settings(
                microscope='LS850',
                simulator_tier='firmware',
                simulator_firmware=SimulatorFirmware.V5_0,
            ),
            simulate=True,
            installation_path=str(root),
        )

    def after_a_start(request):
        """What the next start tells of ``request``, and what it leaves recorded."""
        up = session()
        up.scope.firmware.record_request(Board.MOTOR, request)
        up.shutdown()
        heard.clear()
        up = session()
        left = up.scope.firmware.waiting_request(Board.MOTOR)
        up.scope.firmware.withdraw_request(Board.MOTOR)
        up.shutdown()
        return _reasons(heard), left

    up = session()
    stated = up.scope.diagnostics.motor_info
    up.shutdown()
    its_own = _unfinished(None, uid=stated.uid.upper(), build=stated.build)
    another_board = _unfinished(None, uid=OTHER_UID, build=stated.build)
    another_build = _unfinished(None, uid=stated.uid, build='another')

    assert after_a_start(its_own) == ([], None)
    assert after_a_start(another_board) == ([_UNFINISHED], another_board)
    assert after_a_start(another_build) == ([_UNFINISHED], another_build)
