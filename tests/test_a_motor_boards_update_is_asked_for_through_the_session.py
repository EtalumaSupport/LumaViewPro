# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""A motor board's firmware update is offered, asked for, finished and withdrawn through the session.

The contract is the motor half of the session's ``firmware_offer``,
``request_firmware_update`` and ``withdraw_firmware_update``. The board is
found on USB, whatever its firmware does: by its port, whose listing gives
its chip id, or on the drive its bootloader serves, which gives none. A
scope whose model has no EL-0940 motor board is offered nothing whatever is
on USB (``no_package``), unless an update of it is recorded, which can then
still be withdrawn. Where the board is gone (``board_absent``), two boards
could be meant, or the board there is not the one whose update did not
finish, the offer states the refusal the request raises. An update that
changed its board is, asked for again, finished with what its first try
kept; withdrawn, it is told with where the board's files are.

What the next start does with a request is
``tests/test_a_motor_boards_update_is_finished_or_told_at_the_start.py``'s,
and the LED board's half of these members
``tests/test_a_firmware_update_is_offered_and_asked_for_through_the_session.py``'s.
"""

import contextlib
from dataclasses import replace

import pytest
from starlette.testclient import TestClient

from _lumascope.drivers import firmware_packages
from _lumascope.drivers.board_link import PROTOCOL_VERSIONS, BoardLink
from _lumascope.drivers.exceptions import BoardBootloaderError
from _lumascope.drivers.serial_backend import PYSERIAL
from _lumascope.drivers.sim_wire.backend import MOTOR_DEVICE, MotorBoardSpec, SimWireBackend
from _lumascope.modules.exceptions import (
    FirmwareUpdatedNotice,
    FirmwareUpdateRecordError,
    FirmwareUpdateRefusedError,
)
from _lumascope.modules.lumascope_api import _lumascope, firmware
from _lumascope.modules.lumascope_api.firmware import FirmwareUpdateRequest, needs_lvp
from _lumascope.modules.lumascope_api.simulation import SimulatedScope
from _lumascope.modules.notification_center import Severity, notifications
from _lumascope.modules.scope_parts import Board
from _lumascope.modules.scope_session import ScopeSession
from _lumascope.rest.app import PREFIX, build_app
from tests.board_file_ports.motor_board import OTHER_UID, field_motor_board
from tests.board_file_ports.stub_builds import STUB_BUILD, STUB_UID, stub_package
from tests.settings_fixtures import complete_settings, installation_of_its_own
from tests.test_a_simulated_scope_comes_up_as_a_units_own_config import OEM_NAME, unit_config
from tests.uf2_images import bootloader_drive, runtime_image

_RECORD = 'motor_firmware_update_request.json'


@pytest.fixture
def root():
    yield installation_of_its_own()
    firmware.take_updates_at_start()


@pytest.fixture
def heard():
    """Every outcome of a firmware update the reporter tells, from a notice up."""
    told = []

    def hear(outcome):
        if outcome.category == 'Firmware':
            told.append(outcome)

    notifications.add_listener(hear, min_severity=Severity.NOTICE)
    yield told
    notifications.remove_listener(hear)


@pytest.fixture
def board(file_ports, mounts, no_hardware, monkeypatch, tmp_path):
    """A field motor board on this computer's USB that no driver has taken,
    and the stub build carried for it."""
    package = stub_package('motor')
    package = stub_package(
        'motor', image=runtime_image(tmp_path / 'runtime.uf2', package.micropython)
    )
    monkeypatch.setattr(firmware.firmware_packages, 'read_package', lambda build: package)
    on_usb = field_motor_board(file_ports, mounts, tmp_path)
    monkeypatch.setattr(_lumascope, 'PYSERIAL', on_usb)
    return on_usb


@contextlib.contextmanager
def _session(root, microscope='LS850', **kwargs):
    """A session in engineering mode on ``root``: a real scope's, unless ``kwargs`` say simulated."""
    settings = kwargs.pop('settings', {})
    session = ScopeSession.create(
        complete_settings(microscope=microscope, **settings), installation_path=str(root), **kwargs
    )
    try:
        session.set_engineering_mode(True)
        yield session
    finally:
        session.shutdown()


def _ask(session):
    return session.request_firmware_update(Board.MOTOR, confirmed_needs_lvp=needs_lvp(Board.MOTOR))


def _refused(session):
    """The reason a request is refused for, which nothing is recorded by."""
    waiting = session.scope.firmware.waiting_request(Board.MOTOR)
    with pytest.raises((FirmwareUpdateRefusedError, BoardBootloaderError)) as refused:
        _ask(session)
    assert session.scope.firmware.waiting_request(Board.MOTOR) == waiting
    return refused.value.reason


def _unfinished(root, **over):
    return FirmwareUpdateRequest(
        **{
            'port': None,
            'uid': STUB_UID,
            'build': 'the build before',
            'begun': True,
            'changed': True,
            'backup': root / 'kept',
            **over,
        }
    )


@pytest.mark.slow
@pytest.mark.firmware_tier
def test_an_update_asked_for_is_installed_at_the_next_start(board, root):
    with _session(root) as session:
        offer = session.firmware_offer(Board.MOTOR)
        request = _ask(session)
        waiting = session.firmware_offer(Board.MOTOR).waiting

    with _session(root) as session:
        at_start = session.firmware_update_at_start(Board.MOTOR)
        left = session.firmware_offer(Board.MOTOR)

    assert (offer.board, offer.package_build, offer.refusal) == (Board.MOTOR, STUB_BUILD, None)
    assert (offer.installed, offer.waiting) == (None, None)
    assert request == waiting == FirmwareUpdateRequest(port=None, uid=STUB_UID, build=STUB_BUILD)
    assert isinstance(at_start, FirmwareUpdatedNotice)
    assert board.holds()['main.py'] == stub_package('motor').files['main.py']
    assert (left.waiting, left.update_at_start) == (None, at_start)


def test_a_board_waiting_in_its_bootloader_is_asked_for_with_no_id(board, root):
    board.put_in_its_bootloader()

    with _session(root) as session:
        assert session.firmware_offer(Board.MOTOR).refusal is None
        assert _ask(session) == FirmwareUpdateRequest(port=None, uid=None, build=STUB_BUILD)


def test_a_request_outside_engineering_mode_is_refused_not_released(board, root):
    with _session(root) as session:
        session.set_engineering_mode(False)

        assert session.firmware_offer(Board.MOTOR).refusal.reason == 'not_released'
        assert _refused(session) == 'not_released'


@pytest.mark.parametrize('microscope', ['LS620', 'LS720'])
def test_a_model_with_no_el_0940_motor_board_is_offered_nothing_for_a_pico_on_usb(
    board, root, microscope
):
    """Any Pico running MicroPython lists as the motor board does: one a
    person has plugged in beside a manual scope, or an LS720 whose motors
    are on a TMCM-6110, is not that scope's. An update already recorded is
    offered all the same: a board cut off part way names no model, so the
    one stored may not be its scope's."""
    with _session(root, microscope) as session:
        assert session.firmware_offer(Board.MOTOR) is None
        assert _refused(session) == 'no_package'

        session.scope.firmware.record_request(Board.MOTOR, _unfinished(root))

        assert session.firmware_offer(Board.MOTOR).refusal is None
        assert _ask(session).uid == STUB_UID


def test_a_board_gone_is_offered_as_absent_and_its_recorded_update_can_be_withdrawn(
    board, root, monkeypatch
):
    with _session(root) as session:
        recorded = _ask(session)
        monkeypatch.setattr(board, 'comports', lambda: [])

        offer = session.firmware_offer(Board.MOTOR)
        refused = _refused(session)
        session.withdraw_firmware_update(Board.MOTOR)

        assert (offer.waiting, offer.package_build) == (recorded, STUB_BUILD)
        assert offer.refusal.reason == refused == 'board_absent'
        left = session.firmware_offer(Board.MOTOR)
        assert (left.waiting, left.refusal.reason) == (None, 'board_absent')
        assert _refused(session) == 'board_absent'


def test_with_two_boards_connected_none_is_asked_for_until_an_unfinished_update_says_which(
    board, root
):
    board.others.append(('/dev/cu.other', OTHER_UID))
    with _session(root) as session:
        refusal = session.firmware_offer(Board.MOTOR).refusal
        assert refusal.reason == _refused(session) == 'two_boards'
        assert STUB_UID in str(refusal) and OTHER_UID in str(refusal)

        session.scope.firmware.record_request(Board.MOTOR, _unfinished(root))

        assert session.firmware_offer(Board.MOTOR).refusal is None
        assert _ask(session).uid == STUB_UID


def test_an_unfinished_update_asked_for_again_is_finished_with_what_its_first_try_kept(board, root):
    """The chip id is compared whatever its case: some systems list it in capitals."""
    unfinished = _unfinished(root, uid=STUB_UID.upper())
    with _session(root) as session:
        session.scope.firmware.record_request(Board.MOTOR, unfinished)

        assert session.firmware_offer(Board.MOTOR).waiting == unfinished
        assert _ask(session) == replace(unfinished, begun=False, build=STUB_BUILD)


def test_an_unfinished_update_is_not_asked_for_on_another_board_until_it_is_withdrawn(board, root):
    with _session(root) as session:
        session.scope.firmware.record_request(Board.MOTOR, _unfinished(root, uid=OTHER_UID))

        assert (
            session.firmware_offer(Board.MOTOR).refusal.reason
            == _refused(session)
            == 'another_board_unfinished'
        )
        # Its board may be the one waiting in its bootloader, which states no id.
        board.put_in_its_bootloader()
        assert _ask(session).uid == OTHER_UID

        session.withdraw_firmware_update(Board.MOTOR)
        board.drive.joinpath('runtime.uf2').touch()
        assert _ask(session).uid == STUB_UID


def test_an_update_begun_that_changed_nothing_is_replaced_by_one_for_the_board_there(board, root):
    begun = _unfinished(root, uid=OTHER_UID, changed=False, backup=None)
    with _session(root) as session:
        session.scope.firmware.record_request(Board.MOTOR, begun)

        assert _ask(session) == FirmwareUpdateRequest(port=None, uid=STUB_UID, build=STUB_BUILD)


def test_a_withdrawal_is_told_only_of_an_update_that_changed_its_board(board, root, heard):
    with _session(root) as session:
        _ask(session)
        session.withdraw_firmware_update(Board.MOTOR)
        assert heard == []

        session.scope.firmware.record_request(Board.MOTOR, _unfinished(root))
        session.withdraw_firmware_update(Board.MOTOR)

        assert [n.reason for n in heard] == ['firmware_update_withdrawn']
        assert str(root / 'kept') in heard[0].detail
        assert not (root / _RECORD).exists()


def test_a_record_that_cannot_be_read_is_withdrawn_and_told_since_its_board_may_be_changed(
    board, root, heard
):
    kept = root / 'firmware_backups' / 'motor'
    kept.mkdir(parents=True)
    with _session(root) as session:
        (root / _RECORD).write_text('{not json')
        # The offer reads the record too, and says that it cannot.
        with pytest.raises(FirmwareUpdateRecordError):
            session.firmware_offer(Board.MOTOR)
        heard.clear()

        session.withdraw_firmware_update(Board.MOTOR)

        assert [n.reason for n in heard] == ['firmware_update_withdrawn_unread']
        assert str(kept) in heard[0].detail
        assert session.firmware_offer(Board.MOTOR).waiting is None


@pytest.mark.slow
@pytest.mark.firmware_tier
def test_a_simulated_scope_is_offered_its_own_board_and_never_this_computers(
    root, mounts, tmp_path, monkeypatch
):
    """On a firmware tier the simulated board is on a port of its own, its
    firmware running or not, and an OEM unit's under a name of its own; on
    the fast tier the board is on none."""
    mounts.append(bootloader_drive(tmp_path / 'RPI-RP2'))
    monkeypatch.setattr(
        PYSERIAL, 'comports', lambda: pytest.fail('a port was listed'), raising=False
    )
    tier = {'simulator_tier': 'firmware', 'simulator_firmware': '5.0'}
    dark = SimulatedScope(boards_without_firmware=frozenset({Board.MOTOR}))

    with _session(root, simulate=True, settings=tier) as session:
        stated = session.scope.diagnostics.motor_info.build
        offer = session.firmware_offer(Board.MOTOR)
        assert (offer.installed, offer.refusal) == (stated, None)
        assert stated is not None
    with _session(root, simulate=True, settings=tier, simulated_scope=dark) as session:
        offer = session.firmware_offer(Board.MOTOR)
        assert (offer.installed, offer.refusal) == (None, None)
    oem = SimulatedScope(unit_config=unit_config('XYZ'))
    with _session(root, simulate=True, settings=tier, simulated_scope=oem) as session:
        assert session.scope.diagnostics.motor_info.model == OEM_NAME
        assert session.firmware_offer(Board.MOTOR).refusal is None
    with _session(root, simulate=True) as session:
        assert session.firmware_offer(Board.MOTOR) is None
        assert _refused(session) == 'no_package'


@pytest.mark.slow
@pytest.mark.firmware_tier
def test_over_rest_the_motor_board_is_offered_asked_for_and_withdrawn_by_name(root):
    settings = {
        'simulator_tier': 'firmware',
        'rest_api': {**complete_settings()['rest_api'], 'allow_firmware_update': True},
    }
    asked = {'board': 'motor', 'confirmed_needs_lvp': needs_lvp(Board.MOTOR)}

    with (
        _session(root, simulate=True, settings=settings) as session,
        TestClient(build_app(session)) as client,
    ):

        def waiting():
            answer = client.get(f'{PREFIX}/firmware_offer', params={'board': 'motor'})
            assert answer.status_code == 200, answer.json()
            return answer.json()['waiting']

        before = waiting()
        answer = client.post(f'{PREFIX}/request_firmware_update', json=asked)
        assert answer.status_code == 200, answer.json()
        recorded = waiting()
        client.post(f'{PREFIX}/withdraw_firmware_update', json={'board': 'motor'})

        assert before is None
        assert recorded == answer.json()
        assert recorded['build'] == firmware.read_update_package(Board.MOTOR).build
        assert waiting() is None


@pytest.mark.firmware_tier
def test_the_version_a_motor_update_needs_is_the_first_that_speaks_its_builds_language():
    """The build carried is run, and the version named is the first that
    speaks the language it states."""
    backend = SimWireBackend(MotorBoardSpec('LS850T', frozenset('XYZT'), dialect='5.0'))
    link = BoardLink(backend, MOTOR_DEVICE, '[Motor]')
    try:
        stated = dict(
            pair.split('=', 1) for pair in link.ask('INFO', timeout_s=10.0).values.split()
        )
    finally:
        link.close()

    assert stated['build'] == firmware_packages.read_package(firmware_packages.MOTOR_BUILD).build
    assert needs_lvp(Board.MOTOR) == PROTOCOL_VERSIONS[stated['proto']]
