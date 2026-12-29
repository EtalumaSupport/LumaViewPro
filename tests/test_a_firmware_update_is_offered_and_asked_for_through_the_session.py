# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""A firmware update is offered, asked for and withdrawn through the session.

The contract is the session's four members: ``firmware_offer`` answers what
an update of the LED board would install, the request waiting, the install
at this session's start and whether a request would be refused, for the
update itself (``not_released`` outside engineering mode) or for an LED
board that is gone (``board_absent``), and offers nothing (None) on a scope
whose LED is on no serial board, connected or not, and fails
(``InstallationFileError``, naming the file in the system's words) when the
firmware this LumaViewPro carries cannot be read;
``request_firmware_update`` refuses, before it records anything, while
another holds the control session or anything holds the scope, without the
version the board will need confirmed, outside engineering mode, and on
those two scopes (``no_package``, ``board_absent``), and
otherwise records the request for the next start; ``withdraw_firmware_update``
removes it, a record that is no request among them, which fails the offer
(``FirmwareUpdateRecordError``) until then; ``firmware_update_at_start`` is
the outcome of the install the session's scope ran as it was built.

Everything here runs against the simulated scope, whose board refuses a
file session, so a request installed at the next start ends
``backup_failed`` (``tests/test_a_firmware_update_is_installed_at_the_next_start.py``
pins the step itself). A board no firmware runs on is the simulated scope's
``boards_without_firmware``; a board gone is one pulled once the scope is up.
"""

import pytest

from _lumascope.drivers import firmware_packages
from _lumascope.drivers.board_link import PROTOCOL_VERSIONS, BoardLink
from _lumascope.drivers.sim_wire.backend import LED_DEVICE, LedBoardSpec
from _lumascope.modules.exceptions import (
    ControlSessionRefusedError,
    FirmwareUpdateRecordError,
    FirmwareUpdateRefusedError,
    HardwareCommandRefusedError,
    InstallationFileError,
)
from _lumascope.modules.lumascope_api import firmware
from _lumascope.modules.lumascope_api.firmware import FirmwareUpdateRequest, needs_lvp
from _lumascope.modules.lumascope_api.simulation import SimulatedScope
from _lumascope.modules.scope_parts import Board
from _lumascope.modules.scope_session import ScopeSession
from tests.settings_fixtures import complete_settings, installation_of_its_own
from tests.wire_boards import WatchedBackend

# The 5.0 LED board on the firmware tier, which states its build and uid.
_FIVE_O = {'simulator_tier': 'firmware', 'simulator_led_firmware': '5.0'}


def _session(root, **settings) -> ScopeSession:
    return ScopeSession.create(
        complete_settings(microscope='LS850', **settings),
        installation_path=str(root),
        simulate=True,
    )


@pytest.fixture
def root():
    yield installation_of_its_own()
    firmware.take_updates_at_start()


@pytest.fixture
def on_5_0(root):
    session = _session(root, **_FIVE_O)
    yield session
    session.shutdown()


@pytest.mark.slow
def test_the_offer_names_the_build_the_board_states_and_the_one_it_would_install(on_5_0):
    stated = on_5_0.scope.illumination.board_identity()

    offer = on_5_0.firmware_offer(Board.LED)

    assert offer.installed == stated.build
    assert offer.package_build == firmware.read_update_package(Board.LED).build
    assert offer.needs_lvp == needs_lvp(Board.LED)
    assert offer.waiting is None
    assert offer.update_at_start is None


@pytest.mark.firmware_tier
def test_the_version_an_led_update_needs_is_the_first_that_speaks_its_builds_language():
    """The build carried is run, and the version named is the first that speaks
    the language it states."""
    backend = WatchedBackend(
        None, led=LedBoardSpec('LS850T', firmware='5.0', build=firmware_packages.FIELD_LED_BUILD)
    )
    link = BoardLink(backend, LED_DEVICE, '[LED]')
    try:
        stated = dict(
            pair.split('=', 1) for pair in link.ask('INFO', timeout_s=10.0).values.split()
        )
    finally:
        link.close()

    assert needs_lvp(Board.LED) == PROTOCOL_VERSIONS[stated['proto']]


@pytest.mark.slow
def test_the_offer_names_a_field_boards_firmware_by_its_date(root):
    """The field firmware states no version; the person tells it apart by
    its date, not by the API's name for it, ``original``."""
    session = _session(root, simulator_tier='firmware', simulator_led_firmware='field')
    try:
        assert session.firmware_offer(Board.LED).installed == '2024-06-05'
    finally:
        session.shutdown()


@pytest.mark.slow
def test_the_offer_states_not_released_outside_engineering_mode_and_nothing_in_it(on_5_0):
    outside = on_5_0.firmware_offer(Board.LED).refusal
    on_5_0.set_engineering_mode(True)

    assert (outside.reason, outside.board) == ('not_released', Board.LED)
    assert "The LED board's firmware update" in str(outside)
    assert on_5_0.firmware_offer(Board.LED).refusal is None


@pytest.mark.slow
def test_an_unreadable_carried_firmware_fails_the_offer_naming_the_file_in_the_systems_words(
    on_5_0, tmp_path, monkeypatch
):
    """The firmware this LumaViewPro carries is missing: the refusal names the
    file and says what the system said, never Python's rendering of it."""
    monkeypatch.setattr(firmware_packages, 'BUILDS', tmp_path)

    with pytest.raises(InstallationFileError) as failed:
        on_5_0.firmware_offer(Board.LED)

    assert failed.value.file_path == tmp_path / firmware_packages.FIELD_LED_BUILD / 'MANIFEST.json'
    assert 'cannot be read (No such file or directory)' in str(failed.value)
    assert '[Errno' not in str(failed.value)


def test_a_scope_whose_led_is_on_no_serial_board_is_offered_nothing_and_refused_no_package(root):
    """The fast tier's LED board is its driver alone, on no port, as a Classic's is on the camera's USB."""
    session = _session(root)
    try:
        session.set_engineering_mode(True)
        assert session.firmware_offer(Board.LED) is None
        with pytest.raises(FirmwareUpdateRefusedError) as refused:
            session.request_firmware_update(Board.LED, confirmed_needs_lvp=needs_lvp(Board.LED))
        assert refused.value.reason == 'no_package'
    finally:
        session.shutdown()


def test_a_scope_with_no_led_board_to_update_is_offered_nothing_whatever_its_record_holds(root):
    session = _session(root)
    try:
        (root / 'firmware_update_request_simulated.json').write_text('{not json')

        assert session.firmware_offer(Board.LED) is None
    finally:
        session.shutdown()


@pytest.mark.parametrize('camera_present', [True, False])
def test_a_classic_is_offered_no_led_board_update_connected_or_not(root, camera_present):
    """A Classic's LED is on its camera's USB: with nothing plugged in, no
    LED board of it is missing."""
    session = ScopeSession.create(
        complete_settings(microscope='LS620'),
        installation_path=str(root),
        simulate=True,
        simulated_scope=SimulatedScope(camera_present=camera_present),
    )
    try:
        session.set_engineering_mode(True)
        assert session.scope.led_connected is camera_present
        assert session.firmware_offer(Board.LED) is None
        with pytest.raises(FirmwareUpdateRefusedError) as refused:
            session.request_firmware_update(Board.LED, confirmed_needs_lvp=needs_lvp(Board.LED))
        assert refused.value.reason == 'no_package'
    finally:
        session.shutdown()


@pytest.mark.slow
def test_a_led_board_pulled_once_the_scope_is_up_is_offered_as_absent_with_what_waits(on_5_0):
    on_5_0.set_engineering_mode(True)
    waiting = on_5_0.request_firmware_update(Board.LED, confirmed_needs_lvp=needs_lvp(Board.LED))
    on_5_0.scope.simulation.unplug(Board.LED)
    # The board finds its cable pulled at its next command.
    on_5_0.scope.illumination.leds_off()

    offer = on_5_0.firmware_offer(Board.LED)
    with pytest.raises(FirmwareUpdateRefusedError) as refused:
        on_5_0.request_firmware_update(Board.LED, confirmed_needs_lvp=needs_lvp(Board.LED))

    assert (offer.installed, offer.waiting) == (None, waiting)
    assert offer.refusal.reason == refused.value.reason == 'board_absent'


@pytest.mark.slow
@pytest.mark.firmware_tier
def test_a_led_board_no_firmware_runs_on_is_offered_its_update_and_its_port_recorded(root):
    """A board the scope came up without because no firmware runs on it is
    offered as running no firmware, and a request records its port, so the
    next start installs there."""
    session = ScopeSession.create(
        complete_settings(microscope='LS850', simulator_tier='firmware'),
        installation_path=str(root),
        simulate=True,
        simulated_scope=SimulatedScope(boards_without_firmware=frozenset({Board.LED})),
    )
    try:
        session.set_engineering_mode(True)

        offer = session.firmware_offer(Board.LED)
        request = session.request_firmware_update(
            Board.LED, confirmed_needs_lvp=needs_lvp(Board.LED)
        )
    finally:
        session.shutdown()

    assert offer is not None and offer.installed is None
    assert request == FirmwareUpdateRequest(
        port=LED_DEVICE, uid=None, build=firmware.read_update_package(Board.LED).build
    )


@pytest.mark.slow
def test_a_request_records_the_boards_port_uid_and_the_build_carried(on_5_0):
    on_5_0.set_engineering_mode(True)
    stated = on_5_0.scope.illumination.board_identity()

    request = on_5_0.request_firmware_update(Board.LED, confirmed_needs_lvp=needs_lvp(Board.LED))

    assert request == FirmwareUpdateRequest(
        port=stated.port, uid=stated.uid, build=firmware.read_update_package(Board.LED).build
    )
    assert on_5_0.firmware_offer(Board.LED).waiting == request


@pytest.mark.slow
def test_a_withdrawn_request_leaves_none_waiting(on_5_0):
    on_5_0.set_engineering_mode(True)
    on_5_0.request_firmware_update(Board.LED, confirmed_needs_lvp=needs_lvp(Board.LED))

    on_5_0.withdraw_firmware_update(Board.LED)

    assert on_5_0.firmware_offer(Board.LED).waiting is None


@pytest.mark.slow
def test_a_record_that_is_no_request_fails_the_offer_until_it_is_withdrawn(root, on_5_0):
    (root / 'firmware_update_request_simulated.json').write_text('{not json')

    with pytest.raises(FirmwareUpdateRecordError) as failed:
        on_5_0.firmware_offer(Board.LED)
    on_5_0.withdraw_firmware_update(Board.LED)

    assert failed.value.reason == 'firmware_update_record_unusable'
    assert failed.value.board is Board.LED
    assert "The LED board's firmware update" in str(failed.value)
    assert on_5_0.firmware_offer(Board.LED).waiting is None


@pytest.mark.slow
def test_a_request_that_cannot_be_written_fails_naming_its_record(root, on_5_0):
    """A folder where the record goes: the operating system refuses the write."""
    on_5_0.set_engineering_mode(True)
    record = root / 'firmware_update_request_simulated.json'
    record.mkdir()

    with pytest.raises(FirmwareUpdateRecordError) as failed:
        on_5_0.request_firmware_update(Board.LED, confirmed_needs_lvp=needs_lvp(Board.LED))

    assert failed.value.file_path == record


@pytest.mark.slow
def test_a_withdrawal_that_cannot_remove_the_record_fails_naming_it(root, on_5_0):
    record = root / 'firmware_update_request_simulated.json'
    record.mkdir()

    with pytest.raises(FirmwareUpdateRecordError) as failed:
        on_5_0.withdraw_firmware_update(Board.LED)

    assert failed.value.file_path == record


@pytest.mark.slow
def test_a_request_without_the_version_confirmed_is_refused_and_records_nothing(on_5_0):
    on_5_0.set_engineering_mode(True)

    with pytest.raises(FirmwareUpdateRefusedError) as refused:
        on_5_0.request_firmware_update(Board.LED, confirmed_needs_lvp='4.0.0-beta1')

    assert refused.value.reason == 'needs_lvp_not_confirmed'
    assert on_5_0.firmware_offer(Board.LED).waiting is None


@pytest.mark.slow
def test_a_request_outside_engineering_mode_is_refused_not_released(on_5_0):
    with pytest.raises(FirmwareUpdateRefusedError) as refused:
        on_5_0.request_firmware_update(Board.LED, confirmed_needs_lvp=needs_lvp(Board.LED))

    assert refused.value.reason == 'not_released'
    assert on_5_0.firmware_offer(Board.LED).waiting is None


@pytest.mark.slow
def test_a_request_while_the_scope_is_held_is_refused_scope_held(on_5_0):
    on_5_0.set_engineering_mode(True)

    with on_5_0.diagnostic_claim(), pytest.raises(HardwareCommandRefusedError) as refused:
        on_5_0.request_firmware_update(Board.LED, confirmed_needs_lvp=needs_lvp(Board.LED))

    assert refused.value.reason == 'scope_held'
    assert on_5_0.firmware_offer(Board.LED).waiting is None


@pytest.mark.slow
def test_a_request_while_another_holds_control_is_refused_control_session_held(on_5_0):
    on_5_0.set_engineering_mode(True)
    on_5_0.take_control('another client')

    with pytest.raises(ControlSessionRefusedError) as refused:
        on_5_0.request_firmware_update(Board.LED, confirmed_needs_lvp=needs_lvp(Board.LED))

    assert refused.value.reason == 'control_session_held'


@pytest.mark.slow
def test_the_next_session_carries_what_the_install_at_its_start_ended_in(root):
    first = _session(root, **_FIVE_O)
    first.set_engineering_mode(True)
    first.request_firmware_update(Board.LED, confirmed_needs_lvp=needs_lvp(Board.LED))
    first.shutdown()

    second = _session(root, **_FIVE_O)
    try:
        at_start = second.firmware_update_at_start(Board.LED)
        assert at_start.reason == 'backup_failed'
        assert second.firmware_offer(Board.LED).update_at_start is at_start
    finally:
        second.shutdown()
    third = _session(root, **_FIVE_O)
    try:
        assert third.firmware_update_at_start(Board.LED) is None
    finally:
        third.shutdown()
