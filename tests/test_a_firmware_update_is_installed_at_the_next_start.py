# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""A firmware update recorded in one session is installed by the next scope built on that installation.

The contract is `FirmwareAPI._install_at_start`, the step `Lumascope.__init__`
runs right after the scope's instance lock and before any board opens: a
scope takes only a request its own kind recorded, removes the record before
anything else, refuses a request whose build is not the one this LumaViewPro
carries or whose port is not listed, with nothing on the board touched, and
reports the outcome once, holds it for the session that comes up
(`take_updates_at_start`), and comes up after it whatever it was.

The install's own file work on a board is `tests/test_firmware_updater.py`'s,
on the `mpy://` test port: a simulated board refuses a file session, so a
simulated request here ends where the install opens the port.
"""

import pytest
import serial.tools.list_ports as list_ports

from _lumascope.drivers.exceptions import FirmwareUpdateFailedError
from _lumascope.modules.exceptions import FirmwareUpdateRefusedError
from _lumascope.modules.lumascope_api import firmware
from _lumascope.modules.lumascope_api._constants import SimulatorFirmware
from _lumascope.modules.lumascope_api.bring_up import UPDATING_FIRMWARE
from _lumascope.modules.lumascope_api.firmware import FirmwareUpdateRequest
from _lumascope.modules.notification_center import Severity, notifications
from _lumascope.modules.scope_parts import Board
from tests.scope_fakes import build_scope
from tests.settings_fixtures import installation_of_its_own

# The 5.0 LED board on the firmware tier: the simulated scope whose LED board
# states the uid and build a request records.
_FIVE_O = {'simulate': True, 'sim_tier': 'firmware', 'sim_led_firmware': SimulatorFirmware.V5_0}


@pytest.fixture
def heard():
    """Every outcome the reporter tells, from a notice up, and the held one taken after."""
    told = []
    notifications.add_listener(told.append, min_severity=Severity.NOTICE)
    yield told
    notifications.remove_listener(told.append)
    firmware.take_updates_at_start()


def _request_as_a_session_records_it(scope, build=None):
    """The request the session's member records, from what the scope's LED board stated."""
    stated = scope.illumination.board_identity()
    request = FirmwareUpdateRequest(
        port=stated.port,
        uid=stated.uid,
        build=build or firmware.read_update_package(Board.LED).build,
    )
    scope.firmware.record_request(Board.LED, request)
    return request


def _firmware_outcomes(heard):
    return [n for n in heard if n.category == 'Firmware']


@pytest.mark.slow
def test_a_simulated_request_is_taken_once_reported_once_and_held_and_the_scope_comes_up(heard):
    root = installation_of_its_own()
    first = build_scope(**_FIVE_O, installation_path=root)
    _request_as_a_session_records_it(first)
    first.disconnect()

    steps = []
    scope = build_scope(
        **_FIVE_O, installation_path=root, on_progress=lambda _pct, words: steps.append(words)
    )

    # The simulated board refuses a file session, so the install ends at its
    # first stage with nothing on the board changed.
    told = _firmware_outcomes(heard)
    assert [(n.reason, n.title) for n in told] == [('backup_failed', 'Board Firmware Not Updated')]
    held = firmware.take_updates_at_start()[Board.LED]
    assert isinstance(held, FirmwareUpdateFailedError)
    assert held.reason == 'backup_failed'
    assert UPDATING_FIRMWARE[Board.LED] in steps
    assert scope.illumination.board_identity() is not None

    # Taken once: the next start finds no request and says nothing.
    scope.disconnect()
    heard.clear()
    steps.clear()
    build_scope(**_FIVE_O, installation_path=root, on_progress=lambda _pct, w: steps.append(w))
    assert _firmware_outcomes(heard) == []
    assert firmware.take_updates_at_start() == {}
    assert UPDATING_FIRMWARE[Board.LED] not in steps


@pytest.mark.slow
def test_a_request_whose_build_is_not_the_one_carried_is_refused_package_changed(heard):
    root = installation_of_its_own()
    first = build_scope(**_FIVE_O, installation_path=root)
    _request_as_a_session_records_it(first, build='another-build')
    first.disconnect()

    build_scope(**_FIVE_O, installation_path=root)

    assert [n.reason for n in _firmware_outcomes(heard)] == ['package_changed']
    held = firmware.take_updates_at_start()[Board.LED]
    assert isinstance(held, FirmwareUpdateRefusedError)
    assert held.reason == 'package_changed'


def test_a_simulated_scope_with_no_led_board_port_ends_a_request_board_absent(heard):
    """The fast tier's LED board is its driver, on no port: nothing lists the recorded one."""
    root = installation_of_its_own()
    recorder = build_scope(simulate=True, installation_path=root)
    recorder.firmware.record_request(
        Board.LED,
        FirmwareUpdateRequest(
            port='simwire:led', uid=None, build=firmware.read_update_package(Board.LED).build
        ),
    )
    recorder.disconnect()

    build_scope(simulate=True, installation_path=root)

    assert [n.reason for n in _firmware_outcomes(heard)] == ['board_absent']
    assert firmware.take_updates_at_start()[Board.LED].reason == 'board_absent'


def test_a_real_scope_leaves_a_simulated_request_and_a_simulated_one_a_real_request(
    heard, no_hardware, monkeypatch
):
    root = installation_of_its_own()
    request = FirmwareUpdateRequest(
        port='/dev/cu.usbmodem1', uid=None, build=firmware.read_update_package(Board.LED).build
    )
    simulated = build_scope(simulate=True, installation_path=root)
    simulated.firmware.record_request(Board.LED, request)
    simulated.disconnect()
    # The real scope's step lists the machine's ports; this machine has none.
    monkeypatch.setattr(list_ports, 'comports', lambda *args, **kwargs: [])

    build_scope(installation_path=root).disconnect()

    assert _firmware_outcomes(heard) == []
    assert firmware.take_updates_at_start() == {}
    build_scope(simulate=True, installation_path=root)
    assert [n.reason for n in _firmware_outcomes(heard)] == ['board_absent']


def test_a_real_request_on_a_port_not_listed_ends_board_absent_inside_the_lock(
    heard, no_hardware, monkeypatch
):
    """The step runs under the constructor's one take of the lock: the scope
    comes up after it, and gives the lock back at its disconnect, so the next
    real scope in this process is built."""
    root = installation_of_its_own()
    monkeypatch.setattr(list_ports, 'comports', lambda *args, **kwargs: [])
    recorder = build_scope(installation_path=root)
    recorder.firmware.record_request(
        Board.LED,
        FirmwareUpdateRequest(
            port='/dev/cu.usbmodem1', uid=None, build=firmware.read_update_package(Board.LED).build
        ),
    )
    recorder.disconnect()

    scope = build_scope(installation_path=root)

    assert [n.reason for n in _firmware_outcomes(heard)] == ['board_absent']
    assert firmware.take_updates_at_start()[Board.LED].reason == 'board_absent'
    scope.disconnect()
    build_scope(installation_path=root).disconnect()
    assert len(_firmware_outcomes(heard)) == 1


def test_a_record_that_cannot_be_read_as_a_request_is_reported_removed_and_the_scope_comes_up(
    heard,
):
    root = installation_of_its_own()
    (root / 'firmware_update_request_simulated.json').write_text('{not json')

    scope = build_scope(simulate=True, installation_path=root)

    told = _firmware_outcomes(heard)
    assert len(told) == 1
    assert told[0].severity == Severity.ERROR
    assert not (root / 'firmware_update_request_simulated.json').exists()
    # Built: the constructor returned, the bad record reported rather than raised.
    assert scope.firmware is not None
