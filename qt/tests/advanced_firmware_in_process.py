# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The Firmware section of Advanced Settings over a simulated scope whose two boards are each on a port of its own.

In engineering mode each board has a line saying what an update would
install and what waits, one Update asks for every board that can be updated
now, and one Withdraw withdraws every update that waits. Outside it there is
no section and no board is looked for. What a request is refused for, and
what the next start does with one, are the API's tests'.

The module enters an installation at import, so it runs in a pytest process
of its own, started by ``test_in_process_checks``.
"""

import qt.testing as testing  # before the API's first import, so its logs go to the installation

_INSTALLATION = testing.make_installation(microscope='LS850', prefix='lvp_qt_firmware_')
testing.enter(_INSTALLATION)

import contextlib  # noqa: E402

import pytest  # noqa: E402

from qt.tests.in_process import advanced_settings, pump_for, pump_until  # noqa: E402

_MOTOR_RECORD = _INSTALLATION.root / 'motor_firmware_update_request_simulated.json'


@pytest.fixture(scope='module', autouse=True)
def _the_installation_goes_with_the_module():
    yield
    _INSTALLATION.remove()


@contextlib.contextmanager
def _dialog(*, engineering=True, microscope='LS850'):
    """The dialog, not yet shown, over a scope with no update waiting; and the outcomes a person is shown."""
    from _lumascope.modules.scope_session import ScopeSession

    settings = ScopeSession.load_user_settings(_INSTALLATION.root)
    settings.update(microscope=microscope, simulator_tier='firmware')
    with advanced_settings(_INSTALLATION, settings) as (app, session, dialog):
        session.set_engineering_mode(engineering)
        shown = []
        session.add_outcome_listener(lambda told: shown.append(told) if told.shown else None)
        try:
            yield app, session, dialog, shown
        finally:
            for board in _boards():
                session.withdraw_firmware_update(board)


def _boards():
    from _lumascope.modules.scope_parts import Board

    return Board.LED, Board.MOTOR


def _open(app, dialog):
    """The section once the dialog is shown and every board is answered."""
    firmware = dialog._firmware
    dialog.show()
    pump_until(app, lambda: not firmware.looking.isVisibleTo(firmware.box))
    return firmware


def _press(app, firmware, button):
    """Press ``button``; back once the press is answered and the boards are read again, with one of the two live."""
    buttons = (firmware.update_button, firmware.withdraw_button)
    assert button.isEnabled()
    button.click()
    assert not any(b.isEnabled() for b in buttons), 'both gray until the press is answered'
    pump_until(app, lambda: any(b.isEnabled() for b in buttons))


def _waiting(session):
    return [board for board in _boards() if session.scope.firmware.waiting_request(board)]


def _unplug_the_led_board(session):
    session.scope.simulation.unplug(_boards()[0])
    # The board finds its cable pulled at its next command.
    session.scope.illumination.leds_off()


def test_outside_engineering_mode_there_is_no_section_and_no_board_is_looked_for(monkeypatch):
    with _dialog(engineering=False) as (app, session, dialog, _shown):
        looked_for = []
        monkeypatch.setattr(session, 'firmware_offer', looked_for.append)
        dialog.show()
        pump_for(app, 0.5)

        assert not dialog._firmware.box.isVisibleTo(dialog)
        assert looked_for == []


def test_one_update_asks_for_both_boards_and_one_withdraw_withdraws_both():
    led, motor = _boards()
    with _dialog() as (app, session, dialog, shown):
        firmware = _open(app, dialog)
        before = {board: line.text() for board, line in firmware.lines.items()}
        for board, words in before.items():
            offer = session.firmware_offer(board)
            assert firmware.lines[board].isVisibleTo(dialog)
            for stated in (offer.installed, offer.package_build, offer.needs_lvp):
                assert stated in words, (board, words)
        assert not firmware.withdraw_button.isEnabled(), 'nothing waits'

        _press(app, firmware, firmware.update_button)
        assert _waiting(session) == [led, motor]
        for line in firmware.lines.values():
            assert 'installs the next time LumaViewPro starts' in line.text()

        _press(app, firmware, firmware.withdraw_button)
        assert _waiting(session) == []
        assert {board: line.text() for board, line in firmware.lines.items()} == before
        assert shown == []


def test_a_board_gone_as_update_is_pressed_stops_both_and_the_next_press_asks_for_the_other():
    led, motor = _boards()
    with _dialog() as (app, session, dialog, shown):
        firmware = _open(app, dialog)
        _unplug_the_led_board(session)
        shown.clear()

        _press(app, firmware, firmware.update_button)
        assert _waiting(session) == []
        assert [told.reason for told in shown] == ['board_absent']
        assert str(session.firmware_offer(led).refusal) in firmware.lines[led].text()

        _press(app, firmware, firmware.update_button)
        assert _waiting(session) == [motor]


def test_a_motor_update_that_did_not_finish_is_stated_and_update_asks_for_it_again():
    from _lumascope.modules.lumascope_api.firmware import FirmwareUpdateRequest

    _led, motor = _boards()
    with _dialog() as (app, session, dialog, _shown):
        session.scope.firmware.record_request(
            motor,
            FirmwareUpdateRequest(
                port=None, uid=None, build='the build before', begun=True, changed=True
            ),
        )
        firmware = _open(app, dialog)
        assert 'did not finish' in firmware.lines[motor].text()
        assert firmware.withdraw_button.isEnabled()

        _press(app, firmware, firmware.update_button)
        assert not session.scope.firmware.waiting_request(motor).begun
        assert 'installs the next time LumaViewPro starts' in firmware.lines[motor].text()


def test_an_update_whose_record_cannot_be_read_is_stated_and_withdraw_removes_it():
    led, motor = _boards()
    with _dialog() as (app, session, dialog, shown):
        _MOTOR_RECORD.write_text('{not json')
        firmware = _open(app, dialog)
        assert 'cannot be read' in firmware.lines[motor].text()
        assert firmware.lines[led].isVisibleTo(dialog), "the other board's line is its own"
        assert [told.reason for told in shown] == ['firmware_update_record_unusable']

        _press(app, firmware, firmware.withdraw_button)
        assert not _MOTOR_RECORD.exists()
        assert session.firmware_offer(motor).package_build in firmware.lines[motor].text()


def test_a_scope_with_no_board_of_ours_has_no_section():
    with _dialog(microscope='LS620') as (app, _session, dialog, shown):
        firmware = _open(app, dialog)

        assert not firmware.box.isVisibleTo(dialog)
        assert shown == []


def test_return_typed_in_a_box_of_the_dialog_never_presses_update():
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest

    with _dialog() as (app, session, dialog, _shown):
        firmware = _open(app, dialog)
        assert firmware.update_button.isEnabled()
        QTest.keyClick(dialog._video_limit, Qt.Key.Key_Return)
        pump_for(app, 0.5)

        assert _waiting(session) == []
