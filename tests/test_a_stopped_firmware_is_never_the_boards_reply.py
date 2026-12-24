# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""A field board whose firmware stopped: MicroPython's answer is never the reply.

A field firmware ends when a handler raises (the field motor loop catches
nothing) or a ``0x03`` reaches its loop, and leaves MicroPython's traceback
and prompt where its reply would be. Every read of a field board's reply
judges that (`SerialBoard`'s one judge, asked by both exchanges and the
STIM probe), so a command fails as ``BoardFirmwareStoppedError``,
``'firmware_stopped'``, never returning the traceback as the board's
answer; it is a kind of no reply, so the API holds the LEDs unknown.

Pinned on the firmware tier, a ``0x03`` written to the port the driver holds,
as it reaches a board on the bench (the simulator offers no member that
stops a firmware); the simulator's 1.19.1 prompt answers what follows,
where the bench's sends nothing, so the 1.19.1 shape, the stop seen only
before the write, is scripted from the bench's record. A firmware's own
``ERROR:`` line staying its reply is pinned in
``test_motor_stop_capability_probe.py``.
"""

import pytest

from _lumascope.drivers.exceptions import BoardFirmwareStoppedError
from _lumascope.drivers.motorboard import MotorBoard
from _lumascope.drivers.serial_backend import EL0940_MOTOR_USB_ID
from _lumascope.drivers.serialboard import SerialBoard, Unanswered
from _lumascope.modules.exceptions import ScopeDisconnectFailedError
from _lumascope.modules.lumascope_api.illumination import LedState
from _lumascope.modules.scope_session import ScopeSession
from tests.motorconfig_fixtures import SHIPPED_MOTOR_DEFAULTS
from tests.scripted_port import LED_PID, LED_VID, ScriptedBackend, ScriptedLink
from tests.settings_fixtures import complete_settings
from tests.wire_boards import led_on_the_wire, motor_on_the_wire

# What a field firmware wrote as a 0x03 ended it on the simulator's 1.19.1
# runtime, its last frame and the runtime's banner shortened.
_ENDED_BY_A_0X03 = (
    b'Traceback (most recent call last):\r\n'
    b'  File "main.py", line 265, in <module>\r\n'
    b'KeyboardInterrupt: \r\n'
    b'MicroPython v1.19.1 on 2022-06-18; Raspberry Pi Pico with RP2040\r\n'
    b'Type "help()" for more information.\r\n'
    b'>>> '
)


def _stop_the_firmware(board) -> None:
    """End the board's firmware as a ``0x03`` on the wire does.

    The simulated board holds the write until the interrupt has reached
    its REPL, so the traceback and prompt are on their way when it returns.
    """
    board.driver.write(b'\x03')


@pytest.mark.slow
@pytest.mark.firmware_tier
def test_an_led_board_whose_firmware_stopped_fails_leds_off_and_is_held_unknown():
    """``leds_off`` on a board whose firmware a ``0x03`` ended raises the
    stop, and every address is held unknown: nothing is believed dark that
    was never darkened, and the scope's close says the LEDs were not
    confirmed off."""
    session = ScopeSession.create(
        complete_settings(simulator_tier='firmware', microscope='LS850T'), simulate=True
    )
    try:
        scope = session.scope
        scope.illumination.led_on_by_address(3, 100)
        # The port the session's LED driver holds: the wire the 0x03 travels.
        _stop_the_firmware(scope._led_driver)

        with pytest.raises(BoardFirmwareStoppedError) as raised:
            scope.illumination.leds_off()

        assert raised.value.reason == 'firmware_stopped'
        assert {r.state for r in scope.illumination.led_states} == {LedState.UNKNOWN}
    finally:
        with pytest.raises(ScopeDisconnectFailedError) as closed:
            session.shutdown()
    assert 'firmware_stopped' in [failure.reason for failure in closed.value.failures]


# parametrize-justified: each dialect is its own firmware image on the wire
@pytest.mark.slow
@pytest.mark.firmware_tier
@pytest.mark.parametrize('dialect', ['field', '3.0'])
def test_a_motor_board_whose_firmware_stopped_takes_no_move_and_reports_no_position(dialect):
    """A move and a position read on a motor board whose firmware stopped
    each raise the stop: the first command sees MicroPython's lines waiting
    and is not sent, the next is answered by the prompt."""
    board, _sim = motor_on_the_wire(dialect=dialect)
    _stop_the_firmware(board)

    with pytest.raises(BoardFirmwareStoppedError):
        board.move('Z', 1000)
    with pytest.raises(BoardFirmwareStoppedError):
        board.current_pos_steps('Z')


@pytest.mark.slow
@pytest.mark.firmware_tier
def test_a_multiline_read_and_the_stim_probe_raise_the_stop():
    """The two reads that do not go through ``exchange_command`` judge the
    same: a multi-line read, and the STIM probe, which reads the port
    itself, each raise the stop, asked once and asked again."""
    board, _sim = led_on_the_wire()
    _stop_the_firmware(board)

    for _again in range(2):
        with pytest.raises(BoardFirmwareStoppedError):
            board.exchange_multiline('SELFTEST', timeout=3)
    for _again in range(2):
        with pytest.raises(BoardFirmwareStoppedError):
            board.supports_firmware_stim()


@pytest.mark.slow
@pytest.mark.firmware_tier
def test_a_blocking_led_on_does_not_ask_a_stopped_firmware_again():
    """``led_on(block=True)`` asks again only on a dropped reply: against a
    stopped firmware it raises at its first exchange."""
    board, _sim = led_on_the_wire()
    _stop_the_firmware(board)
    with pytest.raises(BoardFirmwareStoppedError):
        board.leds_off()  # takes what the stop wrote before any write

    with pytest.raises(BoardFirmwareStoppedError):
        board.led_on(1, 100, block=True)

    assert board.driver.written.count(b'LED1_100\n') == 1


def test_a_stop_seen_before_the_write_is_not_sent():
    """On MicroPython 1.19.1 the prompt sends nothing: what the firmware
    wrote as it ended is waiting before the next command and nothing comes
    after it. The command fails as the stop and is never written."""
    # a stand-in by design: the bench's 1.19.1 prompt is silent where the
    # simulator's answers, so its shape is scripted from the bench's record.
    link = ScriptedLink({'INFO': ['Firmware:     2024-06-05ESWEA']})
    board = SerialBoard(LED_VID, LED_PID, '[Test]', backend=ScriptedBackend(link))
    board.connect()
    board.driver.arrive(_ENDED_BY_A_0X03)

    with pytest.raises(BoardFirmwareStoppedError) as raised:
        board.exchange_command('LEDS_OFF')

    assert 'KeyboardInterrupt:' in raised.value.written
    assert 'LEDS_OFF' not in link.commands()


def test_a_firmware_that_ends_during_the_connect_is_no_firmware():
    """A field motor firmware that answers ``INFO`` and whose ``FULLINFO``
    handler raises runs no firmware once it has: the connect closes the
    board as ``no_firmware``, never as one that sent nothing."""
    # a stand-in by design: no simulated firmware raises in a handler, so
    # the field motor loop's traceback is scripted.
    link = ScriptedLink(
        {
            'INFO': ['EL-0940-01 Integrated Mainboard Firmware:     2024-09-10'],
            'FULLINFO': [
                'Traceback (most recent call last):',
                '  File "main.py", line 731, in <module>',
                'MemoryError: memory allocation failed',
            ],
        }
    )
    board = MotorBoard(
        motorconfig_defaults=SHIPPED_MOTOR_DEFAULTS,
        backend=ScriptedBackend(link, *EL0940_MOTOR_USB_ID),
    )

    assert board.unanswered is Unanswered.NO_FIRMWARE
    assert not board.is_connected()
