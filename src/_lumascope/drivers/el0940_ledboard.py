# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.

"""El0940LedBoard -- an EL-0940 LED board running the 5.0 firmware.

The board speaks the 5.0 language through `board_link`; the field firmware
on the same hardware speaks another through `ledboard`. A board is this
driver's when its ``INFO`` says ``board=led`` in a version of the language
known here.

The board states its own limits: how many channels it drives, the most one
is driven at and the most it drives across all of them are read from
``INFO`` at connect and written nowhere here.

A light is one exchange. ``ON`` and ``OFF`` are answered when the DAC is
written, so the reply is the acknowledgement and nothing is polled after
it. The board refuses a light past a limit itself; the API judges both
limits before it writes, so a refusal from the board means the two
disagree.

The driver holds no LED state: which address is lit is `IlluminationAPI`'s
store.
"""

from __future__ import annotations

import logging
import math
import time
from typing import ClassVar, NamedTuple

from _lumascope.drivers.board_link import LinkedBoard, key_values
from _lumascope.drivers.exceptions import BoardPortFailedError, BoardReplyUnreadableError
from _lumascope.drivers.protocols import (
    LedSelftestChannelNow,
    LedSelftestNow,
    LedSenseNow,
    LedStateNow,
    SerialIdentity,
)
from _lumascope.drivers.registry import led_registry
from _lumascope.drivers.serial_backend import EL0940_LED_USB_ID, PYSERIAL, SerialBackend
from _lumascope.lib.led_selftest import LedSelftestFinding

logger = logging.getLogger('LVP.drivers.el0940_ledboard')

# ``READ``'s word for a current past what the board's sense amplifier reads.
_PAST_THE_SENSE = 'over'

# ``STATE``'s words for the ADC: the fitted chip, one that misread every
# channel at the board's start, or another ID.
_ADC_FITTED = ('ok', 'bad')
_ADC_WRONG_ID = 'id:'

# ``STATE``'s word for no job running.
_NO_JOB = 'none'

# ``RESULT TEST``'s words for how a self test ended: at its end, by an
# ``OFF``, and none run since the board's start.
_SELFTEST_DONE = 'done'
_SELFTEST_STOPPED = 'stopped'
_SELFTEST_NONE_RUN = 'none'

# How often the board is asked whether its self test still runs.
SELFTEST_POLL_S = 0.05

# ``I2C SCAN``'s word for a bus on which no device answered.
_NO_ADDRESS = 'none'


def commanded_tenths(mA: float) -> int:
    """The current the 5.0 LED firmware is commanded for a request, in
    tenths of a milliamp, the step ``ON`` reads.

    A request goes to the nearest tenth, a half going up. A request above
    zero but under a tenth goes to one tenth: rounding it to 0 would leave
    a channel dark that was asked to light. 0 stays 0.
    """
    if mA <= 0:
        return 0
    return max(1, math.floor(float(mA) * 10 + 0.5))


def _channels_named(stated: dict[str, str], word: str) -> tuple[int, ...]:
    """The channels ``STATE`` lists under *word*; none when it does not state it.

    Raises:
        ValueError: the list is not channel numbers.
    """
    return tuple(int(channel) for channel in stated[word].split(',')) if word in stated else ()


def _measured_ma(ma: str) -> float | None:
    """A current as the board states one it measured; None for one past what
    it can measure."""
    return None if ma == _PAST_THE_SENSE else float(ma)


def _selftest_channel(stated: dict[str, str]) -> LedSelftestChannelNow:
    """One data line of ``RESULT TEST``.

    Raises:
        KeyError, ValueError: the line is not that shape.
    """
    found = LedSelftestFinding(stated['led'])
    if found is not LedSelftestFinding.FITTED or not stated['set']:
        return LedSelftestChannelNow(found, ())
    return LedSelftestChannelNow(
        found,
        tuple(
            (float(asked), _measured_ma(read))
            for asked, read in zip(stated['set'].split(','), stated['ma'].split(','), strict=True)
        ),
    )


def current_text(tenths: int) -> str:
    """A current as ``ON`` is sent it: whole when it has no tenths."""
    whole, tenth = divmod(tenths, 10)
    return f'{whole}.{tenth}' if tenth else str(whole)


class _Limits(NamedTuple):
    """What ``INFO`` states of the board's lights.

    Attributes:
        channels: How many channels it drives.
        max_ma: The most one channel is driven at, in mA.
        max_total_ma: The most it drives across all its channels, in mA.
    """

    channels: int
    max_ma: int
    max_total_ma: int


# Tried after the field driver, which meets every EL-0940 LED board first,
# and before the Classic's.
@led_registry.register('el0940', priority=90)
class El0940LedBoard(LinkedBoard):
    """The LED board of an EL-0940 running the 5.0 firmware.

    Found, asked and closed as `LinkedBoard` says: it never raises for
    finding none.

    Raises:
        HardwareError: a 5.0 LED board was found and its ``INFO`` did not
            state its channels and limits (``BoardReplyUnreadableError``);
            its port is closed first.
    """

    # The text-command door speaks the field firmware's verbs.
    takes_text_commands: ClassVar[bool] = False

    USB_ID = EL0940_LED_USB_ID
    BOARD_WORD = 'led'
    LABEL = '[LED 5.0   ]'

    def __init__(self, backend: SerialBackend = PYSERIAL):
        # ``INFO`` states the commit the board's files were built from, and
        # no date.
        self.firmware_date: str | None = None
        self._limits: _Limits | None = None

        super().__init__(backend)
        if not self.found:
            return
        try:
            self._limits = _Limits(
                channels=int(self.info['channels']),
                max_ma=int(self.info['max']),
                max_total_ma=int(self.info['total']),
            )
        except (KeyError, ValueError) as ex:
            self.disconnect()
            raise BoardReplyUnreadableError(
                f'INFO: the board stated no channels, max or total: {self.info}',
                in_the_language=True,
            ) from ex
        logger.info(
            f'{self.LABEL} Connected on {self.port}: firmware {self.firmware_version}, '
            f'{self._limits.channels} channels, {self._limits.max_ma} mA a channel, '
            f'{self._limits.max_total_ma} mA a board'
        )

    def _stated(self) -> _Limits:
        """The limits ``INFO`` stated at connect.

        Raises:
            BoardPortFailedError: no board was found, so none stated any.
        """
        if self._limits is None:
            raise BoardPortFailedError('no 5.0 LED board was found to state its limits')
        return self._limits

    # ------------------------------------------------------------------
    # What the board states
    # ------------------------------------------------------------------

    def available_channels(self) -> tuple[int, ...]:
        """The LED addresses this board drives.

        Addresses only: which layer an address lights is the unit's layer
        identity's to say, never the board's.

        Raises:
            BoardPortFailedError: no board was found.
        """
        return tuple(range(self._stated().channels))

    def max_ma(self) -> int:
        """The most one channel is driven at, in mA.

        Raises:
            BoardPortFailedError: no board was found.
        """
        return self._stated().max_ma

    def max_total_ma(self) -> int | None:
        """The most the board drives across all its channels, in mA.

        Raises:
            BoardPortFailedError: no board was found.
        """
        return self._stated().max_total_ma

    def commanded_ma(self, mA: float) -> float:
        return commanded_tenths(mA) / 10

    def supports_firmware_stim(self) -> bool:
        """Whether a pulse train can be started here: never, since this
        driver starts none, whatever verbs the board lists. A yes would show
        stimulation controls that send nothing."""
        return False

    def serial_identity(self) -> SerialIdentity | None:
        """The port, and the build and chip ``INFO`` stated at connect;
        None once disconnected, the port and answer kept for the log."""
        if not self.is_connected():
            return None
        return SerialIdentity(self.port, self.info.get('build'), self.info.get('uid'))

    @property
    def calibrated(self) -> bool:
        """Whether the board took its calibration file at its start."""
        return self.info.get('cal') == '1'

    def read_led_current(self, channel: int) -> LedSenseNow:
        """A channel's current and its LED's cathode, measured now, one
        conversion each.

        Raises:
            BoardReportedError: ``NOT_PRESENT``, the board's ADC did not
                identify itself; ``HW_ERROR``, it failed this read, or it
                misread this channel at the board's start, or the channel's
                calibration is judged wrong; ``RANGE``, a channel the board
                does not have.
            BoardReplyUnreadableError: the reply is not ``READ``'s shape.
            HardwareError: the board did not answer, or its port failed.
        """
        values = self._ask('READ', str(int(channel))).values
        try:
            stated = key_values(values)
            return LedSenseNow(ma=_measured_ma(stated['ma']), cathode_v=float(stated['led_k']))
        except (KeyError, ValueError) as ex:
            raise BoardReplyUnreadableError(
                f'READ: the board answered {values!r}', in_the_language=True
            ) from ex

    def led_state_now(self) -> LedStateNow:
        """The current the board counts on each channel, its ADC and the job
        it runs, from one ``STATE``.

        Raises:
            BoardReplyUnreadableError: the reply is not ``STATE``'s shape.
            HardwareError: the board did not answer, or its port failed.
        """
        values = self._ask('STATE').values
        try:
            stated = key_values(values)
            adc = stated['adc']
            return LedStateNow(
                commanded_ma=tuple(float(ma) for ma in stated['ma'].split(',')),
                wrong_adc_id=None if adc in _ADC_FITTED else int(adc.removeprefix(_ADC_WRONG_ID)),
                misread_channels=_channels_named(stated, 'dark'),
                off_nominal_channels=_channels_named(stated, 'fit'),
                job=None if stated['job'] == _NO_JOB else stated['job'],
            )
        except (KeyError, ValueError) as ex:
            raise BoardReplyUnreadableError(
                f'STATE: the board answered {values!r}', in_the_language=True
            ) from ex

    def run_selftest(self) -> LedSelftestNow:
        """Have the board test its own channels; what it found, once it ended.

        The board darkens every channel, then lights each in turn alone: one
        with an LED at levels up to 500 mA, each read. It goes on answering
        meanwhile, any ``OFF`` ends it, and every channel is dark after it.
        One still running past the bound the board stated is ended.

        Raises:
            BoardReportedError: ``NOT_PRESENT``, the board's ADC did not
                identify itself; ``HW_ERROR``, it misread every channel at
                the board's start; ``BUSY``, a job is running. Nothing was
                lit.
            BoardReplyUnreadableError: a reply is not its verb's shape.
            HardwareError: the board did not answer, or its port failed.
        """
        values = self._ask('TEST').values
        try:
            bound_s = int(key_values(values)['bound_ms']) / 1000
        except (KeyError, ValueError) as ex:
            raise BoardReplyUnreadableError(
                f'TEST: the board answered {values!r}', in_the_language=True
            ) from ex
        deadline = time.monotonic() + bound_s
        past_bound = False
        while self.led_state_now().job is not None:
            if time.monotonic() >= deadline:
                self.leds_off()
                past_bound = True
                break
            time.sleep(SELFTEST_POLL_S)
        channels, ended = self._selftest_result()
        if ended == _SELFTEST_DONE:
            ended_short = None
        elif ended == _SELFTEST_STOPPED and past_bound:
            ended_short = (
                f'still running {bound_s:g} s after it started, the bound the board stated'
            )
        elif ended == _SELFTEST_NONE_RUN:
            # One was started, so the board has started again since.
            ended_short = 'the board restarted'
        else:
            # The board joins its words with a colon.
            ended_short = ended.replace(':', ' ')
        logger.info(f'{self.LABEL} TEST: {ended_short or "ran to its end"}')
        return LedSelftestNow(channels, ended_short)

    def _selftest_result(self) -> tuple[tuple[LedSelftestChannelNow, ...], str]:
        """What the last self test found of each channel, and the board's
        word for how it ended."""
        reply = self._ask('RESULT', 'TEST')
        try:
            stated = [key_values(line) for line in reply.data]
            if [int(line['channel']) for line in stated] != list(self.available_channels()):
                raise ValueError('not a line a channel')
            return tuple(_selftest_channel(line) for line in stated), key_values(reply.values)[
                'ended'
            ]
        except (KeyError, ValueError) as ex:
            raise BoardReplyUnreadableError(
                f'RESULT TEST: the board answered {reply.data!r}, {reply.values!r}',
                in_the_language=True,
            ) from ex

    def scan_i2c(self) -> tuple[int, ...]:
        """The address of each device that answers on the board's I2C bus,
        lowest first, from one ``I2C SCAN``.

        Raises:
            BoardReportedError: ``HW_ERROR``, the bus failed.
            BoardReplyUnreadableError: the reply is not ``I2C SCAN``'s shape.
            HardwareError: the board did not answer, or its port failed.
        """
        values = self._ask('I2C', 'SCAN').values
        try:
            addresses = key_values(values)['addresses']
            if addresses == _NO_ADDRESS:
                return ()
            return tuple(int(address) for address in addresses.split(','))
        except (KeyError, ValueError) as ex:
            raise BoardReplyUnreadableError(
                f'I2C SCAN: the board answered {values!r}', in_the_language=True
            ) from ex

    # ------------------------------------------------------------------
    # The light
    # ------------------------------------------------------------------

    def led_on(self, channel: int, mA: int, block: bool = False, timeout_s: float = 5.0) -> None:
        """Drive a channel at a current; returns once the board has written
        its DAC.

        Args:
            channel: LED address.
            mA: Drive current in milliamps, sent on the board's step of
                0.1 mA; 0 darkens the channel, the board taking no current
                of zero.
            block: Waits for nothing more: the reply is the acknowledgement.
            timeout_s: Unused, for the same reason.

        Raises:
            BoardReportedError: the board refused the light: ``RANGE`` for
                a channel it does not have or a current over the channel's
                limit, ``SAFETY`` for one that would take the board past
                its total. Nothing was written.
            HardwareError: the board did not answer, or its port failed.
        """
        tenths = commanded_tenths(mA)
        if tenths == 0:
            self.led_off(channel)
            return
        self._ask('ON', str(int(channel)), current_text(tenths))

    def led_off(self, channel: int) -> None:
        """Darken a channel.

        Raises:
            BoardReportedError: ``RANGE``, a channel the board does not have.
            HardwareError: the board did not answer, or its port failed.
        """
        self._ask('OFF', str(int(channel)))

    def leds_off(self) -> None:
        """Darken every channel.

        Raises:
            HardwareError: the board did not answer, or its port failed.
        """
        self._ask('OFF')
