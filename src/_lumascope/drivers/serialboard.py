# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""
SerialBoard -- base class for RP2040-based serial controllers.

Shared infrastructure for LEDBoard and MotorBoard: port discovery,
connect/disconnect, firmware version detection, and serial exchange with
echo handling. A board's files are `board_files`', on a port no driver holds.
"""

import logging
import re
import time
from collections.abc import Iterable
import serial
from enum import Enum
from typing import ClassVar
from _lumascope.lib.log_helpers import logger
from _lumascope.lib.log_helpers import VERBOSE
from _lumascope.lib.profile_trace import TimedLock
import threading

from _lumascope.lib import profile_trace
from _lumascope.drivers import host_clock
from _lumascope.drivers.board_link import is_a_line_of_this_language
from _lumascope.drivers.exceptions import (
    BoardFirmwareStoppedError,
    BoardNoReplyError,
    BoardPortFailedError,
    HardwareError,
)
from _lumascope.drivers.serial_backend import PYSERIAL, SerialBackend

_serial_log = logging.getLogger('LVP.serial')

# What a board's connect meets from the board or its port. Anything else
# raised during a connect is our own defect and leaves as itself.
CONNECT_FAILURES = (HardwareError, serial.SerialException, OSError)


class Unanswered(Enum):
    """Why no firmware answered a board's connect; each value is the
    registry's cause for it (``DriverFallback.cause``)."""

    # Nothing at all came back: the board is hung or its USB bridge is stuck,
    # and only a power cycle brings it back.
    SENT_NOTHING = 'not_responding'
    # The board's MicroPython answered and no firmware did: a new board, a cut
    # install, a ``main.py`` that is missing or raises. A power cycle starts
    # the same nothing again; its firmware has to be installed.
    NO_FIRMWARE = 'no_firmware'


def _reads_as_firmware_error(text: str) -> bool:
    """Whether a board's reply text carries the firmware's own error words."""
    return 'ERROR' in text or 'FAIL' in text or 'exceeds safe' in text


# Every shipped firmware's INFO answer carries this line: the field motor
# board's one line ``<BoardRev> Firmware: <date>``, the 3.0 motor board's
# with its version after it, the field LED board's ``Firmware: <date>``
# among its four. `board_files` reads the same marks.
INFO_ANSWER_MARK = 'Firmware:'

# What MicroPython writes where no firmware is running to take a command. A
# firmware that ends prints its traceback, and the prompt reads a command as
# Python and answers with one; then the prompt itself, read as a stripped
# line. The raw REPL frames its replies with ``\x04``, and in raw paste,
# where a file session cut short leaves a board, it sends ``\x01`` for each
# window and ``\x04`` to end the paste (mpremote's ``raw_paste_write``). No
# field firmware prints a traceback (the 3.0 loops print ``ERROR:`` for what
# they catch) or writes the prompt, either byte or the raw REPL's banner.
REPL_ANSWER_MARKS = (
    'Traceback (most recent call last):',
    '>>>',
    "NameError: name '",
    'raw REPL; CTRL-B to exit',
    '\x04',
    '\x01',
)


def answered_by_a_repl(lines: Iterable[str]) -> bool:
    """Whether a board's answer to a command is MicroPython's, from either
    REPL or a firmware ending, and not a firmware's."""
    return any(mark in line for line in lines for mark in REPL_ANSWER_MARKS)


def lines_in(data: bytes) -> list[str]:
    """The stripped lines of bytes read from a board."""
    return [line.strip() for line in data.decode('utf-8', 'ignore').splitlines()]


def version_and_date_stated(info: str) -> tuple[str | None, str | None]:
    """The version (``3.0.6``, from ``v3.0.6``) and the date
    (``2024-02-01``) an ``INFO`` answer states, each None when it states
    none: the firmwares before 3.0 state a date alone."""
    version = re.search(r'v(\d+\.\d+(?:\.\d+)?)', info)
    date = re.search(r'(\d{4}-\d{2}-\d{2})', info)
    return (version.group(1) if version else None, date.group(1) if date else None)


def _describe_port(port) -> str:
    """One listed serial port: its device, USB VID:PID, description and serial number."""
    usb_id = '-' if port.vid is None else f'{port.vid:04X}:{port.pid:04X}'
    return f'{port.device} (VID:PID {usb_id}, {port.description!r}, SN {port.serial_number})'


class ProtocolVersion(Enum):
    LEGACY = 'legacy'  # All pre-v3.0 firmware (including v2.0 dev builds)
    V3 = 'v3'  # v3.0 JSON Lines protocol


class SerialBoard:
    # Whether the diagnostic door may send it text commands.
    takes_text_commands: ClassVar[bool] = True

    # What this driver's board is called where it is named as another
    # driver's. Each driver states its own: 'a motor board'.
    _board_word: ClassVar[str] = 'a board'

    def __init__(
        self,
        vid,
        pid,
        label,
        timeout=0.1,
        write_timeout=0.1,
        port=None,
        backend: SerialBackend = PYSERIAL,
    ):
        # Threading audit -- TimedLock records acquire-wait + hold time to
        # lock_trace.csv when profile_trace_enabled is set in settings.json
        # (zero overhead when off). The label (`[LED Class ]` / `[XYZ Class ]`)
        # makes per-board contention distinguishable in traces. Validates the
        # 32 ms hold-time comment at src/_lumascope/drivers/motorboard.py:79 across more
        # sessions and surfaces outliers.
        _lock_label = (label or 'SerialBoard').strip(' []') or 'SerialBoard'
        self._lock = TimedLock(threading.RLock(), name=f'SerialBoard._lock.{_lock_label}')
        self._backend = backend
        self._vid = vid
        self._pid = pid
        self._label = label
        self.found = False
        self.port = None
        self.firmware_version = None
        self.firmware_date = None
        self.firmware_responding = False
        # Why the last connect found no firmware to work with, None when one
        # answered. Such a connect closes the port again, and the board reads
        # as unanswered, not as a port another program holds.
        self.unanswered: Unanswered | None = None
        # Running total of non-empty bytes captured by
        # _detect_firmware_version(). _reset_firmware() reads the
        # delta to know whether each detection attempt saw any bytes,
        # which is how it distinguishes "silent board" from "board
        # that responded with garbage."
        self._detect_response_bytes = 0
        # What the board sent across the last connect's reset, all of it.
        self._bytes_heard_at_connect = 0
        self.driver = None
        self._last_error_log_time = 0.0
        self._error_log_interval = 2.0  # seconds between repeated error logs
        self._min_command_interval = 0.0  # seconds; 0 = no rate limit (subclass can override)
        self._last_command_time = 0  # host_clock.steady_ns() of the last command
        self.baudrate = 115200
        self.bytesize = serial.EIGHTBITS
        self.parity = serial.PARITY_NONE
        self.stopbits = serial.STOPBITS_ONE
        self.timeout = timeout
        self.write_timeout = write_timeout
        self.protocol_version = ProtocolVersion.LEGACY
        # Whether the board answered INFO in the 5.0 language: such a board
        # answers none of this driver's other commands.
        self.speaks_5_0 = False
        if port is not None:
            self.port = port
            self.found = True
        else:
            self._find_port()

    def _find_port(self):
        """Search for serial port matching VID/PID."""
        ports = self._backend.comports()
        for port in ports:
            if port.vid == self._vid and port.pid == self._pid:
                self.port = port.device
                self.found = True
                logger.info(f'{self._label} Found device at {_describe_port(port)}')
                return
        # What the OS did list tells "not on USB" apart from a board that
        # enumerated under another VID:PID, as another device, or with no
        # serial ports listed at all.
        listed = '; '.join(_describe_port(port) for port in ports) or 'none'
        logger.info(
            f'{self._label} No device with VID:PID {self._vid:04X}:{self._pid:04X}; '
            f'the OS listed {len(ports)} serial port(s): {listed}'
        )

    # ------------------------------------------------------------------
    # Connection helpers (used by connect)
    # ------------------------------------------------------------------
    def _open_serial(self):
        """Open serial port and create driver."""
        if self.port is None:
            raise BoardPortFailedError(f'No port found for {self._label}')
        try:
            self.driver = self._backend.open(
                port=self.port,
                baudrate=self.baudrate,
                bytesize=self.bytesize,
                parity=self.parity,
                stopbits=self.stopbits,
                timeout=self.timeout,
                write_timeout=self.write_timeout,
            )
        except serial.SerialException:
            # M29: Port may have changed (different USB port) -- re-scan.
            logger.info(f'{self._label} Port {self.port} failed, re-scanning...')
            old_port = self.port
            self.port = None
            self.found = False
            self._find_port()
            if self.port and self.port != old_port:
                logger.info(f'{self._label} Found at new port {self.port}')
                self.driver = self._backend.open(
                    port=self.port,
                    baudrate=self.baudrate,
                    bytesize=self.bytesize,
                    parity=self.parity,
                    stopbits=self.stopbits,
                    timeout=self.timeout,
                    write_timeout=self.write_timeout,
                )
            else:
                raise
        # Log opened-port state so connect diagnostics are visible in serial.log
        # even when nothing else gets logged (e.g. board goes silent before
        # first response). Added for #619 -- "LED board found but totally
        # silent" needs a full diagnostic trail.
        try:
            _serial_log.info(
                f'{self._label} OPEN port={self.port} baud={self.baudrate} '
                f'timeout={self.timeout:.2f}s write_timeout={self.write_timeout:.2f}s '
                f'in_waiting={self.driver.in_waiting}B'
            )
        except Exception as e:
            _serial_log.info(f'{self._label} OPEN port={self.port} (state read failed: {e})')

    def _drain_serial(self):
        """Drain all pending data from the serial buffer.

        Returns the total number of bytes drained. Also logs what was
        drained to serial.log when non-empty -- when a board goes silent
        (#619), knowing WHAT was in the buffer before we threw it away
        is the difference between "stale response to the previous
        command" (board was responding, we just missed it) and "USB
        garbage / boot noise" (port is in a bad state).

        The drained content is logged as repr, truncated to 200 chars
        so boot-output floods don't balloon the log file.
        """
        total = 0
        drained = bytearray()
        for _ in range(50):
            n = self.driver.in_waiting
            if n > 0:
                chunk = self.driver.read(n)
                total += len(chunk)
                drained.extend(chunk)
                time.sleep(0.05)
            else:
                saved = self.driver.timeout
                self.driver.timeout = 0.2
                leftover = self.driver.read(4096)
                self.driver.timeout = saved
                if not leftover:
                    break
                total += len(leftover)
                drained.extend(leftover)
        if total > 0:
            content = bytes(drained)
            snippet = repr(content[:200])
            if len(content) > 200:
                snippet = snippet[:-1] + f'...+{len(content) - 200}B)'
            _serial_log.info(f'{self._label} DRAIN {total}B: {snippet}')
        return total

    def _reset_firmware(self):
        """Ensure firmware is running and detect version.

        Handles all common states the board might be in on connect:
          - Normal operation (main.py running) -- drain stale data, detect
          - Friendly REPL (>>> prompt) -- Ctrl-D soft reset to restart
          - Raw REPL (Thonny left it here) -- Ctrl-B to exit, then Ctrl-D
          - Boot output still arriving -- drain before commands
          - Old firmware with WDT -- Ctrl-D kills WDT timer, so skip it
          - **Silent board (hung firmware / stuck USB hub)** -- sends zero
            bytes across everything. Skip destructive Ctrl-D recovery
            and surface as a hard failure (#619).

        Strategy:
          1. Drain stale buffer, try version detection.
          2. If that fails but we saw SOME bytes (drain content or
             partial INFO response), the board is doing something --
             try full recovery with Ctrl-C/B/D soft reset.
          3. If we've seen ZERO bytes, skip the soft reset path
             entirely (it isn't going to help a board that can't even
             echo garbage) and go straight to a gentle Ctrl-C retry.
          4. If no firmware has answered after all retries, record why in
             ``unanswered``: ``SENT_NOTHING`` when the board never sent a
             byte, ``NO_FIRMWARE`` when its MicroPython did. connect()
             closes the port on either.

        Diagnostic logging (#619): every step is logged to
        serial.log with per-step timing, bytes drained/written, and
        driver state.
        """
        t_total_start = host_clock.steady_ns()
        _serial_log.info(f'{self._label} RESET begin')
        # Reset per-attempt state so reconnect after a power cycle
        # starts fresh instead of carrying over a stale verdict from the
        # previous attempt.
        self.unanswered = None
        self._detect_response_bytes = 0
        # Tracks whether the board has produced ANY bytes during the
        # entire connect sequence. If this stays 0 through all
        # detection attempts, we're dealing with a hung board and the
        # Ctrl-D soft-reset path is not going to help.
        bytes_ever_seen = 0

        # Step 1: Drain stale data from boot or previous session
        t0 = host_clock.steady_ns()
        drained = self._drain_serial()
        bytes_ever_seen += drained
        _serial_log.info(
            f'{self._label} RESET step1 drain: {drained}B in {(host_clock.steady_ns() - t0) / 1e6:.0f}ms'
        )

        # Step 2: Flush board's input buffer -- USB CDC enumeration can
        # leave stale bytes (e.g. \x00) that arrive after our drain and
        # get prepended to the first real command. A blank newline makes
        # the board process (and reject) any partial garbage, clearing
        # its input state.
        self._safe_write(b'\n', context='RESET step2 wake newline')
        time.sleep(0.1)
        t0 = host_clock.steady_ns()
        drained = self._drain_serial()
        bytes_ever_seen += drained
        _serial_log.info(
            f'{self._label} RESET step2 drain: {drained}B in {(host_clock.steady_ns() - t0) / 1e6:.0f}ms'
        )

        # Step 3: Try version detection -- works if firmware is running
        _serial_log.info(
            f'{self._label} RESET step3 detect (in_waiting={self._safe_in_waiting()}B)'
        )
        t0 = host_clock.steady_ns()
        pre_bytes = self._detect_response_bytes
        self._detect_firmware_version()
        bytes_ever_seen += max(0, self._detect_response_bytes - pre_bytes)
        _serial_log.info(
            f'{self._label} RESET step3 detect result: '
            f'responding={self.firmware_responding} '
            f'version={self.firmware_version} '
            f'in {(host_clock.steady_ns() - t0) / 1e6:.0f}ms'
        )
        if self.firmware_responding:
            _serial_log.info(
                f'{self._label} RESET done (step3 ok) total='
                f'{(host_clock.steady_ns() - t_total_start) / 1e6:.0f}ms'
            )
            return  # Firmware running (version may or may not be parseable)

        # Step 4: Soft-reset recovery -- always attempted.
        #
        # We send Ctrl-C / Ctrl-C / Ctrl-B / Ctrl-D regardless of
        # whether any bytes have been seen so far. The reason
        # matters and is not obvious -- an earlier version of this
        # code had a `skip_soft_reset = (bytes_ever_seen == 0)`
        # optimization that bypassed step 4 when no bytes had been
        # seen yet, on the theory "if the board sent nothing, Ctrl-D
        # won't help either." That theory was wrong for an important
        # case, and the skip optimization was reverted.
        #
        # Why we always send Ctrl-D (to recover from a MicroPython
        # REPL state left behind by Thonny or similar tools):
        #
        # A board that appears silent to drain + first INFO detect
        # is NOT necessarily a hung board. The most common benign
        # case is **a board that was just used by Thonny and then
        # disconnected**. Thonny drives MicroPython via raw REPL
        # mode (entered with Ctrl-A), and depending on how the
        # disconnect happened the board can be left in either
        # friendly REPL (`>>>` prompt, idle) or raw REPL (silent,
        # buffered). Either way our first INFO write doesn't reach
        # main.py -- the REPL just echoes it as input.
        #
        # Observed example (2026-04-14, LS850T bench after Thonny
        # connect/disconnect cycle): step 4 drain after Ctrl-D
        # captured 252 bytes containing `>>>` followed by
        # `MPY: soft reboot` and the normal v3.0.9 INFO banner --
        # proving the board was sitting at the friendly-REPL prompt
        # and Ctrl-D triggered the soft reset that restarted
        # main.py. The raw-REPL case produces no echo at all but
        # the same Ctrl-D recovery applies.
        #
        # In both cases, `bytes_ever_seen` stays at 0 during steps
        # 1-3 even though the board is perfectly alive and listening.
        # Sending Ctrl-D is exactly what wakes either REPL state up:
        # it tells MicroPython "soft-reset" -> main.py restarts ->
        # normal operation resumes.
        #
        # The recovery sequence Ctrl-C / Ctrl-C / Ctrl-B / Ctrl-D
        # handles multiple possible pre-startup states:
        #
        #   - Ctrl-C interrupts any in-flight REPL input
        #   - Ctrl-B exits raw REPL back to friendly REPL
        #   - Ctrl-D soft-resets MicroPython -> restarts main.py
        #
        # On a board that's truly silent / hung (the in-house bench
        # brick case from #619), this step still fires and costs
        # ~5 extra seconds before we fall through to step 6 and
        # the final silent verdict in step 7. That cost is worth
        # it. Skipping Ctrl-D to save 5 seconds breaks Thonny-user
        # workflows, which is a more common dev scenario than the
        # truly-silent bench-brick case.
        #
        # **Guiding principle for the whole recovery path: be as
        # robust as possible on startup. Try the cheap read-only
        # path first (steps 1-3). If that fails, run the recovery
        # fallback (this step) before declaring the board dead.**
        logger.info(
            f'{self._label} Firmware not responding -- attempting recovery (Ctrl-C/Ctrl-B/Ctrl-D)'
        )
        _serial_log.info(f'{self._label} RESET step4 soft-reset recovery begin')
        t0 = host_clock.steady_ns()
        self._safe_write(b'\x03', context='RESET step4 Ctrl-C #1')
        time.sleep(0.2)
        self._safe_write(b'\x03', context='RESET step4 Ctrl-C #2')
        time.sleep(0.2)
        self._safe_write(b'\x02', context='RESET step4 Ctrl-B (raw REPL exit)')
        time.sleep(0.2)
        self._safe_write(b'\x04', context='RESET step4 Ctrl-D (soft reset)')
        time.sleep(5.0)  # Wait for firmware to fully boot

        # Drain all boot output (motor firmware prints SPI init, etc.)
        drained = self._drain_serial()
        bytes_ever_seen += drained
        _serial_log.info(
            f'{self._label} RESET step4 drain after Ctrl-D+5s: {drained}B '
            f'(elapsed {(host_clock.steady_ns() - t0) / 1e6:.0f}ms)'
        )

        # Step 5: Retry version detection after recovery
        _serial_log.info(
            f'{self._label} RESET step5 detect (in_waiting={self._safe_in_waiting()}B)'
        )
        t0 = host_clock.steady_ns()
        pre_bytes = self._detect_response_bytes
        self._detect_firmware_version()
        bytes_ever_seen += max(0, self._detect_response_bytes - pre_bytes)
        _serial_log.info(
            f'{self._label} RESET step5 detect result: '
            f'responding={self.firmware_responding} '
            f'version={self.firmware_version} '
            f'in {(host_clock.steady_ns() - t0) / 1e6:.0f}ms'
        )
        if self.firmware_responding:
            _serial_log.info(
                f'{self._label} RESET done (step5 ok after soft reset) total='
                f'{(host_clock.steady_ns() - t_total_start) / 1e6:.0f}ms'
            )
            return  # Recovery with soft reset worked

        # Step 6: Gentle Ctrl-C-only retry.
        # Soft reset in step 4 can kill WDT on pre-v3.0.4 LED firmware
        # (Ctrl-D kills the Timer that feeds the 8388ms WDT, causing
        # board reset mid-recovery). Ctrl-C keeps the WDT alive and
        # gives the board one more chance to recover before we give
        # up and declare it silent.
        logger.info(f'{self._label} Trying WDT-safe Ctrl-C recovery')
        _serial_log.info(f'{self._label} RESET step6 WDT-safe retry begin')
        t0 = host_clock.steady_ns()
        self._safe_write(b'\x03', context='RESET step6 Ctrl-C #1')
        time.sleep(0.2)
        self._safe_write(b'\x03', context='RESET step6 Ctrl-C #2')
        time.sleep(0.5)
        drained = self._drain_serial()
        bytes_ever_seen += drained
        _serial_log.info(f'{self._label} RESET step6 drain after Ctrl-C: {drained}B')

        # Send a blank line to exit any partial REPL state, then try INFO
        self._safe_write(b'\n', context='RESET step6 blank newline')
        time.sleep(0.2)
        drained = self._drain_serial()
        bytes_ever_seen += drained
        _serial_log.info(
            f'{self._label} RESET step6 drain after newline: {drained}B '
            f'(elapsed {(host_clock.steady_ns() - t0) / 1e6:.0f}ms)'
        )

        _serial_log.info(
            f'{self._label} RESET step7 detect (in_waiting={self._safe_in_waiting()}B)'
        )
        t0 = host_clock.steady_ns()
        pre_bytes = self._detect_response_bytes
        self._detect_firmware_version()
        bytes_ever_seen += max(0, self._detect_response_bytes - pre_bytes)
        _serial_log.info(
            f'{self._label} RESET step7 detect result: '
            f'responding={self.firmware_responding} '
            f'version={self.firmware_version} '
            f'in {(host_clock.steady_ns() - t0) / 1e6:.0f}ms'
        )

        # Final decision: no firmware answered any detect. A board that never
        # sent a byte is hung (#619); one whose bytes were all MicroPython's
        # (its banner, its prompt, a traceback) runs no firmware.
        if not self.firmware_responding:
            self.unanswered = (
                Unanswered.SENT_NOTHING if bytes_ever_seen == 0 else Unanswered.NO_FIRMWARE
            )
        self._bytes_heard_at_connect = bytes_ever_seen
        _serial_log.info(
            f'{self._label} RESET done (final) total='
            f'{(host_clock.steady_ns() - t_total_start) / 1e6:.0f}ms '
            f'responding={self.firmware_responding} '
            f'unanswered={None if self.unanswered is None else self.unanswered.value} '
            f'bytes_ever_seen={bytes_ever_seen}'
        )

    def _safe_write(self, data: bytes, context: str) -> int:
        """Write raw bytes and log the outcome.

        Used by _reset_firmware() so that every write during the
        connect/recovery sequence shows up in serial.log with its byte
        count, elapsed time, and any exception. When a board goes
        silent (#619), this tells us whether our commands are even
        reaching the OS-level serial driver -- critical for telling
        "board not responding" apart from "our write failed."

        Returns the number of bytes written (0 on failure). Exceptions
        are logged but not re-raised so the caller can continue its
        recovery sequence.
        """
        t0 = host_clock.steady_ns()
        try:
            n = self.driver.write(data)
            elapsed_ms = (host_clock.steady_ns() - t0) / 1e6
            _serial_log.info(
                f'{self._label} WRITE {context}: {len(data)}B written={n} in {elapsed_ms:.0f}ms'
            )
            return n or len(data)
        except Exception as e:
            elapsed_ms = (host_clock.steady_ns() - t0) / 1e6
            _serial_log.error(
                f'{self._label} WRITE {context}: {len(data)}B FAILED after {elapsed_ms:.0f}ms ({e})'
            )
            return 0

    def _safe_in_waiting(self) -> int:
        """Return driver.in_waiting; -1 if the underlying read fails.

        Used exclusively in diagnostic log format strings during board
        detection and reset. Propagating the exception would break
        logging at exactly the moments (a serial port in a weird
        state) when diagnostic visibility matters most; returning -1
        as a sentinel keeps the log lines well-formed and the byte-
        count obviously-not-real for a reader. The swallowed
        exception class is logged at INFO, beside the lines it formats, so a reader
        investigating a connect failure can see WHAT failed.
        """
        try:
            return self.driver.in_waiting
        except Exception as e:
            _serial_log.info(f'{self._label} in_waiting read failed: {type(e).__name__}: {e}')
            return -1

    # ------------------------------------------------------------------
    # Connection
    # ------------------------------------------------------------------
    def connect(self) -> None:
        """Open serial connection, reset firmware, detect version.

        A board no firmware answered is closed again (``unanswered`` says
        why), never taken for a firmware that states no version.
        """
        with self._lock:
            self.unanswered = None
            try:
                self._open_serial()
                self._reset_firmware()
                if self._closed_unanswered() or self._passed_on_a_5_0_board():
                    return
                if self.firmware_version is not None:
                    logger.info(f'{self._label} Connected (firmware v{self.firmware_version})')
                elif self.firmware_date is not None:
                    logger.info(
                        f'{self._label} Connected (legacy firmware, date={self.firmware_date})'
                    )
                else:
                    logger.info(
                        f'{self._label} Connected (a firmware answered INFO '
                        f'stating no version and no date)'
                    )
            except CONNECT_FAILURES as e:
                self._connect_failed(e)

    def _closed_unanswered(self) -> bool:
        """Close the port after the reset when no firmware answered it.

        Called under ``self._lock`` by each connect, straight after
        ``_reset_firmware``, before anything else is sent.

        Returns:
            True when the board was closed, ``unanswered`` saying why.
        """
        if self.unanswered is None:
            return False
        port = self.port
        self._close_driver()
        if self.unanswered is Unanswered.SENT_NOTHING:
            logger.error(
                f'{self._label} {port} sent nothing to the whole connect sequence: '
                f'the board is hung or its USB bridge is stuck; it needs a power cycle'
            )
        else:
            logger.error(
                f'{self._label} {port}: no firmware is running. Its MicroPython answered '
                f'the connect ({self._bytes_heard_at_connect} B) and no firmware answered INFO'
            )
        return True

    @property
    def another_drivers_board(self) -> str | None:
        """What the board is when it works and is not this driver's, else None.

        The registry reads it: such a board is passed on to the next driver
        and counted as no failure of this one.
        """
        return f'{self._board_word} on the 5.0 firmware' if self.speaks_5_0 else None

    def _passed_on_a_5_0_board(self) -> bool:
        """Close the port after the detect when the board speaks 5.0.

        A board on the 5.0 firmware answers INFO and none of this driver's
        other commands, so it is sent no more. Called under ``self._lock``
        by each connect, straight after ``_reset_firmware``.

        Returns:
            True when the board was closed for the 5.0 driver, False for a
            board that is this driver's to go on with.
        """
        if not self.speaks_5_0:
            return False
        self._close_driver()
        logger.info(
            f'{self._label} {self.port} answered INFO in the 5.0 language; '
            f'closed for the 5.0 driver'
        )
        return True

    def _connect_failed(self, exc: Exception) -> None:
        """The one failure path of every board's connect: close and log.

        A firmware that answered ``INFO`` and ended on a later connect
        command runs no firmware now, as one that never answered.
        """
        if isinstance(exc, BoardFirmwareStoppedError):
            self.unanswered = Unanswered.NO_FIRMWARE
        elif isinstance(exc, BoardNoReplyError):
            self.unanswered = Unanswered.SENT_NOTHING
        else:
            self.unanswered = None
        self._close_driver()
        logger.error(f'{self._label} connect() failed: {exc}')

    def disconnect(self):
        """Close serial connection and clear cached state."""
        logger.info(f'{self._label} Disconnecting...')
        with self._lock:
            try:
                if self.driver is not None:
                    self._close_driver()
                    self.port = None
                    self._on_disconnect()
                    logger.info(f'{self._label} disconnect() succeeded')
                else:
                    logger.info(f'{self._label} disconnect(): not connected')
            except Exception as e:
                self._close_driver()
                self._on_disconnect()
                logger.error(f'{self._label} disconnect() failed: {e}')

    def _on_disconnect(self):
        """Hook for subclasses to clear cached state on disconnect.

        Called under self._lock. Override in LEDBoard/MotorBoard to reset
        state caches so reconnect doesn't use stale data.
        """
        pass

    def is_connected(self) -> bool:
        """Whether the port is open, answered without the serial lock.

        An exchange holds the lock until the board answers, and the motor
        board answers HOME only when the home ends, so a question that
        waited on the lock waited out the whole home -- the window froze
        while the status bar asked it. The read is one reference, which
        cannot tear, so the lock guarded nothing here.
        """
        return self.driver is not None

    def is_responsive(self) -> bool:
        """Whether the board answers, not merely whether its port opened.

        A board whose port opened and on which no firmware then answered the
        connect (it sent nothing, or only its MicroPython answered) is closed
        again by the connect; selected, it would hand the caller an object
        that fails everything it is asked to do, one failure per command.
        This exposes that verdict so a caller declines the board; why it was
        not answered is ``unanswered``.
        """
        return self.unanswered is None

    def _close_driver(self):
        """Safely close and clear the serial driver."""
        try:
            if self.driver is not None:
                self.driver.close()
        except Exception as e:
            logger.debug(f'{self._label} _close_driver() ignored: {e}')
        self.driver = None

    # ------------------------------------------------------------------
    # Firmware version
    # ------------------------------------------------------------------
    def _detect_firmware_version(self):
        """Query INFO and parse firmware version string.

        Reads multiple response lines to handle both motor (single-line
        INFO) and LED (multi-line INFO where version is on "Firmware:" line).
        Uses a short per-read timeout (0.5s) to avoid wasting time when
        the board sends fewer lines than requested.

        Also detects protocol version: if INFO response starts with '{'
        it's v3.0 JSON Lines; otherwise LEGACY.

        Sets:
            firmware_version: Parsed version string (e.g. "3.0.3") or None,
                None for a board answering in the 5.0 language
            firmware_date: Parsed date string (e.g. "2024-02-01") or None
            firmware_responding: True if a firmware answered INFO; False for
                no reply and for the MicroPython prompt's own answer
            speaks_5_0: True if that response is in the 5.0 language
        """
        # Snapshot pre-INFO driver state so serial.log shows what the
        # port looked like before we asked for version info. #619 --
        # when the board falls through to "legacy, no version info"
        # we need to know whether the port was truly silent or had
        # partial/stale bytes waiting.
        pre_in_waiting = self._safe_in_waiting()
        _serial_log.info(f'{self._label} DETECT begin (in_waiting={pre_in_waiting}B)')
        # Use a short timeout for version detection -- we don't want
        # to block for the board's default timeout (could be 2-30s)
        # on each of the 6 readline() calls. 0.5s per line is enough
        # for USB CDC response delivery.
        #
        # stop_on_empty=True so we break out of the readline loop
        # as soon as an empty line arrives after non-empty content.
        # Motor INFO is single-line -- without this, we waste 5 x
        # 0.5s = 2.5s on every motor connect waiting for lines
        # that never come. LED INFO is multi-line with no empty
        # lines inside the content, so this is also safe for LED.
        #
        # No reply is the board's answer here, recorded for the reset
        # ladder to try its next recovery step; a port that failed
        # before the send, and our own defect, leave as themselves.
        try:
            resp_lines = self.exchange_command(
                'INFO',
                response_numlines=6,
                timeout=0.5,
                stop_on_empty=True,
                expect_unsupported=True,
            )
        except BoardFirmwareStoppedError as e:
            # A board at either REPL has answered, so it is not silent, but no
            # firmware did: the reset ladder goes on to its soft reset, which
            # starts the firmware again, where taking the REPL's answer for a
            # firmware's left the board connected with no axes, or named as
            # the original firmware. What MicroPython wrote counts toward
            # the bytes the connect heard, or a board that answered from its
            # REPL alone would be judged one that sent nothing.
            self._detect_response_bytes = getattr(self, '_detect_response_bytes', 0) + sum(
                len(line) for line in e.written if line
            )
            self._no_firmware_answered()
            logger.info(f'{self._label} INFO was answered by MicroPython, not a firmware')
            _serial_log.warning(f'{self._label} DETECT MicroPython answered, no firmware')
            return
        except BoardNoReplyError as e:
            self._no_firmware_answered()
            logger.info(f'{self._label} No response from INFO')
            # Log full diagnostic snapshot so the failure case is
            # debuggable from a user-uploaded log alone (#619).
            _serial_log.warning(
                f'{self._label} DETECT no-reply: '
                f'pre_in_waiting={pre_in_waiting}B '
                f'post_in_waiting={self._safe_in_waiting()}B '
                f'({e})'
            )
            return
        resp = '\n'.join(resp_lines)

        # Detection judges its own reply (expect_unsupported above). The
        # field firmwares answer every line that is not a command, the reset's
        # wake newline included; a board still booting at the open answers it
        # after the wake's drain, so that rejection lands in INFO's reply,
        # ahead of the board's answer. Beside the answer it is the wake's late
        # answer; with no answer it is INFO's failure.
        errors = [line for line in resp_lines if _reads_as_firmware_error(line)]
        if errors:
            if any(INFO_ANSWER_MARK in line for line in resp_lines):
                _serial_log.info(
                    f"{self._label} DETECT the wake's late answer, ahead of INFO's: {errors!r}"
                )
            else:
                _serial_log.warning(f'{self._label} FIRMWARE ERROR: INFO -> {resp_lines}')

        # Accumulate non-empty response bytes so _reset_firmware
        # can track whether any detection attempt ever saw output.
        # Only non-empty lines count -- empty strings from readline
        # timeouts are what we're trying to detect as "silent."
        # getattr default for the __new__ test-construction path.
        prev = getattr(self, '_detect_response_bytes', 0)
        self._detect_response_bytes = prev + sum(len(ln) for ln in resp_lines if ln)
        resp_stripped = resp.strip()

        # Board is responding -- mark it even if we can't parse a version
        self.firmware_responding = True
        self.speaks_5_0 = any(is_a_line_of_this_language(line) for line in resp_lines)
        if self.speaks_5_0:
            # The answer is in the 5.0 driver's language, not this one's: it
            # is read for no version, date or protocol, and the connect passes
            # the board on, saying so.
            self.firmware_version = None
            return

        # v3.0 STUB: JSON Lines protocol detection
        if resp_stripped.startswith('{'):
            self.protocol_version = ProtocolVersion.V3
            logger.info(f'{self._label} Detected v3.0 JSON Lines protocol')
        else:
            self.protocol_version = ProtocolVersion.LEGACY

        # A version is stated by the 3.0 firmware on; a date by every format.
        # A date this answer does not state leaves the one read before.
        self.firmware_version, date = version_and_date_stated(resp)
        if self.firmware_version is not None:
            logger.info(f'{self._label} Firmware version: {self.firmware_version}')
        if date is not None:
            self.firmware_date = date
            logger.info(f'{self._label} Firmware date: {self.firmware_date}')

        if self.firmware_version:
            logger.info(f'{self._label} Firmware v{self.firmware_version} detected')
        else:
            logger.info(
                f'{self._label} Legacy firmware (no version string, date={self.firmware_date})'
            )

    def _no_firmware_answered(self) -> None:
        """Record a detect that no firmware answered."""
        self.firmware_version = None
        self.firmware_responding = False
        self.speaks_5_0 = False
        self.protocol_version = ProtocolVersion.LEGACY

    def detect_firmware_version(self):
        """Re-detect firmware version from the connected board.

        Useful after firmware updates when the version may have changed
        without a full reconnect cycle. Updates firmware_version,
        firmware_date, and firmware_responding attributes.
        """
        self._detect_firmware_version()

    @property
    def is_v2(self) -> bool:
        """True if firmware is v2.0 or later."""
        if self.firmware_version is None:
            return False
        try:
            major = int(self.firmware_version.split('.')[0])
            return major >= 2
        except (ValueError, IndexError):
            return False

    def _build_command(self, cmd):
        """Build command string for current protocol version."""
        # v3.0 STUB: JSON command format
        # if self.protocol_version == ProtocolVersion.V3:
        #     import json
        #     return json.dumps({"cmd": cmd}) + "\n"
        return cmd + '\n'

    def _parse_response(self, response):
        """Parse response for current protocol version."""
        # v3.0 STUB: JSON Lines response parsing
        # if self.protocol_version == ProtocolVersion.V3:
        #     import json
        #     return json.loads(response)
        return response

    # ------------------------------------------------------------------
    # Serial communication
    # ------------------------------------------------------------------
    def _judge_for_a_stopped_firmware(self, command: str, lines: list[str], *, sent: bool) -> None:
        """Raise when what a board wrote around ``command`` is MicroPython's.

        Every read of a field board's reply asks this, before and after the
        command is written, so no caller takes a traceback or the prompt as
        the firmware's answer.

        Args:
            command: The command being sent.
            lines: The lines read: before the write, what was waiting;
                after it, the reply and what followed it.
            sent: Whether the command had been written.

        Raises:
            BoardFirmwareStoppedError: the lines carry MicroPython's marks,
                logged here once with what it wrote.
        """
        if not answered_by_a_repl(lines):
            return
        written = tuple(line for line in lines if line)
        when = 'after it was sent' if sent else 'before it was sent, so it was not'
        _serial_log.warning(
            f'{self._label} {command} -> FIRMWARE STOPPED, seen {when}: '
            f'MicroPython wrote {written!r}'
        )
        raise BoardFirmwareStoppedError(
            f"{command}: the board's firmware is not running, seen {when}: "
            f'MicroPython wrote {written[:3]!r}',
            written=written,
        )

    def exchange_command(
        self,
        command,
        response_numlines=1,
        timeout=None,
        stop_on_empty=False,
        expect_unsupported=False,
    ):
        if profile_trace.ENABLE_PROFILE_TRACE:
            with profile_trace.timer(
                'serial_trace.csv',
                'ts_ms,duration_ms,board,command,response_lines',
                lambda: [
                    self._label.strip('[] '),
                    # The truncation is deliberate; the comma substitution that
                    # used to sit here is not needed -- the writer quotes.
                    command.strip()[:40],
                    response_numlines,
                ],
            ):
                return self._exchange_command_impl(
                    command,
                    response_numlines,
                    timeout,
                    stop_on_empty,
                    expect_unsupported,
                )
        return self._exchange_command_impl(
            command,
            response_numlines,
            timeout,
            stop_on_empty,
            expect_unsupported,
        )

    def _exchange_command_impl(
        self,
        command,
        response_numlines=1,
        timeout=None,
        stop_on_empty=False,
        expect_unsupported=False,
    ):
        """Send command and read response(s).

        Handles LED echo detection (RE: prefix),
        multi-line responses, and firmware error logging.

        Args:
            command: Serial command string to send.
            response_numlines: Number of response lines to read.
            timeout: Per-call read timeout in seconds. If provided,
                temporarily overrides the board's default timeout for
                this call only. Useful for long-running commands like
                HOME (5-15s) or CALIBRATE (30-60s).
            stop_on_empty: If True, break out of the read loop as
                soon as readline() returns an empty line AFTER at
                least one non-empty line has been received. Used by
                _detect_firmware_version to avoid waiting the full
                per-line timeout on every subsequent line when the
                motor board sends its INFO as a single line
                (previously wasted 2.5s on every motor connect).
                Safe because neither motor nor LED INFO responses
                contain intentional empty lines in the middle of
                their content.

        Returns:
            str | list[str]: The reply line, or the reply lines (padded
                with '' to ``response_numlines``) for a multi-line read.

        Raises:
            BoardNoReplyError: no line arrived, the write timed out, or
                the board was found silent at connect, and the port stays
                open; or the port failed after the command was sent, which
                closes it: the board may have done what it was told.
            BoardFirmwareStoppedError: MicroPython wrote what was waiting
                before the write, and the command was not sent; or it
                answered the command: the firmware is not running.
            BoardPortFailedError: the port is closed, or it failed before
                the command was sent, which closes it: nothing reached the
                board.
        """
        with self._lock:
            if self.driver is None:
                raise BoardPortFailedError(f'{command}: the port is closed')

            # Rate limiting: enforce minimum interval between commands
            min_interval = getattr(self, '_min_command_interval', 0)
            if min_interval > 0:
                elapsed = (host_clock.steady_ns() - self._last_command_time) / 1e9
                if elapsed < min_interval:
                    time.sleep(min_interval - elapsed)
                self._last_command_time = host_clock.steady_ns()

            # Per-call timeout override
            saved_timeout = None
            if timeout is not None and self.driver is not None:
                saved_timeout = self.driver.timeout
                self.driver.timeout = timeout

            cmd_upper = command.strip().upper()
            stream = command.encode('utf-8') + b'\n'
            t_start = host_clock.steady_ns()
            sent = False
            try:
                # Flush any stale data in the input buffer before writing.
                # If a previous readline() timed out, the firmware's response
                # is still sitting in the buffer and would be misread as this
                # command's response, causing a permanent desync cascade.
                # What a firmware writes as it ends lands here too.
                stale = self.driver.in_waiting
                if stale > 0:
                    discarded = self.driver.read(stale)
                    _serial_log.info(f'{self._label} FLUSH {stale}B: {discarded!r}')
                    self._judge_for_a_stopped_firmware(command, lines_in(discarded), sent=False)

                self.driver.write(stream)
                sent = True
                resp_lines = []
                saw_content = False
                for _ in range(response_numlines):
                    line = self.driver.readline().decode('utf-8', 'ignore').strip()
                    # Auto-detect and drain echoes:
                    # - LED board: "RE: INFO" prefix
                    # - Motor board: raw echo of command via MicroPython input()
                    if line.startswith('RE:') or line.upper() == cmd_upper:
                        line = self.driver.readline().decode('utf-8', 'ignore').strip()
                    resp_lines.append(line)
                    if line:
                        saw_content = True
                    elif stop_on_empty and saw_content:
                        # Motor INFO fix: stop reading once we've seen
                        # at least one non-empty line and the next line
                        # is empty (timeout). Saves ~2.5s per motor
                        # connect. Pad resp_lines so response_numlines
                        # callers that expect exactly N entries still
                        # get a uniform-length list.
                        while len(resp_lines) < response_numlines:
                            resp_lines.append('')
                        break

                # A read that produced no line at all is no reply. A read
                # timeout comes back from readline() as an empty line, and
                # neither board ever answers a command with one, so handing
                # the caller '' would let it read silence as an answer.
                if not saw_content:
                    response = None
                else:
                    response = resp_lines[0] if response_numlines == 1 else resp_lines

                # Drain any remaining data from multi-line response bursts.
                # Old firmware (pre-v3.0) sends multi-line INFO/STATUS even
                # when we only requested 1 line. Without this drain, leftover
                # lines pollute the next command's response. What is drained
                # is logged: it can be the rest of the board's answer, such
                # as every line after the first of a firmware traceback.
                time.sleep(0.02)  # Brief pause for remaining lines to arrive
                remaining = self.driver.in_waiting
                drained = b''
                if remaining > 0:
                    drained = self.driver.read(remaining)
                    _serial_log.info(f'{self._label} {command} DRAIN {remaining}B: {drained!r}')
                self._judge_for_a_stopped_firmware(
                    command, [*resp_lines, *lines_in(drained)], sent=True
                )

                elapsed_ms = (host_clock.steady_ns() - t_start) / 1e6

                # Serial log: compact command -> response with timing
                resp_repr = repr(response)
                if len(resp_repr) > 200:
                    resp_repr = resp_repr[:200] + '...'
                if response is None:
                    _serial_log.info(f'{self._label} {command} -> NO REPLY ({elapsed_ms:.1f}ms)')
                    raise BoardNoReplyError(f'{command}: no reply from the board')
                _serial_log.log(
                    VERBOSE, f'{self._label} {command} -> {resp_repr} ({elapsed_ms:.1f}ms)'
                )

                resp_str = str(response)
                if _reads_as_firmware_error(resp_str):  # noqa: SIM102
                    # Capability probes (e.g. motor_stop sending STOP to
                    # firmware that may or may not support it) pass
                    # expect_unsupported=True so the warning doesn't
                    # surface a false-alarm at the call site that's
                    # already handling the unsupported case.
                    if not expect_unsupported:
                        _serial_log.warning(
                            f'{self._label} FIRMWARE ERROR: {command} -> {response}'
                        )

                return response

            except serial.SerialTimeoutException as e:
                elapsed_ms = (host_clock.steady_ns() - t_start) / 1e6
                now = time.monotonic()
                last = getattr(self, '_last_error_log_time', 0.0)
                interval = getattr(self, '_error_log_interval', 2.0)
                if now - last >= interval:
                    _serial_log.warning(f'{self._label} {command} -> TIMEOUT ({elapsed_ms:.1f}ms)')
                    self._last_error_log_time = now
                raise BoardNoReplyError(f'{command}: the write to the board timed out') from e

            except (serial.SerialException, OSError) as e:
                elapsed_ms = (host_clock.steady_ns() - t_start) / 1e6
                now = time.monotonic()
                last = getattr(self, '_last_error_log_time', 0.0)
                interval = getattr(self, '_error_log_interval', 2.0)
                if now - last >= interval:
                    _serial_log.error(
                        f'{self._label} {command} -> EXCEPTION: {e} ({elapsed_ms:.1f}ms)'
                    )
                    self._last_error_log_time = now
                self._close_driver()
                if sent:
                    raise BoardNoReplyError(
                        f'{command}: the port failed after the command was sent: {e}'
                    ) from e
                raise BoardPortFailedError(f'{command}: the port failed: {e}') from e

            finally:
                if saved_timeout is not None and self.driver is not None:
                    self.driver.timeout = saved_timeout

    def exchange_multiline(
        self,
        command: str,
        timeout: float = 60,
        end_markers: list[str] | None = None,
        line_end: bytes = b'\n',
    ) -> str:
        """Send command and read variable-length multi-line response.

        Reads lines until an end marker is found, no more data arrives,
        or the overall timeout expires.  LED echo lines (RE: prefix) are
        automatically stripped.

        Args:
            command: Serial command string to send.
            timeout: Overall timeout in seconds for the entire response.
            end_markers: List of strings to check for in each line
                (case-insensitive). When found, reads a few more drain
                lines then stops.  Defaults to common completion markers.
            line_end: Bytes that end the command. A firmware main loop
                reads with readline() and takes a newline; an input()
                prompt on MicroPython 1.19 ends a line on a carriage
                return only.

        Returns:
            The reply lines joined, or the lines that arrived before a
            write timeout.

        Raises:
            BoardNoReplyError: no line arrived, and the port stays open; or
                the port failed after the command was sent, which closes
                it: the board may have done what it was told.
            BoardFirmwareStoppedError: MicroPython wrote what was waiting
                before the write, and the command was not sent; or it
                answered the command: the firmware is not running.
            BoardPortFailedError: the port is closed, or it failed before
                the command was sent, which closes it: nothing reached the
                board.
        """
        if end_markers is None:
            end_markers = ['PASS', 'FAIL', 'COMPLETE', 'DONE', 'ERROR']

        with self._lock:
            if self.driver is None:
                raise BoardPortFailedError(f'{command}: the port is closed')

            saved_timeout = self.driver.timeout
            self.driver.timeout = min(timeout, 5.0)  # per-readline timeout

            cmd_upper = command.strip().upper()
            t_start = host_clock.steady_ns()
            # Before the write: a write that times out is answered from it.
            lines = []
            sent = False
            try:
                # Flush stale data
                stale = self.driver.in_waiting
                if stale > 0:
                    discarded = self.driver.read(stale)
                    _serial_log.info(f'{self._label} FLUSH {stale}B')
                    self._judge_for_a_stopped_firmware(command, lines_in(discarded), sent=False)

                self.driver.write(command.encode('utf-8') + line_end)
                sent = True
                start = time.monotonic()
                while time.monotonic() - start < timeout:
                    raw = self.driver.readline()
                    if not raw:
                        if lines:
                            break
                        continue
                    line = raw.decode('utf-8', 'ignore').strip()
                    # Skip echo lines (LED "RE:" prefix or raw motor echo)
                    if line.startswith('RE:') or line.upper() == cmd_upper:
                        continue
                    if line:
                        lines.append(line)
                    if any(m in line.upper() for m in [em.upper() for em in end_markers]):
                        # Take the few lines the board prints right after the
                        # marker, and stop once it goes quiet for the port's own
                        # read timeout: waiting the call's long per-line window
                        # on each of them costs five full windows when the
                        # reply is already over. Quiet is watched on in_waiting,
                        # never by changing the port timeout: on Windows every
                        # timeout change reconfigures the port, and doing that
                        # while the board is still sending dropped bytes.
                        for _ in range(5):
                            quiet_until = min(time.monotonic() + saved_timeout, start + timeout)
                            while self.driver.in_waiting == 0 and time.monotonic() < quiet_until:
                                time.sleep(0.005)
                            if self.driver.in_waiting == 0:
                                break
                            extra = self.driver.readline()
                            if not extra:
                                break
                            decoded = extra.decode('utf-8', 'ignore').strip()
                            if decoded and not decoded.startswith('RE:'):
                                lines.append(decoded)
                        break

                elapsed_ms = (host_clock.steady_ns() - t_start) / 1e6
                # Log the full response content, not just the line count, so a
                # multi-line diagnostic / calibration reply is recoverable from
                # serial.log. Joined onto one line (grep-friendly); these
                # exchanges are infrequent, so the verbosity is acceptable.
                shown = ' | '.join(lines) if lines else '(no response)'
                _serial_log.info(
                    f'{self._label} {command} -> {len(lines)} lines: {shown!r} ({elapsed_ms:.1f}ms)'
                )
                self._judge_for_a_stopped_firmware(command, lines, sent=True)
                if not lines:
                    raise BoardNoReplyError(f'{command}: no reply from the board')
                return '\n'.join(lines)

            except serial.SerialTimeoutException as e:
                elapsed_ms = (host_clock.steady_ns() - t_start) / 1e6
                _serial_log.warning(f'{self._label} {command} -> TIMEOUT ({elapsed_ms:.1f}ms)')
                if not lines:
                    raise BoardNoReplyError(f'{command}: the write to the board timed out') from e
                return '\n'.join(lines)

            except (serial.SerialException, OSError) as e:
                elapsed_ms = (host_clock.steady_ns() - t_start) / 1e6
                _serial_log.error(f'{self._label} {command} -> EXCEPTION: {e} ({elapsed_ms:.1f}ms)')
                self._close_driver()
                if sent:
                    raise BoardNoReplyError(
                        f'{command}: the port failed after the command was sent: {e}'
                    ) from e
                raise BoardPortFailedError(f'{command}: the port failed: {e}') from e

            finally:
                if self.driver is not None:
                    self.driver.timeout = saved_timeout
