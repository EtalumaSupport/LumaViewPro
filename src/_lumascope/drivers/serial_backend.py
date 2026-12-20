# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""Where a board's port comes from: discovery and open, and nothing else.

A board driver finds its port by USB VID/PID and opens it; everything after
the open -- connect, reset, detection, exchange, timeouts -- is the driver's
and talks to whatever object the open returned through pyserial's own
surface. That makes the open the one place a simulated port can stand in for
a real one while every line of the driver still runs: the simulator answers
discovery with its own ports and opens them as pyserial ``SerialBase``
objects, so the driver cannot tell the difference and has no simulate branch.

The pyserial backend resolves ``serial.Serial`` and ``list_ports.comports``
at call time, not at import, so anything that replaces those module
attributes (the test suite's real-port refusal does) still sees every open
and every enumeration made through it.

A backend opens a port a second way, for a board's files: as mpremote's
transport, which opens the port itself by name (`board_files`).
"""

import sys
from typing import TYPE_CHECKING, Protocol

import serial
import serial.tools.list_ports as list_ports
from serial.tools.list_ports_common import ListPortInfo

from _lumascope.drivers.exceptions import BoardPortFailedError

if TYPE_CHECKING:
    from mpremote.transport_serial import SerialTransport

# What a port call raises when the port failed: the one family a handler
# around pyserial catches, so anything else such a call raises is our own
# defect and leaves as itself. pyserial raises its own SerialException (an
# OSError) for most failures, lets the OS's OSError through from an ioctl it
# does not wrap (in_waiting), and on macOS and Linux lets termios.error
# through from the termios calls it does not wrap: the open's port settings
# (tcsetattr), reset_input_buffer and reset_output_buffer (tcflush), flush
# (tcdrain). termios.error is no OSError, and Windows has no termios.
if sys.platform == 'win32':
    SERIAL_PORT_ERRORS: tuple[type[BaseException], ...] = (serial.SerialException, OSError)
else:
    import termios

    SERIAL_PORT_ERRORS = (serial.SerialException, OSError, termios.error)

# The read and write timeouts of a port opened for a board's files.
# mpremote's command line passes neither, and a read then waits forever on
# a board that goes silent behind a bridge that stays enumerated.
FILE_TRANSPORT_TIMEOUT_S = 5.0


class SerialBackend(Protocol):
    def comports(self) -> list[ListPortInfo]:
        """Every port this backend can open, with its USB VID/PID."""
        ...

    def open(self, **kwargs) -> serial.SerialBase:
        """Open a port found by ``comports()``; ``kwargs`` are pyserial's
        ``Serial`` arguments. Raises one of ``SERIAL_PORT_ERRORS`` on failure."""
        ...

    def open_file_transport(self, port: str) -> 'SerialTransport':
        """mpremote's transport on the port named ``port``, opened with
        ``FILE_TRANSPORT_TIMEOUT_S`` as its read and write timeouts.

        Raises:
            BoardPortFailedError: the port could not be opened, or this
                backend's boards have no files to give.
        """
        ...


class PyserialBackend:
    """The machine's real serial ports."""

    def comports(self) -> list[ListPortInfo]:
        return list_ports.comports(include_links=True)

    def open(self, **kwargs) -> serial.SerialBase:
        """Open the port for this process alone.

        macOS and Linux let any number of processes open one tty, and each
        read then takes whichever bytes arrive first, so two readers garble
        both sides' replies. Exclusive access refuses a second opener that
        asks for it (another LumaViewPro, a probe, a test suite) with a
        ``SerialException``; the lock is advisory, so a program that opens
        the tty without asking is not refused. Windows already opens every
        port exclusively.
        """
        return serial.Serial(**kwargs, exclusive=True)

    def open_file_transport(self, port: str) -> 'SerialTransport':
        # Imported here, where a file session opens, and nowhere else:
        # importing mpremote's transport sets up the console on Windows.
        from mpremote.transport import TransportError
        from mpremote.transport_serial import SerialTransport

        try:
            transport = SerialTransport(port, timeout=FILE_TRANSPORT_TIMEOUT_S)
        except TransportError as ex:
            # mpremote answers every failed open with these words and no
            # cause: a port another program holds, and a board that has left.
            raise BoardPortFailedError(
                f'{port} could not be opened for file transfer: another program holds '
                f'the port (close Thonny or any other serial program), or the board is '
                f'not connected'
            ) from ex
        transport.serial.write_timeout = FILE_TRANSPORT_TIMEOUT_S
        return transport


PYSERIAL = PyserialBackend()

# The USB identity each EL-0940 board answers discovery with, as (vendor
# ID, product ID): the Pico the motor board carries, on any firmware, and
# the hub's UART bridge the LED board is reached through. Stated here
# alone: the drivers, the updater, the simulator, the USB census and the
# tools read these.
EL0940_MOTOR_USB_ID = (0x2E8A, 0x0005)
EL0940_LED_USB_ID = (0x0424, 0x704C)
