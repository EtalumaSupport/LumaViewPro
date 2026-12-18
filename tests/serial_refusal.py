"""A real serial port is unreachable from a test, in the suite's process and in its children.

Both boards connect inside their constructors: SerialBoard enumerates with
list_ports.comports and opens the match with serial.Serial; a board's file
session opens its port by name through serial.serial_for_url. A test that
reaches a real board therefore opens the bench's port when a scope is
attached (two concurrent full-suite runs held both boards' ports and
interrupted the motor firmware; a test's child process held a Pico on the
Mac's USB as its motor board while firmware was reading it) and passes
quietly through the no-port path when none is, so the suite behaved
differently by what was plugged in.

``install`` makes enumeration find nothing and the open raise, and records
each touch in ``touches``: the driver registry's auto mode swallows a failed
constructor into a null driver, so an exception alone would let the test go
green on a null board, which is the quiet pass again. The suite's process
installs it from ``tests/conftest.py``, which fails the test that touched.
A child process the suite starts inherits none of that, so a child script
that builds a real scope calls ``refuse_in_this_child`` first
(``tests/guards/test_a_child_scope_reaches_no_serial_port.py``), which
exits the child non-zero, by the banner, if anything touched.
"""

import atexit
import os
import sys

SERIAL_REFUSAL_BANNER = 'REAL SERIAL PORT REACHED'
touches: list[tuple[str, str]] = []

# The status a child that touched exits with, so no test reads it as success.
TOUCHED_EXIT_STATUS = 4


def install():
    import serial
    import serial.tools.list_ports as list_ports

    real_serial = serial.Serial

    def refused_comports(*args, **kwargs):
        touches.append(('enumerate', 'serial.tools.list_ports.comports'))
        return []

    class RefusedSerial(real_serial):
        # A subclass, so a Mock(spec=serial.Serial) keeps the real methods;
        # only the open is intercepted. Refused in __new__, before an instance
        # exists, since pyserial's __del__ closes a half-built one and raises.
        def __new__(cls, *args, **kwargs):
            port = kwargs.get('port') or (args[0] if args else '?')
            touches.append(('open', str(port)))
            raise serial.SerialException(f'{SERIAL_REFUSAL_BANNER}: {port} (no --run-hardware)')

    real_for_url = serial.serial_for_url

    def refused_for_url(url, *args, **kwargs):
        # A device's name is opened as serial.Serial, which pyserial builds
        # with no port and names afterwards: refused here, where the name is
        # known. A URL with a scheme is a handler's object and no device.
        if '://' not in str(url):
            touches.append(('open', str(url)))
            raise serial.SerialException(f'{SERIAL_REFUSAL_BANNER}: {url} (no --run-hardware)')
        return real_for_url(url, *args, **kwargs)

    list_ports.comports = refused_comports
    serial.Serial = RefusedSerial
    serial.serial_for_url = refused_for_url


def _fail_the_child_that_touched():
    if not touches:
        return
    kind, detail = touches[0]
    sys.stderr.write(
        f'{SERIAL_REFUSAL_BANNER}: a test child process reached the real serial layer '
        f'({len(touches)} touch(es); first: {kind} {detail}). Build its scope with '
        'simulate=True, or stand in its boards (tests.scope_fakes.stand_in_null_boards).\n'
    )
    sys.stderr.flush()
    os._exit(TOUCHED_EXIT_STATUS)


def refuse_in_this_child():
    """The suite's refusal, in a child process the suite started: the child
    exits ``TOUCHED_EXIT_STATUS`` at its end if anything reached the serial layer."""
    install()
    atexit.register(_fail_the_child_that_touched)
