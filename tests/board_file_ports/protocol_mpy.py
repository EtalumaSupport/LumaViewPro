# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""``mpy://<name>``: the simulator's MicroPython 1.29.0 at its prompt, its
stdin and stdout the wire and its files in the folder registered as
``boards[name]`` (a `RuntimeBoard`).

What the runtime answers is MicroPython's, so a write, a read, a hash and a
rename through it are the real ones. The two edits a `RuntimeBoard` can make
to the bytes in flight stand for a link that corrupts them.

Three things here are not the runtime's, each what a board does and the
desktop runtime does not:

- It runs the folder's ``main.py``, if there is one, as it starts, as a
  board does at power-on, with ``mp/`` on its path for the board's
  ``machine``.
- A soft reset ends the desktop runtime's process where it restarts a
  board's, so this port starts the runtime again on the same folder, says
  ``MPY: soft reboot`` as a board does, and runs ``main.py`` again, unless
  the reset was asked from the raw REPL, where a board runs nothing and
  stays: the new process is put back in it.
- A board's USB takes Ctrl-C out of what it hands the program and raises
  ``KeyboardInterrupt`` in it; down a pipe it is one more byte, so while a
  program runs, before the runtime's prompt shows, this port sends the
  runtime ``SIGINT`` for it instead.

Closing the port leaves the runtime running, as a board runs on: code sent
just before the close, as ``machine.bootloader()`` is, still runs. The
board's next open starts it afresh, and `end_boards_left_running` ends the
rest.
"""

import os
import pathlib
import signal
import subprocess
import time
from dataclasses import dataclass

from _lumascope.drivers.sim_wire.backend import _runtime_at
from tests.board_file_ports import boards

# The board's own modules, which the desktop runtime has none of or another of.
_BOARD_MODULES = pathlib.Path(__file__).resolve().parent / 'mp'

# Runs the folder's main.py, as a board runs it after a reset.
_RUN_MAIN = "import os\ntry:\n os.stat('main.py')\nexcept OSError:\n pass\nelse:\n exec(open('main.py').read())\n"

_PROMPT = b'>>> '
_CTRL_C = 3

# The runtime each closed port left running, by its board's folder.
_left_running: dict[pathlib.Path, subprocess.Popen] = {}


@dataclass
class RuntimeBoard:
    """Where the runtime's files are, and what the link does to the bytes.

    ``to_board`` and ``to_host``, each ``(old, new)``, replace ``old`` with
    ``new`` in every write the host makes and in everything the host reads.
    """

    folder: pathlib.Path
    to_board: tuple[bytes, bytes] | None = None
    to_host: tuple[bytes, bytes] | None = None


class Serial:
    """The pyserial surface mpremote and the file session use."""

    def __init__(self, port=None, timeout=None, **_kwargs):
        self.port = port
        self.timeout = timeout
        self.write_timeout = None
        self._process = None
        self._board = None
        self._held = bytearray()
        self._in_raw_repl = False
        # Whether a program may be running: from a start until the prompt.
        self._running = False
        self._tail = b''

    def isOpen(self) -> bool:
        return self._process is not None

    def open(self) -> None:
        self._board = boards[self.port.partition('://')[2]]
        left = _left_running.pop(self._board.folder, None)
        if left is not None:
            self._end(left)
        self._start(run_main=True)

    def _start(self, *, run_main: bool) -> None:
        self._running = True
        self._tail = b''
        self._process = subprocess.Popen(
            [str(_runtime_at('v1.29.0')), '-i', '-c', _RUN_MAIN if run_main else 'pass'],
            cwd=self._board.folder,
            env={**os.environ, 'MICROPYPATH': f':{_BOARD_MODULES}:.frozen'},
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            bufsize=0,
        )
        os.set_blocking(self._process.stdout.fileno(), False)

    def close(self) -> None:
        process, self._process = self._process, None
        if process is not None:
            _left_running[self._board.folder] = process

    @staticmethod
    def _end(process) -> None:
        process.kill()
        process.wait()
        process.stdin.close()
        process.stdout.close()

    def write(self, data: bytes) -> int:
        sent = bytes(data)
        if self._board.to_board is not None:
            sent = sent.replace(*self._board.to_board)
        # Ctrl-A enters the raw REPL and Ctrl-B leaves it; a file's own
        # bytes never hold either, mpremote sending them as Python text.
        for byte in sent:
            if byte in (1, 2):
                self._in_raw_repl = byte == 1
        if self._running:
            self._pull()
        if self._running and _CTRL_C in sent:
            self._process.send_signal(signal.SIGINT)
            sent = sent.replace(bytes([_CTRL_C]), b'')
        try:
            self._process.stdin.write(sent)
        except BrokenPipeError:
            # The runtime ended before the write: its soft reset, caught
            # mid-write. A board's USB shows a write no such fault, and the
            # bytes are lost as a board loses them in its reset, as they are
            # when the write reaches the runtime just before it ends.
            self._process.wait()
            fd = self._process.stdout.fileno()
            while arrived := os.read(fd, 65536):
                self._took(arrived)
            self._restart()
        return len(data)

    def _pull(self) -> None:
        try:
            arrived = os.read(self._process.stdout.fileno(), 65536)
        except BlockingIOError:
            return
        if not arrived:
            # End of output: the runtime ended, which is its soft reset.
            self._restart()
            return
        self._took(arrived)

    def _restart(self) -> None:
        """The runtime's soft reset: a new process on the same folder, put
        back in the raw REPL when the reset was asked from it."""
        self._end(self._process)
        self._held += b'MPY: soft reboot\r\n'
        self._start(run_main=not self._in_raw_repl)
        if self._in_raw_repl:
            self._process.stdin.write(b'\x01')

    def _took(self, arrived: bytes) -> None:
        """What the runtime printed, held for the host to read."""
        if self._running and _PROMPT in self._tail + arrived:
            self._running = False
        self._tail = arrived[-len(_PROMPT) :]
        if self._board.to_host is not None:
            arrived = arrived.replace(*self._board.to_host)
        self._held += arrived

    @property
    def in_waiting(self) -> int:
        self._pull()
        return len(self._held)

    def inWaiting(self) -> int:
        return self.in_waiting

    def read(self, size: int = 1) -> bytes:
        deadline = None if self.timeout is None else time.monotonic() + self.timeout
        while self.in_waiting < size and (deadline is None or time.monotonic() < deadline):
            time.sleep(0.001)
        taken = bytes(self._held[:size])
        del self._held[:size]
        return taken


def end_boards_left_running() -> None:
    """End every runtime a closed port left running, for a test's end."""
    while _left_running:
        Serial._end(_left_running.popitem()[1])
