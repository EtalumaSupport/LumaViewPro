# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""``scripted://<name>``: a board whose answers the test sets, registered
as ``boards[name]`` (a `ScriptedBoard`).

For what the real runtime behind ``mpy://`` cannot be made to do: a
firmware answering ``INFO`` and ``REPL`` on either side of a file session,
and a port that fails. It holds the three states a board's port can be in
(a firmware's loop, the MicroPython prompt, the raw REPL) and moves between
them on the control bytes MicroPython defines. It runs no code: a raw REPL
execution is answered from ``runs``, and file contents are never its to
give, which is the runtime's job.

A read returns at once with what has arrived, or with nothing: what a read
that waited out its timeout returns, without the wait.
"""

from dataclasses import dataclass, field

from tests.board_file_ports import boards

_PROMPT = b'>>> '
_RAW_BANNER = b'raw REPL; CTRL-B to exit\r\n>'
_NAME_ERROR = (
    b'Traceback (most recent call last):\r\n'
    b'  File "<stdin>", line 1, in <module>\r\n'
    b"NameError: name 'INFO' isn't defined\r\n"
)


@dataclass
class ScriptedBoard:
    """One board's answers, and everything that reached it.

    Attributes:
        answers: What the firmware's loop answers each line with, by the
            line; a line with no entry is answered with nothing.
        catches_ctrl_c: Whether the loop survives Ctrl-C, as a 5.0
            firmware's does; a field firmware's ends at the prompt.
        leaves_on: The line the loop leaves for the prompt on, after
            answering it: ``>REPL#bf`` on a 5.0 board.
        start_up: What a restart prints before the loop reads; a restart
            puts the board back in its loop.
        starts: Whether a restart reaches the loop at all; False leaves the
            board at its prompt after ``start_up``, as a ``main.py`` that
            raised does.
        prompt_runs_a_line_feed: Whether the prompt runs a line ended by a
            line feed alone, as MicroPython 1.29.0's does. False is the
            prompt of 1.19.1, which echoes what is typed and runs nothing
            on a line feed.
        answers_after_restart: The loop's answers once it has restarted;
            None keeps ``answers``.
        deaf_after_restart: How many lines the restarted firmware takes and
            does not answer, as one still in its start-up when they arrive.
        state: ``'firmware'``, ``'prompt'`` or ``'raw'``.
        runs: What a raw REPL execution prints, by a piece of text its code
            holds; code matching none prints nothing.
        silent_at_the_window: Whether the board grants raw paste and then
            sends no window size.
        open_fault: Raised by the open, as pyserial raises for a port
            another program holds.
        read_fault: Raised by every read once ``reads_before_fault`` reads
            have been answered.
        close_fault: Raised by the close, as a device that has left raises.
        written: Every write, in order.
    """

    answers: dict[str, list[str]] = field(default_factory=dict)
    catches_ctrl_c: bool = False
    leaves_on: str | None = None
    start_up: list[str] = field(default_factory=list)
    starts: bool = True
    prompt_runs_a_line_feed: bool = True
    answers_after_restart: dict[str, list[str]] | None = None
    deaf_after_restart: int = 0
    state: str = 'firmware'
    runs: dict[str, bytes] = field(default_factory=dict)
    silent_at_the_window: bool = False
    open_fault: Exception | None = None
    read_fault: Exception | None = None
    reads_before_fault: int = 0
    close_fault: Exception | None = None
    written: list[bytes] = field(default_factory=list)
    closed: bool = False

    def sent(self) -> bytes:
        """Everything written to the board, joined."""
        return b''.join(self.written)


class Serial:
    """The pyserial surface mpremote and the file session use."""

    def __init__(self, port=None, timeout=None, **_kwargs):
        self.port = port
        self.timeout = timeout
        self.write_timeout = None
        self._board: ScriptedBoard | None = None
        self._out = bytearray()
        self._line = bytearray()
        self._code = bytearray()
        self._reads = 0
        self._deaf_for = 0

    def isOpen(self) -> bool:
        return self._board is not None

    def open(self) -> None:
        board = boards[self.port.partition('://')[2]]
        if board.open_fault is not None:
            raise board.open_fault
        self._board = board

    def close(self) -> None:
        board, self._board = self._board, None
        if board is not None:
            board.closed = True
            if board.close_fault is not None:
                raise board.close_fault

    @property
    def in_waiting(self) -> int:
        return len(self._out)

    def inWaiting(self) -> int:
        return self.in_waiting

    def read(self, size: int = 1) -> bytes:
        board = self._board
        if board.read_fault is not None:
            if self._reads >= board.reads_before_fault:
                raise board.read_fault
            self._reads += 1
        taken = bytes(self._out[:size])
        del self._out[:size]
        return taken

    def write(self, data: bytes) -> int:
        self._board.written.append(bytes(data))
        for byte in bytes(data):
            self._take(byte)
        return len(data)

    # -- the three states ------------------------------------------------
    def _take(self, byte: int) -> None:
        board = self._board
        if board.state == 'raw':
            self._take_raw(byte)
        elif byte == 3:
            if board.state == 'firmware' and not board.catches_ctrl_c:
                board.state = 'prompt'
                self._out += b'KeyboardInterrupt:\r\n' + _PROMPT
        elif byte == 1 and board.state == 'prompt':
            board.state = 'raw'
            self._out += _RAW_BANNER
        elif byte == 4 and board.state == 'prompt':
            self._restart()
        elif board.state == 'prompt' and not board.prompt_runs_a_line_feed:
            if byte not in (1, 2, 4, ord('\r'), ord('\n')):
                self._out.append(byte)
        elif byte == ord('\n'):
            line, self._line = self._line.decode().strip(), bytearray()
            if board.state == 'firmware':
                self._answer(line)
            elif line:
                self._out += (_NAME_ERROR if line == 'INFO' else b'') + _PROMPT
        elif byte not in (1, 2, 4, ord('\r')):
            self._line.append(byte)

    def _answer(self, line: str) -> None:
        board = self._board
        if line and self._deaf_for:
            self._deaf_for -= 1
            return
        for answer in board.answers.get(line, []):
            self._out += answer.encode() + b'\r\n'
        if line and line == board.leaves_on:
            board.state = 'prompt'
            self._out += b'MicroPython v1.29.0\r\n' + _PROMPT

    def _restart(self) -> None:
        board = self._board
        self._out += b'MPY: soft reboot\r\n'
        for printed in board.start_up:
            self._out += printed.encode() + b'\r\n'
        if board.answers_after_restart is not None:
            board.answers = board.answers_after_restart
        if board.starts:
            board.state = 'firmware'
            self._deaf_for = board.deaf_after_restart
        else:
            self._out += _PROMPT

    def _take_raw(self, byte: int) -> None:
        board = self._board
        if byte == 2:
            board.state = 'prompt'
            self._code.clear()
            self._out += b'\r\n' + _PROMPT
        elif byte == 3:
            self._code.clear()
        elif byte == 4:
            code, self._code = bytes(self._code), bytearray()
            if not code.strip():
                # Ctrl-D on no code: a soft reset that comes back raw.
                self._out += b'OK\r\nMPY: soft reboot\r\n' + _RAW_BANNER
                return
            printed = b''.join(out for piece, out in board.runs.items() if piece.encode() in code)
            self._out += b'OK' + printed + b'\x04\x04>'
        else:
            self._code.append(byte)
            if bytes(self._code) == b'\x05A\x01':
                # The raw-paste request: granted with nothing after it, or
                # understood and not offered, which mpremote takes as the
                # plain raw REPL.
                self._code.clear()
                self._out += b'R\x01' if board.silent_at_the_window else b'R\x00'
