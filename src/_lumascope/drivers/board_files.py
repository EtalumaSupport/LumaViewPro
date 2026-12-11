# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""A board's files, read and written over MicroPython's raw REPL.

MicroPython defines the raw REPL and its raw-paste flow control, and
mpremote is its reference implementation. The session here uses mpremote's
``SerialTransport`` as a library for the entry, the execution, the listing,
the read and the write, and adds what a board in an instrument needs round
them:

- A board on the 5.0 firmware catches Ctrl-C in its loop, so it is asked to
  leave with ``REPL`` and its prompt is read before the entry.
- A write goes to a temporary name, is hashed on the board, and is swapped in
  by one command, the file it replaces kept as ``.bak``: the old file stays
  until the new one is whole on the board.
- A read is compared with the board's own hash of the file.
- Closing restarts the firmware and waits for its answer to ``INFO``; a
  board that had no firmware answering when the session opened, and that
  the session did not change, may come back with none.
- Every failure is one of the drivers' errors, carrying what the board last
  sent.

The session opens its port itself, by name, through a `SerialBackend`, and
belongs to no driver: a caller that holds a driver on the port disconnects
it first and builds another afterwards. Entering restarts the firmware, so a
motor board comes back un-homed.

    with BoardFiles(PYSERIAL, port, '[Backup]') as files:
        data = files.read('motorconfig.json')
    files.answered  # the INFO lines of the firmware that came back
"""

import contextlib
import hashlib
import logging
import stat
import struct
import time
from collections.abc import Iterator

import serial

from _lumascope.drivers.board_link import (
    ERR,
    OK,
    REPLY_TIMEOUT_S,
    build_request,
    is_a_line_of_this_language,
    key_values,
    read_line,
    take_check,
)
from _lumascope.drivers.exceptions import (
    BoardNoReplyError,
    BoardPortFailedError,
    BoardReplyUnreadableError,
    BoardReportedError,
    HardwareError,
)
from _lumascope.drivers.serial_backend import SerialBackend
from _lumascope.drivers.serialboard import (
    INFO_ANSWER_MARK,
    answered_by_a_repl,
    version_and_date_stated,
)

logger = logging.getLogger('LVP.drivers.board_files')
_serial_log = logging.getLogger('LVP.serial')

# How much of what the board last sent the serial log carries with a failure.
HEARD_KEPT = 400

# How long the lines answering one INFO are read for.
INFO_WINDOW_S = 0.5

# How long the opening asks INFO before it goes to the entry unanswered: a
# 5.0 board still starting is silent, and would catch the entry's Ctrl-C.
OPENING_ASK_S = 2.0

# How long a 5.0 board has, after its OK to REPL, to finish its exit routine
# and show the prompt.
PROMPT_AFTER_REPL_S = 5.0

# How long a restarted firmware has to answer INFO. A bound for a board
# that never answers; the firmware answers in the first seconds.
FIRMWARE_ANSWER_S = 20.0

_PROMPT = b'>>> '

# What MicroPython prints as a soft reset begins, on every runtime.
_RESTART_MARK = 'soft reboot'

# The id the one REPL request carries. The session sends no other request
# in the 5.0 language, so no reply can be another's.
_REPL_REQUEST_ID = 'bf'

# Hashes a file on the board into ``h``. The runtime the field firmware
# shipped on names the module uhashlib.
_HASH_ON_BOARD = (
    'try:\n import hashlib\nexcept ImportError:\n import uhashlib as hashlib\n'
    'h=hashlib.sha256()\n'
    'b=memoryview(bytearray(256))\n'
    "with open({name!r},'rb') as f:\n"
    ' while True:\n'
    '  n=f.readinto(b)\n'
    '  if n==0:\n'
    '   break\n'
    '  h.update(b[:n])\n'
)

# Puts a verified temporary file under its name, the file it replaces kept
# as ``.bak``. Errno 2 is a file that is not there, which is no failure of
# either step before the last; anything else raises on the board.
_SWAP_ON_BOARD = (
    'import os\n'
    'try:\n os.remove({bak!r})\nexcept OSError as e:\n if e.args[0]!=2:\n  raise\n'
    'try:\n os.rename({name!r},{bak!r})\nexcept OSError as e:\n if e.args[0]!=2:\n  raise\n'
    'os.rename({tmp!r},{name!r})\n'
)

# Removes the files ``names`` lists, a file that is not there skipped.
_REMOVE_ON_BOARD = (
    'import os\n'
    'for n in {names!r}:\n'
    ' try:\n  os.remove(n)\n except OSError as e:\n  if e.args[0]!=2:\n   raise\n'
)


class _HeardPort:
    """The session's port: pyserial's, keeping the last bytes read from it
    and raising a failure of the port as the drivers' own error.

    mpremote turns a board's ``OSError`` traceback into an ``OSError`` of
    its own, so a port's failure is told here, where it arises, and never
    by its class once it has passed through mpremote.
    """

    def __init__(self, port: serial.SerialBase, name: str):
        self._port = port
        self._name = name
        self.heard = bytearray()

    def _failed(self, doing: str, ex: Exception) -> BoardPortFailedError:
        return BoardPortFailedError(f'{self._name}: the port failed {doing}: {ex}')

    def read(self, size: int = 1) -> bytes:
        try:
            data = self._port.read(size)
        except (serial.SerialException, OSError) as ex:
            raise self._failed('on a read', ex) from ex
        self.heard += data
        del self.heard[:-HEARD_KEPT]
        return data

    def write(self, data: bytes) -> int:
        try:
            return self._port.write(data)
        except (serial.SerialException, OSError) as ex:
            raise self._failed('on a write', ex) from ex

    @property
    def in_waiting(self) -> int:
        try:
            return self._port.in_waiting
        except (serial.SerialException, OSError) as ex:
            raise self._failed('on a read', ex) from ex

    def inWaiting(self) -> int:
        """pyserial's older spelling, which mpremote calls."""
        return self.in_waiting

    def close(self) -> None:
        self._port.close()


class BoardFiles:
    """One session with a board's files, from the open of its port to the
    firmware's answer after it.

    Opening interrupts the firmware and enters the raw REPL; closing leaves
    it, restarts the firmware and waits for its answer. Used as a context
    manager, the close runs on every exit: when the body raised, the body's
    failure is the one raised and a failure of the close is logged beside it.

    Attributes:
        opened: The lines the running firmware answered the opening's
            ``INFO`` with, as `_asked_for_5_0` read them; empty for a board
            that answered nothing, at its prompt among them.
        answered: The lines the restarted firmware answered ``INFO`` with;
            empty until `close` has returned, and after it for a board that
            came back with no firmware as the session found it.

    Both keep a 5.0 board's lines as it wrote them, their checks included:
    they are the record. Every line of the 5.0 language in them is whole,
    one whose check does not hold being raised where it is read.
    """

    def __init__(self, backend: SerialBackend, port: str, label: str):
        """Open ``port`` and enter the board's raw REPL.

        Raises:
            BoardPortFailedError: the port could not be opened (another
                program holds it, the board is gone, or the backend's
                boards have no files), or it failed.
            BoardReplyUnreadableError: a 5.0 board's answer to ``INFO`` or
                to ``REPL`` was damaged; nothing was written.
            BoardReportedError: a 5.0 board refused ``REPL``.
            BoardNoReplyError: the board did not enter the raw REPL.
        """
        self._label = label
        self._name = port
        self._unread = bytearray()
        self.opened: tuple[str, ...] = ()
        self.answered: tuple[str, ...] = ()
        # Whether the session wrote to the board or ran code on it, either of
        # which can change what starts at the restart.
        self._changed = False
        self._transport = backend.open_file_transport(port)
        self._port: _HeardPort | None = _HeardPort(self._transport.serial, port)
        self._transport.serial = self._port
        _serial_log.info(f'{label} FILES open port={port}')
        try:
            if self._asked_for_5_0():
                self._leave_the_5_0_loop()
            with self._told('entering the raw REPL'):
                self._transport.enter_raw_repl()
        except BaseException:
            self._close_port()
            raise

    def __enter__(self) -> 'BoardFiles':
        return self

    def __exit__(self, exc_type, exc, traceback) -> bool:
        if self._port is None:
            return False
        if exc is None:
            self.close()
            return False
        try:
            self.close()
        except HardwareError as closing:
            logger.error(f'{self._label} {self._name}: the close also failed: {closing}')
        return False

    # ------------------------------------------------------------------
    # The file operations
    # ------------------------------------------------------------------
    def names(self) -> list[str]:
        """The names in the board's root directory; [] is a board with none.

        Raises:
            HardwareError: as `_told` raises.
        """
        return [name for name, _ in self.listing()]

    def listing(self) -> list[tuple[str, bool]]:
        """Each name in the board's root directory, with whether it is a
        folder.

        Raises:
            HardwareError: as `_told` raises.
        """
        with self._told('listing the files'):
            return [
                (entry.name, stat.S_ISDIR(entry.st_mode)) for entry in self._transport.fs_listdir()
            ]

    def read(self, name: str) -> bytes:
        """The contents of the file ``name``, equal to what the board hashes.

        Raises:
            BoardReportedError: the board raised, a missing file among them,
                or it cannot hash.
            BoardReplyUnreadableError: what arrived is not what the board
                hashed.
            HardwareError: as `_told` raises.
        """
        with self._told(f'reading {name}'):
            data = bytes(self._transport.fs_readfile(name))
            on_board = self._hash_on_board(name)
        if hashlib.sha256(data).digest() != on_board:
            raise self._failure(
                BoardReplyUnreadableError,
                f'reading {name}: the {len(data)} bytes that arrived are not the file the '
                f'board hashed',
            )
        return data

    def write(self, name: str, data: bytes) -> None:
        """Put ``data`` on the board as the file ``name``.

        The bytes go to ``<name>.tmp``; once the board's hash of that file is
        the hash of ``data`` it is renamed to ``name``, the file it replaces
        to ``<name>.bak``. Until then the old file is untouched; a
        temporary file that failed its hash stays, and the next write of the
        name replaces it.

        Raises:
            BoardReplyUnreadableError: the board's hash of what it received
                differs; the old file is in place.
            BoardReportedError: the board raised, in the write, the hash or
                the swap.
            HardwareError: as `_told` raises.
        """
        tmp = f'{name}.tmp'
        self._changed = True
        with self._told(f'writing {name}'):
            self._transport.fs_writefile(tmp, data)
            on_board = self._hash_on_board(tmp)
        if hashlib.sha256(data).digest() != on_board:
            raise self._failure(
                BoardReplyUnreadableError,
                f'writing {name}: the board received other than the {len(data)} bytes sent; '
                f'{name} is unchanged',
            )
        with self._told(f'putting {name} in place'):
            self._transport.exec(_SWAP_ON_BOARD.format(name=name, tmp=tmp, bak=f'{name}.bak'))
        logger.info(f'{self._label} wrote {name} ({len(data)} bytes, hashed on the board)')

    def remove(self, names: list[str]) -> None:
        """Remove each file of ``names`` from the board; one that is not
        there is no failure.

        Raises:
            BoardReportedError: the board raised removing one.
            HardwareError: as `_told` raises.
        """
        if not names:
            return
        with self._told(f'removing {", ".join(names)}'):
            self._transport.exec(_REMOVE_ON_BOARD.format(names=names))
        logger.info(f'{self._label} removed {", ".join(names)}')

    def run(self, code: str) -> bytes:
        """Run ``code`` on the board and return what it printed.

        Raises:
            BoardReportedError: the code raised; its traceback is in the words.
            HardwareError: as `_told` raises.
        """
        self._changed = True
        with self._told('running code'):
            return self._transport.exec(code)

    def _hash_on_board(self, name: str) -> bytes:
        """The board's SHA-256 of its file ``name``. Called inside `_told`."""
        self._transport.exec(_HASH_ON_BOARD.format(name=name))
        return self._transport.eval('h.digest()')

    # ------------------------------------------------------------------
    # The two endings
    # ------------------------------------------------------------------
    def close(self) -> tuple[str, ...]:
        """Leave the raw REPL, restart the firmware, wait for its answer to
        ``INFO`` and close the port, whatever the wait found.

        Returns:
            The lines the firmware answered with, also kept as ``answered``;
            none when the restart ended at the prompt on a board that had no
            firmware answering at the open and that the session did not
            change: the board as the session found it.

        Raises:
            BoardReportedError: the restart ended at the prompt on a board
                whose firmware answered at the open, or that the session
                wrote to or ran code on: no firmware is running, and what the
                board printed, its traceback, is in the words.
            BoardNoReplyError: no firmware answered in ``FIRMWARE_ANSWER_S``.
            BoardReplyUnreadableError: a 5.0 firmware answered, and its
                answer was damaged.
            BoardPortFailedError: the port failed.
        """
        try:
            with self._told('leaving the raw REPL'):
                self._transport.exit_raw_repl()
                # Ctrl-D at the prompt: a soft reset, which starts main.py.
                self._port.write(b'\x04')
            self.answered = self._firmware_answer()
        finally:
            self._close_port()
        _serial_log.info(f'{self._label} FILES closed port={self._name}: {self.answered!r}')
        return self.answered

    def leave_running(self, code: str) -> None:
        """Send ``code``, read no reply to its run, and close the port: the
        ending for code that takes the board off the port, as
        ``machine.bootloader()`` does.

        Raises:
            HardwareError: the board did not take the code, as `_told` raises.
        """
        try:
            with self._told('sending code that leaves the port'):
                self._transport.exec_raw_no_follow(code)
        finally:
            self._close_port()

    def _close_port(self) -> None:
        """Close by pyserial's own close, as every driver closes these boards.

        mpremote's ``close()`` sets RTS and DTR first, for another family of
        boards, and on a device that has left it raises before it closes.
        """
        port, self._port = self._port, None
        if port is None:
            return
        try:
            port.close()
        except (serial.SerialException, OSError) as ex:
            # A device that has left, as a board gone to its bootloader has.
            logger.info(f'{self._label} Closing {self._name} failed: {ex}')

    # ------------------------------------------------------------------
    # The firmware on either side of the session
    # ------------------------------------------------------------------
    def _asked_for_5_0(self) -> bool:
        """Ask ``INFO`` and answer whether a 5.0 firmware is the one running.

        ``INFO`` as a plain line is the one request every firmware answers.
        A field firmware's answer, either REPL's and silence all go to the
        entry, which interrupts a running program and takes a board at
        either REPL. The answer that decided is kept as ``opened``.

        Raises:
            BoardReplyUnreadableError: a 5.0 board answered, and a line of
                its answer was damaged.
        """
        deadline = time.monotonic() + OPENING_ASK_S
        while time.monotonic() < deadline:
            lines = self._ask_info()
            if any(is_a_line_of_this_language(line) for line in lines):
                self._judge_the_5_0_lines(lines, "the opening's INFO")
                self.opened = tuple(lines)
                return True
            if any(INFO_ANSWER_MARK in line for line in lines):
                self.opened = tuple(lines)
                return False
            if answered_by_a_repl(lines):
                return False
        return False

    def _leave_the_5_0_loop(self) -> None:
        """Send ``REPL`` and read the prompt.

        The board writes its ``OK`` before its exit routine runs (the LED
        board's turns every channel dark), so an entry sent on the ``OK``
        could interrupt it; the prompt comes after it.

        Raises:
            BoardReportedError: the board answered ``ERR`` and is still in
                its loop.
            BoardReplyUnreadableError: a line of the language came damaged.
            BoardNoReplyError: no status line came, or no prompt after it.
        """
        request = build_request('REPL', (), _REPL_REQUEST_ID)
        self._port.write(request)
        deadline = time.monotonic() + REPLY_TIMEOUT_S
        while True:
            raw = self._next_line(deadline)
            if raw is None:
                raise self._failure(
                    BoardNoReplyError, f'{request!r}: no status line in {REPLY_TIMEOUT_S} s'
                )
            if not is_a_line_of_this_language(raw.decode('ascii', 'replace')):
                continue
            line = read_line(self._checked(raw, f'{request!r}'))
            if line is None or line.request_id != _REPL_REQUEST_ID:
                continue
            if line.kind == ERR:
                raise self._failure(
                    BoardReportedError,
                    f'{request!r}: the board answered {raw!r} and has not left its loop',
                    code=line.words.partition(' ')[0] or None,
                )
            if line.kind == OK:
                break
        deadline = time.monotonic() + PROMPT_AFTER_REPL_S
        while not self._unread.endswith(_PROMPT):
            if not self._take(deadline):
                raise self._failure(
                    BoardNoReplyError,
                    f'{request!r}: answered OK, and no prompt came in {PROMPT_AFTER_REPL_S} s',
                )
        self._unread.clear()

    def _firmware_answer(self) -> tuple[str, ...]:
        """Ask ``INFO`` until the restarted firmware answers; its lines.

        A 5.0 board's answer is an ``OK`` stating ``board=``. A field
        firmware's is a line carrying ``Firmware:``, and two of them print
        such a line once as they start, before their loop reads anything:
        so a ``Firmware:`` line counts only when its ``INFO`` was sent after
        an earlier one had been read, which makes it the loop's.

        A board with no firmware running is read, not asked: after the
        restart's own line it prints what its ``main.py`` raised and then the
        prompt, an unfinished line. The prompt of MicroPython 1.19.1 runs
        nothing on the line feed ``INFO`` ends with, so it never answers.
        The prompt printed before the restart, on leaving the raw REPL, is
        finished by the restart's line and is not that one. The prompt is
        the answer, none, on a board whose firmware did not answer at the
        open and that the session did not change: a backup of a board whose
        ``main.py`` raises reads its files and leaves it as it was.

        Raises:
            BoardReplyUnreadableError: a line of the 5.0 language in the
                answer was damaged.
        """
        deadline = time.monotonic() + FIRMWARE_ANSWER_S
        start_up_line_read = False
        restarted = False
        while time.monotonic() < deadline:
            was_read = start_up_line_read
            lines = self._ask_info()
            restarted = restarted or any(_RESTART_MARK in line for line in lines)
            if restarted and self._unread.startswith(_PROMPT):
                if not self.opened and not self._changed:
                    logger.info(
                        f'{self._label} {self._name}: back at the MicroPython prompt, as the '
                        'session found it: no firmware answered before the session or after it'
                    )
                    return ()
                raise self._failure(
                    BoardReportedError,
                    'after the restart the board is at the MicroPython prompt: no firmware '
                    f'is running; it printed: {self._printed_since_the_restart()}',
                )
            self._judge_the_5_0_lines(lines, "the restarted firmware's INFO")
            if any(_info_of_a_5_0_board(line) is not None for line in lines):
                # Its reply alone: the restart's own print is read in the
                # same window, and is no line of the 5.0 language.
                return tuple(line for line in lines if is_a_line_of_this_language(line))
            if any(INFO_ANSWER_MARK in line for line in lines):
                if was_read:
                    return tuple(lines)
                start_up_line_read = True
        raise self._failure(
            BoardNoReplyError,
            f'after the restart no firmware answered INFO in {FIRMWARE_ANSWER_S} s; '
            f'it printed: {self._printed_since_the_restart()}',
        )

    def _printed_since_the_restart(self) -> str:
        """What the board printed from its restart's own line on, as text:
        what its ``main.py`` raised, or printed and never answered after,
        the words a person reports."""
        heard = self._heard().decode('utf-8', 'replace')
        # From the start of the restart's line; a restart line already past
        # what is kept leaves only what followed it, which is all kept.
        mark = heard.rfind(_RESTART_MARK)
        since = heard[heard.rfind('\n', 0, mark) + 1 :] if mark >= 0 else heard
        return ' / '.join(
            line.strip() for line in since.splitlines() if line.strip() not in ('', '>>>')
        )

    def _judge_the_5_0_lines(self, lines: list[str], doing: str) -> None:
        """Verify the check of each line of the 5.0 language in ``lines``.

        Raises:
            BoardReplyUnreadableError: one's check does not hold.
        """
        for line in lines:
            if is_a_line_of_this_language(line):
                self._checked(line.encode('ascii', 'replace'), doing)

    def _checked(self, line: bytes, doing: str) -> bytes:
        """``line`` without its check (`take_check`), a failure raised as
        the session's, with what the board last sent logged beside it.

        Raises:
            BoardReplyUnreadableError: its check does not hold.
        """
        try:
            return take_check(line, doing)
        except BoardReplyUnreadableError as ex:
            raise self._failure(
                BoardReplyUnreadableError, str(ex), in_the_language=ex.in_the_language
            ) from ex

    def _ask_info(self) -> list[str]:
        """Write ``INFO`` as the plain line and return the whole lines read
        in the ``INFO_WINDOW_S`` after it."""
        self._port.write(b'INFO\n')
        deadline = time.monotonic() + INFO_WINDOW_S
        lines = []
        while (raw := self._next_line(deadline)) is not None:
            text = raw.decode('utf-8', 'replace').strip()
            if text:
                lines.append(text)
        return lines

    def _next_line(self, deadline: float) -> bytes | None:
        """The next whole line, without its ending; None when the deadline
        passes first, the piece that has come staying held.

        `BoardLink` reads lines by deadline too, on a port it opened at a
        read timeout of its own. This port's timeout is mpremote's, five
        seconds, and is never written here, so a read waits for nothing:
        `_take` polls ``in_waiting``.
        """
        while True:
            end = self._unread.find(b'\n')
            if end >= 0:
                line = bytes(self._unread[:end]).rstrip(b'\r')
                del self._unread[: end + 1]
                return line
            if not self._take(deadline):
                return None

    def _take(self, deadline: float) -> bool:
        """Move what the port holds into ``_unread``, waiting for a byte
        until ``deadline``; whether any came."""
        while True:
            waiting = self._port.in_waiting
            if waiting:
                self._unread += self._port.read(waiting)
                return True
            if time.monotonic() >= deadline:
                return False
            time.sleep(0.01)

    # ------------------------------------------------------------------
    # Failures
    # ------------------------------------------------------------------
    def _failure(self, kind: type[HardwareError], words: str, **facts) -> HardwareError:
        """One of the drivers' errors, logged to the serial log with what the
        board last sent, which its words leave out."""
        failure = kind(f'{self._label} {self._name}: {words}', **facts)
        _serial_log.warning(
            f'FILES {type(failure).__name__}: {failure}; the board last sent {self._heard()!r}'
        )
        return failure

    def _heard(self) -> bytes:
        """The bytes the board last sent, up to ``HEARD_KEPT``."""
        return bytes(self._port.heard) if self._port is not None else b''

    @contextlib.contextmanager
    def _told(self, doing: str) -> Iterator[None]:
        """Raise whatever a call into mpremote raises as the drivers' error.

        Raises:
            BoardPortFailedError: the port failed (`_HeardPort`).
            BoardReportedError: the code raised on the board, a missing
                file among them.
            BoardNoReplyError: the board did not answer a stage of the raw
                REPL in mpremote's bound.
            BoardReplyUnreadableError: the reply was short or garbled.
        """
        from mpremote.transport import TransportError, TransportExecError

        try:
            yield
        except HardwareError as ex:
            _serial_log.warning(
                f'{self._label} FILES {doing}: {type(ex).__name__}: {ex}; '
                f'the board last sent {self._heard()!r}'
            )
            raise
        except TransportExecError as ex:
            raise self._failure(
                BoardReportedError, f'{doing}: the board raised: {ex.error_output.strip()}'
            ) from ex
        except TransportError as ex:
            raise self._failure(BoardNoReplyError, f'{doing}: {ex}') from ex
        except OSError as ex:
            # mpremote's own, made from the board's OSError traceback; the
            # port's failures are raised by `_HeardPort` as the case above.
            raise self._failure(BoardReportedError, f'{doing}: the board raised: {ex}') from ex
        except (struct.error, SyntaxError, ValueError, TypeError) as ex:
            # What mpremote raises reading a reply that is short or not
            # what the stage sends: it unpacks and evaluates what arrived.
            raise self._failure(
                BoardReplyUnreadableError, f'{doing}: {type(ex).__name__}: {ex}'
            ) from ex


def _info_of_a_5_0_board(text: str) -> dict[str, str] | None:
    """What a 5.0 board's ``OK`` to ``INFO`` states, by key; None for any
    other line. Such an answer states ``board=``.

    Raises:
        BoardReplyUnreadableError: a line of the 5.0 language whose check
            does not hold; the session raises those where it reads them,
            so ``opened`` and ``answered`` hold none.
    """
    if not is_a_line_of_this_language(text):
        return None
    line = read_line(take_check(text.strip().encode('ascii', 'replace'), 'an INFO answer'))
    if line is None or line.kind != OK:
        return None
    stated = key_values(' '.join(word for word in line.words.split() if '=' in word))
    return stated if 'board' in stated else None


def stated_by_a_5_0_board(answered: tuple[str, ...]) -> dict[str, str] | None:
    """What a 5.0 board's ``INFO`` answer states of it, by key (``board``,
    ``build``, ``uid`` among them); None for the answer of any other
    firmware, and for none."""
    for text in answered:
        stated = _info_of_a_5_0_board(text)
        if stated is not None:
            return stated
    return None


def firmware_stated(answered: tuple[str, ...]) -> str | None:
    """The firmware an ``INFO`` answer names: a 5.0 board's ``fw=`` as it is,
    else the version the field and 3.0 firmwares state, else their date."""
    stated = stated_by_a_5_0_board(answered)
    if stated is not None:
        return stated.get('fw')
    version, date = version_and_date_stated('\n'.join(answered))
    return version or date
