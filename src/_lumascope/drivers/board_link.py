# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The host's half of the one language a 5.0 board speaks: a request written,
and its reply read to the end.

A request is one line: a start character, a verb, its arguments separated by
single spaces, an id, a check, a line feed.

    >ON 5 999.5#k3*1a2b3c4d

A reply is zero or more data lines and then exactly one status line, each
line ending in its check. A line's first word says which it is:

    OK    the status line of a request that was done; its values, the id last
    ERR   the status line of a request that was refused; a code, words, the id
    +     a data line of the reply now being sent
    !     a line nobody asked for

The status line carrying the request's id is the end of its reply: nothing
here counts lines or waits out a pause.

The check is ``*`` and eight lower-case hex digits, the CRC-32 of the line's
bytes before it (a request's after its start character), so a line changed
on its way is told from a whole one. Every line read is judged by its check
before anything reads it: a line whose check does not hold is the board
failing, raised, and never read for a value. The board refuses a request
whose check does not hold with ``BAD_CHECK`` and does not do it.

The start character tells the board a line starts here, so a piece of an
earlier request the board still holds is dropped and never joined to this
one. A line ending written on its own would do the opposite and finish the
piece as a request, so nothing here writes one.

The id is what makes a reply this request's. A reply that arrives after its
request was given up on carries that request's id, and is dropped by name
where a flush before each write would miss one that lands after it; so
nothing is flushed, and bytes the port holds are read as the lines they are.

A board is found the same way whichever it is: by its USB pair, asked
``INFO``, and taken when it states the driver's own board word in a version
of the language known here. `LinkedBoard` is that, with the port's close;
each 5.0 driver states its pair, its word and its label.

The field and 3.0 firmwares speak another language through `serialboard`,
which shares nothing with this module.
"""

import itertools
import logging
import threading
import time
import zlib
from dataclasses import dataclass
from types import MappingProxyType
from typing import ClassVar

from _lumascope.drivers.exceptions import (
    BoardNoReplyError,
    BoardPortFailedError,
    BoardReplyUnreadableError,
    BoardReportedError,
    HardwareError,
)
from _lumascope.drivers.serial_backend import SERIAL_PORT_ERRORS, SerialBackend
from _lumascope.lib.log_helpers import VERBOSE

logger = logging.getLogger('LVP.drivers.board_link')
_serial_log = logging.getLogger('LVP.serial')

# The versions of the language spoken here (``INFO``'s ``proto``), each with
# the first LumaViewPro version every build of which speaks it: what a person
# is told a board needs once it runs a build in that language. A version set
# in version.txt before the language was spoken does not count, since its
# earlier builds decline the board.
PROTOCOL_VERSIONS = MappingProxyType({'2': '4.1.0-beta1'})

# How long one reply may take. An exchange as built is a few milliseconds on
# a bare Pico; the bound is for a board that has stopped answering.
REPLY_TIMEOUT_S = 1.0

# The port's read timeout, set when the link opens the port and never
# after. A read returns at its first byte, so a reply's time does not wait
# on it; it bounds how far past its deadline a read with nothing to read
# can run.
READ_TICK_S = 0.05

# The longest line a board takes, its start character, its check and its
# line feed included; a longer one is refused whole by the board.
LINE_LIMIT = 64

# A line's check: '*' and eight lower-case hex digits, its last nine bytes.
_CHECK_MARK = b'*'
_CHECK_LENGTH = 9
_HEX_DIGITS = frozenset(b'0123456789abcdef')

OK = 'OK'
ERR = 'ERR'
DATA = '+'
UNSOLICITED = '!'

# Every code a refusal carries.
ERROR_CODES = frozenset(
    {
        'BAD_PARAM',
        'UNKNOWN_CMD',
        'HW_ERROR',
        'RANGE',
        'SAFETY',
        'BUSY',
        'TIMEOUT',
        'NOT_PRESENT',
        'BAD_CHECK',
        'DRIVER_FAULT',
    }
)

_ID_CHARACTERS = '0123456789abcdefghijklmnopqrstuvwxyz'
_VERB_CHARACTERS = frozenset('ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789')
# The start character, the id's mark and the check's are their marks and
# nothing else, in either direction.
_MARKS = frozenset('>#*')


def check_of(data: bytes) -> bytes:
    """The check of ``data``: its CRC-32 as eight lower-case hex digits."""
    return b'%08x' % zlib.crc32(data)


def build_request(verb: str, arguments: tuple[str, ...], request_id: str) -> bytes:
    """One request line, as the bytes written to the board.

    Raises:
        ValueError: the grammar does not allow the request (a verb that is
            not upper-case letters and digits, an argument that is empty or
            holds a space, a mark or a character that is not printable
            ASCII, an id that is not one or two of 0-9a-z), or its line,
            its check counted, is longer than ``LINE_LIMIT``.
    """
    if not verb or not _VERB_CHARACTERS.issuperset(verb):
        raise ValueError(f'a verb is upper-case letters and digits, not {verb!r}')
    for argument in arguments:
        if not argument or not all('!' <= c <= '~' and c not in _MARKS for c in argument):
            raise ValueError(
                f'an argument of {verb} is printable ASCII with no space, >, # or *, '
                f'not {argument!r}'
            )
    if not 1 <= len(request_id) <= 2 or not set(_ID_CHARACTERS).issuperset(request_id):
        raise ValueError(f'an id is one or two of 0-9a-z, not {request_id!r}')
    request = f'{" ".join((verb, *arguments))}#{request_id}'.encode('ascii')
    line = b'>' + request + _CHECK_MARK + check_of(request) + b'\n'
    if len(line) > LINE_LIMIT:
        raise ValueError(f'a request is at most {LINE_LIMIT} bytes; {line!r} is {len(line)}')
    return line


@dataclass(frozen=True)
class ReplyLine:
    """One line a board wrote.

    Attributes:
        kind: ``OK``, ``ERR``, ``DATA`` or ``UNSOLICITED``.
        words: What follows the first word, without the id.
        request_id: The id a status line carries, None when it carries none;
            None on every other kind.
    """

    kind: str
    words: str
    request_id: str | None = None


def read_line(line: bytes) -> ReplyLine | None:
    """Read one whole line, without its line feed and its check
    (`take_check`); None when it is none of the four kinds."""
    try:
        text = line.decode('ascii')
    except UnicodeDecodeError:
        return None
    kind, _, words = text.partition(' ')
    if kind in (DATA, UNSOLICITED):
        return ReplyLine(kind, words)
    if kind not in (OK, ERR):
        return None
    # The board writes a '#' nowhere but before the id, which ends the line.
    words, mark, request_id = words.partition('#')
    return ReplyLine(kind, words.rstrip(' '), request_id if mark else None)


def _has_a_check(line: bytes) -> bool:
    """Whether ``line`` ends in a check's shape, whether or not it holds."""
    return (
        len(line) >= _CHECK_LENGTH
        and line[-_CHECK_LENGTH:-8] == _CHECK_MARK
        and _HEX_DIGITS.issuperset(line[-8:])
    )


def _is_a_line_of_this_language(line: bytes) -> bool:
    if not _has_a_check(line):
        return False
    return line[:-_CHECK_LENGTH].partition(b' ')[0] in (b'OK', b'ERR', b'+', b'!')


def is_a_line_of_this_language(text: str) -> bool:
    """Whether ``text`` is a line only a 5.0 board writes: one of the
    language's four kinds, ending in a check's shape, whether or not the
    check holds.

    No field firmware's line meets it: theirs begin ``RE:``, ``Firmware:``
    or prose, and their echo of a request is upper-cased. For a driver of
    another language that has asked ``INFO`` its own way and must tell
    whose board answered, and for the file session's readers.
    """
    return _is_a_line_of_this_language(text.strip().encode('ascii', 'replace'))


def take_check(line: bytes, where: str, *, after_a_whole_line: bool = False) -> bytes:
    """``line``, a whole line a board wrote without its line feed, with its
    check verified and taken off.

    Args:
        line: The line.
        where: Who read it, and for what, as the words of a failure begin.
        after_a_whole_line: Whether a whole line of this language came
            before it in the same reply, which tells that the board writes
            the language though this line no longer looks it.

    Raises:
        BoardReplyUnreadableError: the check does not hold, or the line has
            none; ``in_the_language`` says whether the board wrote the
            language: the line meets `is_a_line_of_this_language`, or
            ``after_a_whole_line``.
    """
    body = line[:-_CHECK_LENGTH]
    if _has_a_check(line) and line[-8:] == check_of(body):
        return body
    failed = 'its check does not hold' if _has_a_check(line) else 'it carries no check'
    raise BoardReplyUnreadableError(
        f'{where}: the board wrote {line!r}, and {failed}',
        in_the_language=_is_a_line_of_this_language(line) or after_a_whole_line,
    )


def key_values(words: str) -> dict[str, str]:
    """``key=value`` words by key, of a 5.0 line whose check held.

    Raises:
        BoardReplyUnreadableError: a word holds no ``=``; ``in_the_language``,
            the line having been whole.
    """
    stated = {}
    for word in words.split():
        key, mark, value = word.partition('=')
        if not mark:
            raise BoardReplyUnreadableError(
                f'the word {word!r} of {words!r} is no key=value', in_the_language=True
            )
        stated[key] = value
    return stated


@dataclass(frozen=True)
class Reply:
    """What a board answered a request it did.

    Attributes:
        values: The words of its ``OK`` line, ``''`` for none.
        data: Its data lines, in the order written, each without its ``+``.
    """

    values: str
    data: tuple[str, ...]


class BoardLink:
    """One board's port, and the exchanges made over it one at a time.

    The link opens the port itself, at a read timeout of ``READ_TICK_S``,
    and nothing writes the port's timeouts after that: on Windows pyserial's
    timeout setter reconfigures the port (``SetCommTimeouts`` and the whole
    DCB by ``SetCommState``), and bytes arriving while it does are changed.
    Each reply's deadline is kept by the link's own clock.
    """

    def __init__(self, backend: SerialBackend, device: str, label: str):
        """Open the port on ``device`` through ``backend``; ``label`` is the
        name the board goes by in the log and in what is raised.

        Raises:
            SERIAL_PORT_ERRORS: the port could not be opened.
        """
        self._port = backend.open(
            port=device, baudrate=115200, timeout=READ_TICK_S, write_timeout=REPLY_TIMEOUT_S
        )
        self._label = label
        self._lock = threading.Lock()
        # Two characters, so 1296 requests pass before an id comes round
        # again: a late reply never carries the id of the request it lands on.
        self._ids = itertools.cycle(a + b for a in _ID_CHARACTERS for b in _ID_CHARACTERS)
        # Bytes read and not yet a line: a reply can arrive in pieces, and a
        # piece is judged only once its line feed has come.
        self._unread = bytearray()

    def ask(self, verb: str, *arguments: str, timeout_s: float) -> Reply:
        """Send one request and read its reply.

        Args:
            verb: The command, upper-case letters and digits.
            *arguments: Its arguments, each already the text the board reads.
            timeout_s: How long the reply's status line may take from the write.

        Raises:
            ValueError: the grammar does not allow the request, or its line
                is over ``LINE_LIMIT``; nothing was written.
            BoardNoReplyError: no status line carrying this request's id came
                in time. The board may or may not have done the request.
            BoardReportedError: the board answered ``ERR``; ``code`` is its code,
                ``BAD_CHECK`` for a request that reached it changed.
            BoardReplyUnreadableError: the board wrote a whole line whose
                check does not hold, or that has none, or that is none of
                the four kinds; ``in_the_language`` as `take_check` says.
            BoardPortFailedError: the port failed.
        """
        with self._lock:
            request_id = next(self._ids)
            request = build_request(verb, arguments, request_id)
            started = time.monotonic()
            deadline = started + timeout_s
            try:
                try:
                    self._port.write(request)
                    reply = self._read_reply(request, request_id, deadline, timeout_s)
                except SERIAL_PORT_ERRORS as ex:
                    raise BoardPortFailedError(f'{self._label}: {request!r}: {ex}') from ex
            except HardwareError as ex:
                # The trace holds every exchange, the ones that failed too:
                # what is raised goes up, and may be caught before any log.
                _serial_log.info(
                    '%s %r -> %s (%.1fms)',
                    self._label,
                    request,
                    type(ex).__name__,
                    (time.monotonic() - started) * 1e3,
                )
                raise
            _serial_log.log(
                VERBOSE,
                '%s %r -> %r %r (%.1fms)',
                self._label,
                request,
                reply.values,
                reply.data,
                (time.monotonic() - started) * 1e3,
            )
            return reply

    def _read_reply(
        self, request: bytes, request_id: str, deadline: float, timeout_s: float
    ) -> Reply:
        data: list[str] = []
        whole_line_read = False
        while True:
            raw = self._next_line(deadline)
            if raw is None:
                raise BoardNoReplyError(
                    f'{self._label}: {request!r}: no status line in {timeout_s} s'
                    + (f'; holding the piece {bytes(self._unread)!r}' if self._unread else '')
                )
            raw = take_check(raw, f'{self._label}: {request!r}', after_a_whole_line=whole_line_read)
            whole_line_read = True
            line = read_line(raw)
            if line is None:
                raise BoardReplyUnreadableError(
                    f'{self._label}: {request!r}: the board wrote {raw!r}', in_the_language=True
                )
            if line.kind == UNSOLICITED:
                _serial_log.info('%s: unsolicited: %r', self._label, raw)
            elif line.kind == DATA:
                data.append(line.words)
            elif line.request_id != request_id:
                # Another request's reply, or one whose id was lost: its data
                # lines came before it and are not this request's either.
                _serial_log.warning(
                    '%s: %r: dropped a reply that is not its own: %r after data %r',
                    self._label,
                    request,
                    raw,
                    data,
                )
                data.clear()
            elif line.kind == ERR:
                code, _, said = line.words.partition(' ')
                if not code:
                    raise BoardReplyUnreadableError(
                        f'{self._label}: {request!r}: an ERR with no code: {raw!r}',
                        in_the_language=True,
                    )
                raise BoardReportedError(
                    f'{self._label}: {request!r}: the board answered {raw!r}',
                    code=code,
                    said=said,
                )
            else:
                return Reply(line.words, tuple(data))

    def _next_line(self, deadline: float) -> bytes | None:
        """The next whole line, without its line feed; None when the deadline
        passes first, whatever piece has come staying held for its end.

        Each read waits at most the port's ``READ_TICK_S``, so the deadline
        is kept to within one tick with no timeout written to the port.
        `BoardFiles` reads lines by deadline too, on mpremote's port, whose
        timeout is mpremote's: it polls ``in_waiting`` instead.
        """
        while True:
            end = self._unread.find(b'\n')
            if end >= 0:
                line = bytes(self._unread[:end])
                del self._unread[: end + 1]
                return line
            if time.monotonic() >= deadline:
                return None
            self._unread += self._port.read(max(1, self._port.in_waiting))

    def close(self) -> None:
        """Close the port.

        Raises:
            SERIAL_PORT_ERRORS: the close failed.
        """
        self._port.close()


class LinkedBoard:
    """One 5.0 board, from the search for it to its port's close.

    Constructed on every host the registry tries its driver on, so it opens
    only a port with its board's USB identity, closes one whose ``INFO`` is
    not its board's, and never raises for finding none: it answers
    ``found = False``, and names in ``another_drivers_board`` a 5.0 board
    that does not state its board word in a language version known here,
    which the registry passes on.

    Attributes:
        USB_ID: The (vendor ID, product ID) the board answers discovery with.
        BOARD_WORD: What its ``INFO`` states as ``board=``.
        LABEL: The name it goes by in the log and in what is raised.
        found: Whether a board of this kind was taken.
        port: The device it was found on, None when none was.
        firmware_version: What its ``INFO`` stated as ``fw=``.
        info: Every fact its ``INFO`` stated, by key; empty when none was taken.
        verbs: The verbs its ``INFO`` listed; empty when none was taken.

    Raises:
        HardwareError: a port with the board's identity failed while it was
            asked, its board refused ``INFO``, or a 5.0 board's answer was
            damaged (``BoardReplyUnreadableError`` stating
            ``in_the_language``); the port is closed first.
    """

    USB_ID: ClassVar[tuple[int, int]]
    BOARD_WORD: ClassVar[str]
    LABEL: ClassVar[str]

    def __init__(self, backend: SerialBackend):
        self._backend = backend
        self._link: BoardLink | None = None
        self.port: str | None = None
        self.firmware_version: str | None = None
        self.info: dict[str, str] = {}
        self.verbs: frozenset[str] = frozenset()
        self.another_drivers_board: str | None = None
        self.found = self._open_identified()
        self.firmware_responding = self.found

    def _open_identified(self) -> bool:
        """Open the first port with the board's USB identity whose ``INFO``
        is this board's; whether one was found."""
        for info in self._backend.comports():
            if (info.vid, info.pid) != self.USB_ID:
                continue
            try:
                link = BoardLink(self._backend, info.device, self.LABEL)
            except SERIAL_PORT_ERRORS as ex:
                logger.warning(f'{self.LABEL} {info.device} could not be opened: {ex}')
                continue
            # The judgement of what answered sits in this one try, so the
            # port is closed on any raise: a port left open refuses every
            # later open of it in the process.
            try:
                reply = link.ask('INFO', timeout_s=REPLY_TIMEOUT_S)
                stated = key_values(reply.values)
            except (BoardNoReplyError, BoardReplyUnreadableError) as ex:
                link.close()
                if isinstance(ex, BoardReplyUnreadableError) and ex.in_the_language:
                    # A 5.0 board whose answer was damaged: it is this
                    # language's board failing, never another firmware's.
                    logger.warning(
                        f'{self.LABEL} {info.device} is a 5.0 board and its answer to INFO '
                        f'was damaged; closed ({ex})'
                    )
                    raise
                # Not this language: a field board, or a board answering
                # nothing. The field driver is the one that judges those.
                logger.info(f'{self.LABEL} {info.device} is not a 5.0 board; closed ({ex})')
                continue
            except BaseException:
                link.close()
                raise
            if (
                stated.get('board') != self.BOARD_WORD
                or stated.get('proto') not in PROTOCOL_VERSIONS
            ):
                link.close()
                self.another_drivers_board = (
                    f'a 5.0 board stating board={stated.get("board")} proto={stated.get("proto")}'
                )
                logger.info(
                    f'{self.LABEL} {info.device} is a 5.0 board and not a {self.BOARD_WORD} '
                    f'board in a language version known here ({stated}); closed'
                )
                continue
            self._link, self.port = link, info.device
            self.firmware_version = stated.get('fw')
            self.info = stated
            self.verbs = frozenset(word for line in reply.data for word in line.split())
            logger.info(f'{self.LABEL} {info.device} answered INFO: {stated}')
            return True
        logger.info(f'{self.LABEL} No 5.0 {self.BOARD_WORD} board found')
        return False

    @property
    def firmware_build(self) -> str | None:
        """The commit the board's files were compiled from, as ``INFO`` stated it."""
        return self.info.get('build')

    @property
    def chip_uid(self) -> str | None:
        """The board's microcontroller's unique id, in hex, as ``INFO`` stated it."""
        return self.info.get('uid')

    @property
    def reset_cause(self) -> str | None:
        """Why the chip last started, as ``INFO`` stated it at connect."""
        return self.info.get('reset')

    def _ask(self, verb: str, *arguments: str) -> Reply:
        """One exchange with the board; `BoardLink.ask`'s reply.

        A port that fails is dropped and stays gone: nothing reopens a
        board during a session, and ``is_connected`` then says so.

        Raises:
            BoardPortFailedError: no board is connected, or the port failed.
            HardwareError: as `BoardLink.ask` raises.
        """
        link = self._link
        if link is None:
            raise BoardPortFailedError(f'{verb}: the 5.0 {self.BOARD_WORD} board is not connected')
        try:
            return link.ask(verb, *arguments, timeout_s=REPLY_TIMEOUT_S)
        except BoardPortFailedError:
            self.disconnect()
            raise

    def disconnect(self) -> None:
        link, self._link = self._link, None
        if link is not None:
            try:
                link.close()
            except SERIAL_PORT_ERRORS as ex:
                logger.warning(f'{self.LABEL} Closing {self.port} failed: {ex}')

    def is_connected(self) -> bool:
        return self._link is not None
