# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The loggers the drivers and src/_lumascope/lib/ write to, by name, and their composition helpers.

No Kivy / platformdirs / config dependencies, so the lower layers import
their loggers from here without importing ``lvp_logger``, which loads the
settings layer. A logger is a process-wide object found by its name:
``lvp_logger``'s start takes these same objects and attaches the handlers,
levels and files to them, so a line written here lands where it always has.
The ``log_to`` helper is the shared dual / multi-write primitive that
subsystem-mirroring callers use (camera.log today; motor.log / led.log /
ids.log when those land).
"""

import collections
import enum
import logging
import threading
import time
from collections.abc import Callable

# Between INFO and DEBUG: the routine hardware traffic, a line per command (a
# serial exchange, a camera setter, an LED lit, a move made). INFO keeps the
# events and anomalies a field log needs; DEBUG keeps developer internals with
# no hardware fact in them. Registered here, the lowest module every writer and
# the settings' level check import, so "VERBOSE" is a level before anything
# names it. Written as ``log.log(VERBOSE, message)``.
VERBOSE = 15
logging.addLevelName(VERBOSE, 'VERBOSE')

# The names are literal, never ``__name__``: LumaViewPro's records are under one
# logger, 'LVP', which is the main log's own. lvp_logger's main-log floor passes
# a record below INFO only from under it, and the session sets the main log's
# level on it, so a logger named for this module would drop every driver's
# DEBUG line from lumaviewpro.log.
logger = logging.getLogger('LVP')
camera_logger = logging.getLogger('LVP.camera')

# The file a crash's stacks are written to (``fatal_errors.log``), open for
# the whole process: faulthandler writes to its descriptor when nothing can be
# opened. Set once, by lvp_logger's crash hooks, when a LumaViewPro program
# owns the process; None in a script that imports the SDK. Held here, below
# the drivers, so a driver that bounds a step with faulthandler's watchdog
# sends the stacks where every other crash's go.
crash_file = None


def log_to(*loggers, level: str, message: str) -> None:
    """Mirror one message to multiple loggers (primary + N mirrors).

    Use this when a single event should land in BOTH the main log AND
    a per-subsystem dedicated log (camera.log today; motor.log /
    led.log / ids.log when those land). The first non-None logger
    argument is the primary; subsequent non-None ones are mirrors. If
    a mirror raises, the primary's call still landed and the failure
    is downgraded to a ``primary.debug()`` line so caller control flow
    stays intact.

    Args:
        *loggers: One or more logger-like objects exposing methods
            named by ``level`` (``logging.Logger`` instances qualify,
            as do test doubles). ``None`` entries are skipped so
            callers can pass an optional mirror without a guard. At
            least one non-None primary is required; with zero
            primaries the call is a silent no-op.
        level: ``'info'`` / ``'warning'`` / ``'error'`` / ``'debug'`` /
            ``'critical'`` / ``'exception'``. Same set as Python
            logging level-method names.
        message: The full log message. Convention: include the
            subsystem prefix (``'[CAM Class ]'``, ``'[XYZ Class ]'``,
            ``'[LED Class ]'``) so the line is grep-friendly across
            files.

    Canonical example -- the camera dual-write that
    ``pyloncamera._log_cam`` wraps over::

        log_to(logger, _cam_log, level='info',
               message='[CAM Class ] Disconnected from Pylon camera')
    """
    primary = None
    mirrors = []
    for lg in loggers:
        if lg is None:
            continue
        if primary is None:
            primary = lg
        else:
            mirrors.append(lg)
    if primary is None:
        return

    getattr(primary, level)(message)
    for mirror in mirrors:
        try:
            getattr(mirror, level)(message)
        except Exception:
            primary.debug(f'log_to: mirror.{level}() raised')


# The quiet that ends a frame fault's burst. Set above the gaps on record
# (8-10 discarded payloads a minute from a Basler dart, 2-7 incomplete frames
# in 10 s from an IDS): below them most events would be a burst of their own.
FRAME_FAULT_QUIET_S = 30.0


class FaultBurst:
    """One fault that can repeat on every frame: said once per cause, then counted.

    The first event of each cause is written in full and later ones are
    counted. A burst ends once ``quiet_s`` passes without an event, noticed
    at the next event or good one, or at ``end``, and closes with
    one line: how many, over how long (first event to last), and how many of
    each cause. A burst of one event has no closing line. One still going
    writes a running total every ``TOTAL_EVERY_S``, since a support report is
    taken while the fault is happening.

    Considered a ``logging`` filter on repeated text; rejected because the
    lines differ (an error's text, a byte count) and a filter never hears the
    good events that say the fault stopped.

    Any thread may call it: a frame listener is removed from one thread while
    the frame thread is counting it.

    Args:
        what: The fault's name, which starts its count lines.
        write: Writes one line to the log. It must not raise where the caller
            cannot let an exception out (an SDK's own thread).
        quiet_s: How long without an event ends the burst. Longer than the
            fault's usual gap, or each event is a burst of its own.
        clock: The time source, in seconds.
    """

    TOTAL_EVERY_S = 600.0

    def __init__(
        self,
        what: str,
        write: Callable[[str], None],
        *,
        quiet_s: float,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._what = what
        self._write = write
        self._quiet_s = quiet_s
        self._clock = clock
        # Each cause's count in the open burst, in the order they appeared;
        # empty when no burst is open.
        self._causes: dict[str, int] = {}
        self._events = 0
        self._lock = threading.Lock()
        self._started = self._last = self._last_total = 0.0

    def happened(
        self,
        cause: str,
        text: str,
        *,
        count: int = 1,
        detail: Callable[[], str] | None = None,
    ) -> None:
        """The fault happened: ``text`` is written if ``cause`` is new to the burst.

        ``count`` is how many this one event stands for (frames skipped);
        ``detail`` returns what goes on the lines after ``text`` (a
        traceback). It is called only when ``text`` is written, since building
        it for every event of a fault that repeats on every frame would slow
        the thread that must keep up with the frames.
        """
        with self._lock:
            now = self._clock()
            self._close_if_quiet(now)
            if not self._causes:
                self._started = self._last_total = now
            is_new = cause not in self._causes
            self._causes[cause] = self._causes.get(cause, 0) + count
            self._events += 1
            self._last = now
            if is_new:
                self._write(f'{text}; repeats are counted' + (f'\n{detail()}' if detail else ''))
            if now - self._last_total >= self.TOTAL_EVERY_S:
                self._last_total = now
                self._write(self._total('still going'))

    def good(self) -> None:
        """It worked this time: closes the burst if its quiet time has passed."""
        with self._lock:
            self._close_if_quiet(self._clock())

    def end(self) -> None:
        """Nothing more will be told: closes a burst still open."""
        with self._lock:
            self._close_if_quiet(self._clock())
            if self._causes:
                self._close('still going at the end')

    def _close_if_quiet(self, now: float) -> None:
        if self._causes and now - self._last >= self._quiet_s:
            self._close(f'over, none for {self._quiet_s:g} s')

    def _close(self, how: str) -> None:
        if self._events > 1:
            self._write(self._total(how))
        self._causes = {}
        self._events = 0

    def _total(self, how: str) -> str:
        causes = ', '.join(f'{cause} x{n}' for cause, n in self._causes.items())
        return (
            f'{self._what}: {how}; {sum(self._causes.values())} in '
            f'{self._last - self._started:.1f} s ({causes})'
        )


class _LinesBeforeAWarning(logging.Handler):
    """The recent VERBOSE lines a trace log did not write, written before its next warning.

    At INFO a trace log leaves out the routine command traffic, which is
    what a mid-run fault needs beside it: the commands that led there. This
    keeps the last ``capacity`` records the file's level kept out, and when
    a WARNING or above reaches the logger writes them to the file under one
    INFO header, before the warning itself (it is the logger's first
    handler), then holds nothing. At VERBOSE or DEBUG the file wrote every
    line already and nothing is held.
    """

    def __init__(self, file_handler: logging.Handler, capacity: int) -> None:
        super().__init__(level=VERBOSE)
        self._file = file_handler
        self._held: collections.deque[logging.LogRecord] = collections.deque(maxlen=capacity)

    def emit(self, record: logging.LogRecord) -> None:
        if record.levelno < logging.WARNING:
            if record.levelno < self._file.level:
                self._held.append(record)
            return
        if not self._held:
            return
        held = list(self._held)
        self._held.clear()
        header = logging.makeLogRecord(record.__dict__)
        header.levelno, header.levelname, header.args, header.exc_info, header.exc_text = (
            logging.INFO,
            'INFO',
            None,
            None,
            None,
        )
        header.msg = f'The {len(held)} VERBOSE lines before the {record.levelname} that follows:'
        self._file.handle(header)
        for line in held:
            self._file.handle(line)


class LogWindow(enum.Enum):
    """A stretch of the trace logs' traffic a support read opens first, kept in its own file.

    The rolling trace logs keep whatever the traffic after it left room
    for: on a long run, bring-up and the run's start are rotated away hours
    before a bundle is taken. Each window's file holds the serial, camera
    and api lines from its opening to its end, at VERBOSE whatever the
    session's level (DEBUG under debug_mode). The value is its file's name.
    """

    BRING_UP = 'bringup.log'
    # A protocol run's start (a full protocol or a single scan), to its
    # outcome or its budget, whichever is first.
    RUN_START = 'run_start.log'


class _Window(logging.Handler):
    """One window: the trace loggers' records written to its file while it is open.

    It is open from ``open_window`` until ``end_window``, or until it has
    written ``budget_bytes``, whichever comes first, since an end can be far
    off or never come (a bring-up that never reaches its startup motion).
    A window that spends its budget writes one line saying so, the last of
    that window. Each opening writes a header naming what opened it, and
    only its owner ends it, so a run that ends after a successor opened the
    window leaves the successor's open. The file is appended to across
    openings and processes, and rotates at its cap as every log does.
    """

    def __init__(self, window: LogWindow, file_handler: logging.Handler, budget_bytes: int):
        super().__init__(level=logging.NOTSET)
        self._window = window
        self._file = file_handler
        self._budget_bytes = budget_bytes
        self._open = False
        self._owner: object = None
        self._written = 0

    def _write(self, message: str) -> None:
        self._file.handle(
            logging.makeLogRecord(
                {'name': 'LVP', 'msg': message, 'levelno': logging.INFO, 'levelname': 'INFO'}
            )
        )

    def open(self, opened_by: str, owner: object) -> None:
        with self.lock:
            self._open = True
            self._owner = owner
            self._written = 0
            self._write(f'{self._window.value} window opened: {opened_by}')

    def end(self, owner: object) -> bool:
        """End the window if ``owner`` opened it; whether it was open and this owner's."""
        with self.lock:
            if not self._open or self._owner is not owner:
                return False
            self._open = False
            return True

    def emit(self, record: logging.LogRecord) -> None:
        if not self._open:
            return
        self._file.handle(record)
        self._written += len(self._file.format(record)) + 1
        if self._written >= self._budget_bytes:
            self._open = False
            self._write(
                f'{self._window.value} window closed: it wrote its budget of '
                f'{self._budget_bytes} bytes before its end'
            )


# Each trace logger and the file it writes, whose levels apply_session_level sets.
_trace_files: dict[logging.Logger, logging.Handler] = {}

# Each window this process writes; empty when logging was declined, so an
# opening or an end does nothing.
_windows: dict[LogWindow, _Window] = {}

_session_level = logging.INFO
_levels_lock = threading.Lock()


def write_trace_log(
    trace_logger: logging.Logger, file_handler: logging.Handler, *, held_lines: int
) -> None:
    """Give a trace logger its file, written at the session's level, with its held lines first."""
    trace_logger.addHandler(_LinesBeforeAWarning(file_handler, held_lines))
    trace_logger.addHandler(file_handler)
    with _levels_lock:
        _trace_files[trace_logger] = file_handler
    apply_session_level(_session_level)


def write_window(
    window: LogWindow,
    file_handler: logging.Handler,
    *,
    trace_loggers: tuple[logging.Logger, ...],
    budget_bytes: int,
) -> None:
    """Give a window its file, written from the trace loggers while the window is open.

    One handler on every trace logger, which do not propagate, so each
    record is written once, in the order it was logged.
    """
    keeper = _Window(window, file_handler, budget_bytes)
    for trace_logger in trace_loggers:
        trace_logger.addHandler(keeper)
    with _levels_lock:
        _windows[window] = keeper


def open_window(window: LogWindow, opened_by: str, *, owner: object = None) -> None:
    """Write the trace loggers' lines to the window's file from here, until ``owner`` ends it.

    Nothing when the window has no file (logging declined).
    """
    keeper = _windows.get(window)
    if keeper is not None:
        keeper.open(opened_by, owner)


def end_window(window: LogWindow, *, owner: object = None) -> bool:
    """Write no more to the window's file if ``owner`` opened it; whether it ended it."""
    keeper = _windows.get(window)
    return keeper is not None and keeper.end(owner)


def apply_session_level(level: int | str) -> None:
    """Put the session's log level on every log that follows it.

    'LVP' takes it: the main log's logger, and so every LVP.* logger
    without a level of its own (the GUI interaction and protocol logs
    among them). The trace logs' files take it too; the trace loggers pass
    VERBOSE whatever the level, so a file at INFO still has its held lines
    and an open window (``LogWindow``) has every line.
    """
    global _session_level
    level = logging.getLevelName(level.upper()) if isinstance(level, str) else level
    with _levels_lock:
        _session_level = level
        logger.setLevel(level)
        for trace_logger, file_handler in _trace_files.items():
            trace_logger.setLevel(min(level, VERBOSE))
            file_handler.setLevel(level)


def begin_bring_up() -> None:
    """A session is being brought up: its trace traffic is kept in ``bringup.log`` until it ends."""
    open_window(LogWindow.BRING_UP, 'a session is being brought up')


def end_bring_up() -> None:
    """Bring-up has ended: ``bringup.log`` takes no more of it."""
    if end_window(LogWindow.BRING_UP):
        logger.info(
            f'[Logger    ] Bring-up has ended: its serial, camera and api lines are in '
            f'{LogWindow.BRING_UP.value}'
        )
