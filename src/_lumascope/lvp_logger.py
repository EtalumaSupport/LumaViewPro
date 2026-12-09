#!/usr/bin/python3
# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.

"""
src/_lumascope/lvp_logger.py configures a standard python logger for LumaViewPro.

Importing it configures nothing: no file, handler or level. A process's
logging starts at one call -- ``start_program_logging`` by a LumaViewPro
program, ``start_session_logging`` from a session's first call, or an
integrator's own ``configure_logging`` -- and at most once.
"""

import faulthandler
import os
import logging
from logging.handlers import RotatingFileHandler
import sys
import ctypes
import threading

# Thread-local storage for tracking paused threads
_paused_threads = threading.local()

# version.txt format:
#   Line 1: version string (e.g., "4.0.0-beta2") - used in folder names, must be path-safe
#   Line 2: build timestamp (e.g., "2026-03-27 18:52") - displayed in title bar only
#
# Read through the application's one reader of the file, which strips a
# byte-order mark: the version names an installed build's Documents data
# folder and is stamped into the TIFF Software tag of every saved image, so
# a second reader with a different policy is how the two drifted apart
# before. path_utils imports nothing that imports the logger, so this
# import cannot reach back into it.
from _lumascope.lib.build_files import build_root
from _lumascope.lib.real_numbers import whole_number_in
from _lumascope.modules.path_utils import (
    app_runtime,
    get_log_dir,
    get_source_root,
    launch_root,
    read_version,
    seed_installed_data_root,
)

from _lumascope.modules.api_surface import api
from _lumascope.modules.log_stamp import (
    MAIN_LAYOUT,
    TRACE_LAYOUT,
    WINDOW_LAYOUT,
    make_formatter,
    now_stamp,
)

# The main and camera loggers are named in src/_lumascope/lib/log_helpers, where the drivers
# and src/_lumascope/lib/ take them without importing this module; this module's start configures them.
from _lumascope.lib import log_helpers
from _lumascope.lib.log_helpers import camera_logger, logger

version, build_timestamp = read_version()

# The logs live in the data root, which an installed build keeps in
# Documents; path_utils decides it for every reader.
lvp_appdata = str(get_source_root())

from _lumascope.modules.settings_init import load_debug_setting


# The log folder's path; the start makes the folder.
log_dir = str(get_log_dir())

# files to which messages are logged
LOG_FILE = os.path.join(log_dir, 'lumaviewpro.log')

ERRORS_LOG_FILE = os.path.join(log_dir, 'lumaviewpro_errors.log')

REST_API_LOG_FILE = os.path.join(log_dir, 'lumaviewpro_rest_api.log')
SERIAL_LOG_FILE = os.path.join(log_dir, 'serial.log')
AUTOFOCUS_LOG_FILE = os.path.join(log_dir, 'autofocus.log')
API_LOG_FILE = os.path.join(log_dir, 'api.log')
CAMERA_LOG_FILE = os.path.join(log_dir, 'camera.log')
GUI_LOG_FILE = os.path.join(log_dir, 'gui_interactions.log')
METRICS_LOG_FILE = os.path.join(log_dir, 'metrics.log')
PROTOCOL_LOG_FILE = os.path.join(log_dir, 'protocol.log')
BRINGUP_LOG_FILE = os.path.join(log_dir, log_helpers.LogWindow.BRING_UP.value)
RUN_START_LOG_FILE = os.path.join(log_dir, log_helpers.LogWindow.RUN_START.value)
# Every thread's stack at a fatal error in native code, which ends the
# process before any log record can be written. Not a rotating log: it is
# appended to only at a process start (one line) and at a fatal error.
FATAL_ERRORS_LOG_FILE = os.path.join(log_dir, 'fatal_errors.log')

_MB = 1024 * 1024

# Each log's cap -- its file size and how many backups it keeps -- has this
# one row, and every rotating handler is made from it by _rotating_handler.
# A support bundle carries the whole log folder and must stay small enough
# to email, under 25 MB zipped. Measured over 34 field bundles, these logs
# zip between 5:1 (autofocus) and 37:1 (errors), so the table at every cap
# is at most about 13 MB zipped, leaving room for three installs' installer logs.
LOG_CAPS = {
    'lumaviewpro.log': (10 * _MB, 3),
    'serial.log': (2 * _MB, 2),
    'camera.log': (2 * _MB, 2),
    'api.log': (2 * _MB, 2),
    'lumaviewpro_errors.log': (5 * _MB, 2),
    'lumaviewpro_rest_api.log': (5 * _MB, 1),
    'protocol.log': (5 * _MB, 1),
    'autofocus.log': (5 * _MB, 1),
    'gui_interactions.log': (2 * _MB, 2),
    'metrics.log': (2 * _MB, 1),
    log_helpers.LogWindow.BRING_UP.value: (2 * _MB, 2),
    log_helpers.LogWindow.RUN_START.value: (2 * _MB, 2),
}

# The table's sum, every log at its cap with all its backups. A cap raised
# past it fails the budget test, so the bundle's size is revisited with it.
LOG_BUDGET_BYTES = 125 * _MB


def minimize_logger_window() -> None:
    if sys.platform == 'win32':
        try:
            console_window = ctypes.windll.kernel32.GetConsoleWindow()
            # A windowed build (the installed exe) has no console: nothing to
            # minimize, and nothing wrong.
            if console_window:
                # Setting the found console window to a minimized state (state 6)
                ctypes.windll.user32.ShowWindow(console_window, 6)
                logger.info('[Logger  ] Console window minimized')
        except Exception as e:
            logger.error(f'[Logger  ] Failed to minimize console window: {e}')


def pause_thread():
    """Pause logging for the current thread. Logs will not be recorded until unpause_thread is called."""
    _paused_threads.paused = True


def unpause_thread():
    """Resume logging for the current thread."""
    _paused_threads.paused = False


def is_thread_paused():
    """Check if logging is paused for the current thread."""
    return getattr(_paused_threads, 'paused', False)


class ThreadPauseFilter(logging.Filter):
    """Filter that prevents logging from paused threads."""

    def filter(self, record):
        # Allow the log if the thread is not paused
        return not getattr(_paused_threads, 'paused', False)


# Log traceback if we have a crash to tell us more info on what happened.
# The traceback is formatted into the message itself, so every handler the
# record reaches writes it, whatever that handler's formatter does with
# `exc_info`. LVP's own formatter renders `exc_info` too (a plain
# `logging.Formatter`).
import traceback as _traceback

# Set on an exception object by the outcome reporter once it has logged it,
# with the outcome id its every delivery carries. Defined here, beside the
# crash hooks that read them, so this module imports nothing above it.
OUTCOME_LOGGED_MARK = '_lvp_outcome_logged'
OUTCOME_ID_MARK = '_lvp_outcome_id'


def _crash_record(exc_type, exc_value, exc_traceback) -> str:
    """What a crash line says after ``CRASH - Uncaught Exception``.

    A raise the reporter has already logged, with its traceback, is named
    by its outcome id instead of being logged a second time.
    """
    if getattr(exc_value, OUTCOME_LOGGED_MARK, False):
        outcome_id = getattr(exc_value, OUTCOME_ID_MARK, None)
        named = ''.join(_traceback.format_exception_only(exc_type, exc_value)).rstrip()
        return f', logged as outcome {outcome_id}: {named}'
    tb_text = ''.join(_traceback.format_exception(exc_type, exc_value, exc_traceback))
    return f':\n{tb_text}'


def custom_except_hook(exc_type, exc_value, exc_traceback):
    if issubclass(exc_type, KeyboardInterrupt):
        logger.critical('Logger ] Keyboard interrupt quit.')
        sys.__excepthook__(exc_type, exc_value, exc_traceback)
        return

    logger.critical(
        f'Logger ] CRASH - Uncaught Exception{_crash_record(exc_type, exc_value, exc_traceback)}'
    )
    # The process is stopping: whoever started it from a terminal is told
    # why in the exception's own words, the message the installed build's
    # bootloader dialog shows; the traceback stays in the log. Written to the
    # stream the program set, so a probe's console record keeps it; under
    # Kivy, whose stream logs each line, that line is logged once more after
    # the crash record. A windowed build has no stream.
    if sys.stderr is not None:
        sys.stderr.write(''.join(_traceback.format_exception_only(exc_type, exc_value)))
        sys.stderr.flush()


def rotated_log_name(name: str) -> str:
    """Every log's backup name: ``lumaviewpro.log.1`` -> ``lumaviewpro.1.log``.

    Only the file name is edited. Editing the whole path renamed into a
    folder that does not exist whenever a folder above the log had ``.log``
    in its name (a user ``j.logan``), and every record after that failed
    rollover was lost.
    """
    folder, file_name = os.path.split(name)
    stem, _, index = file_name.rpartition('.log.')
    return os.path.join(folder, f'{stem}.{index}.log')


def _remove_backups_past(path: str, backups: int) -> None:
    """Remove ``<stem>.<n>.log`` for every n above ``backups``.

    Rotation only ever renames up to the handler's backup count, so a
    backup left from a larger count is never touched again: without this,
    lowering a cap shrinks nothing in a folder that already holds logs.
    A backup already gone is the state this wants -- another LVP process
    sharing the folder may rotate it away between the listing and the
    removal -- and any other failure is raised.
    """
    folder, file_name = os.path.split(path)
    prefix = file_name.removesuffix('.log') + '.'
    for name in os.listdir(folder):
        index = whole_number_in(name.removeprefix(prefix).removesuffix('.log'))
        if not (name.startswith(prefix) and name.endswith('.log') and index is not None):
            continue
        if index > backups:
            try:
                os.remove(os.path.join(folder, name))
            except FileNotFoundError:
                pass


def _rotating_handler(path: str, *, layout: str, delay: bool):
    """The one maker of a rotating log handler: its cap from LOG_CAPS, its
    every line starting with the one stamp, every file UTF-8."""
    max_bytes, backups = LOG_CAPS[os.path.basename(path)]
    _remove_backups_past(path, backups)
    handler = RotatingFileHandler(
        path,
        mode='a',
        maxBytes=max_bytes,
        backupCount=backups,
        encoding='utf-8',
        delay=delay,
    )
    handler.namer = rotated_log_name
    handler.setFormatter(make_formatter(layout))
    return handler


"""

Example of forcing a log record to also go to the errors log file:

logger.info("Info message that should also go to errors file", extra={'force_error': True})

"""


class ErrorOrForcedFilter(logging.Filter):
    """Allows records that are ERROR/CRITICAL or explicitly marked via extra={'force_error': True}."""

    def filter(self, record):
        if record.levelno >= logging.WARNING:
            return True
        return bool(getattr(record, 'force_error', False))


class RestAPIFilter(logging.Filter):
    """Only allows records explicitly marked as REST API traffic."""

    def filter(self, record):
        return bool(getattr(record, 'api_request', False))


# How many lines each trace log keeps before a warning.
_HELD_LINES = 200

# The most one opening of a window writes. A simulated bring-up writes
# about 4 KB; the budget ends one that never reaches its end.
_BRING_UP_BUDGET_BYTES = 1 * _MB
# At a 22 h field run's rates (serial about 57 KB/min, api about 128, camera
# about 25), about the run's first five minutes.
_RUN_START_BUDGET_BYTES = 1 * _MB

# The lanes: each writes its own file and the errors log, and none reaches the
# main log (the start sets each one's propagate False). The loggers are
# named here, where the modules that write to them take them; the start gives
# them their files.
serial_logger = logging.getLogger('LVP.serial')
metrics_logger = logging.getLogger('LVP.metrics')
protocol_logger = logging.getLogger('LVP.protocol')
af_logger = logging.getLogger('LVP.autofocus')
api_logger = logging.getLogger('LVP.api')
gui_logger = logging.getLogger('LVP.gui_interactions')
kivy_logger = logging.getLogger('kivy')

# Re-exported from _lumascope.lib.log_helpers so callers can `from
# _lumascope.lvp_logger import log_to` next to `logger` without learning a separate import
# path.
from _lumascope.lib.log_helpers import log_to  # noqa: F401  intentional re-export so callers can import log_to from lvp_logger


class _MainLogFloor(logging.Filter):
    """LVP's records at the level its loggers allow; anyone else's from INFO up."""

    def filter(self, record: logging.LogRecord) -> bool:
        return record.levelno >= logging.INFO or record.name.split('.')[0] == logger.name


# debug_mode as the start read it from the installation; False until a start
# reads it, and in a process that declined the files.
debug = False

# What this process's logging is, written by the start alone: None until one;
# then 'declined' (no files), 'lumascope' (the files on LumaViewPro's own
# logger, 'LVP': an integrator's process) or 'root' (the files on root: a
# LumaViewPro program owns the process).
_started: str | None = None
_start_lock = threading.Lock()


@api(in_process=True)
def configure_logging(*, log_files: bool = True) -> None:
    """Configure LumaViewPro's logging in this process: its log files, or none.

    A script logs by default: its first ``ScopeSession.load_user_settings``
    or ``ScopeSession.create`` starts the log folder, so it leaves the support
    bundle. Call this before that only to catch what comes earlier, or with
    ``log_files=False`` to open no file at all. The files hang off
    ``LVP``, the one logger LumaViewPro logs everything under: the root
    logger, ``logging.basicConfig()`` and the script's own records stay the
    script's, and LumaViewPro's records also reach the script's logging as
    any library's do.

    Args:
        log_files: False to open no log file in this process; the session
            then starts none either.

    Raises:
        LoggingConfigurationRefusedError: ``'logging_configured_otherwise'``, the
            process's logging is already configured another way: a decline after
            the files opened, the files after a decline, or either in a
            LumaViewPro program, which owns its process's logging. Nothing
            was changed. Asking for what the process has is a no-op.
    """
    _start('lumascope' if log_files else 'declined', refuse_otherwise=True)


def start_program_logging() -> None:
    """Start the logging of a process a LumaViewPro program owns, as it starts.

    The GUI, the headless REST server, the tools, the Scripts and the bench
    harnesses own their process, so the bundle's files hang on the root
    logger: a third-party library's and the program's own root records reach
    the bundle, Kivy's warnings with them, the debug console echoes them, and
    on Windows the console window is minimized. The program takes
    LumaViewPro's crash policy with it: an uncaught exception on any thread
    is logged as a crash, an exception raised where Python can only ignore it
    (an object's cleanup) is logged as an error, and a fatal error in native
    code writes every thread's stack to ``fatal_errors.log``.

    Raises:
        LoggingConfigurationRefusedError: ``'logging_configured_otherwise'``, a session
            or a script already started logging in this process.
    """
    _start('root', refuse_otherwise=True)


def start_session_logging() -> None:
    """The start a session's first call makes: the files on LumaViewPro's loggers, unless anything started.

    ``ScopeSession.load_user_settings`` and ``ScopeSession.create`` call it
    first, so every scope run leaves the support bundle without a line of
    setup. After any start, or a decline, it does nothing: it asks for
    whatever the process has, so it never refuses.
    """
    _start('lumascope', refuse_otherwise=False)


def logging_started() -> str | None:
    """What this process's logging is: None before a start, else 'declined', 'lumascope' or 'root'."""
    return _started


def _start(asked: str, *, refuse_otherwise: bool) -> None:
    global _started
    with _start_lock:
        if _started is None:
            if asked != 'declined':
                _open_the_files(take_root=asked == 'root')
            _started = asked
            if asked != 'declined':
                _write_the_process_line()
            if asked == 'root':
                minimize_logger_window()
                _install_crash_hooks()
        elif _started != asked and refuse_otherwise:
            from _lumascope.modules.exceptions import LoggingConfigurationRefusedError

            raise LoggingConfigurationRefusedError(has=_started, asked=asked)


def _open_the_files(*, take_root: bool) -> None:
    """Open the log folder's files and hang them on their loggers: the bundle's two on root
    when the program owns the process, else on LumaViewPro's own loggers."""
    global debug, file_handler, error_file_handler, rest_api_handler, serial_file_handler
    global camera_file_handler, metrics_file_handler, protocol_file_handler
    global _af_file_handler, _api_file_handler, gui_handler, bringup_file_handler
    global run_start_file_handler

    os.makedirs(log_dir, exist_ok=True)

    file_handler = _rotating_handler(LOG_FILE, layout=MAIN_LAYOUT, delay=False)
    file_handler.addFilter(ThreadPauseFilter())

    # Additional rotating file handler for errors and critical logs only
    error_file_handler = _rotating_handler(ERRORS_LOG_FILE, layout=MAIN_LAYOUT, delay=False)
    error_file_handler.addFilter(ThreadPauseFilter())

    # Accept all levels on the handler but filter to ERROR+ or forced records
    error_file_handler.setLevel(logging.NOTSET)
    error_file_handler.addFilter(ErrorOrForcedFilter())

    # REST API log handler -- captures records marked with extra={'api_request': True}
    # Don't create the file until the first REST API log message.
    rest_api_handler = _rotating_handler(REST_API_LOG_FILE, layout=MAIN_LAYOUT, delay=True)
    rest_api_handler.addFilter(ThreadPauseFilter())
    rest_api_handler.addFilter(RestAPIFilter())

    # Serial log -- dedicated file for all serial command/response traffic with timing.
    # Uses its own logger (LVP.serial) with propagate=False so serial traffic
    # does NOT appear in the main log.  Errors still go to the errors log.
    serial_logger.propagate = False  # Keep serial traffic out of the main log

    # The trace logs (serial, camera, api) are written at the session's level,
    # DEBUG under debug_mode, else logging.default.level; that level is their
    # files' (log_helpers.apply_session_level). The loggers themselves pass VERBOSE
    # always, so the lines a file at INFO leaves out are held for the next warning.
    serial_file_handler = _rotating_handler(SERIAL_LOG_FILE, layout=TRACE_LAYOUT, delay=False)
    serial_file_handler.addFilter(ThreadPauseFilter())
    log_helpers.write_trace_log(serial_logger, serial_file_handler, held_lines=_HELD_LINES)
    # Also send serial errors/warnings to the errors log
    serial_logger.addHandler(error_file_handler)

    # Camera log -- dedicated file for all camera SDK command traffic with
    # timing. Same shape as serial.log but for Pylon / IDS / FX2 / simulator
    # camera drivers. Captures every meaningful SDK call (Gain, ExposureTime,
    # StartGrabbing, StopGrabbing, PixelFormat, Binning, Width/Height, etc).
    # Per-frame callback events are NOT logged here -- they're in the per-frame
    # pylon_callback_trace.csv when profile_trace_enabled is set in
    # settings.json. Always-on (not engineering-gated) to match serial.log
    # behavior.
    # Under debug_mode it is the firehose for camera debugging: every
    # per-frame check, every SDK-call return value, every state transition.
    # Main log stays uncluttered via propagate=False;
    # the dual-write helper `_log_cam` in pyloncamera.py mirrors load-bearing
    # events (identity, connect, GetArray failures) to both files.
    camera_logger.propagate = False  # Keep camera traffic out of the main log

    camera_file_handler = _rotating_handler(CAMERA_LOG_FILE, layout=TRACE_LAYOUT, delay=False)
    camera_file_handler.addFilter(ThreadPauseFilter())
    log_helpers.write_trace_log(camera_logger, camera_file_handler, held_lines=_HELD_LINES)
    # Also send camera errors/warnings to the errors log
    camera_logger.addHandler(error_file_handler)

    # Metrics log -- dedicated file for periodic runtime-health snapshots
    # (system metrics, handle/GC counts, buffer churn, frame-interval
    # percentiles). Routed here instead of errors.log so errors.log stays
    # signal-only. Written in the main log's layout.
    metrics_logger.setLevel(logging.INFO)
    metrics_logger.propagate = False  # Keep metrics out of the main log

    metrics_file_handler = _rotating_handler(METRICS_LOG_FILE, layout=MAIN_LAYOUT, delay=False)
    metrics_file_handler.addFilter(ThreadPauseFilter())
    metrics_logger.addHandler(metrics_file_handler)
    # Metrics errors/warnings still hit the errors log
    metrics_logger.addHandler(error_file_handler)

    # Protocol log -- volume-offload lane for the stills writer's per-capture
    # narrative (the one producer: protocol_image_writer's image-captured /
    # execution-record lines). A long protocol soak emits tens of thousands
    # of these per run; routing them here keeps the main log readable. The
    # admission criterion is VOLUME, not topic -- low-volume protocol
    # narrative (runner lifecycle, video-step summaries at a few rows per
    # step) deliberately stays in the main log, where one file tells the
    # run's causal story. propagate=False keeps the firehose out of the main
    # log; warnings/errors still mirror to the errors log.
    protocol_logger.propagate = False  # Keep protocol detail out of the main log

    # Don't create the file until the first write -- absence means no stills protocol ran.
    protocol_file_handler = _rotating_handler(PROTOCOL_LOG_FILE, layout=MAIN_LAYOUT, delay=True)
    protocol_file_handler.addFilter(ThreadPauseFilter())
    protocol_logger.addHandler(protocol_file_handler)
    # Protocol errors/warnings still hit the errors log
    protocol_logger.addHandler(error_file_handler)

    # Autofocus log -- dedicated file for AF sweep data, scores, timing.
    # Always-on, attached by the start like camera.log, so every host writes it.
    af_logger.setLevel(logging.INFO)
    af_logger.propagate = False  # Keep AF data out of the main log
    # Always send AF errors to the errors log
    af_logger.addHandler(error_file_handler)

    # Don't create the file until the first write.
    _af_file_handler = _rotating_handler(AUTOFOCUS_LOG_FILE, layout='%(message)s', delay=True)
    _af_file_handler.addFilter(ThreadPauseFilter())
    af_logger.addHandler(_af_file_handler)

    # API log -- internal Lumascope API calls (state-changing operations).
    # Always-on, attached by the start like camera.log: every host -- the GUI,
    # the REST server, a script -- writes it from the first call of bring-up.
    api_logger.propagate = False  # Keep API traffic out of the main log
    # Always send API errors to the errors log
    api_logger.addHandler(error_file_handler)

    # Don't create the file until the first write.
    _api_file_handler = _rotating_handler(API_LOG_FILE, layout=TRACE_LAYOUT, delay=True)
    _api_file_handler.addFilter(ThreadPauseFilter())
    log_helpers.write_trace_log(api_logger, _api_file_handler, held_lines=_HELD_LINES)

    # Bring-up's serial, camera and api traffic, kept apart from the rolling
    # trace logs, which rotate it away on a long run. Not created until a
    # session is brought up.
    bringup_file_handler = _rotating_handler(BRINGUP_LOG_FILE, layout=WINDOW_LAYOUT, delay=True)
    bringup_file_handler.addFilter(ThreadPauseFilter())
    log_helpers.write_window(
        log_helpers.LogWindow.BRING_UP,
        bringup_file_handler,
        trace_loggers=(serial_logger, camera_logger, api_logger),
        budget_bytes=_BRING_UP_BUDGET_BYTES,
    )

    # A protocol run's start, kept the same way. Not created until one runs.
    run_start_file_handler = _rotating_handler(RUN_START_LOG_FILE, layout=WINDOW_LAYOUT, delay=True)
    run_start_file_handler.addFilter(ThreadPauseFilter())
    log_helpers.write_window(
        log_helpers.LogWindow.RUN_START,
        run_start_file_handler,
        trace_loggers=(serial_logger, camera_logger, api_logger),
        budget_bytes=_RUN_START_BUDGET_BYTES,
    )

    # Only the REST sink is logger-specific; the bundle file handlers live on
    # their owners (below) and are reached by propagation.
    logger.addHandler(rest_api_handler)

    # GUI interaction log -- every user action for crash forensics, at INFO.
    # What the window shows as it changes (gui_logger.display) is DEBUG; the
    # logger takes the session's level, so debug_mode brings those lines in.
    gui_handler = _rotating_handler(GUI_LOG_FILE, layout=MAIN_LAYOUT, delay=False)
    gui_logger.addHandler(gui_handler)
    gui_logger.propagate = False

    file_handler.addFilter(_MainLogFloor())
    if take_root:
        _hang_the_bundle_on_root()
    else:
        # An integrator's process: root, its basicConfig() and its own records
        # are the integrator's. The bundle hangs off LumaViewPro's one logger
        # root, 'LVP', which still propagates, so its records also reach the
        # integrator's handlers, and none is written to the bundle twice.
        logger.addHandler(file_handler)
        logger.addHandler(error_file_handler)

    # debug_mode is read once the log files are open, from the data folder an
    # installed build's first launch has not filled yet, so the shipped data
    # is seeded just before the read. A seeding that fails, or a shipped
    # settings file that cannot answer, stops the start (an OSError, or
    # InstallationFileError naming the file), and the main log records it
    # once as the crash it is: the crash hook is not installed until after
    # the start, and a debug flag read as off would hide the broken
    # installation behind a quieter log.
    try:
        seed_installed_data_root()
        debug = load_debug_setting(lvp_appdata)
    except Exception:
        custom_except_hook(*sys.exc_info())
        raise

    # The level until a session is created: DEBUG when debug_mode is on (the
    # installation's switch for a detailed log, so startup is in it too), INFO
    # otherwise. After that the session applies its own (scope_session._apply_logging).
    # Note: do NOT reintroduce a global logging.disable() here -- it overrides every
    # logger's own level (it was silently starving camera.log of DEBUG) and split
    # the toggle into two gates. The per-logger level is the canonical mechanism.
    log_helpers.apply_session_level(logging.DEBUG if debug else logging.INFO)

    if take_root and debug and sys.__stderr__ is not None:
        _root_console = logging.StreamHandler(sys.__stderr__)
        _root_console.addFilter(_MainLogFloor())
        _root_console.setFormatter(make_formatter(MAIN_LAYOUT))
        logging.getLogger().addHandler(_root_console)


# Single logging config when a LumaViewPro program owns the process: the root
# logger writes to the shared bundle (and, when a console stream exists, to it
# too), so any entry point that logs on the root logger -- a standalone CLI
# script's logging.info(), or a third-party library -- is captured by default
# without rolling its own logging setup. Root sits at DEBUG so a script's own
# DEBUG-level per-run file handler still receives records; the bundle handler
# passes LVP's own records at whatever level the LVP loggers let through
# (logging.default.level, set by the session) and everything else from INFO up,
# so a root / library DEBUG firehose does not flood the bundle. The console
# handler echoes to the terminal only in debug: every logger now propagates to
# root, so a non-debug console would surface all LVP + framework output as
# terminal noise (the reason the old non-debug path stripped root's stream
# handlers). It writes to the process's own stderr, never to whatever
# sys.stderr is at the start: Kivy replaces sys.stderr with a stream that logs
# each line, so a handler made after Kivy loaded wrote into it and logged its
# own output until the recursion limit. It is also gated on that stream -- a
# packaged windowed build has none, and a StreamHandler over a missing stream
# raises on emit.
def _hang_the_bundle_on_root() -> None:
    # The root logger is the single owner of the bundle file handlers; every
    # logger reaches the bundle by propagating to root, and no logger holds its
    # own copy of those handler instances. Propagation is therefore
    # load-bearing -- it is the only path LVP output takes to the bundle -- so it
    # stays enabled (the default). (An earlier design attached the same handler
    # instances to both the LVP loggers and root; a propagated record then wrote
    # the bundle line twice, masked only by disabling propagation in non-debug,
    # which left debug runs -- when the bundle matters most -- double-logged.)
    logger.propagate = True

    # Kivy reaches the bundle by propagating to root (the single handler owner);
    # its level is Kivy's, set at its import from the environment
    # (app_environment.KIVY_ENVIRONMENT), so its INFO startup block stays out.
    # It previously held its own copies of the bundle handlers and set
    # propagate False to avoid writing the bundle twice through root's copies --
    # the same shared-handler duplication the LVP loggers carried.
    kivy_logger.propagate = True

    # LVP.* records reach the bundle by propagating through 'LVP' to root
    # (the single handler owner); no per-logger bundle handler is attached here.
    _root_logger = logging.getLogger()
    _root_logger.setLevel(logging.DEBUG)
    _root_logger.addHandler(file_handler)
    _root_logger.addHandler(error_file_handler)


def _write_the_process_line() -> None:
    # Every process that starts logging shares the log folder, so each one's
    # first record says what it is: the GUI, the REST server, a headless
    # script and a bench run alike. A process that brings up a scope then
    # writes the banner (log_environment_banner), from its first session's
    # creation.
    logger.info(
        f'[Process   ] LumaViewPro {version or "(no version.txt)"}, {app_runtime()}, '
        f'from {launch_root()}, data in {lvp_appdata}, PID {os.getpid()}'
    )


def _collect_installed_packages() -> dict:
    """Map distribution name -> version for every installed package.

    Uses importlib.metadata (stdlib) instead of shelling out to
    `pip freeze`: works inside the frozen exe, needs no subprocess, and
    doesn't depend on pip being importable. Sorted case-insensitively;
    duplicate names (rare, from overlapping metadata dirs) keep the
    first seen.
    """
    import importlib.metadata as _imeta

    packages: dict = {}
    for _dist in _imeta.distributions():
        try:
            _name = _dist.metadata['Name']
        except Exception:
            _name = None
        if not _name or _name in packages:
            continue
        packages[_name] = _dist.version or 'unknown'
    return dict(sorted(packages.items(), key=lambda kv: kv[0].lower()))


def collect_installed_packages() -> dict:
    """Public entry point for the installed-package inventory.

    Callers outside this module need the same map the launch banner
    records. Exposing it by name keeps them off the underscore-prefixed
    implementation and keeps the inventory a single implementation
    rather than one per consumer.
    """
    return _collect_installed_packages()


def git_revision() -> str | None:
    """The commit the running code was built from, or None.

    The banner's ``Git:`` line and any record that names the build read it
    here, so the two can never disagree. It looks where the code really
    lives (``build_root``, links resolved), never in the folder
    LumaViewPro was launched from: a launch from a folder of links into a
    clone has no ``.git`` of its own. A frozen build asks git nothing: its
    bundle is no checkout, and a folder around it may be another one.
    """
    root = str(build_root())
    # SHA lookup precedence:
    #   1) .git_archival.txt -- GitHub ZIP downloads substitute the
    #      $Format:%H$ placeholder with the real SHA at archive time.
    #      In a local git clone the placeholder is unsubstituted ($Format
    #      prefix); in a ZIP it has been replaced with the 40-char SHA.
    #   2) `git rev-parse --short HEAD` -- works in local clones with
    #      .git present. Installer builds wipe .git so this returns
    #      nothing.
    # Either path that yields a real value wins; otherwise fall back to
    # Built + CommitGUID for triage.
    _git_hash = None
    try:
        with open(os.path.join(root, '.git_archival.txt'), encoding='utf-8') as _af:
            for _line in _af:
                if _line.startswith('node: ') and not _line.startswith('node: $Format'):
                    _git_hash = _line.split(': ', 1)[1].strip()[:12]
                    break
    except Exception:
        pass
    if not _git_hash and not app_runtime().frozen:
        try:
            import subprocess

            _git_hash = (
                subprocess.check_output(
                    ['git', 'rev-parse', '--short', 'HEAD'],
                    cwd=root,
                    stderr=subprocess.DEVNULL,
                    timeout=2,
                )
                .decode()
                .strip()
            )
        except Exception:
            pass
    return _git_hash


# Whether this process has written its banner: a process may build many
# sessions (a script that reconnects, the test suite) and the banner costs a
# git call and a package scan each time.
_banner_written = False
_banner_lock = threading.Lock()


def log_environment_banner(
    install_path: str,
    version_str: str,
    camera_sdk_lines: list[str],
    driver_lines: list[tuple[int, str]],
) -> None:
    """Emit the standard launch-time environment fingerprint.

    ``install_path`` is the directory the executable runs from -- where
    version.txt and build_id.txt ship. On an installed build this is
    the install root, NOT the per-user data directory; on a source/dev run
    the two coincide.

    ``camera_sdk_lines`` is the output of
    ``_lumascope.modules.app_environment.camera_sdk_probe()`` -- required (not
    defaulted, not imported here) so no entry point can silently drop the
    camera-SDK fingerprint, while importing this module never imports the
    camera bindings the probe imports.

    ``driver_lines`` is the output of
    ``_lumascope.modules.lumascope_api._lumascope.driver_availability_lines()``:
    ``(level, line)`` pairs for what the driver imports found (the FX2 gate,
    the IDS registration, each registry's drivers), each written at its
    level. Required for the same reason as the camera-SDK lines: the imports
    decide them where nothing has started logging, so the banner is the one
    place a support bundle gets them.

    Logs git hash, the process ID, run time, host/OS, Python interpreter +
    version, Kivy, the camera-SDK lines and the driver lines, so a support bundle identifies
    the exact environment that produced the log. The PID ties the banner to
    its process: every process that starts its log files writes to the same
    log, and the CPU profiler finds the build it profiles by it.

    Written once per process, by ``ScopeSession.create``, the one bring-up
    every host makes, so a log from the REST server, a script or a probe
    names its environment as the GUI's does; a later call writes nothing,
    because the banner describes the process, not a session. Every process
    that starts its log files first writes its one ``[Process]`` line:
    version, runtime, launch folder, data root and PID.
    """
    global _banner_written
    with _banner_lock:
        if _banner_written:
            return
        _banner_written = True

    import sys as _sys

    logger.info('[LVP Main  ] -----------------------------------------')
    logger.info(f'[LVP Main  ] Version:   {version_str}')

    # Two DIFFERENT identities, deliberately reported as two lines.
    #
    # Lines 2-3 (timestamp, GUID) are written by the pre-commit hook and
    # identify a COMMIT -- the GUID is random per commit, not per
    # build. It was previously labelled "BuildGUID", which reads as a build
    # identity and is not one: three separate builds of one SHA produced
    # byte-identical banners, and telling them apart needed an install-log
    # timestamp. That collision happens precisely when build INPUTS change
    # while source does not -- a bundled driver, a dependency version.
    #
    # build_id.txt is the real build identity, written by the build script
    # into its OWN file. It shared version.txt until a build-time rewrite
    # left a byte-order mark on line 1, and line 1 is not a diagnostic --
    # it names the Documents data folder and reaches every image's TIFF
    # Software tag, so the mark shipped as a garbled title bar, a fresh
    # data folder that orphaned the user's settings, and a failed save on
    # every capture. A diagnostic writer does not share a file with a
    # path-critical string.
    #
    # The file names no branch: a commit made from a detached worktree, as
    # every track's are, cannot know the branch it is going to, and a branch
    # line kept whatever name the worktree inherited. The commit names its
    # branches.
    # Triage chains:
    #   - `git log -S "<guid>" -- version.txt` finds the exact commit
    #     by GUID (works in any distribution).
    #   - `git log --before=<Built>+1m` finds it by timestamp.
    #   - `.git_archival.txt` carries the actual SHA in GitHub ZIPs.
    _built = ''
    _commit_guid = ''
    _build_id = ''
    try:
        with open(os.path.join(install_path, 'version.txt'), encoding='utf-8-sig') as _vf:
            _lines = _vf.read().splitlines()
            if len(_lines) >= 2:
                _built = _lines[1].strip()
            if len(_lines) >= 3:
                _commit_guid = _lines[2].strip()
    except Exception as _e:
        logger.debug(f'[LVP Main  ] version.txt not read from {install_path}: {_e}')

    try:
        with open(os.path.join(install_path, 'build_id.txt'), encoding='utf-8-sig') as _bf:
            _build_id = _bf.read().strip()
    except FileNotFoundError:
        pass  # No build event: a source run, or a builder that predates the file.
    except Exception as _e:
        logger.debug(f'[LVP Main  ] build_id.txt not read from {install_path}: {_e}')
    logger.info(f'[LVP Main  ] Built:     {_built or "unknown"}')
    logger.info(f'[LVP Main  ] CommitGUID: {_commit_guid or "unknown"}')
    # A missing build ID means two different things and they must not share
    # a message: a frozen build with no build ID was produced by a build
    # script too old to stamp one, and saying "source / dev" there would be
    # a lying log line introduced by the fix meant to stop misattribution.
    if _build_id:
        _build_id_str = _build_id
    elif app_runtime().frozen:
        _build_id_str = 'unknown (built by build script < v3)'
    else:
        _build_id_str = 'source / dev (no build event)'
    logger.info(f'[LVP Main  ] BuildID:   {_build_id_str}')

    logger.info(f'[LVP Main  ] Runtime:   {app_runtime()}')
    logger.info(f'[LVP Main  ] PID:       {os.getpid()}')

    _git_hash = git_revision()
    logger.info(f'[LVP Main  ] Git:       {_git_hash or "unknown (use CommitGUID or Built)"}')

    # debug_mode puts the main log at DEBUG, the live view's [PERF] lines
    # included.
    # State the resolved value AND which file it came from so a
    # support bundle alone answers "was debug on, and where is it set?" --
    # the live value is read from current.json once that exists, so editing
    # settings.json has no effect on an established install.
    # This is the level the log started at, read from the launch folder's
    # installation when the process started its log files; a session then
    # puts its own settings' level on the log, which a host that hands in its
    # settings can set otherwise, and states it in its "[Session  ] Log level"
    # line. A process that declined the files read nothing.
    from _lumascope.modules import settings_init as _si

    if _started == 'declined':
        logger.info(
            '[LVP Main  ] Debug:     not read -- this process started no log files '
            '(configure_logging(log_files=False)); each session states its own level'
        )
    else:
        logger.info(
            f"[LVP Main  ] Debug:     debug_mode={debug} at the log's start "
            f'(from {_si.debug_setting_source or "default -- settings file unread"}); '
            f'each session states its own level'
        )

    # Host + OS + Python + key library versions.
    try:
        import platform as _platform

        logger.info(f'[LVP Main  ] Host: {_platform.node()}')
        logger.info(f'[LVP Main  ] OS: {_platform.platform()}')
        logger.info(f'[LVP Main  ] Cores: {os.cpu_count()}')
    except Exception as e:
        logger.info(f'[LVP Main  ] OS: unavailable ({e})')
    logger.info(f'[LVP Main  ] Python: {_sys.version.split()[0]} ({_sys.executable})')
    # Kivy's version is read from a Kivy this process already runs, never
    # imported for the line: every host writes this banner, and a REST
    # server, a script or a probe drives the scope without the UI.
    _kivy = _sys.modules.get('kivy')
    if _kivy is None:
        logger.info('[LVP Main  ] Kivy: not loaded by this process')
    else:
        logger.info(f'[LVP Main  ] Kivy: {getattr(_kivy, "__version__", "unknown")}')

    # Camera SDKs -- log both the Python binding version AND the
    # underlying SDK runtime. Binding/SDK mismatch has bitten us before.
    # The lines come from the caller (camera_sdk_probe() output), which
    # probes by IMPORT: frozen builds bundle the modules with almost no
    # dist metadata, so the metadata read that used to live here claimed
    # "not installed" for importable bindings and hid the reason when one
    # truly could not import. Passed in rather than imported so importing
    # this module never imports the camera bindings.
    for _sdk_line in camera_sdk_lines:
        logger.info(f'[LVP Main  ] {_sdk_line}')

    # Each line keeps its own tag ([FX2 Driver], [SCOPE API ], [registry]),
    # the words a support search has always found it by.
    for _level, _driver_line in driver_lines:
        logger.log(_level, _driver_line)

    # Full installed-package inventory. install.bat / pip upgrades change
    # behavior -- e.g. the ffmpeg + libx264 build bundled inside `av` -- WITHOUT
    # changing the LVP build identity above, so a support bundle has to record
    # the exact dependency set that produced it or the run is unreproducible.
    # Highlights line first (the versions most likely to change behavior), then
    # the full freeze in pip `name==version` form so `grep "av==" lumaviewpro.log`
    # answers "which av" outright.
    try:
        _pkgs = _collect_installed_packages()
    except Exception as e:
        _pkgs = {}
        logger.info(f'[LVP Main  ] Installed packages: unavailable ({e})')
    if _pkgs:
        _highlights = (
            'av',
            'numpy',
            'tifffile',
            'imagecodecs',
            'scikit-image',
            'scipy',
            'opencv-python',
            'opencv-python-headless',
            'pandas',
            'matplotlib',
            'Pillow',
        )
        _hl = ' | '.join(f'{_n}=={_pkgs[_n]}' for _n in _highlights if _n in _pkgs)
        if _hl:
            logger.info(f'[LVP Main  ] Key deps: {_hl}')
        _freeze = [f'{_n}=={_v}' for _n, _v in _pkgs.items()]
        logger.info(f'[LVP Main  ] Installed packages ({len(_freeze)}):')
        _PER_LINE = 6
        for _i in range(0, len(_freeze), _PER_LINE):
            logger.info('[LVP Main  ]   ' + ', '.join(_freeze[_i : _i + _PER_LINE]))

    logger.info('[LVP Main  ] -----------------------------------------')


# Also catch unhandled exceptions in worker threads (Python 3.8+).
# Same traceback-rendering workaround as custom_except_hook above.
def _thread_except_hook(args):
    if issubclass(args.exc_type, KeyboardInterrupt):
        return
    record = _crash_record(args.exc_type, args.exc_value, args.exc_traceback)
    logger.critical(f"Logger ] CRASH - Uncaught Exception in thread '{args.thread.name}'{record}")


# An exception Python cannot raise to anyone -- in a __del__, a finalizer, a
# garbage-collected Tk variable -- reaches only stderr by default, which a
# windowed build lacks and a script's terminal does not keep.
def _unraisable_hook(unraisable):
    tb_text = ''.join(
        _traceback.format_exception(
            unraisable.exc_type, unraisable.exc_value, unraisable.exc_traceback
        )
    )
    where = unraisable.err_msg or 'Exception ignored in'
    if unraisable.object is not None:
        where = f'{where}: {unraisable.object!r}'
    logger.error(f'Logger ] {where}\n{tb_text}')


# Open for the whole process: faulthandler writes to its descriptor at the
# fatal error, when nothing can be opened.
_fatal_errors_log = None


def _install_crash_hooks() -> None:
    """Take LumaViewPro's crash policy for a process a LumaViewPro program owns.

    Called once, by ``start_program_logging``: importing this module installs
    nothing, so a script that imports the SDK crashes as any Python program
    does, its traceback on stderr. Each process start appends one stamped
    line to ``fatal_errors.log``, so a stack dumped below it is that
    process's.
    """
    global _fatal_errors_log
    sys.excepthook = custom_except_hook
    threading.excepthook = _thread_except_hook
    sys.unraisablehook = _unraisable_hook
    _fatal_errors_log = open(FATAL_ERRORS_LOG_FILE, 'a', encoding='utf-8')  # noqa: SIM115 -- open for the process's life
    _fatal_errors_log.write(f'{now_stamp()} process {os.getpid()} started\n')
    _fatal_errors_log.flush()
    faulthandler.enable(file=_fatal_errors_log, all_threads=True)
