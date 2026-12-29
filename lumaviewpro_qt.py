#!/usr/bin/python3
# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""LumaViewPro's window, in Qt (PySide6).

    python lumaviewpro_qt.py --simulate

The host's launch duties, as ``lumaviewpro.py`` does them for the Kivy
window: the checkout's own API first on the path, the camera SDKs preloaded
while the process is nearly empty, the program's logging started before
anything can log, the single-instance lock taken before a window opens. The
window itself is ``qt.host.QtHost``, whose bring-up reads the installation's
settings.

Automation flags, for a check or a benchmark with no person at the screen:
``--quit-after=S`` closes the window S seconds after the start has finished,
``--screenshot=PATH`` saves the window just before, ``--stats=PATH`` writes
the live view's figures there as JSON. ``--background`` runs the window as
macOS's background app, for a check with a person working at the Mac: the
launch takes nobody's focus and the window stays behind theirs
(``qt.background``). ``--walk=FILE`` performs the file's steps on the window
once the start has finished (``qt.walk``).

A start that fails is told in a box of its own once the scope is closed and
the window gone, and LumaViewPro ends when the box is closed. With
``--quit-after``, or a walk that ends the app itself, nobody is there to
close a box, so none is shown and the log says why.
"""

import os
import sys

# This checkout's own API, whatever lumascope.pth the interpreter holds; the
# link is not followed, so a scratch folder of links stays its own launch
# folder, with its own data, logs and lock port.
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'src'))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# The window's package sets how PySide6 loads, which PySide6 reads at its first
# import: before any import below can make it.
import qt  # noqa: F401

# The IDS camera stack must initialize while the process is still nearly
# empty, before Qt's and numpy's libraries are loaded.
# The first import of the API refuses a Python older than its floor and a
# run whose packages are not as pinned; the startup window shows either and
# exits, as Kivy's does, since PySide6 itself may be what cannot load; and
# anything else from the import goes up unchanged.
try:
    from _lumascope.modules.app_environment import preload_camera_sdks
except Exception as _first_import_error:
    from startup_window import refuse_an_import_refusal

    refuse_an_import_refusal(_first_import_error)
    raise

preload_camera_sdks()

import argparse  # noqa: E402
import json  # noqa: E402
import pathlib  # noqa: E402
import time  # noqa: E402


def _arguments(argv: list[str]):
    """The window's flags, the simulated scope its ``--sim-*`` flags name (None for a real scope), and the walk ``--walk`` names (None without one)."""
    from _lumascope.modules.sim_launch import (
        SIM_LAUNCH_FLAGS,
        SimLaunchFlagError,
        take_simulated_scope,
    )
    from _lumascope.modules.walk_file import take_walk_flag

    parser = argparse.ArgumentParser(
        prog='lumaviewpro_qt.py',
        description=__doc__.splitlines()[0],
        # Whole flags only: a prefix such as --sim would be taken for
        # --simulate, which the shared --sim-* parse reads first.
        allow_abbrev=False,
        epilog='with --simulate: '
        + ', '.join(f'--{flag.name}={flag.usage}' for flag in SIM_LAUNCH_FLAGS)
        + '; --walk=FILE performs the steps in FILE on the window once it has started',
    )
    parser.add_argument('--simulate', action='store_true', help='drive the simulated scope')
    parser.add_argument(
        '--skip-startup-motion', action='store_true', help='run no startup motion (home, turret)'
    )
    parser.add_argument(
        '--no-engineering',
        action='store_true',
        help='leave out the engineering plugin, as if it were not installed',
    )
    parser.add_argument(
        '--quit-after',
        type=float,
        help='close the window this many seconds after the start finished',
    )
    parser.add_argument(
        '--screenshot', help='save the window here just before --quit-after closes it'
    )
    parser.add_argument(
        '--light',
        action='store_true',
        help='light the shown channel once the start has finished, as its LED button would',
    )
    parser.add_argument(
        '--show-panel', help='bring the panel with this title to the front before --screenshot'
    )
    parser.add_argument(
        '--background',
        action='store_true',
        help="run as macOS's background app: the launch takes nobody's focus, the window stays behind",
    )
    parser.add_argument(
        '--stats',
        help='write the live view figures here as JSON just before --quit-after closes it',
    )
    # The --sim-* flags are the launch parse Kivy's launcher shares, taken
    # out of argv before the parser reads the rest.
    argv = list(argv)
    try:
        simulated = take_simulated_scope(argv, simulate='--simulate' in argv)
    except SimLaunchFlagError as error:
        sys.exit(str(error))
    try:
        walk = take_walk_flag(
            argv,
            simulate='--simulate' in argv,
            needs=(
                'PySide6.QtTest',
                "PySide6's QtTest module, which this installation does not hold",
            ),
        )
    except (OSError, ValueError) as error:
        sys.exit(f'--walk=<file>: {error}')
    arguments = parser.parse_args(argv)
    # Each acts only in the automatic close's run, so alone it would do nothing.
    if arguments.quit_after is None:
        for flag in ('light', 'show_panel', 'screenshot', 'stats'):
            if getattr(arguments, flag):
                parser.error(f'--{flag.replace("_", "-")} acts only with --quit-after')
    return arguments, simulated, walk


def _finish_automatically(host, arguments: argparse.Namespace) -> None:
    """Save the screenshot and figures the flags ask for, then close, asking nothing."""
    from PySide6.QtCore import QTimer

    def finish() -> None:
        live_view = host.window.live_view
        if arguments.screenshot:
            path = pathlib.Path(arguments.screenshot)
            path.parent.mkdir(parents=True, exist_ok=True)
            host.window.grab().save(str(path))
            live_view.grabFramebuffer().save(str(path.with_name(path.stem + '_live' + path.suffix)))
        if arguments.stats:
            stats = live_view.stats()
            session = host.session
            figures = {
                'camera_fps': session.scope.imaging.delivered_rate.frame_rate_fps,
                'display_fps': stats.display_fps,
                'frames_drawn': stats.frames_drawn,
                'frames_heard': stats.frames_heard,
                'heard_to_paint_ms': stats.heard_to_paint_ms,
                'arrival_to_swap_ms': stats.arrival_to_swap_ms,
                'paint_ms': stats.paint_ms,
                'frame_intervals_ms': live_view.frame_interval_percentiles_ms(),
                'image_size': live_view.image_size,
                'last_frame': live_view.last_frame_description(),
                'gl': live_view.gl_description,
            }
            pathlib.Path(arguments.stats).write_text(
                json.dumps(figures, indent=2), encoding='utf-8'
            )
        # Nobody is there to answer the exit question.
        host.request_close(confirmed=True)

    def when_started(session) -> None:
        if arguments.light:
            from _lumascope.modules import gui_logger, gui_request

            gui_logger.button('LIGHT_SHOWN_CHANNEL', 'automation')
            gui_request.submit_reported(
                lambda: session.light_shown_channel(True),
                None,
                'LIGHT_SHOWN_CHANNEL',
                lane=session.executor_bundle.worker_pool,
            )
        # Shown now, not at the screenshot: a panel just selected is laid out
        # on a later turn of the event loop, and a grab before it draws the
        # page where the previous layout left it.
        if arguments.show_panel and not host.window.select_panel(arguments.show_panel):
            print(f'--show-panel: no panel titled {arguments.show_panel!r}', file=sys.stderr)
        QTimer.singleShot(int(arguments.quit_after * 1000), finish)

    host.run_when_started(when_started)


def _tell_with_no_window(title: str, body: str) -> None:
    """A critical box shown while there is no window, before it exists or once it is gone; returns at the person's OK."""
    from PySide6.QtWidgets import QMessageBox

    from _lumascope.modules import gui_logger
    from qt import questions
    from qt.dialog_records import record_shown

    box = questions.headed(QMessageBox(), title, body)
    box.setIcon(QMessageBox.Icon.Critical)
    # Recorded here: the application's record of dialogs goes with the window.
    record_shown(title, body)
    box.exec()
    gui_logger.popup_response(title, 'OK')


def main(argv: list[str]) -> int:
    launched_s = time.monotonic()
    arguments, simulated, walk = _arguments(argv)

    # LumaViewPro owns this process: the logging, its crash hooks with it,
    # start before anything below can write a record or raise.
    from _lumascope.lvp_logger import start_program_logging

    start_program_logging()

    from _lumascope.lvp_logger import log_dir, logger
    from _lumascope.modules.app_environment import (
        capture_installer_logs,
        close_launch_splash,
        init_environment,
    )

    # An install's own logs, which Windows clears from TEMP in time.
    capture_installer_logs(log_dir)

    environment = init_environment()
    installation_path = environment.installation_path
    title_version = environment.version
    if environment.build_timestamp:
        title_version = f'{environment.version} ({environment.build_timestamp})'
    logger.info(f'[LVP Qt    ] LumaViewPro {title_version}, Qt window')

    # One LumaViewPro per installation: taken before Qt starts, so a second
    # launch exits before it touches the scope, and its refusal window, Tk's,
    # opens in a process Qt does not own (on macOS Tk aborts the process when
    # the application object is Qt's).
    import _lumascope.modules.lvp_lock as lvp_lock

    instance_lock = lvp_lock.take_instance_lock(installation_path)
    # Nobody is there to close a box that says why there is no window.
    from _lumascope.modules.walk_file import unattended

    # How the log names the launch nobody watches; empty when a person does.
    unwatched = ''
    if walk is not None and unattended(walk[1]):
        unwatched = f'[WALK      ] {walk[0]}'
    elif arguments.quit_after is not None:
        unwatched = '[LVP Qt    ] --quit-after'
    if instance_lock is None and unwatched:
        logger.warning(f'{unwatched}: not started: another copy is running')
        return 1
    if instance_lock is None:
        # Kivy's refusal, in its window and words, so a second launch looks
        # the same whichever window the first copy is.
        from startup_window import show_refusal

        not_shown = show_refusal(lvp_lock.ALREADY_RUNNING_TITLE, lvp_lock.ALREADY_RUNNING)
        if not_shown is not None:
            logger.warning(f'[LVP Lock ] Could not display already-running popup: {not_shown}')
        return 1

    import matplotlib

    matplotlib.use('Agg')

    from PySide6.QtCore import Qt
    from PySide6.QtGui import QIcon
    from PySide6.QtWidgets import QApplication

    from _lumascope.lib.build_files import build_file
    from qt.live_view import request_gl_format
    from qt.style import (
        APPLICATION_SHEET,
        WINDOW_FONT_PX,
        KivyLayoutStyle,
        kivy_font,
        kivy_palette,
    )

    # The GL format is the process's default before the application exists.
    request_gl_format()
    app = QApplication(sys.argv[:1])
    if arguments.background:
        from qt.background import make_background_app

        # Before anything is queued or shown: a window shown before the
        # launch has finished draws once and stops.
        make_background_app(app)
    app.setApplicationName('LumaViewPro')
    # Kivy's icon, the Etaluma sphere: the Dock's on the Mac and every
    # window's title bar and taskbar button on Windows, not the interpreter's.
    app.setWindowIcon(QIcon(build_file('data/icons/icon.png')))
    app.setStyle(KivyLayoutStyle())
    app.setPalette(kivy_palette())
    # The window is dark whatever the system's appearance, so the system's
    # own parts (title bars, the file dialogs) are asked for dark too.
    app.styleHints().setColorScheme(Qt.ColorScheme.Dark)
    app.setStyleSheet(APPLICATION_SHEET)
    # The application's font, not a panel's: macOS's theme gives labels, buttons
    # and check boxes fonts of their own, which Qt puts before a panel's. After
    # the sheet: setting one puts the theme's back.
    app.setFont(kivy_font(WINDOW_FONT_PX))

    from _lumascope.modules.caller import Caller, calling
    from _lumascope.modules.notification_center import notifications, outcome_of
    from qt.host import HostOptions, OpenGlNotAvailableError, QtHost

    try:
        try:
            host = QtHost(
                HostOptions(
                    installation_path=installation_path,
                    title=f'LumaViewPro {title_version}',
                    simulate=arguments.simulate,
                    simulated=simulated,
                    skip_motion=arguments.skip_startup_motion,
                    no_engineering=arguments.no_engineering,
                )
            )
        finally:
            # Above every window, so gone before the host's shows, or the
            # box that says why there is none.
            close_launch_splash()
    except OpenGlNotAvailableError as no_opengl:
        # Before the window exists: logged once, then told in a box of its own.
        notifications.report_outcome(no_opengl, solicited=False, category='Host')
        if unwatched:
            logger.warning(f'{unwatched}: not started: {no_opengl.title}')
        else:
            _tell_with_no_window(no_opengl.title, str(no_opengl))
        instance_lock.close()
        return 1
    if arguments.quit_after is not None:
        _finish_automatically(host, arguments)
    if walk is not None:
        from qt.walk import perform_when_started

        perform_when_started(host, walk, launched_s=launched_s, stop_dir=pathlib.Path(log_dir))
    # Every call the Qt main thread makes is the GUI's, bring-up's start with
    # them; the threads the GUI hands work to are stamped where it hands it
    # (gui_request, start_window_bring_up).
    try:
        with calling(Caller.GUI):
            host.start()
            code = app.exec()
            host.close_what_no_close_closed()
    finally:
        host.dispose()
        instance_lock.close()
    failure = host.loop_handler.start_failure
    if code and failure is not None:
        # Last, with the scope closed and the lock released: the box waits
        # for the person however long, and holds nothing meanwhile.
        told = outcome_of(failure)
        title = told.title or 'LumaViewPro Could Not Start'
        if unwatched:
            logger.warning(f'{unwatched}: the start failed: {title}')
        else:
            _tell_with_no_window(title, told.shown_words)
    logger.info('[LVP Qt    ] LumaViewPro exiting.', extra={'force_error': True})
    return code


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
