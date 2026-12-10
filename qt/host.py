# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The Qt host's duties: bring the scope up, start the window over it, and close it.

Every host brings its scope up through ``ScopeSession.create`` and runs the
startup motion through ``start_startup_motion``; this is the Qt
host's, the shape of the Kivy host's:

1. On the Qt main thread, before anything is built: the process's UI
   dispatcher (``qt.dispatch.install_ui_dispatcher``), the loop's one
   exception handler, the GPU the window's GL context names.
2. As the GUI (``Caller.GUI``), through ``ScopeSession.start_create``, which
   runs ``create`` off the UI thread: the outcome listener, the
   installation's settings file, the progress callback and the drawing GPU;
   started again on the shipped template, from the hand-over, if the stored
   settings name a model or objective the installation cannot configure.
   The window shows bring-up's steps meanwhile.
3. Back on the UI thread: the window is fitted over the session (live view
   and panels), then the startup motion starts; when it ends, the two
   startup questions are asked (a settings file set aside, the objective),
   the panels are told, the metrics start, and the start has finished.
4. A close, on the UI thread, takes back a held control session first,
   while the window still listens, then the window stops listening to the
   scope; the Closing box holds the window and shows what the close waits
   for while ``session.shutdown()``, which mutes what its own teardown
   reports, runs as the window's last request on the session's ordered
   worker (``start_request``); when it settles the application quits. A
   close during bring-up waits for the scope to be up.
"""

from __future__ import annotations

import concurrent.futures
import dataclasses
import logging
from collections.abc import Callable
from typing import TYPE_CHECKING, ClassVar

from PySide6.QtCore import QTimer
from PySide6.QtGui import QOffscreenSurface, QOpenGLContext
from PySide6.QtWidgets import QApplication, QProgressDialog, QPushButton

from _lumascope.lib.lumascope_error import Fault, RefusalCause
from _lumascope.modules import gui_logger, gui_request
from _lumascope.modules.caller import Caller, calling
from _lumascope.modules.exceptions import SessionClosingError
from _lumascope.modules.host_resources import DrawingGpu
from _lumascope.modules.ui_queue import schedule_ui, schedule_ui_latest
from qt.live_view import GL_VERSION_NEEDED
from qt.dispatch import LoopExceptionHandler, UiHoldWatch, advance_input, install_ui_dispatcher
from qt.main_window import MainWindow, work_item_text
from qt import questions
from qt.notifications import OutcomePresenter
from qt.progress_dialog import hold_the_window

if TYPE_CHECKING:
    from _lumascope.modules.lumascope_api.simulation import SimulatedScope
    from _lumascope.modules.operation import Operation
    from _lumascope.modules.scope_session import ScopeSession

logger = logging.getLogger('LVP.qt.host')

_GL_VENDOR = 0x1F00
_GL_RENDERER = 0x1F01
CLOSE_WATCH_S = 0.2


@dataclasses.dataclass(frozen=True)
class HostOptions:
    """What the launch decided, handed to the host.

    Attributes:
        installation_path: The installation's data root.
        settings: The prepared settings (``settings_init.load_lvp_settings``).
        title: The window's title.
        simulate: Build a simulated scope.
        simulated: The simulated scope's record and faults; None for the
            declared model with none.
        skip_motion: Run no startup motion.
    """

    installation_path: str
    settings: dict
    title: str
    simulate: bool = False
    simulated: SimulatedScope | None = None
    skip_motion: bool = False


class OpenGlNotAvailableError(Fault, RuntimeError):
    """This PC gave the window no OpenGL it can draw with: no context, or one below ``GL_VERSION_NEEDED``.

    Raised by ``drawing_gpu``, where the window first makes a context, so a
    PC that cannot draw the window (a remote session, an old or missing
    graphics driver) is told why, rather than the first OpenGL call crashing
    or the live view drawing nothing. Its words name the version needed and
    what the PC gave.
    """

    causes: ClassVar[dict[str, RefusalCause | None]] = {'opengl_not_available': None}
    words_for_person = True
    title = 'OpenGL Not Available'


def _no_opengl(gave: str) -> OpenGlNotAvailableError:
    major, minor = GL_VERSION_NEEDED
    return OpenGlNotAvailableError(
        f'LumaViewPro cannot draw its window: it needs OpenGL {major}.{minor}, and this PC '
        f"gave {gave}. Update the graphics driver, or run LumaViewPro on the PC's own "
        'screen rather than through a remote session.'
    )


def drawing_gpu() -> DrawingGpu:
    """The GPU the window draws on, as an OpenGL context of the window's default format names it; on the UI thread.

    Raises:
        OpenGlNotAvailableError: The context cannot be created or made
            current, or is below ``GL_VERSION_NEEDED``.
    """
    surface = QOffscreenSurface()
    surface.create()
    context = QOpenGLContext()
    if not context.create():
        raise _no_opengl('no OpenGL context')
    if not context.makeCurrent(surface):
        raise _no_opengl('an OpenGL context that could not be used')
    got = context.format()
    if (got.majorVersion(), got.minorVersion()) < GL_VERSION_NEEDED:
        context.doneCurrent()
        raise _no_opengl(f'OpenGL {got.majorVersion()}.{got.minorVersion()}')
    gl = context.functions()
    gpu = DrawingGpu(vendor=gl.glGetString(_GL_VENDOR), renderer=gl.glGetString(_GL_RENDERER))
    context.doneCurrent()
    return gpu


class QtHost:
    """One window over one session, from bring-up to the close.

    Built on the Qt main thread after the QApplication. ``started`` is set
    once the start has finished, ``closed`` once the close has; for a
    caller (a test, the benchmark) waiting on either.
    """

    def __init__(self, options: HostOptions) -> None:
        self.options = options
        # First: a PC that cannot draw the window is told so before anything is built.
        self._gpu = drawing_gpu()
        logger.info(f'[LVP Qt    ] drawing on {self._gpu.vendor} | {self._gpu.renderer}')
        self.loop_handler = LoopExceptionHandler()
        self.loop_handler.install()
        install_ui_dispatcher()
        self.hold_watch = UiHoldWatch()
        # The current bring-up's operation (``ScopeSession.start_create``):
        # the first, or the template fallback's once the hand-over has
        # started it. Replaced only on the UI thread; the hand-over, the
        # close and a bring-up box's remedy all take the session from it.
        self.bring_up: Operation[ScopeSession] | None = None
        self.started: concurrent.futures.Future[None] = concurrent.futures.Future()
        self.closed: concurrent.futures.Future[None] = concurrent.futures.Future()
        self.presenter = OutcomePresenter(self.with_the_session)
        self.window = MainWindow(options.title, self.request_close)
        self.presenter.set_parent(self.window)
        self._closing_begun = False
        self._fitted = False
        self._start_questions_done = False
        self._close_request: Operation | None = None
        self._close_dialog: QProgressDialog | None = None
        self._discard: QPushButton | None = None

    @property
    def session(self) -> ScopeSession:
        """The session, once bring-up has brought it up."""
        return self.bring_up.result(timeout=0)

    def start(self) -> None:
        """Show the window and start bring-up; on the UI thread, as the GUI."""
        from _lumascope.modules.app_config import load_mode

        self.window.show()
        # Read before the factory, which a plugin may then turn on; the
        # fallback's second compose starts from the same mode.
        self._start_bring_up(
            self.options.settings, load_mode(self.options.settings), on_the_template=False
        )

    # ---- bring-up ----

    def _start_bring_up(
        self, from_settings: dict, engineering_mode: bool, *, on_the_template: bool
    ) -> None:
        """Start composing the session from ``from_settings`` and post its end to the hand-over; on the UI thread, which ``bring_up`` is replaced on."""
        from _lumascope.modules.scope_session import ScopeSession

        options = self.options

        def on_progress(percent: float, step: str | None) -> None:
            schedule_ui_latest(
                (self, 'bring_up_step'),
                lambda dt: self.window.bring_up_view.show_step(percent, step),
            )

        self.bring_up = ScopeSession.start_create(
            settings=from_settings,
            installation_path=options.installation_path,
            simulate=options.simulate,
            warn_pre_release=False,
            engineering_mode=engineering_mode,
            simulated_scope=options.simulated,
            outcome_listener=self.presenter.listener,
            settings_file=ScopeSession.user_settings_file(options.installation_path),
            on_progress=on_progress,
            drawing_gpu=self._gpu,
        )
        self.bring_up.add_done_callback(
            lambda done: schedule_ui(
                lambda dt: self._hand_over(done, engineering_mode, on_the_template=on_the_template)
            )
        )

    def _hand_over(
        self, done: Operation[ScopeSession], engineering_mode: bool, *, on_the_template: bool
    ) -> None:
        """On the UI thread, once per bring-up: the session goes to a close begun during bring-up, else to the window.

        A raise from bring-up is raised here and ends the application
        through the loop's handler, since the start has not finished.
        """
        from _lumascope.lvp_logger import logger as lvp_logger
        from _lumascope.modules.exceptions import CatalogNameRefusedError, ObjectiveUnknownError
        from _lumascope.modules.settings_init import fall_back_to_template

        # A stored model or objective the installation cannot configure the
        # scope from comes up on the shipped template, marked provisional,
        # the recovery the Kivy host runs; any other raise is a start that
        # failed. A close begun meanwhile still takes the fallback's
        # session, at its hand-over.
        try:
            session = done.result()
        except (CatalogNameRefusedError, ObjectiveUnknownError) as unusable:
            if on_the_template:
                raise
            self._start_bring_up(
                fall_back_to_template(lvp_logger, self.options.installation_path, str(unusable)),
                engineering_mode,
                on_the_template=True,
            )
            return
        if self._closing_begun:
            self._run_the_close(session)
            return
        self._fit(session)

    def with_the_session(self, use: Callable[[ScopeSession], None]) -> None:
        """Hand ``use`` the session on the UI thread: once bring-up has brought it up, or at once if it has.

        For what is offered before the window is fitted, a bring-up box's
        remedy. A bring-up the template fallback replaced hands on to the
        fallback's: its hand-over, posted before this, has started it. A
        bring-up that raised otherwise hands nothing: that ends the
        application (``_hand_over``).
        """

        def on_the_ui_thread(done: Operation[ScopeSession]) -> None:
            if done is not self.bring_up:
                self.with_the_session(use)
            elif done.exception() is None:
                use(done.result())

        self.bring_up.add_done_callback(lambda done: schedule_ui(lambda dt: on_the_ui_thread(done)))

    def _fit(self, session: ScopeSession) -> None:
        self._fitted = True
        self.hold_watch.set_session(session)
        self.window.fit(session)
        # The session's metrics, started at the startup motion's end, log
        # this display's drawn rate beside the camera's.
        session.attach_metrics_display(self.window.live_view)
        started = session.start_startup_motion(skip_motion=self.options.skip_motion)
        started.add_done_callback(
            lambda motion: schedule_ui(lambda dt: self._startup_motion_settled(session, motion))
        )

    def _startup_motion_settled(
        self, session: ScopeSession, motion: concurrent.futures.Future
    ) -> None:
        # The window's close began, or the session's close ended the startup:
        # its answer, a refusal shown and reported by nobody.
        if self._closing_begun or isinstance(motion.exception(), SessionClosingError):
            return
        # Raised here, on the UI thread, where the loop's handler takes it.
        motion.result()
        self.window.panels_started()
        self._ask_about_rejected_settings(session)
        self.window.objective.ask(on_resolved=self._start_questions_settled)
        # The last step: from here the loop's handler reports a raise and
        # the window stays up.
        self.loop_handler.started = True
        self.started.set_result(None)
        logger.info('[LVP Qt    ] start finished')

    # ---- the startup questions ----

    def _ask_about_rejected_settings(self, session: ScopeSession) -> None:
        """Ask what happens to a settings file bring-up could not use; nothing is saved until answered."""
        set_aside = session.bring_up_record.settings_set_aside
        if set_aside is None:
            return

        def use_defaults() -> None:
            gui_request.submit_reported(
                session.retire_set_aside_settings,
                lambda: self._after_retire(session),
                'USE_DEFAULTS',
                lane=session.executor_bundle.worker_pool,
            )

        questions.ask(
            self.window,
            'Settings file could not be used',
            f'{set_aside.message}\n\nYour file has not been changed, and nothing will be saved '
            'until you choose. "Use defaults" keeps the old file alongside it for support.',
            'Use defaults',
            'Quit and repair',
            on_confirm=use_defaults,
            on_cancel=self.request_close,
        )

    def _after_retire(self, session: ScopeSession) -> None:
        if session.bring_up_record.settings_set_aside is not None:
            self._ask_about_rejected_settings(session)
        else:
            # Withheld while the settings were set aside: asked now, and
            # what waits on the start's questions with it.
            self.window.objective.ask(on_resolved=self._start_questions_settled)

    def _start_questions_settled(self) -> None:
        """The start's questions are settled, answered or cancelled: the panels' first acts that wait on them; once.

        Latched before the call, so a second settling (the question asked
        again after the settings question resolves) runs nothing twice.
        """
        if self._start_questions_done:
            return
        self._start_questions_done = True
        self.window.start_questions_settled()

    # ---- the close ----

    def request_close(self) -> None:
        """A person asked to close: commit what was typed, confirm when the session is still doing something or a protocol is unsaved, then close.

        The request is an input of its own, as a press is, so a refusal left
        by an earlier press is not taken as this input's.
        """
        advance_input()
        if self._closing_begun:
            logger.info('[LVP Qt    ] close already in progress; ignoring the request')
            return
        if not self._fitted:
            logger.info(
                f'[LVP Qt    ] close during bring-up; step={self.window.bring_up_view.step!r}'
            )
            self._prepare_the_close()
            self._show_close_dialog('Closing LumaViewPro once the scope is up.')
            return
        # A value typed and not yet committed is an edit, so it is committed
        # before the close asks anything; one the API refuses stops the close,
        # its refusal shown, so nothing closes on a value the person did not get.
        for panel in self.window.panels:
            panel.commit_typed_edits()
        if gui_request.refused_in_this_input():
            logger.info('[LVP Qt    ] close stopped: a typed edit was refused')
            return
        unsaved = [text for panel in self.window.panels if (text := panel.unsaved_changes_text())]
        if unsaved:
            logger.info(f'[LVP Qt    ] close requested with unsaved changes: {" ".join(unsaved)}')
        session = self.session
        work = session.live_work.work
        if work or unsaved:
            told = []
            if work:
                told.append(
                    'LumaViewPro is still doing:\n'
                    + '\n'.join(f'- {work_item_text(item)}' for item in work)
                    + '\n\nExiting stops a running protocol or recording, keeping what it '
                    'captured, and lets the rest finish before LumaViewPro closes.'
                )
            told.extend(f'{text} Exiting discards them.' for text in unsaved)
            questions.ask(
                self.window,
                'Confirm Exit',
                '\n\n'.join(told) + '\n\nAre you sure you want to exit?',
                'Confirm Exit',
                'Cancel',
                on_confirm=lambda: self._close(session),
            )
            return
        self._close(session)

    def _close(self, session: ScopeSession) -> None:
        """The close itself, once nothing stops it or the person confirmed it."""
        if self._closing_begun:
            return
        self._prepare_the_close()
        self._show_close_dialog('Closing LumaViewPro...')
        self._run_the_close(session)

    def _prepare_the_close(self) -> None:
        """The window's part of a close, on the UI thread, before the session's own.

        A held control session is taken back first, while the window still
        listens, so a take-back that raises is shown, as Kivy's is; the
        close's Discard is then the window's to press. The window stops
        listening to the scope before the scope is torn down; the session's
        close mutes what its teardown reports, so those failures reach the
        log, not a stack of boxes.
        """
        self._closing_begun = True
        self.hold_watch.stop()
        if self._fitted:
            gui_request.run_unasked(self.session.take_back_control, 'CLOSE_TAKE_BACK_CONTROL')
            self.window.release()

    def _show_close_dialog(self, words: str) -> None:
        dialog = QProgressDialog(words, None, 0, 0, self.window)
        dialog.setWindowTitle('Closing')
        discard = QPushButton('Discard Remaining Video Frames')
        discard.setVisible(False)
        discard.clicked.connect(self._discard_pressed)
        dialog.setCancelButton(discard)
        dialog.canceled.disconnect()
        # Kivy's Closing popup holds the window: nothing behind it is pressed
        # while the close drains, and only the close's end takes it away.
        hold_the_window(dialog)
        dialog.setMinimumDuration(0)
        dialog.show()
        self._close_dialog = dialog
        self._discard = discard

    def _discard_pressed(self) -> None:
        gui_logger.button('DISCARD_REMAINING_VIDEO')
        session = self.bring_up.result()
        # Called here, never through the request door: the close is the
        # door's running request, and the Discard is the close's escape.
        gui_request.run_reported(session.discard_pending_video, None, 'DISCARD_REMAINING_VIDEO')

    def _run_the_close(self, session: ScopeSession) -> None:
        """Run the session's close as the window's last request, keeping the close's dialog current; quit when it returns.

        A close that raised is reported by the request door, once, to the
        log: the close removed the window's listener, so nothing is shown.
        """
        if self._close_request is not None:
            return
        self._close_request = session.start_request(
            lambda: self._shut_the_session_down(session), label='CLOSE'
        )
        timer = QTimer(self.window)
        timer.setInterval(int(CLOSE_WATCH_S * 1000))

        def watch() -> None:
            if not self._close_request.done():
                work = session.live_work.work
                words = (
                    'Finishing before LumaViewPro closes:\n'
                    + '\n'.join(work_item_text(item) for item in work)
                    if work
                    else 'Closing LumaViewPro...'
                )
                if self._close_dialog is not None:
                    self._close_dialog.setLabelText(words)
                    self._discard.setVisible(any(item.discardable for item in work))
                return
            timer.stop()
            if self._close_dialog is not None:
                # Hidden, not closed: the box ignores every close event.
                self._close_dialog.hide()
            self.window.allow_close()
            self.window.close()
            self.closed.set_result(None)
            QApplication.instance().quit()

        timer.timeout.connect(watch)
        timer.start()

    @staticmethod
    def _shut_the_session_down(session: ScopeSession) -> None:
        """The session's close, as the GUI; a held control session was taken back before it.

        Its raise is the request door's to report, once, to the log; the
        watch sees the request settle and the window quits.
        """
        logger.info('[LVP Qt    ] session.shutdown()')
        with calling(Caller.GUI):
            session.shutdown()

    def close_what_no_close_closed(self) -> None:
        """After the event loop has returned, on the UI thread: close the session when the window's close never did.

        The loop ends without a close when a raise on the UI thread ends a
        start that has not finished (the loop's handler exits it), so the
        window would be deleted and the instance lock released with the
        scope still up. Bring-up is waited for; one that failed made nothing
        to close. A session it made is closed as the window's close closes
        it, the window's part first, and a raise from the close is reported,
        not raised, so the window and the lock are still let go after it.
        A close the window already ran leaves nothing to do.

        The loop has ended, so a bring-up still running is waited for with
        the dispatcher's ended form in place: what is posted to this thread
        from here on runs nowhere, so its hand-over never fits and no
        template fallback starts, and with no UI thread named the wait on
        this thread is not refused.
        """
        if self.closed.done():
            return
        bring_up = self.bring_up
        if not bring_up.done():
            from _lumascope.modules.scope_session import ScopeSession
            from _lumascope.modules.ui_queue import UiDispatcher

            self._prepare_the_close()
            ScopeSession.set_ui_dispatcher(
                UiDispatcher(schedule=lambda func, delay: None, thread=None)
            )
        if bring_up.exception() is not None:
            # Reported by the factory, which tore down what it had made:
            # there is no session to close.
            logger.info(
                f'[LVP Qt    ] bring-up ended with {bring_up.exception()!r}; nothing to close'
            )
            return
        session = bring_up.result()
        logger.info('[LVP Qt    ] the loop ended with the session open; closing it')
        if not self._closing_begun:
            self._prepare_the_close()
        gui_request.run_unasked(lambda: self._shut_the_session_down(session), 'CLOSE')

    def dispose(self) -> None:
        """Delete the window while the application still exists; after the event loop has returned.

        The live view frees its GL resources first, while its context can
        still be made current; left to the interpreter's own teardown, the
        window outlives the application and nothing frees them.
        """
        import shiboken6

        if self.window.live_view is not None:
            self.window.live_view.release_gl()
        self.window.scheduler.shutdown()
        shiboken6.delete(self.window)

    def run_when_started(self, use: Callable[[ScopeSession], None]) -> None:
        """Hand ``use`` the session on the UI thread once the start has finished; for automation."""
        self.started.add_done_callback(lambda done: schedule_ui(lambda dt: use(self.session)))
