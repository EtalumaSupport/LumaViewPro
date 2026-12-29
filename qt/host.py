# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The Qt host's duties: bring the scope up, start the window over it, and close it.

Every host brings its scope up through ``ScopeSession.create`` and runs the
startup motion through ``start_startup_motion``; this is the Qt
host's, the shape of the Kivy host's:

1. On the Qt main thread, before anything is built: the process's UI
   dispatcher (``qt.dispatch.install_ui_dispatcher``), the loop's one
   exception handler, the GPU the window's GL context names.
2. As the GUI (``Caller.GUI``), through ``ScopeSession.start_window_bring_up``,
   a window's own bring-up, run off the UI thread: the outcome listener, the progress
   callback and the drawing GPU. The installation's settings are left to the
   start, which reads them, recovers a file it cannot use on the shipped
   defaults, and saves them to the installation's file, or to none when
   simulating. The window shows bring-up's steps meanwhile.
3. Back on the UI thread: the window is fitted over the session (live view
   and panels), a piece in each turn of the event loop, so it draws and
   answers a close meanwhile; then the startup motion starts, and the tools
   are shown, a turn each. When the motion ends, the two startup questions
   are asked (a settings file set aside, the objective), the panels are
   told, the metrics start, and the start has finished.
4. A close, on the UI thread, takes back a held control session first,
   while the window still listens, then the window stops listening to the
   scope; the Closing box holds the window and shows what the close waits
   for while ``session.shutdown()``, which mutes what its own teardown
   reports, runs as the window's last request on the session's ordered
   worker (``start_request``); when it settles the application quits. A
   close during bring-up waits for the scope to be up, and one while the
   window is built runs in place of its next piece; a quit after the event
   loop has ended stops bring-up instead.
"""

from __future__ import annotations

import concurrent.futures
import dataclasses
import logging
from collections.abc import Callable, Iterator
from typing import TYPE_CHECKING, ClassVar

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QOffscreenSurface, QOpenGLContext
from PySide6.QtWidgets import (
    QApplication,
    QDialog,
    QLabel,
    QProgressBar,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from _lumascope.lib.lumascope_error import Fault, RefusalCause
from _lumascope.modules import gui_logger, gui_request, live_work
from _lumascope.modules.caller import Caller, calling
from _lumascope.modules.exceptions import SessionClosingError
from _lumascope.modules.host_resources import DrawingGpu
from _lumascope.modules.plugins import PluginsToLoad
from _lumascope.modules.scope_session import ScopeSession
from _lumascope.modules.ui_queue import UiDispatcher
from _lumascope.rest.served import START_REST_SERVER, ServedBeside
from qt.live_view import GL_VERSION_NEEDED
from qt.dispatch import LoopExceptionHandler, UiHoldWatch, advance_input, install_ui_dispatcher
from qt.main_window import MainWindow
from qt import questions
from qt.notifications import OutcomePresenter
from qt.progress_dialog import hold_the_window

if TYPE_CHECKING:
    from _lumascope.modules.lumascope_api.simulation import SimulatedScope
    from _lumascope.modules.operation import Operation
    from PySide6.QtWidgets import QMessageBox

    from qt.panels import Panel

logger = logging.getLogger('LVP.qt.host')

_GL_VENDOR = 0x1F00
_GL_RENDERER = 0x1F01
CLOSE_WATCH_S = 0.2
# What ``QtHost._in_turns`` reads once every piece has run.
_NO_MORE = object()


@dataclasses.dataclass(frozen=True)
class HostOptions:
    """What the launch decided, handed to the host.

    Attributes:
        installation_path: The installation's data root.
        title: The window's title.
        simulate: Build a simulated scope.
        simulated: The simulated scope's record and faults; None for the
            declared model with none.
        skip_motion: Run no startup motion.
        no_engineering: Leave out the engineering plugin, as if it were
            not installed (``PluginsToLoad.ALL_BUT_ENGINEERING``).
    """

    installation_path: str
    title: str
    simulate: bool = False
    simulated: SimulatedScope | None = None
    skip_motion: bool = False
    no_engineering: bool = False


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
        f"gave {gave}. Please update the graphics driver, or run LumaViewPro on the PC's own "
        'screen rather than through a remote session.'
    )


class ClosingBox(QDialog):
    """The Closing box, as Kivy's Closing popup: what the close waits for over a running bar, held until the close ends.

    Its Discard button, hidden until a recording's frames are waited on,
    lets those frames go; nothing else takes it away but the close's end
    (``hide``): no close event, no Escape (``hold_the_window``).
    """

    def __init__(self, words: str, parent: QWidget, on_discard: Callable[[], None]) -> None:
        super().__init__(parent)
        self.setWindowTitle('Closing')
        # Shown as written: its words come from outside the window and may hold < or &.
        self._words = QLabel(words)
        self._words.setTextFormat(Qt.TextFormat.PlainText)
        bar = QProgressBar()
        # A bar with no range runs without an end, as the close has none it can tell.
        bar.setRange(0, 0)
        self._discard = QPushButton('Discard Remaining Video Frames')
        self._discard.setVisible(False)
        self._discard.clicked.connect(lambda checked=False: on_discard())
        layout = QVBoxLayout(self)
        layout.addWidget(self._words)
        layout.addWidget(bar)
        layout.addWidget(self._discard, 0, Qt.AlignmentFlag.AlignRight)
        # On top as the exit question is: a notice still up would cover its Discard.
        hold_the_window(self, escape_closes=False, stays_on_top=True)

    def words(self) -> str:
        """What the box says the close waits for."""
        return self._words.text()

    def say(self, words: str) -> None:
        """Say ``words`` for what the close waits for, the box grown or shrunk to them."""
        self._words.setText(words)
        # Inside the window it does not grow to its contents as a window does.
        self.adjustSize()

    def offer_discard(self, offered: bool) -> None:
        """Show the Discard button while there are frames to discard."""
        if offered != self._discard.isVisibleTo(self):
            self._discard.setVisible(offered)
            self.adjustSize()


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
        # Bring-up's operation (``ScopeSession.start_window_bring_up``), set once, on
        # the UI thread; the hand-over, the close and a bring-up box's remedy
        # all take the session from it.
        self.bring_up: Operation[ScopeSession] | None = None
        self.started: concurrent.futures.Future[None] = concurrent.futures.Future()
        self.closed: concurrent.futures.Future[None] = concurrent.futures.Future()
        # The REST server beside the window, made here so every close finds
        # it, a close during bring-up included.
        self.rest = ServedBeside(self._shut_the_session_down)
        self.window = MainWindow(options.title, self.request_close)
        self.presenter = OutcomePresenter(self.window, self.with_the_session)
        self._closing_begun = False
        # Every panel is built, so the window can be asked what it holds.
        self._fitted = False
        self._start_questions_done = False
        self._close_request: Operation | None = None
        self._close_dialog: ClosingBox | None = None
        # The close's question until its answer has been acted on, so a second
        # request asks no second one.
        self._exit_question: QMessageBox | None = None

    @property
    def session(self) -> ScopeSession:
        """The session, once bring-up has brought it up."""
        return self.bring_up.result(timeout=0)

    def start(self) -> None:
        """Open the window and start bring-up; on the UI thread, as the GUI."""
        self.window.open()
        self._start_bring_up()

    # ---- bring-up ----

    def _start_bring_up(self) -> None:
        """Start composing the session and post its end to the hand-over; on the UI thread.

        The installation's settings are left to the start, which reads them,
        recovers a file it cannot use on the shipped defaults, and saves
        them to the installation's file, or to none when simulating.
        """
        options = self.options

        def on_progress(percent: float, step: str | None) -> None:
            ScopeSession.post_state_to_ui(
                (self, 'bring_up_step'),
                lambda: self._show_bring_up_step(percent, step),
            )

        self.bring_up = ScopeSession.start_window_bring_up(
            installation_path=options.installation_path,
            simulate=options.simulate,
            simulated_scope=options.simulated,
            outcome_listener=self.presenter.listener,
            on_progress=on_progress,
            drawing_gpu=self._gpu,
            plugins=(
                PluginsToLoad.ALL_BUT_ENGINEERING if options.no_engineering else PluginsToLoad.ALL
            ),
        )
        self.bring_up.add_done_callback(
            lambda done: ScopeSession.post_to_ui(lambda: self._hand_over(done))
        )

    def _show_bring_up_step(self, percent: float, step: str | None) -> None:
        """Show bring-up's step on the bring-up view, and in the Closing box while a close waits on it, as Kivy's."""
        self.window.bring_up_view.show_step(percent, step)
        if self._closing_begun and not self._fitted and self._close_dialog is not None:
            self._close_dialog.say(self._closing_once_up())

    def _closing_once_up(self) -> str:
        """The Closing box's words for a close before the window is fitted: what bring-up is doing, while it is what the close waits for."""
        if self.bring_up.done():
            return 'Closing LumaViewPro...'
        return f'Closing LumaViewPro once the scope is up.\n{self.window.bring_up_view.step}'

    def _hand_over(self, done: Operation[ScopeSession]) -> None:
        """On the UI thread, once: the session goes to a close begun during bring-up, else to the window.

        A raise from bring-up is raised here and ends the application
        through the loop's handler, since the start has not finished: the
        start has recovered every stored value the shipped defaults can
        stand in for, and reported what it raises.
        """
        session = done.result()
        if self._closing_begun:
            self._run_the_close(session)
            return
        self._fit(session)

    def with_the_session(self, use: Callable[[ScopeSession], None]) -> None:
        """Hand ``use`` the session on the UI thread: once bring-up has brought it up, or at once if it has.

        For what is offered before the window is fitted, a bring-up box's
        remedy. A bring-up that raised hands nothing: that ends the
        application (``_hand_over``).
        """

        def on_the_ui_thread(done: Operation[ScopeSession]) -> None:
            if done.exception() is None:
                use(done.result())

        self.bring_up.add_done_callback(
            lambda done: ScopeSession.post_to_ui(lambda: on_the_ui_thread(done))
        )

    def _fit(self, session: ScopeSession) -> None:
        # The session came up with its plugins loaded: the engineering
        # plugin's load turns engineering mode on, which the panels read as
        # they are built. The session's close unloads them, as its first
        # step; no plugin widget lives on this window's thread to be let go
        # of sooner.
        #
        # Every mount is the Kivy window's (its builder answers a Kivy
        # widget), so this window attaches none; a plugin that registered no
        # described panel is named in the log so its author finds why its
        # panel is missing, and its builder is never called.
        described = {plugin for plugin, _panel in session.plugins.panels.panels}
        for plugin_name, mount_point, _builder in session.plugins.ui.mounts():
            if plugin_name in described:
                continue
            logger.warning(
                f'[LVP Qt    ] The {plugin_name} plugin registered a panel at '
                f"{mount_point}, the Kivy window's; this window draws only a panel "
                f'described as data (lumascope.Panel), so it is not shown.'
            )
        self.hold_watch.set_session(session)
        self._in_turns(
            session, self.window.fit(session, self.rest), then=lambda: self._window_built(session)
        )

    def _in_turns(
        self, session: ScopeSession, pieces: Iterator[None], then: Callable[[], None]
    ) -> None:
        """Run each of ``pieces`` in a turn of the event loop of its own, then ``then``; a close begun meanwhile runs in place of the next."""

        def turn() -> None:
            if self._closing_begun:
                self._run_the_close(session)
                return
            if next(pieces, _NO_MORE) is _NO_MORE:
                then()
                return
            QTimer.singleShot(0, self.window, turn)

        # The window's own turns: one still waiting when the window is deleted never runs.
        QTimer.singleShot(0, self.window, turn)

    def _window_built(self, session: ScopeSession) -> None:
        """Start the startup motion, then show the tools; on the UI thread, once the window is built."""
        self._fitted = True
        # The session's metrics, started at the startup motion's end, log
        # this display's drawn rate beside the camera's.
        session.attach_metrics_display(self.window.live_view)
        # Before any tool can be pressed: the motion holds the scope from
        # here, where a press that took it first would have the motion
        # refused and the start fail.
        started = session.start_startup_motion(skip_motion=self.options.skip_motion)

        def tools_shown() -> None:
            started.add_done_callback(
                lambda motion: ScopeSession.post_to_ui(
                    lambda: self._startup_motion_settled(session, motion)
                )
            )

        self._in_turns(session, self.window.show_tools(), then=tools_shown)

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
        self.window.objective.start_asking(self._start_questions_settled)
        # A port already taken is reported, and the window runs on without a
        # server.
        gui_request.run_unasked(lambda: self.rest.start(session), START_REST_SERVER)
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
            on_cancel=self._quit_and_repair,
        )

    def _quit_and_repair(self) -> None:
        """End the loop with nothing saved, as Kivy's: no exit question, no Closing box; the session closes after the loop."""
        logger.warning('[LVP Qt    ] user chose to repair settings; exiting without saving')
        # exit, not quit: Qt's quit first offers the window a close, which is
        # the close with its question and Closing box this answer skips.
        QApplication.instance().exit(0)

    def _after_retire(self, session: ScopeSession) -> None:
        # The retire can fail under a Windows file lock and leave the file
        # set aside: the question is put back. Otherwise the Session tells
        # the objective question it withheld while the file was set aside.
        if session.bring_up_record.settings_set_aside is not None:
            self._ask_about_rejected_settings(session)

    def _start_questions_settled(self) -> None:
        """The start's questions are settled, answered or cancelled: the panels' first acts that wait on them; once.

        Latched before the call, so a second settling (each answer, each
        cancel, each time the question goes away) runs nothing twice.
        """
        if self._start_questions_done:
            return
        self._start_questions_done = True
        self.window.start_questions_settled()

    # ---- the close ----

    def request_close(self, *, confirmed: bool = False) -> None:
        """A close asked for: commit what was typed, ask whether to exit, then close.

        Every close a person asks for is asked about, over whatever box is
        up, whether or not anything is running or unsaved, and once: a
        request while the question is up asks nothing. A close during
        bring-up has nothing to ask about and does not. The request is an
        input of its own, as a press is, so a refusal left by an earlier
        press is not taken as this input's.

        Args:
            confirmed: The request carries its own answer, for automation
                with nobody to ask: recorded as any request is, it closes
                without the question, unsaved changes discarded.
        """
        advance_input()
        # Recorded before anything is decided, the second request of a close
        # too, so the record names what asked to close and what was held.
        if self._fitted:
            session = self.session
            locked_by = session.controls_lock.named
            logger.info(
                f'[LVP Qt    ] close requested; locked_by={locked_by} '
                f'live_work={[item.kind for item in session.live_work.work]}'
            )
            gui_logger.window_event('close-requested', f'locked_by={locked_by}')
        else:
            gui_logger.window_event('close-requested', 'bringing up')
        if self._closing_begun:
            logger.info('[LVP Qt    ] close already in progress; ignoring the request')
            return
        if self._exit_question is not None:
            # A second question would need two Cancels.
            logger.info('[LVP Qt    ] the exit question is already up; ignoring the request')
            return
        if not self._fitted:
            logger.info(
                f'[LVP Qt    ] close during bring-up; step={self.window.bring_up_view.step!r}'
            )
            self._prepare_the_close()
            self._show_close_dialog(self._closing_once_up())
            return
        # A value typed and not yet committed is an edit, so it is committed
        # before the close asks anything; one the API refuses stops the close,
        # its refusal shown, so nothing closes on a value the person did not get.
        for panel in self.window.panels:
            panel.commit_typed_edits()
        if gui_request.refused_in_this_input():
            logger.info('[LVP Qt    ] close stopped: a typed edit was refused')
            return
        # Each panel asked once: the protocol's answer writes it out.
        unsaved = [
            (panel, text) for panel in self.window.panels if (text := panel.unsaved_changes_text())
        ]
        if unsaved:
            logger.info(
                f'[LVP Qt    ] close requested with unsaved changes: '
                f'{" ".join(text for _panel, text in unsaved)}'
            )
        session = self.session
        if confirmed:
            self._close(session)
            return
        doing = session.live_work
        told = []
        if doing.work:
            told.append(doing.exit_warning)
        if unsaved:
            # Save and Don't Save both exit, so the work's words above hold
            # whichever is chosen; only the protocol's fate is asked.
            changes = ' '.join(text for _panel, text in unsaved)
            told.append(f'{changes} Save them before exiting?')
            saving = [panel for panel, _text in unsaved]
            question = questions.ask_to_save(
                self.window,
                'Confirm Exit',
                '\n\n'.join(told),
                on_save=lambda: self._save_each_then_close(saving, session),
                on_discard=lambda: self._close(session),
                can_save=not session.controls_lock.controls_locked,
                stays_on_top=True,
            )
        else:
            told.append('Are you sure you want to exit?')
            question = questions.ask(
                self.window,
                'Confirm Exit',
                '\n\n'.join(told),
                'Confirm Exit',
                'Cancel',
                on_confirm=lambda: self._close(session),
                stays_on_top=True,
            )
        self._exit_question = question
        question.finished.connect(self._exit_answered)

    def _exit_answered(self, _result: int) -> None:
        self._exit_question = None

    def _save_each_then_close(self, panels: list[Panel], session: ScopeSession) -> None:
        """Save each panel's unsaved changes in turn, then close; a save cancelled or refused stops the close."""
        if not panels:
            self._close(session)
            return
        first, rest = panels[0], panels[1:]
        first.save_then(lambda: self._save_each_then_close(rest, session))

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
            # A client's take_control landing after the take-back below would
            # hold the scope again and refuse the close's Discard, so the
            # server refuses every call first.
            self.rest.refuse_calls()
            gui_request.run_unasked(self.session.take_back_control, 'CLOSE_TAKE_BACK_CONTROL')
        # Not only once fitted: a window built part-way listens already.
        self.window.release()

    def _show_close_dialog(self, words: str) -> None:
        # Kivy's Closing popup holds the window: nothing behind it is pressed
        # while the close drains, and only the close's end takes it away.
        dialog = ClosingBox(words, self.window, self._discard_pressed)
        dialog.show()
        self._close_dialog = dialog

    def _discard_pressed(self) -> None:
        # The Closing box's answer, recorded as Kivy's popup records its action.
        gui_logger.popup_response('Closing', 'ACTION:Discard Remaining Video Frames')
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
            lambda: self.rest.end_session(session), label='CLOSE'
        )
        timer = QTimer(self.window)
        timer.setInterval(int(CLOSE_WATCH_S * 1000))

        def watch() -> None:
            if not self._close_request.done():
                doing = session.live_work
                words = (
                    'Finishing before LumaViewPro closes:\n'
                    + '\n'.join(item.text for item in doing.listed)
                    if doing.work
                    else 'Closing LumaViewPro...'
                )
                if self._close_dialog is not None:
                    self._close_dialog.say(words)
                    self._close_dialog.offer_discard(any(item.discardable for item in doing.work))
                # The words are the progress; the work still waited on is the stage.
                gui_logger.display(
                    'CLOSE_PROGRESS',
                    words,
                    stage=', '.join(item.name for item in doing.listed) or 'Closing LumaViewPro...',
                )
                return
            timer.stop()
            if self._close_dialog is not None:
                # Hidden, not closed: the box ignores every close event.
                self._close_dialog.hide()
            self.window.allow_close()
            self.window.close()
            self.closed.set_result(None)
            # exit, not quit: a quit asks every window to close first, and the
            # close is done whatever is still up.
            QApplication.instance().exit(0)

        timer.timeout.connect(watch)
        timer.start()

    @staticmethod
    def _shut_the_session_down(session: ScopeSession) -> None:
        """The session's close, as the GUI; a held control session was taken back before it.

        Called by ``rest.end_session``: inside the REST server's close while
        it serves, so its clients are answered, else directly.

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
        scope still up. A bring-up still running is stopped, and waited
        for: a platform quit has a deadline, and bring-up ends at its next
        step, the shipped defaults' bring-up included, tearing down what it
        had made; past its last step it settles with the session. One that
        failed or was stopped made nothing to close. A session it made is
        closed as the window's close closes it, the window's part first, and
        a raise from the close is reported, not raised, so the window and
        the lock are still let go after it. A session the window's close
        closed leaves nothing to do; one whose close raised part-way is
        closed again, as Kivy's ``on_stop`` does.

        The loop has ended, so the wait runs with the dispatcher's ended
        form in place: what is posted to this thread from here on runs
        nowhere, so the hand-over never fits, and with no UI thread named
        the wait on this thread is not refused.
        """
        bring_up = self.bring_up
        if not bring_up.done():
            self._prepare_the_close()
            self._end_deliveries()
            bring_up.stop()
        if bring_up.exception() is not None:
            # Reported by the factory, or stopped above: what it had made is
            # torn down, so there is no session to close.
            logger.info(
                f'[LVP Qt    ] bring-up ended with {bring_up.exception()!r}; nothing to close'
            )
            return
        session = bring_up.result()
        if session.live_work.lifecycle == live_work.SessionLifecycle.CLOSED:
            return
        # Reached without the window's close (a platform quit, Quit and
        # repair), or after a close that raised part-way: the close runs here.
        logger.info('[LVP Qt    ] the loop ended with the session open; closing it')
        if not self._closing_begun:
            self._prepare_the_close()
        gui_request.run_unasked(lambda: self.rest.end_session(session), 'CLOSE')

    @staticmethod
    def _end_deliveries() -> None:
        """Put the dispatcher's ended form in place: what is posted to the UI thread from here on runs nowhere."""
        ScopeSession.set_ui_dispatcher(UiDispatcher(schedule=lambda func, delay: None, thread=None))

    def dispose(self) -> None:
        """Delete the window while the application still exists; after the event loop has returned.

        Nothing of the host runs after it, so a box the launch shows next, in
        a loop of its own, meets no delivery, tick or hold report meant for
        the window, and a raise while it is up is recorded and leaves it up.

        The live view frees its GL resources first, while its context can
        still be made current; left to the interpreter's own teardown, the
        window outlives the application and nothing frees them.
        """
        import shiboken6

        if self.window.live_view is not None:
            self.window.live_view.release_gl()
        self.window.scheduler.shutdown()
        self.hold_watch.stop()
        self._end_deliveries()
        self.loop_handler.uninstall()
        shiboken6.delete(self.window)

    def run_when_started(self, use: Callable[[ScopeSession], None]) -> None:
        """Hand ``use`` the session on the UI thread once the start has finished; for automation."""
        self.started.add_done_callback(
            lambda done: ScopeSession.post_to_ui(lambda: use(self.session))
        )
