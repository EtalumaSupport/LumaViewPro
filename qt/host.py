# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The Qt host's duties: bring the scope up, start the window over it, and close it.

Every host brings its scope up through ``ScopeSession.create`` and runs the
startup motion through ``start_application_session``; this is the Qt
host's, the shape of the Kivy host's:

1. On the Qt main thread, before anything is built: the process's UI
   dispatcher (``qt.dispatch.install_ui_dispatcher``), the loop's one
   exception handler, the GPU the window's GL context names.
2. On a bring-up thread, as the GUI (``Caller.GUI``): ``ScopeSession.create``
   with the outcome listener, the installation's settings file, the progress
   callback and the drawing GPU; on the shipped template if the stored
   settings name a model or objective the installation cannot configure.
   The window shows bring-up's steps meanwhile.
3. Back on the UI thread: the window is fitted over the session (live view
   and panels), then the startup motion starts; when it ends, the two
   startup questions are asked (a settings file set aside, the objective),
   the panels are told, the metrics start, and the start has finished.
4. A close stops the live view and the panels, mutes the notifications,
   then, on a thread of its own, takes back a held control session and runs
   ``session.shutdown()`` while the window shows what it waits for; then
   the application quits.
"""

from __future__ import annotations

import concurrent.futures
import dataclasses
import logging
import threading
from collections.abc import Callable
from typing import TYPE_CHECKING

from PySide6.QtCore import QTimer
from PySide6.QtGui import QOffscreenSurface, QOpenGLContext
from PySide6.QtWidgets import QApplication, QMessageBox, QProgressDialog, QPushButton

from _lumascope.modules import gui_logger, gui_request
from _lumascope.modules.caller import Caller, calling
from _lumascope.modules.host_resources import DrawingGpu
from _lumascope.modules.ui_queue import schedule_ui, schedule_ui_latest
from qt.dispatch import LoopExceptionHandler, UiHoldWatch, advance_input, install_ui_dispatcher
from qt.main_window import MainWindow, work_item_text
from qt.notifications import OutcomePresenter

if TYPE_CHECKING:
    from _lumascope.modules.lumascope_api.simulation import SimulatedScope
    from _lumascope.modules.scope_session import ScopeSession

logger = logging.getLogger('LVP.qt.host')

_GL_VENDOR = 0x1F00
_GL_RENDERER = 0x1F01
CLOSE_WATCH_S = 0.2


@dataclasses.dataclass(frozen=True)
class HostOptions:
    """What the launch decided, handed to the host.

    Attributes:
        source_path: The installation's data root.
        settings: The prepared settings (``settings_init.load_lvp_settings``).
        title: The window's title.
        simulate: Build a simulated scope.
        simulated: The simulated scope's record and faults; None for the
            declared model with none.
        no_engineering: Leave the engineering plugin out.
        disable_homing: Skip the startup home.
    """

    source_path: str
    settings: dict
    title: str
    simulate: bool = False
    simulated: SimulatedScope | None = None
    no_engineering: bool = False
    disable_homing: bool = False


def drawing_gpu() -> DrawingGpu:
    """The GPU the window draws on, as an OpenGL context of the window's default format names it; on the UI thread."""
    surface = QOffscreenSurface()
    surface.create()
    context = QOpenGLContext()
    context.create()
    context.makeCurrent(surface)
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
        self.loop_handler = LoopExceptionHandler()
        self.loop_handler.install()
        install_ui_dispatcher()
        self.hold_watch = UiHoldWatch()
        self.bring_up: concurrent.futures.Future[ScopeSession] = concurrent.futures.Future()
        self.started: concurrent.futures.Future[None] = concurrent.futures.Future()
        self.closed: concurrent.futures.Future[None] = concurrent.futures.Future()
        self.presenter = OutcomePresenter(self.bring_up)
        self.window = MainWindow(options.title, self.request_close)
        self.presenter.set_parent(self.window)
        self._gpu = drawing_gpu()
        logger.info(f'[LVP Qt    ] drawing on {self._gpu.vendor} | {self._gpu.renderer}')
        self._closing_begun = False
        self._fitted = False
        self._close_thread: threading.Thread | None = None
        self._close_dialog: QProgressDialog | None = None
        self._discard: QPushButton | None = None

    @property
    def session(self) -> ScopeSession:
        """The session, once bring-up has brought it up."""
        return self.bring_up.result(timeout=0)

    def start(self) -> None:
        """Show the window and start bring-up on its own thread."""
        self.window.show()
        thread = threading.Thread(target=self._bring_up_on_its_thread, name='bring-up', daemon=True)
        thread.start()
        self.bring_up.add_done_callback(lambda done: schedule_ui(lambda dt: self._hand_over(done)))

    # ---- bring-up ----

    def _bring_up_on_its_thread(self) -> None:
        """The bring-up thread's one job: the session or what raised, set on ``bring_up``; it decides nothing."""
        try:
            with calling(Caller.GUI):
                session = self._compose_the_session()
        except BaseException as raised:
            self.bring_up.set_exception(raised)
        else:
            self.bring_up.set_result(session)

    def _compose_the_session(self) -> ScopeSession:
        from _lumascope.lvp_logger import logger as lvp_logger
        from _lumascope.modules.app_config import load_mode
        from _lumascope.modules.exceptions import CatalogNameRefusedError, ObjectiveUnknownError
        from _lumascope.modules.scope_session import ScopeSession
        from _lumascope.modules.settings_init import fall_back_to_template

        options = self.options
        engineering_mode = load_mode(options.settings)

        def on_progress(percent: float, step: str | None) -> None:
            schedule_ui_latest(
                (self, 'bring_up_step'),
                lambda dt: self.window.bring_up_view.show_step(percent, step),
            )

        def compose(from_settings: dict) -> ScopeSession:
            return ScopeSession.create(
                settings=from_settings,
                source_path=options.source_path,
                simulate=options.simulate,
                warn_pre_release=False,
                engineering_mode=engineering_mode,
                no_engineering=options.no_engineering,
                simulated=options.simulated,
                outcome_listener=self.presenter.listener,
                settings_file=ScopeSession.user_settings_file(options.source_path),
                on_progress=on_progress,
                drawing_gpu=self._gpu,
            )

        # A stored model or objective the installation cannot configure the
        # scope from comes up on the shipped template, marked provisional,
        # the recovery the Kivy host runs; any other raise is a start that
        # failed.
        try:
            return compose(options.settings)
        except (CatalogNameRefusedError, ObjectiveUnknownError) as unusable:
            return compose(fall_back_to_template(lvp_logger, options.source_path, str(unusable)))

    def _hand_over(self, done: concurrent.futures.Future[ScopeSession]) -> None:
        """On the UI thread, once: the session goes to a close begun during bring-up, else to the window.

        A raise from bring-up is raised here and ends the application
        through the loop's handler, since the start has not finished.
        """
        session = done.result()
        if self._closing_begun:
            self._run_the_close(session)
            return
        self._fit(session)

    def _fit(self, session: ScopeSession) -> None:
        from _lumascope.modules.manual_recording import sweep_recording_scratch

        self._fitted = True
        self.hold_watch.set_session(session)
        # A crash in a pre-engine release can strand a recording scratch in
        # the live folder; swept before anything records.
        sweep_recording_scratch(session.setting('live_folder'))
        self.window.fit(session)
        started = session.start_application_session(disable_homing=self.options.disable_homing)
        started.add_done_callback(
            lambda motion: schedule_ui(lambda dt: self._startup_motion_settled(session, motion))
        )

    def _startup_motion_settled(
        self, session: ScopeSession, motion: concurrent.futures.Future
    ) -> None:
        if self._closing_begun or session.startup_motion_ended_by_the_close(motion):
            return
        # Raised here, on the UI thread, where the loop's handler takes it.
        motion.result()
        self._ask_about_rejected_settings(session)
        self._ask_the_objective(session)
        self.window.panels_started()
        session.enable_metrics(display=self.window.live_view)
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
        title = 'Settings file could not be used'
        box = QMessageBox(self.window)
        box.setWindowTitle(title)
        box.setText(title)
        box.setInformativeText(
            f'{set_aside.message}\n\nYour file has not been changed, and nothing will be saved '
            'until you choose. "Use defaults" keeps the old file alongside it for support.'
        )
        use_defaults = box.addButton('Use defaults', QMessageBox.ButtonRole.AcceptRole)
        box.addButton('Quit and repair', QMessageBox.ButtonRole.RejectRole)
        gui_logger.dialog(title, set_aside.message)

        def answered(button) -> None:
            confirmed = button is use_defaults
            gui_logger.popup_response(title, 'Use defaults' if confirmed else 'Quit and repair')
            if not confirmed:
                self.request_close()
                return
            gui_request.submit_reported(
                session.retire_set_aside_settings,
                lambda: self._after_retire(session),
                'USE_DEFAULTS',
                lane=session.executor_bundle.worker_pool,
            )

        box.buttonClicked.connect(answered)
        box.setModal(True)
        box.show()

    def _after_retire(self, session: ScopeSession) -> None:
        if session.bring_up_record.settings_set_aside is not None:
            self._ask_about_rejected_settings(session)
        else:
            self._ask_the_objective(session)

    def _ask_the_objective(self, session: ScopeSession) -> None:
        """Ask for the objective in the light path when the session owes the question.

        The box offers the proposed objective; another is chosen from an
        objectives panel. The session withholds the question while it cannot
        be answered (provisional settings among them), so it is asked again
        after the settings question resolves.
        """
        question = session.objective_question
        if question is None:
            return
        title = 'Which objective is in the light path?'
        where = (
            f' in turret slot {question.turret_slot}' if question.turret_slot is not None else ''
        )
        words = f'The scope does not know its objective{where}. Is it {question.proposed}?'
        box = QMessageBox(self.window)
        box.setWindowTitle(title)
        box.setText(title)
        box.setInformativeText(words)
        confirm = box.addButton(f'Use {question.proposed}', QMessageBox.ButtonRole.AcceptRole)
        box.addButton('Later', QMessageBox.ButtonRole.RejectRole)
        gui_logger.dialog(title, words)

        def answered(button) -> None:
            confirmed = button is confirm
            gui_logger.popup_response(title, f'Use {question.proposed}' if confirmed else 'Later')
            if confirmed:
                gui_request.submit_reported(
                    lambda: session.confirm_objective(question.proposed, slot=question.turret_slot),
                    None,
                    'CONFIRM_OBJECTIVE',
                    lane=session.executor_bundle.worker_pool,
                )

        box.buttonClicked.connect(answered)
        # Modal, as the Kivy host's question is: answered before the turret
        # can turn under it to a slot the question does not name.
        box.setModal(True)
        box.show()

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
            title = 'Confirm Exit'
            told = []
            if work:
                told.append(
                    'LumaViewPro is still doing:\n'
                    + '\n'.join(f'- {work_item_text(item)}' for item in work)
                    + '\n\nExiting stops a running protocol or recording, keeping what it '
                    'captured, and lets the rest finish before LumaViewPro closes.'
                )
            told.extend(f'{text} Exiting discards them.' for text in unsaved)
            words = '\n\n'.join(told) + '\n\nAre you sure you want to exit?'
            gui_logger.dialog(title, words)
            answer = QMessageBox.question(self.window, title, words)
            confirmed = answer == QMessageBox.StandardButton.Yes
            gui_logger.popup_response(title, 'Confirm Exit' if confirmed else 'Cancel')
            if not confirmed:
                return
        self._prepare_the_close()
        self._show_close_dialog('Closing LumaViewPro...')
        self._run_the_close(session)

    def _prepare_the_close(self) -> None:
        """The window's part of a close, on the UI thread, before the session's own.

        A held control session is taken back first, while the window still
        listens and before the mute, so a take-back that raises is shown,
        as Kivy's is; the close's Discard is then the window's to press. The
        window stops listening to the scope before the scope is torn down,
        and the notifications are muted so the teardown's own failures reach
        the log, not a stack of boxes.
        """
        from _lumascope.modules.notification_center import notifications

        self._closing_begun = True
        self.hold_watch.stop()
        if self._fitted:
            gui_request.run_unasked(self.session.take_back_control, 'CLOSE_TAKE_BACK_CONTROL')
            self.window.release()
        notifications.set_shutting_down(True)

    def _show_close_dialog(self, words: str) -> None:
        dialog = QProgressDialog(words, None, 0, 0, self.window)
        dialog.setWindowTitle('Closing')
        discard = QPushButton('Discard Remaining Video Frames')
        discard.setVisible(False)
        discard.clicked.connect(self._discard_pressed)
        dialog.setCancelButton(discard)
        dialog.canceled.disconnect()
        dialog.setMinimumDuration(0)
        dialog.show()
        self._close_dialog = dialog
        self._discard = discard

    def _discard_pressed(self) -> None:
        gui_logger.button('DISCARD_REMAINING_VIDEO')
        session = self.bring_up.result()
        gui_request.submit_reported(
            session.discard_pending_video,
            None,
            'DISCARD_REMAINING_VIDEO',
            lane=session.executor_bundle.worker_pool,
            stop=True,
        )

    def _run_the_close(self, session: ScopeSession) -> None:
        """Run the session's close on its own thread, keeping the close's dialog current; quit when it returns."""
        if self._close_thread is not None:
            return
        self._close_thread = threading.Thread(
            target=self._shut_the_session_down, args=(session,), name='session-close', daemon=True
        )
        self._close_thread.start()
        timer = QTimer(self.window)
        timer.setInterval(int(CLOSE_WATCH_S * 1000))

        def watch() -> None:
            if self._close_thread.is_alive():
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
                self._close_dialog.close()
            self.window.allow_close()
            self.window.close()
            self.closed.set_result(None)
            QApplication.instance().quit()

        timer.timeout.connect(watch)
        timer.start()

    @staticmethod
    def _shut_the_session_down(session: ScopeSession) -> None:
        """The session's close, as the GUI; a held control session was taken back before it.

        A raise ends this thread through the crash hook's thread handler,
        which logs it; the watch sees the thread end and the window quits.
        """
        logger.info('[LVP Qt    ] session.shutdown()')
        with calling(Caller.GUI):
            session.shutdown()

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
