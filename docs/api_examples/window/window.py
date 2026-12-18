#!/usr/bin/env python3
# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
r"""A window on the scope, on the simulator: the shape every GUI on LumaViewPro takes.

A small tkinter program that brings a simulated scope up without freezing
its window, shows live view, jogs the stage and the focus, saves a still,
runs a scan of two wells with a Stop, lists every notice and refusal the
scope sends, and closes cleanly, saying what it is still finishing. It uses
only names ``lumascope`` publishes. Every part is written the way any
toolkit needs it written (Qt, wx, a web page): the comments say which
thread each part runs on and why.

The rules it keeps (``docs/guide/window.md`` states them for any toolkit):

- Nothing that waits on the scope runs on the window's thread. Bring-up
  is ``ScopeSession.start_window_bring_up``, which runs on a thread of its own; a
  person's request goes through ``session.start_request``, which runs it
  on the session's one ordered worker; the close is a request too.
- Everything LumaViewPro calls back with (an outcome, a frame, a position,
  an operation ending) arrives on a thread of LumaViewPro's. The window
  hands it to its own thread before it touches a widget, through
  LumaViewPro's own queue: ``ScopeSession.post_to_ui`` for an event,
  ``ScopeSession.post_state_to_ui`` for a state (a position, a live
  frame), of which only the newest is shown.
- The window shows what the outcome listener hands it, and nothing it
  caught itself: every refusal and failure is reported once, by
  LumaViewPro, and the listener hears it.

Run it in a LumaViewPro source folder (how, step by step: README.md in the
folder above):

    venv/bin/python docs/api_examples/window/window.py

and on Windows:

    venv\Scripts\python docs\api_examples\window\window.py

It needs Tk: a python.org Python has it (on Windows unless its installer's
"tcl/tk and IDLE" was unticked); Homebrew's needs
``brew install python-tk@3.13``, and Linux's ``sudo apt install python3-tk``.
Live view draws the newest frame at most once each time the window's thread
takes what LumaViewPro handed it (every 50 ms), at most 640 pixels wide.
"""

import queue
import threading
import tkinter as tk
from tkinter import ttk

from lumascope import ScopeSession, UiDispatcher

# How often the window's thread takes what LumaViewPro handed it, in ms. A
# state waiting is drawn once a take, so this is also live view's ceiling,
# 20 draws a second: a frame drawn more often costs the window's thread more
# than a person sees.
HANDOFF_MS = 50
# How wide live view is drawn.
LIVE_WIDTH = 640
SCAN_WELLS = ('B2', 'B3')


class TkDispatcher:
    """How LumaViewPro reaches Tk's thread: what it hands over is stored, and a Tk timer runs it.

    Tk has no call another thread may make to run something on its thread,
    so ``schedule`` stores what LumaViewPro gives it, and a timer on the
    window's thread runs what it finds. This is all a toolkit with no
    thread-safe post writes: LumaViewPro keeps the order and the newest
    state, and asks for one delivery at a time, so the window's own posts
    go through ``ScopeSession.post_to_ui`` and ``post_state_to_ui``, never
    here. A toolkit with a post of its own (Qt's queued signal, wx's
    ``CallAfter``) uses it in place of this store.
    """

    def __init__(self, root: tk.Tk) -> None:
        self._root = root
        self._waiting: queue.SimpleQueue = queue.SimpleQueue()
        # Made on the window's thread, so it names the thread it delivers on.
        self.dispatcher = UiDispatcher(schedule=self._store, thread=threading.current_thread())

    def _store(self, func, _delay) -> None:
        # LumaViewPro's delivery, from any thread: run func(0) on Tk's.
        self._waiting.put(func)

    def start(self) -> None:
        self._root.after(HANDOFF_MS, self._take)

    def _take(self) -> None:
        # The next take is asked first, so a raise below (reported by Tk's
        # hook, ``report_callback_exception``) never stops the deliveries.
        self._root.after(HANDOFF_MS, self._take)
        while True:
            try:
                func = self._waiting.get_nowait()
            except queue.Empty:
                return
            func(0)


class Window:
    """The program: its controls, and what each part does on which thread."""

    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.tk_dispatcher = TkDispatcher(root)
        # Set once, for the process, before any session: from here on what
        # LumaViewPro hands a window, and what it posts itself, arrives
        # through it. A start before it is refused.
        ScopeSession.set_ui_dispatcher(self.tk_dispatcher.dispatcher)
        root.report_callback_exception = self._uncaught
        root.protocol('WM_DELETE_WINDOW', self.close)

        self.session: ScopeSession | None = None
        self.started = False
        self.closing = False
        self.bring_up = None
        # Whether bring-up's answer has reached this thread: until it has,
        # only _bring_up_ended knows whether there is a session to close.
        self.bring_up_answered = False
        # Scan's request, which its Stop stops, and the run it started.
        self.scan_request = None
        self.scan = None
        self.objective_dialog = None
        self._photo = None

        self._build(root)
        self.tk_dispatcher.start()

    # ---- the widgets ----

    def _build(self, root: tk.Tk) -> None:
        root.title('Scope (simulated)')
        self.status = ttk.Label(root, text='Starting the scope...')
        self.status.pack(fill='x', padx=6, pady=4)
        self.live = ttk.Label(root)
        self.live.pack(padx=6)
        controls = ttk.Frame(root)
        controls.pack(fill='x', padx=6, pady=4)
        self.buttons = {}
        for name, text, press in (
            ('left', 'X -', lambda: self.jog('X', -1)),
            ('right', 'X +', lambda: self.jog('X', 1)),
            ('down', 'Y -', lambda: self.jog('Y', -1)),
            ('up', 'Y +', lambda: self.jog('Y', 1)),
            ('focus_down', 'Z -', lambda: self.jog('Z', -1)),
            ('focus_up', 'Z +', lambda: self.jog('Z', 1)),
            ('still', 'Save still', self.save_still),
            ('scan', 'Scan', self.start_scan),
            ('stop', 'Stop', self.stop_scan),
        ):
            button = ttk.Button(controls, text=text, command=press, state='disabled')
            button.pack(side='left')
            self.buttons[name] = button
        self.position = ttk.Label(root, text='')
        self.position.pack(fill='x', padx=6)
        self.notices = tk.Listbox(root, height=6)
        self.notices.pack(fill='both', expand=True, padx=6, pady=4)

    # ---- bring-up: its start form, which returns at once ----

    def start(self) -> None:
        """Start bringing the scope up, which would hold the window's thread for seconds.

        ``start_window_bring_up`` runs bring-up on a thread of its own, never this
        one and never the session's worker, so a close asked during
        bring-up waits behind nothing. The settings are left to it: it reads
        the installation's own there, and a file that cannot be used, or a
        folder that is no installation, reaches the listener as everything
        else that stops bring-up does.
        """
        self.bring_up = ScopeSession.start_window_bring_up(
            installation_path='.',
            simulate=True,
            # Heard from before the scope is built, so bring-up's own
            # notices reach the window; what stops bring-up is reported to
            # it before the operation settles.
            outcome_listener=self._heard,
            on_progress=self._progress,
            # Nothing is saved on a simulated scope, whose settings are not
            # the real scope's; on a real one they are saved to the
            # installation's own file.
        )
        self.bring_up.add_done_callback(lambda _done: ScopeSession.post_to_ui(self._bring_up_ended))

    def _progress(self, share: float, words: str | None) -> None:
        """On the bring-up thread: says what bring-up is doing, a state, so the newest step is shown."""
        text = f'Starting: {words or ""} ({share:.0f}%)'
        ScopeSession.post_state_to_ui((self, 'progress'), lambda: self.status.configure(text=text))

    def _bring_up_ended(self) -> None:
        self.bring_up_answered = True
        # Already reported to the outcome listener (a stop is logged, not
        # shown): the window shows nothing of what stopped it, it only
        # learns that there is no session.
        if self.bring_up.exception() is not None:
            if self.closing:
                self.root.destroy()
            else:
                self.status.configure(text='The scope did not start; see the notices.')
            return
        self.session = self.bring_up.result()
        if self.closing:
            self._close_session()
            return
        self.status.configure(text='Homing...')
        # The controls are live once there is a session to send them to: a
        # press the scope cannot take yet is refused, and the refusal shown.
        for button in self.buttons.values():
            button.configure(state='normal')
        # Heard before the startup motion, which tells its answer once at
        # its end: from then on each change of the answer is told, whatever
        # caused it (the turret moved to a slot with no objective, an answer
        # given elsewhere), so the window never works out when to ask.
        self.session.add_objective_question_listener(self._objective_told)
        # The startup motion first: a move before it is refused, since the
        # position is unknown, and while it runs it holds the scope, so a
        # move or a capture is refused. Its starting form, since the waiting
        # one is refused on the window's thread.
        motion = self.session.start_startup_motion()
        motion.add_done_callback(lambda _done: ScopeSession.post_to_ui(self._startup_ended))

    def _startup_ended(self) -> None:
        if self.closing:
            return
        session = self.session
        self.started = True
        # The motion ends whether or not its home did: an axis it could not
        # home has no position, and a move of it is refused until it is homed.
        unknown = session.scope.motion.axes_without_position
        if unknown:
            self.status.configure(
                text='No position, the home failed: ' + ', '.join(unknown) + '; see the notices.'
            )
        else:
            self.status.configure(text='Ready.')
        # A position is a state: however fast the stage reports, one draw
        # waits, and it reads the newest position.
        session.scope.motion.add_position_listener(
            lambda changed: ScopeSession.post_state_to_ui((self, 'position'), self._show_position)
        )
        self._ask_about_set_aside_settings()
        # Frames arrive on the camera's thread, which has 24 ms for every
        # listener: the frame is shrunk and made 8-bit there, and posted as
        # a state, so the window's thread draws only the newest. A request like any other,
        # since a scope whose camera did not come up refuses it, and the
        # refusal is shown as the answer to it.
        imaging = session.scope.imaging
        self.request(lambda: imaging.add_frame_listener(self._frame, name='live view'), 'LIVE_VIEW')
        self.request(lambda: session.light_shown_channel(True), 'LIGHT')

    # ---- what LumaViewPro sends, on its threads ----

    def _heard(self, notice) -> None:
        """An outcome, on the thread that reported it: a refusal, a failure, a notice."""
        if notice.shown:
            line = f'{notice.heading}: {notice.detail}'
            ScopeSession.post_to_ui(lambda: self.notices.insert('end', line))

    def _objective_told(self, changed) -> None:
        """On the session's worker: the objective question's answer now, a state, so only the newest is shown."""
        ScopeSession.post_state_to_ui(
            (self, 'objective'), lambda: self._ask_objective(changed.question)
        )

    def _frame(self, frame) -> None:
        """On the camera's thread: the frame, shrunk and 8-bit, posted as the newest to draw."""
        pixels = self.session.scope.imaging.display_pixels(frame, max_width=LIVE_WIDTH)
        ScopeSession.post_state_to_ui((self, 'live view'), lambda: self._draw(pixels))

    def _draw(self, pixels) -> None:
        height, width = pixels.shape
        pgm = b'P5 %d %d 255\n' % (width, height) + pixels.tobytes()
        self._photo = tk.PhotoImage(data=pgm)
        self.live.configure(image=self._photo)

    def _show_position(self) -> None:
        positions = self.session.scope.motion.axis_positions
        self.position.configure(
            text='  '.join(
                f'{axis} {at.position_um:.1f} um'
                for axis, at in sorted(positions.items())
                if at.position_um is not None
            )
        )

    def _uncaught(self, kind, raised, _traceback) -> None:
        """Tk's hook for a raise no callback caught: reported once; before the start has finished, the start failed."""
        if not isinstance(raised, Exception):
            self.root.destroy()
            return
        ScopeSession.report_uncaught(raised)
        if not self.started and not self.closing:
            self.close()

    # ---- a person's requests: off the window's thread, through the session's door ----

    def request(self, call, label: str, redraw=None):
        """Run ``call`` on the session's worker; what it raises is reported, and the listener shows it."""
        return self.session.start_request(call, label=label, redraw=redraw)

    def _ask_about_set_aside_settings(self) -> None:
        """The settings question, when the user's file could not be used and the defaults stand in.

        The session is provisional until the person answers: nothing is
        saved, and the objective question waits, so its listener is told the
        question once the defaults are kept.
        """
        session = self.session
        set_aside = session.bring_up_record.settings_set_aside
        if set_aside is None:
            return
        ask = tk.Toplevel(self.root)
        ask.title('Your settings could not be used')
        ttk.Label(
            ask,
            text=f'{set_aside.path} could not be used: {set_aside.message}\n'
            'The scope is running on the shipped defaults and saves nothing.\n'
            'Keep the defaults (the file is moved aside, not deleted), or quit '
            'and repair it.',
        ).pack(padx=8, pady=8)

        def keep() -> None:
            ask.destroy()
            self.request(session.retire_set_aside_settings, 'USE_DEFAULTS')

        def quit_() -> None:
            ask.destroy()
            self.close()

        ttk.Button(ask, text='Keep the defaults', command=keep).pack(side='left', padx=8, pady=4)
        ttk.Button(ask, text='Quit', command=quit_).pack(side='left', padx=8, pady=4)

    def _ask_objective(self, question) -> None:
        """The objective question told: a still and a scan are refused until it is answered.

        One box, for the newest answer: a box open is closed first, and when
        the answer is None no new one opens, since an answer sent from the
        old box would be refused or stale (a control session held elsewhere,
        an answer given elsewhere).
        """
        if self.objective_dialog is not None and self.objective_dialog.winfo_exists():
            self.objective_dialog.destroy()
        self.objective_dialog = None
        if question is None or self.closing:
            return
        session = self.session
        ask = tk.Toplevel(self.root)
        ask.title('Which objective is mounted?')
        picked = tk.StringVar(value=question.proposed)
        ttk.OptionMenu(ask, picked, question.proposed, *question.choices).pack(padx=8, pady=8)

        def answer() -> None:
            ask.destroy()
            self.request(
                lambda: session.confirm_objective(picked.get(), slot=question.turret_slot),
                'CONFIRM_OBJECTIVE',
            )

        ttk.Button(ask, text='OK', command=answer).pack(pady=4)
        self.objective_dialog = ask

    def jog(self, axis: str, steps: int) -> None:
        motion = self.session.scope.motion
        self.request(lambda: motion.start_jog(axis, steps, coarse=False), f'JOG_{axis}')

    def save_still(self) -> None:
        session = self.session
        # The window draws no overlay on its view, so it asks for no marked copy.
        sent = self.request(
            lambda: session.manual_capture.start_save_still(bullseye=False, crosshairs=False),
            'SAVE_STILL',
            redraw=lambda: self._still_started(sent),
        )

    def _still_started(self, sent) -> None:
        # The request's result is the still's own Operation, which settles
        # once the file is written; what either raised is already shown.
        if sent.exception() is not None:
            return
        sent.result().add_done_callback(
            lambda still: ScopeSession.post_to_ui(lambda: self._still_saved(still))
        )

    def _still_saved(self, still) -> None:
        if still.exception() is not None:
            return
        self.status.configure(
            text='Saved ' + ', '.join(saved.file.name for saved in still.result())
        )

    def start_scan(self) -> None:
        """A protocol with a brightfield step at each well, built and started on the worker."""
        session = self.session

        def build_and_start():
            session.set_channel_settings('BF', acquire='image', illumination_ma=5)
            protocol = session.create_empty_protocol()
            for well in SCAN_WELLS:
                session.scope.motion.move_to_well(well)
                session.add_step(protocol, channels=('BF',))
            return session.protocol_runner.start_single_scan(protocol)

        started = self.request(build_and_start, 'SCAN', redraw=lambda: self._scan_started(started))
        self.scan_request = started

    def _scan_started(self, started) -> None:
        if started.exception() is not None:
            return
        self.scan = started.result()
        self.status.configure(text='Scanning...')
        self.scan.add_done_callback(
            lambda run: ScopeSession.post_to_ui(lambda: self._scan_ended(run))
        )

    def _scan_ended(self, run) -> None:
        outcome = run.result()
        # No count for a run a close tore down before it counted.
        counted = outcome.captures
        self.status.configure(
            text=f'Scan {outcome.status}'
            + ('' if counted is None else f': {counted.captured} of {counted.asked}')
        )

    def stop_scan(self) -> None:
        # A stop only asks, and may be called on the window's thread. The
        # request's stop reaches the run it starts, even while the request
        # is still moving to the wells.
        if self.scan_request is not None:
            self.scan_request.stop()

    # ---- the close ----

    def close(self) -> None:
        """The window's close button: the scope is closed first, off the window's thread, then the window."""
        if self.closing:
            return
        self.closing = True
        for button in self.buttons.values():
            button.configure(state='disabled')
        if self.bring_up is not None and not self.bring_up_answered:
            # Bring-up's answer is still on its way here, even when it has
            # settled: _bring_up_ended closes the session it brings, or the
            # window when there is none. One still running is stopped: it
            # ends at its next step, or, past its last, settles with the
            # session.
            if not self.bring_up.done():
                self.bring_up.stop()
                self.status.configure(text='Canceling the start...')
            return
        if self.session is None:
            self.root.destroy()
            return
        self._close_session()

    def _close_session(self) -> None:
        session = self.session
        session.remove_objective_question_listener(self._objective_told)
        session.scope.imaging.remove_frame_listener(self._frame)
        # After the person's earlier requests, in order; the window goes on
        # taking deliveries meanwhile, and says what is still finishing.
        self.request(session.shutdown, 'CLOSE', redraw=self.root.destroy)
        self._show_closing()

    def _show_closing(self) -> None:
        work = self.session.live_work
        still = ', '.join(item.name for item in work.work) if work.work else 'closing'
        self.status.configure(text=f'Closing: {still}')
        self.root.after(200, self._show_closing)


def main() -> None:
    root = tk.Tk()
    window = Window(root)
    # Started inside the loop, so what bring-up reports (a folder that is no
    # installation among it) reaches the listener with the loop there to
    # show it.
    root.after(0, window.start)
    root.mainloop()


if __name__ == '__main__':
    main()
