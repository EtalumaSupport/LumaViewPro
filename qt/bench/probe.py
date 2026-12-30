# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""What the benchmark measures inside the process it measures, the same way for every host.

Started by ``qt.bench.run_target`` before the host's own script runs, so it
holds no reference to any toolkit at import. It learns the session and the
display through the calls every host makes: the bring-up, a script's
``ScopeSession.create`` or a window's ``ScopeSession.start_window_bring_up``
(the session is learned when its operation settles), then
``ScopeSession.attach_metrics_display`` (a window's, before its startup
motion) and ``ScopeSession.start_startup_motion``, wrapped as the API module
is imported (``after_import``); nothing in ``src/`` is edited. A run whose
host never brought a session up through either is written incomplete.

The window: measuring starts ``SETTLE_S`` after the startup motion's
operation settles (the end of the start, its metrics running, so the shown
channel is lit by then) and lasts ``seconds``. Then the figures are written as JSON and the
probe goes quiet; the host closes itself afterwards.

The figures:

- GIL wake-up lateness: a thread sleeps ``GIL_SLEEP_S`` in a loop and
  records how much later than that it runs again. A thread woken by the OS
  still needs the interpreter lock before its next bytecode, so the
  lateness is the OS's timer slack plus the time some other thread held the
  lock (a C call that never releases it, or up to ``sys.getswitchinterval``
  of pure Python). The ``bare`` target, a process with nothing else in it,
  gives the slack alone.
- Camera delivery: the probe's own frame listener counts every frame and
  keeps its ``arrived_ns`` by ``seq``.
- Displayed frames and frame-to-screen latency: each time the window's
  buffer swap puts a live frame on the screen that was not there at the
  previous swap, the swap is counted and its latency is the session's steady
  clock at the swap's return minus that frame's ``arrived_ns``. The display
  adapters (``_attach_qt``, ``_attach_kivy``) know which frame each window
  drew.
- Input latency: a thread posts a callback through ``ui_queue.schedule_ui``
  every ``INPUT_POST_INTERVAL_S``, the path every API event takes to the UI
  thread, and records the time from the post to the callback's start.
- The process: CPU (percent of one core), RSS and threads, and the whole
  machine's CPU busy (psutil's system-wide percent, 100 every core busy, as
  Task Manager counts it; the bench's judge of a busy run), every second
  from the probe's start; the host's own display and camera rates beside
  the probe's. Not the load average: Windows has none, and psutil's
  emulation reads 0 in a fresh process and climbs from there.
- Startup: seconds from the process's creation to the session created, the
  first frame heard, the first frame drawn and the start finished.
"""

from __future__ import annotations

import atexit
import collections
import functools
import importlib.abc
import itertools
import json
import os
import pathlib
import sys
import threading
import time
from collections.abc import Callable

import psutil

GIL_SLEEP_S = 0.002
INPUT_POST_INTERVAL_S = 0.05
SAMPLE_INTERVAL_S = 1.0
SETTLE_S = 5.0
# How often the startup watch looks for the first frame drawn; it stops once
# it has seen it, before the window opens.
STARTUP_POLL_S = 0.002
# The frames whose arrival is kept for the latency lookup: well past any
# frame a window can still be drawing.
_ARRIVALS_KEPT = 512


class _AfterImport(importlib.abc.MetaPathFinder):
    """Calls ``hooks[name](module)`` once the module ``name`` has executed."""

    def __init__(self, hooks: dict[str, Callable]) -> None:
        self._hooks = dict(hooks)

    def find_spec(self, name, path, target=None):
        hook = self._hooks.pop(name, None)
        if hook is None:
            return None
        for finder in sys.meta_path:
            if finder is self or not hasattr(finder, 'find_spec'):
                continue
            spec = finder.find_spec(name, path, target)
            if spec is not None:
                break
        else:
            return None
        execute = spec.loader.exec_module

        def exec_module(module):
            execute(module)
            hook(module)

        spec.loader.exec_module = exec_module
        return spec


def _percentiles(values: list[float]) -> dict | None:
    if not values:
        return None
    ordered = sorted(values)
    count = len(ordered)

    def at(q: float) -> float:
        return round(ordered[min(count - 1, int(q * count))], 3)

    return {
        'n': count,
        'p50': at(0.50),
        'p95': at(0.95),
        'p99': at(0.99),
        'max': round(ordered[-1], 3),
        'mean': round(sum(ordered) / count, 3),
    }


class Probe:
    """The measurements of one run; ``start`` before the host runs."""

    def __init__(
        self,
        target: str,
        seconds: float,
        out: pathlib.Path,
        *,
        maximize: bool = False,
        frames_off: bool = False,
    ) -> None:
        self.target = target
        self.maximize = maximize
        self.frames_off = frames_off
        self.seconds = seconds
        self.out = out
        self._process = psutil.Process()
        self._created_wall = self._process.create_time()
        self._recording = False
        self._finished = threading.Event()
        self._session = None
        self._display = None
        self._live_views: list = []
        self._marks: dict[str, float] = {}
        self._notes: dict[str, object] = {
            'target': target,
            'pid': os.getpid(),
            'argv': list(sys.argv),
        }

        self._gil_late_ms: list[float] = []
        self._input_ms: list[float] = []
        self._latency_ms: list[float] = []
        self._swap_ns: list[int] = []
        self._arrival_ns: list[int] = []
        self._arrivals: collections.OrderedDict[int, int] = collections.OrderedDict()
        self._arrivals_lock = threading.Lock()
        self._samples: list[dict] = []
        self._listening = False

    # ---- the hooks into the API, installed before anything imports it ----

    def install(self) -> None:
        sys.meta_path.insert(
            0,
            _AfterImport(
                {
                    '_lumascope.modules.scope_session': self._wrap_session,
                    'qt.live_view': self._wrap_live_view,
                }
            ),
        )

    def _wrap_session(self, module) -> None:
        cls = module.ScopeSession
        create = cls.create
        start_window_bring_up = cls.start_window_bring_up
        attach_metrics_display = cls.attach_metrics_display
        start_startup_motion = cls.start_startup_motion
        probe = self

        @functools.wraps(create)
        def created(*args, **kwargs):
            session = create(*args, **kwargs)
            probe._brought_up(session)
            return session

        @functools.wraps(start_window_bring_up)
        def window_bring_up_started(*args, **kwargs):
            bringing_up = start_window_bring_up(*args, **kwargs)

            def settled(operation):
                # A bring-up stopped or failed brought no session up; the
                # host reports it, and the run is written without one.
                if not operation.cancelled() and operation.exception() is None:
                    probe._brought_up(operation.result())

            bringing_up.add_done_callback(settled)
            return bringing_up

        @functools.wraps(attach_metrics_display)
        def display_attached(session, display):
            attach_metrics_display(session, display)
            probe._display = display

        @functools.wraps(start_startup_motion)
        def startup_motion_started(session, *args, **kwargs):
            started = start_startup_motion(session, *args, **kwargs)
            started.add_done_callback(lambda motion: probe._startup_settled(session, motion))
            return started

        cls.create = staticmethod(created)
        cls.start_window_bring_up = staticmethod(window_bring_up_started)
        cls.attach_metrics_display = display_attached
        cls.start_startup_motion = startup_motion_started

    def _wrap_live_view(self, module) -> None:
        cls = module.LiveView
        built = cls.__init__
        probe = self

        @functools.wraps(built)
        def init(view, *args, **kwargs):
            built(view, *args, **kwargs)
            probe._live_views.append(view)

        cls.__init__ = init

    # ---- the run ----

    def start(self) -> None:
        self.install()
        # A host that ends before the window closes leaves what was measured,
        # marked incomplete.
        atexit.register(self._write_at_exit)
        for name, body in (
            ('bench gil probe', self._gil_loop),
            ('bench startup watch', self._startup_watch),
            ('bench input probe', self._input_loop),
            ('bench sampler', self._sample_loop),
        ):
            threading.Thread(target=body, name=name, daemon=True).start()
        if self.target == 'bare':
            self._open_window_after(SETTLE_S)

    def _brought_up(self, session) -> None:
        """The host's session came up: the probe's frame listener and samples read it from here on."""
        self._session = session
        self._mark('session_created')

    def _mark(self, name: str) -> None:
        self._marks.setdefault(name, round(time.time() - self._created_wall, 3))

    def _startup_settled(self, session, motion) -> None:
        """The startup motion's operation settled, on the thread that settled it.

        A start that did not finish opens no window: the host reports it
        and the run writes what it has, marked incomplete. A window's
        attach runs on its UI thread, where the old cue ran.
        """
        if motion.exception() is not None:
            return
        if self.target in ('qt', 'kivy'):
            sys.modules['_lumascope.modules.ui_queue'].schedule_ui(
                lambda dt: self._started(session)
            )
        else:
            self._started(session)

    def _started(self, session) -> None:
        """The start is over, its metrics running: attach to the display and open the window."""
        self._mark('start_finished')
        display = self._display
        if self.target == 'qt':
            self._attach_qt(session, display)
        elif self.target == 'kivy':
            self._attach_kivy(session, display)
        self._open_window_after(SETTLE_S)

    def _open_window_after(self, delay: float) -> None:
        def run():
            time.sleep(delay)
            if self.target in ('qt', 'kivy'):
                sys.modules['_lumascope.modules.ui_queue'].schedule_ui(
                    lambda dt: self._note_sizes()
                )
            self._recording = True
            self._mark('window_open')
            # The sign a sampler started beside the run waits for, holding the
            # PID to sample; renamed into place, so it is never read half written.
            opening = self.out.with_suffix('.opening')
            opening.write_text(str(os.getpid()), encoding='utf-8')
            opening.replace(self.out.with_suffix('.open'))
            time.sleep(self.seconds)
            self._recording = False
            self._mark('window_closed')
            if self.target == 'qt':
                # The live view's own figures over its last paints, read
                # under its lock: a check on the probe's frame-to-screen.
                own = self._display.stats()
                self._notes['qt_own_paint_ms'] = own.paint_ms
                self._notes['qt_own_arrival_to_swap_ms'] = own.arrival_to_swap_ms
                self._notes['qt_own_heard_to_paint_ms'] = own.heard_to_paint_ms
            self.write()

        threading.Thread(target=run, name='bench window', daemon=True).start()

    def wait(self, timeout: float | None = None) -> bool:
        return self._finished.wait(timeout)

    # ---- the frames ----

    def _on_frame(self, frame) -> None:
        with self._arrivals_lock:
            self._arrivals[frame.seq] = frame.arrived_ns
            while len(self._arrivals) > _ARRIVALS_KEPT:
                self._arrivals.popitem(last=False)
        self._mark('first_frame_heard')
        if self._recording:
            self._arrival_ns.append(frame.arrived_ns)

    def _shown(self, arrived_ns: int | None, swapped_ns: int) -> None:
        """A swap put a new live frame on the screen."""
        if not self._recording:
            return
        self._swap_ns.append(swapped_ns)
        if arrived_ns is not None:
            self._latency_ms.append((swapped_ns - arrived_ns) / 1e6)

    def _attach_qt(self, session, display) -> None:
        """Count the Qt live view's swaps; the frame on screen is its ``shown_frame_seq``."""
        last = [None]

        def swapped():
            seq = display.shown_frame_seq
            if seq is None or seq == last[0]:
                return
            last[0] = seq
            now = session.host_steady_ns()
            with self._arrivals_lock:
                arrived = self._arrivals.get(seq)
            self._shown(arrived, now)

        display.frameSwapped.connect(swapped)
        self._notes['display'] = 'qt LiveView (QOpenGLWidget), swap = frameSwapped'
        if self.frames_off:
            # A diagnosis, not a GUI condition: the window stays up and the
            # camera keeps delivering, but the live view is frozen, as the
            # person's Freeze, so it keeps each frame it hears and uploads
            # and paints none.
            display.set_frozen(True)
            self._notes['live_view_frames'] = 'off'
        if self.maximize:
            # The Kivy window opens full screen; a maximized Qt window draws
            # a comparable area.
            display.window().showMaximized()

    def _attach_kivy(self, session, display) -> None:
        """Count the Kivy window's flips that show a new live texture.

        The live texture is set on the UI thread by ``create_and_set_texture``;
        the frame it shows is the display thread's last pickup, recorded just
        before the post (``ScopeDisplay._note_pickup``). The window's ``flip``
        is the SDL buffer swap; the wrapper measures at its return. Read
        through ``sys.modules``: the Kivy process has loaded these, and this
        module imports no toolkit.
        """
        window = sys.modules['kivy.core.window'].Window
        pending = [None]
        set_texture = display.create_and_set_texture

        def create_and_set_texture(image_bytes, shape, generation=0, *, held):
            shown = display.frames_shown
            set_texture(image_bytes, shape, generation, held=held)
            if held is None and display.frames_shown != shown and display._last_pickup is not None:
                pending[0] = display._last_pickup[0]

        flip = window.flip

        def flipped():
            flip()
            arrived, pending[0] = pending[0], None
            if arrived is not None:
                self._shown(arrived, session.host_steady_ns())

        display.create_and_set_texture = create_and_set_texture
        window.flip = flipped
        self._notes['display'] = 'kivy ScopeDisplay, swap = Window.flip (SDL_GL_SwapWindow)'
        self._notes['kivy_maxfps'] = sys.modules['kivy.clock'].Clock._max_fps

    def _note_sizes(self) -> None:
        """The window's and the live image's size in device pixels; on the UI thread."""
        display = self._display
        if self.target == 'qt':
            window = display.window()
            ratio = display.devicePixelRatioF()
            self._notes['window_px'] = [
                round(window.width() * ratio),
                round(window.height() * ratio),
            ]
            self._notes['live_image_px'] = [
                round(display.width() * ratio),
                round(display.height() * ratio),
            ]
        else:
            window = sys.modules['kivy.core.window'].Window
            self._notes['window_px'] = [int(v) for v in window.size]
            self._notes['live_image_px'] = [int(v) for v in display.size]

    # ---- the threads ----

    def _gil_loop(self) -> None:
        clock = time.perf_counter
        sleep = time.sleep
        late = self._gil_late_ms
        while not self._finished.is_set():
            begun = clock()
            sleep(GIL_SLEEP_S)
            overshoot = (clock() - begun - GIL_SLEEP_S) * 1000.0
            if self._recording:
                late.append(overshoot)

    def _startup_watch(self) -> None:
        """Mark the first frame drawn, and add the probe's frame listener once the camera is up."""
        # Here, not at the top: the probe is loaded before LumaViewPro is.
        from _lumascope.modules.scope_parts import Board

        while not self._finished.is_set():
            session = self._session
            if (
                session is not None
                and not self._listening
                and Board.CAMERA not in session.scope.unconnected_parts
            ):
                session.scope.imaging.add_frame_listener(self._on_frame, name='bench probe')
                self._listening = True
            if self._first_frame_drawn():
                self._mark('first_frame_drawn')
            if self._listening and (
                'first_frame_drawn' in self._marks or self.target in ('headless', 'bare')
            ):
                return
            time.sleep(STARTUP_POLL_S)

    def _first_frame_drawn(self) -> bool:
        if self.target == 'qt':
            return any(view.stats().frames_drawn > 0 for view in self._live_views)
        if self.target == 'kivy':
            context = sys.modules.get('_lumascope.modules.app_context')
            ctx = getattr(context, 'ctx', None)
            display = getattr(ctx, 'scope_display', None)
            return getattr(display, 'frames_shown', 0) > 0
        return False

    def _input_loop(self) -> None:
        clock = time.perf_counter
        while not self._finished.is_set():
            time.sleep(INPUT_POST_INTERVAL_S)
            if not self._recording or self.target in ('headless', 'bare'):
                continue
            ui_queue = sys.modules['_lumascope.modules.ui_queue']
            posted = clock()
            ui_queue.schedule_ui(
                lambda dt, posted=posted: self._input_ms.append((clock() - posted) * 1000.0)
            )

    def _sample_loop(self) -> None:
        self._process.cpu_percent(None)
        psutil.cpu_percent(None)
        while not self._finished.is_set():
            time.sleep(SAMPLE_INTERVAL_S)
            cpu = self._process.cpu_percent(None)
            system_cpu = psutil.cpu_percent(None)
            if not self._recording:
                continue
            sample = {
                't': round(time.time() - self._created_wall, 3),
                'cpu_percent': cpu,
                'rss_mb': round(self._process.memory_info().rss / 1e6, 1),
                'threads': self._process.num_threads(),
                'system_cpu_percent': system_cpu,
            }
            session = self._session
            if session is not None:
                sample['host_camera_fps'] = session.scope.imaging.delivered_rate.frame_rate_fps
            if self._display is not None:
                sample['host_display_fps'] = self._display.display_fps()
            self._samples.append(sample)

    # ---- the figures ----

    def figures(self) -> dict:
        seconds = self.seconds
        cpu = [s['cpu_percent'] for s in self._samples]
        rss = [s['rss_mb'] for s in self._samples]
        system_cpu = [s['system_cpu_percent'] for s in self._samples]
        host_display = [s['host_display_fps'] for s in self._samples if 'host_display_fps' in s]
        host_camera = [
            s['host_camera_fps'] for s in self._samples if s.get('host_camera_fps') is not None
        ]
        swaps = self._swap_ns
        intervals = [(b - a) / 1e6 for a, b in itertools.pairwise(swaps)]
        return {
            **self._notes,
            'seconds': seconds,
            'switch_interval_ms': sys.getswitchinterval() * 1000.0,
            'gil_sleep_ms': GIL_SLEEP_S * 1000.0,
            'marks_s': self._marks,
            'gil_late_ms': _percentiles(self._gil_late_ms),
            'gil_late_over_ms': {
                str(limit): sum(1 for v in self._gil_late_ms if v > limit)
                for limit in (1, 2, 5, 10, 20, 50)
            },
            'camera_fps': round(len(self._arrival_ns) / seconds, 2),
            'display_fps': round(len(swaps) / seconds, 2)
            if self.target in ('qt', 'kivy')
            else None,
            'frames_heard': len(self._arrival_ns),
            'frames_shown': len(swaps),
            'frame_to_screen_ms': _percentiles(self._latency_ms),
            'shown_interval_ms': _percentiles(intervals),
            'input_ms': _percentiles(self._input_ms),
            'cpu_percent': _percentiles(cpu),
            'rss_mb': _percentiles(rss),
            'system_cpu_percent': _percentiles(system_cpu),
            'host_display_fps': _percentiles(host_display),
            'host_camera_fps': _percentiles(host_camera),
        }

    def _write_at_exit(self) -> None:
        if not self._finished.is_set():
            self._notes['incomplete'] = 'the process ended before the window closed'
            self._recording = False
            self.write()

    def write(self) -> None:
        if self._session is None and self.target != 'bare':
            # Nothing was heard and no rate read: its zeros measured nothing.
            self._notes['incomplete'] = 'no session'
        figures = self.figures()
        self.out.parent.mkdir(parents=True, exist_ok=True)
        self.out.write_text(json.dumps(figures, indent=2), encoding='utf-8')
        raw = {
            'gil_late_ms': [round(v, 4) for v in self._gil_late_ms],
            'input_ms': [round(v, 4) for v in self._input_ms],
            'frame_to_screen_ms': [round(v, 4) for v in self._latency_ms],
            'samples': self._samples,
        }
        self.out.with_suffix('.raw.json').write_text(json.dumps(raw), encoding='utf-8')
        self._finished.set()
