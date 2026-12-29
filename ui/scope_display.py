# Copyright Etaluma, Inc.
"""
ScopeDisplay -- pull-based image display loop.

Image Pipeline (sensor -> screen):
  1. Camera SDK callback -> ImageHandler._store_frame()     [1 copy: SDK buffer -> numpy]
  2. grab() -> returns the stored read-only frame           [0 copies]
  3. buffered_image():
     - scale bar overlay, on its own copy                   [1 copy, bar on]
     - 12->8 bit LUT conversion (if force_to_8bit)           [1 copy: LUT indexing]
  4. Worker thread: contrast stretch / bullseye LUT          [1 copy: LUT indexing]
  5. image.tobytes() -> blit_buffer() to GPU texture          [1 copy: tobytes]

Copy budget:
  8-bit path:  SDK(1) + tobytes(1)                    = 2 copies
  12-bit path: SDK(1) + 12->8 LUT(1) + tobytes(1)     = 3 copies
  The scale bar, when on, adds 1 to either.

Threading model (Stage B1):
  - Main thread (Kivy): create_and_set_texture() / create_and_set_bullseye_texture()
    blit textures posted from the worker as states (ScopeSession.post_state_to_ui).
  - scope_display_thread (src/_lumascope/modules/scope_display_thread.py): owns the
    FPS-paced loop; calls _render_one_frame(...) per iteration.
  - Generation counter (owned by the thread; mirrored via _current_generation())
    prevents stale callbacks after stop()/start() cycles.
  - FPS pacing lives on the thread (Event.wait(timeout=...) per iteration).
"""

import dataclasses
import logging
import statistics
import threading
import time

import numpy as np

from kivy.clock import Clock
from kivy.core.window import Window
from kivy.graphics import InstructionGroup, Color, Line, Ellipse
from kivy.graphics.texture import Texture
from kivy.metrics import dp
from kivy.properties import StringProperty
from kivy.uix.image import Image
from kivy.uix.widget import Widget
from kivy.input import MotionEvent

from _lumascope.lib.build_files import build_file
from _lumascope.modules import capture_overlays
from _lumascope.modules.contrast_stretcher import ContrastStretcher
from _lumascope.modules import gui_logger
import _lumascope.modules.image_mode as image_mode
import _lumascope.modules.autofocus_functions as autofocus_functions
import _lumascope.modules.image_utils as image_utils
import _lumascope.modules.app_context as _app_ctx
from _lumascope.modules.frame_validity import FrameValidity
from _lumascope.modules.scope_parts import Board
from _lumascope.modules.scope_session import ScopeSession

logger = logging.getLogger('LVP.ui.scope_display')


@dataclasses.dataclass(frozen=True)
class HeldFrame:
    """A saved frame held on screen: for how long, the channel it was taken for, and what it is.

    Attributes:
        seconds: Its time on screen, counted again from its draw.
        channel: The key name of the channel the frame was taken for; it is
            drawn in that channel's shown color.
        label: What the status line says is shown while it is held ("the
            captured still"); None for a frame the line does not name.
    """

    seconds: float
    channel: str
    label: str | None


# --- Display constants ---
BULLSEYE_FPS_CAP = 15  # Max FPS for CPU-intensive bullseye LUT rendering
VALIDITY_DOT_RADIUS = 10  # Engineering-mode validity indicator dot radius (px)
VALIDITY_DOT_MARGIN = 20  # Margin from image edge to dot center (px)

# --- Per-spike frame-drop attribution (the "uneven video" instrument) ---
# A rendered frame is flagged "slow" when its inter-frame interval exceeds
# both FRAME_SPIKE_RATIO x the recent-window median AND an absolute floor.
# Median-relative (not mean) so the few spikes themselves don't move the
# baseline; the floor stops a tiny median (fast steady stream) from firing on
# normal jitter. A sustained-slow stream raises the median to match, so this
# fires only on TRANSIENT stutters, not a uniformly slow rate (display_fps owns
# that). Unconditional WARN -- it must reach a normal bench bundle whether or
# not debug_mode/[PERF] is on, and it self-limits to genuine spikes.
FRAME_SPIKE_RATIO = 2.0  # interval must exceed this x the recent median
# The floor is the shortest gap between displayed frames worth a line: a
# stutter a person watching the live view could see. At the 30 fps cap the
# median is one ~31 ms period and the loop is scheduled in 15.6 ms Windows
# ticks, so a floor near that quantum fires on every missed tick (63 ms) and
# on the engineering-stats hitch; 150 ms is four to five missed frames, past
# the scheduler's jitter tail. The ratio term carries long-exposure streams,
# whose median already exceeds the floor.
FRAME_SPIKE_FLOOR_MS = 150.0  # ...and this absolute floor (ms)
FRAME_SPIKE_WINDOW = 120  # recent OK-frame intervals feeding the median (~4-8 s)
FRAME_SPIKE_MIN_SAMPLES = 30  # need this many before a median is meaningful
# After a change the camera has finished applying (exposure, frame size, LED,
# ...), the old baseline describes a cadence the camera no longer runs, so it is
# discarded and rebuilt from frames delivered under the new setting. The change
# is known and its switch-over frames were never judged, so this needs only
# enough samples that one odd frame cannot move the median: three. With two,
# the median is their mean and a single fast frame halves the baseline.
FRAME_SPIKE_RESTART_SAMPLES = 3
FRAME_SPIKE_MEDIAN_REFRESH_S = 0.5  # recompute the cached median at most this often
# Min gap between SLOW FRAME logs. The median baseline takes ~a window to catch
# up to a sustained rate drop (which display_fps, not this, owns), so without
# this a fast->slow transition would log every frame until it does. This caps
# that burst while still surfacing distinct transient stutters seconds apart.
FRAME_SPIKE_LOG_MIN_GAP_S = 2.0


@dataclasses.dataclass
class _SinceDraw:
    """What the display thread did between two live frames drawn.

    The display thread adds to it at every frame it picks up and every pass
    it held or paused; the UI thread takes it whole at a live draw and judges
    the interval since the previous one by it. A post replaced before it is
    drawn leaves its share here, so the frame drawn answers for every frame
    picked up since the last.

    Attributes:
        posted_at: ``time.monotonic`` when the oldest live frame still
            waiting for the UI thread was posted; None when none waits.
        camera_ms: The longest gap between the arrivals of two frames picked
            up in a row.
        skipped: The frames the camera stored that were never picked up.
        settled: False when any frame picked up came while a camera change
            was switching over.
        held_ms: Time the display deliberately drew nothing (a hold, the
            pause).
        grab_ms: The display thread's reads of the frames picked up.
        proc_ms: Its renders of them.
        eng_ms: Its engineering stats on them.
    """

    posted_at: float | None = None
    camera_ms: float = 0.0
    skipped: int = 0
    settled: bool = True
    held_ms: float = 0.0
    grab_ms: float = 0.0
    proc_ms: float = 0.0
    eng_ms: float = 0.0


def _stopped_ms(began, ended):
    """The milliseconds of ``began`` to ``ended`` (``time.monotonic``) in which no thread of the process ran.

    A standby that suspends the process, or one call that holds the
    interpreter, is no frame the camera or the display was late with: a sim
    run stopped for 10 s logged a 10033 ms slow frame.
    """
    from ui.ui_helpers import process_stopped_s

    return process_stopped_s(began, ended) * 1000.0


class ScopeDisplay(Image):
    # The active capture/save image mode, owned here as the runtime SSOT so UI
    # panels in other widget trees can observe mode changes (e.g. depth-loss
    # hints near the summing/binning controls) by binding to this property.
    image_mode = StringProperty(image_mode.DEFAULT_IMAGE_MODE)

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        logger.debug('[LVP Main  ] ScopeDisplay.__init__()')
        # paused / _display_running / _display_generation / _min_frame_interval /
        # _protocol_hold_until / _cycle_start_time all retired from this widget.
        # Lifecycle + pacing state now owned by ScopeDisplayThread
        # (src/_lumascope/modules/scope_display_thread.py). The widget keeps only render-side
        # state (texture cache, frame-interval history for metrics).

        self.use_bullseye = False
        self.use_crosshairs = False
        self.use_live_image_histogram_equalization = False
        # Whether the camera was present when the display thread last posted
        # the indicator: None until the first frame, then True or False.
        # Written only by _render_one_frame, on the display thread, which
        # posts again only when presence differs from it.
        self._camera_presence_posted = None

        self._bullseye_rgb_buf = None

        # Reusable 8-bit LUT destination for the preview 12->8 conversion;
        # (re)allocated lazily to match the frame in _render_one_frame.
        self._display_8bit_buf = None

        # On-screen widget size (px), cached on the main thread by
        # _on_size_changed so the display thread can downscale each preview
        # frame to roughly the displayed size before the blit. The main-thread
        # blit_buffer of a full-resolution large-sensor frame is the live-view
        # FPS ceiling (it serializes against capture/convert on the GIL);
        # uploading a near-display-size frame removes it. None until the widget
        # is laid out -> full-resolution blit (prior behavior).
        self._preview_target_wh = None
        # Last (src_shape, dst_shape) logged, so the active downscale factor is
        # recorded once per change instead of every frame.
        self._preview_downscale_logged = None
        # Full-resolution (W, H) of the most-recent camera frame, before the
        # preview downscale. self.texture_size reflects the DOWNSCALED preview
        # texture, so coordinate math (click-to-center, cursor pixel/plate
        # readouts) that scales by per-sensor-pixel size must read this instead
        # -- using the downscaled texture under-reports by the downscale factor.
        self._full_res_frame_wh = None
        # Live-view frames put on this widget's texture so far, the mono view
        # and the bullseye alike. Zero means the window still shows the black
        # placeholder, which a walk waits out before its first step.
        self.frames_shown = 0

        # When each live frame was drawn over the last second, appended on the
        # main thread by _count_display_fps and read by display_fps from any
        # thread. The rate is counted from it when asked, so a display that
        # stops drawing reads 0 rather than the last rate it drew at.
        from collections import deque

        self._display_draw_times = deque()

        # The intervals between live frames drawn, for P50/P95/P99. Sized to
        # ~60 s at typical 15-30 fps. The UI thread appends at each live draw;
        # the metrics-log thread reads via `frame_interval_percentiles_ms()`.
        # deque.append is atomic in CPython so no lock needed for occasional
        # snapshot reads.
        self._frame_interval_history = deque(maxlen=2000)

        # Per-spike frame-drop attribution ("uneven video" instrument), judged
        # on the UI thread at each live frame drawn, so it measures the gaps a
        # viewer sees, whichever thread was late. The window of recent drawn
        # intervals feeds the median baseline; the median is cached and
        # refreshed at most every FRAME_SPIKE_MEDIAN_REFRESH_S so the draw
        # doesn't re-sort it every frame. All of it is the UI thread's.
        self._spike_interval_window = deque(maxlen=FRAME_SPIKE_WINDOW)
        self._last_live_draw = None
        self._spike_median_cache = None
        self._spike_median_refresh = 0.0
        self._spike_min_samples = FRAME_SPIKE_MIN_SAMPLES
        self._slow_frame_last_log = 0.0
        # Each non-motion source's last recorded change (its written_ns) as
        # _camera_settled read it at the previous drawn frame; None until the
        # first, which answers by the in-force state alone.
        self._changes_at_last_frame = None
        # What the display thread did since the last live frame drawn: added
        # to on the display thread, taken at the draw on the UI thread.
        self._since_draw = _SinceDraw()
        self._since_draw_lock = threading.Lock()
        # The (arrived_ns, stored) of the frame the display thread picked up
        # last; the display thread's alone. None until the first frame and
        # after the camera goes, whose handler counts again from one.
        self._last_pickup = None
        # Whether the window is minimized, asked on the UI thread when a slow
        # frame is written. The host that owns the window hands its own
        # answer in when it wires the display; a display with no window of
        # its own is never minimized.
        self.window_minimized = lambda: False

        # Engineering stats timing (2x per second)
        self._eng_stats_last_time = 0.0

        # Performance instrumentation (enabled via settings.debug_mode)
        self._perf_log_interval = 5.0  # seconds between perf reports
        self._perf_log_last_time = 0.0
        self._perf_grab_times = []
        self._perf_process_times = []
        # Each live draw's ui_wait (_judge_live_draw), the same measure the
        # slow-frame line states, kept for the [PERF] summary.
        self._perf_ui_waits = []

        # Bullseye frame rate cap (15 FPS -- CPU-intensive LUT rendering)
        self._bullseye_min_interval = 1.0 / BULLSEYE_FPS_CAP
        self._bullseye_last_time = 0.0

        self._contrast_stretcher = ContrastStretcher(
            window_len=3,
            bottom_pct=0.3,
            top_pct=0.3,
        )

        # Counters (were module-level globals in lumaviewpro.py)

        # Display loop state owned by ScopeDisplayThread. Widget keeps:
        self._last_frame_seq = None  # hand-over ordinal of the last displayed frame (dup check)

        # Crosshair canvas overlay (drawn on top of texture, not into pixels)
        self._crosshair_group = InstructionGroup()
        self.canvas.after.add(self._crosshair_group)
        self._crosshair_visible = False

        # Frame validity indicator (engineering mode only)
        # Green dot = frame is valid, red dot = settling after hardware change
        self._validity_group = InstructionGroup()
        self.canvas.after.add(self._validity_group)

        self.bind(
            size=self._on_size_changed, pos=self._on_size_changed, texture=self._on_size_changed
        )

        # Create a black texture to avoid white flash on startup
        self._create_default_black_texture()

        # Display thread start happens from lumaviewpro.py:build()
        # after ctx is fully wired. Starting from __init__ runs during
        # kv tree construction, before ctx.scope_display_thread exists,
        # so the delegate inside self.start() silently no-ops.

    def _create_default_black_texture(self):
        """Create a default black texture to display before camera feed starts."""
        # Create a small black image (will be stretched to fit)
        black_image = np.zeros((100, 100), dtype=np.uint8)
        texture = Texture.create(
            size=(black_image.shape[1], black_image.shape[0]), colorfmt='luminance'
        )
        texture.blit_buffer(black_image.tobytes(), colorfmt='luminance', bufferfmt='ubyte')
        self.texture = texture

    def _on_size_changed(self, *args):
        """Rebuild crosshair overlay when widget size or position changes."""
        # Cache the widget's pixel box for the display thread's preview
        # downscale. A plain tuple assignment is atomic in CPython, so the
        # thread reads a consistent (w, h) without a lock.
        self._preview_target_wh = (int(self.width), int(self.height))
        if self._crosshair_visible:
            self._build_crosshair_overlay()

    def _get_displayed_image_bounds(self):
        """Compute the actual displayed image rectangle within the widget.

        With fit_mode='contain', the image is scaled to fit while maintaining
        aspect ratio. Returns (cx, cy, img_w, img_h) where cx/cy is the center
        and img_w/img_h is the displayed size in widget pixels.
        """
        norm_w, norm_h = self.norm_image_size
        cx = self.center_x
        cy = self.center_y
        return cx, cy, norm_w, norm_h

    def _build_crosshair_overlay(self):
        """Rebuild the crosshair canvas instructions to match current layout."""
        self._crosshair_group.clear()

        cx, cy, img_w, img_h = self._get_displayed_image_bounds()
        if img_w < 1 or img_h < 1:
            return

        min_dim = min(img_w, img_h)
        line_width = dp(1)

        # Semi-transparent white
        self._crosshair_group.add(Color(1, 1, 1, 0.6))

        # Vertical center line (full height of displayed image)
        self._crosshair_group.add(
            Line(
                points=[cx, cy - img_h / 2, cx, cy + img_h / 2],
                width=line_width,
            )
        )

        # Horizontal center line (full width of displayed image)
        self._crosshair_group.add(
            Line(
                points=[cx - img_w / 2, cy, cx + img_w / 2, cy],
                width=line_width,
            )
        )

        # 4 radiating circles, evenly spaced across half the minimum dimension
        num_circles = 4
        circle_spacing = min_dim / 2 / num_circles
        for i in range(num_circles):
            radius = (i + 1) * circle_spacing
            self._crosshair_group.add(
                Line(
                    circle=(cx, cy, radius),
                    width=line_width,
                )
            )

    def show_crosshairs(self, show):
        """Show or hide the crosshair overlay."""
        self._crosshair_visible = show
        if show:
            self._build_crosshair_overlay()
        else:
            self._crosshair_group.clear()

    def _update_validity_dot(self, is_valid: bool):
        """Draw a small green (valid) or red (settling) dot in the top-right corner.

        Only visible in engineering mode. Posted by the display thread after
        each frame grab, the newest state only (ScopeSession.post_state_to_ui).
        """
        self._validity_group.clear()
        ctx = _app_ctx.ctx
        if not ctx.session.engineering_mode:
            return
        gui_logger.display('FRAME_VALID_DOT', 'valid' if is_valid else 'settling')

        center_x, center_y, img_w, img_h = self._get_displayed_image_bounds()
        if img_w < 1 or img_h < 1:
            return

        dot_radius = VALIDITY_DOT_RADIUS
        margin = VALIDITY_DOT_MARGIN
        # Top-right corner of the displayed image
        cx = center_x + img_w / 2 - margin
        cy = center_y + img_h / 2 - margin

        if is_valid:
            self._validity_group.add(Color(0, 1, 0, 0.8))  # green
        else:
            self._validity_group.add(Color(1, 0, 0, 0.8))  # red
        self._validity_group.add(
            Ellipse(
                pos=(cx - dot_radius, cy - dot_radius),
                size=(dot_radius * 2, dot_radius * 2),
            )
        )

    def start(self, fps=None):
        logger.info('[LVP Main  ] ScopeDisplay.start()')
        ctx = _app_ctx.ctx
        if fps is not None:
            self.fps = fps
        elif ctx is not None and 'live_view_fps' in ctx.settings:
            self.fps = ctx.settings['live_view_fps']
        else:
            self.fps = 30
        thread = getattr(ctx, 'scope_display_thread', None) if ctx else None
        if thread is not None:
            thread.start(self, fps=self.fps)
            fps_label = 'uncapped' if self.fps == 0 else f'{self.fps} FPS cap'
            logger.info(f'[LVP Main  ] ScopeDisplay: thread started ({fps_label})')

    def stop(self):
        ctx = _app_ctx.ctx
        thread = getattr(ctx, 'scope_display_thread', None) if ctx else None
        if thread is not None:
            thread.stop()
        logger.info('[LVP Main  ] ScopeDisplay.stop()')

    def touch(self, target: Widget, event: MotionEvent):
        if event.is_touch and (event.device == 'mouse') and (event.button == 'right'):
            from ui.ui_helpers import xy_gestures_offered

            # Not offered without an XY stage to center, or while the
            # controls are locked.
            if not xy_gestures_offered():
                gui_logger.button(
                    'SCOPE_CLICK_TO_CENTER', 'unavailable: no XY stage or controls locked'
                )
                return
            width, height = self.norm_image_size
            # No image has area before its first frame: nothing was clicked on it.
            if width <= 0 or height <= 0:
                return
            # The click as fractions of the shown image, and the hit test on
            # those same numbers, so a click the test passes is a point the
            # API takes. Kivy's y is bottom-up and the frame's row 0 is its
            # top, so y is turned here, once.
            x_fraction = (event.pos[0] - (self.center_x - width / 2)) / width
            y_fraction = 1.0 - (event.pos[1] - (self.center_y - height / 2)) / height

            if 0.0 <= x_fraction <= 1.0 and 0.0 <= y_fraction <= 1.0:
                from ui.ui_helpers import submit_move

                gui_logger.button(
                    'SCOPE_CLICK_TO_CENTER',
                    f'x_fraction={x_fraction:.4f} y_fraction={y_fraction:.4f}',
                )
                motion = _app_ctx.ctx.scope.motion
                submit_move(
                    'SCOPE_CLICK_TO_CENTER',
                    axes=('X', 'Y'),
                    call=lambda: motion.start_center_on(x_fraction, y_fraction),
                    lane=_app_ctx.ctx.motion_executor,
                )

    # The saved overlay copy is rendered below the GUI, where a headless
    # capture reaches it too; these forward to it until the Capture button
    # stops asking the display for them.
    add_crosshairs = staticmethod(capture_overlays.add_crosshairs)
    transform_to_bullseye = staticmethod(capture_overlays.transform_to_bullseye)

    def transform_to_bullseye_prealloc(self, image):
        self._bullseye_rgb_buf = capture_overlays.transform_to_bullseye(
            image, out=self._bullseye_rgb_buf
        )
        return self._bullseye_rgb_buf

    def frame_interval_percentiles_ms(self):
        """``p50``, ``p95``, ``p99`` and ``max`` intervals between live frames drawn, in ms, and ``n`` the samples.

        The intervals the slow-frame judge measures at each live draw, with
        the time the display deliberately drew nothing (holds, pause) and a
        stretch the process did not run (``_stopped_ms``) taken out: what the
        viewer saw, not how often the display loop polled. Empty before the
        first. Read by ``log_system_metrics`` for ``[FRAME INTERVAL]``.
        """
        history = list(self._frame_interval_history)
        n = len(history)
        if n == 0:
            return {}
        history.sort()
        return {
            'p50': history[n // 2],
            'p95': history[min(n - 1, int(n * 0.95))],
            'p99': history[min(n - 1, int(n * 0.99))],
            'max': history[-1],
            'n': n,
        }

    def frames_since(self, mark):
        """None: this display does not time its paints (``DisplayRates``)."""
        return None

    def _note_held(self, held_ms):
        """Add time the display deliberately drew nothing to the record; on the display thread."""
        with self._since_draw_lock:
            self._since_draw.held_ms += held_ms

    def _note_pickup(self, frame, *, settled, posted_at, grab_ms, proc_ms, eng_ms):
        """Add a frame picked up to the record; on the display thread.

        Args:
            frame: The store's ``Frame`` the image was read from.
            settled: ``_camera_settled``'s answer at this frame.
            posted_at: ``time.monotonic`` when the frame was posted to the
                UI thread; None when it was not (the bullseye's rate cap).
            grab_ms: The read of the frame.
            proc_ms: Its render.
            eng_ms: Its engineering stats.
        """
        last = self._last_pickup
        self._last_pickup = (frame.arrived_ns, frame.stored)
        with self._since_draw_lock:
            since = self._since_draw
            if last is not None:
                since.camera_ms = max(since.camera_ms, (frame.arrived_ns - last[0]) / 1e6)
                since.skipped += frame.stored - last[1] - 1
            since.settled = since.settled and settled
            if since.posted_at is None:
                since.posted_at = posted_at
            since.grab_ms += grab_ms
            since.proc_ms += proc_ms
            since.eng_ms += eng_ms

    def _drop_waiting_post(self):
        """The waiting live frame was kept off the screen by a hold; on the UI thread.

        A frame not drawn on purpose did not wait for the UI thread.
        """
        with self._since_draw_lock:
            self._since_draw.posted_at = None

    def _judge_live_draw(self, drawn_at):
        """Take the record at a live frame drawn and judge the interval; on the UI thread.

        The frame's ``ui_wait`` -- how long the oldest live frame waiting
        when it was drawn had waited for the UI thread -- is measured at
        every draw: the slow-frame line states it, and the ``[PERF]`` summary
        reads the same measure.
        """
        with self._since_draw_lock:
            since, self._since_draw = self._since_draw, _SinceDraw()
        ui_wait_ms = (drawn_at - since.posted_at) * 1000.0 if since.posted_at is not None else 0.0
        # Kept under the summary's own condition: it is written, and its
        # waits cleared, only in the mono view.
        if not self.use_bullseye and self._debug_perf_enabled(_app_ctx.ctx):
            self._perf_ui_waits.append(ui_wait_ms)
        self._check_slow_frame(drawn_at, since, ui_wait_ms)

    def _window_state(self):
        """The window's state as a slow-frame line names it; on the UI thread."""
        if self.window_minimized():
            return 'minimized'
        return 'focused' if Window.focus else 'unfocused'

    def _check_slow_frame(self, drawn_at, since, ui_wait_ms):
        """Emit one WARN when the gap to the previous live frame drawn spikes.

        The "uneven video" instrument. Called at each live frame drawn, on the
        UI thread, so the interval to the previous one is the gap the viewer
        sees, whether the camera, the display thread or the UI thread was
        late. Fires when that
        interval exceeds both FRAME_SPIKE_RATIO x the recent-window median AND
        FRAME_SPIKE_FLOOR_MS -- transient stutters, not a uniformly slow stream
        (whose median rises to match; display_fps owns that). The floor is a
        stutter a viewer could see, not the display quantum. Unconditional WARN
        so it reaches a normal bench bundle whether or not debug_mode/[PERF] is
        on; the floor+ratio+rate-limit gate keeps it to genuine spikes.

        ``since.held_ms`` is time the loop deliberately spent not rendering during the
        raw span (protocol / derived-image holds chain a saved frame on screen
        at capture cadence; the pause button freezes the view for as long as
        the user likes). It is subtracted before judging AND before feeding the
        median window -- an intended freeze is not a stutter, and a protocol's
        hold chain must not inflate the baseline. When a genuine spike remains
        after subtraction the WARN still fires, with held= reported so the
        line accounts for the full wall-clock span. A stretch in which no
        thread of the process ran is taken out the same way, and reported as
        stopped= when a spike remains.

        ``since.settled`` is False when a frame picked up since the last draw
        came while the API reported a camera-side change (exposure, gain, LED,
        frame size, ...) whose switch-over frames were still arriving, or one
        recorded since the frame before it (one that came into force while
        nothing was drawn), even when that frame's post was replaced before
        it was drawn. Those draws are not judged, and
        the baseline is discarded and rebuilt from FRAME_SPIKE_RESTART_SAMPLES
        frames once the change has settled: a median built at a 17 ms exposure
        called every frame of a 1000 ms one a stall, and a long exposure's last
        frame arriving after a switch to a short one was judged against the
        short one. Stage motion is not part of
        it -- a move does not change the frame cadence, and a stutter while the
        stage jogs is exactly what a viewer sees.

        Who was late: ``camera=`` is the longest gap between the arrivals of
        two frames picked up in a row, and ``skipped=`` the frames the camera
        stored between them that the display never picked up -- a long gap
        with nothing skipped is the camera; one with frames skipped is the
        display thread or the process. ``ui_wait=`` is how long the oldest
        waiting live frame waited for the UI thread. ``window=`` is the
        window's state at the draw: focused, unfocused or minimized.

        Attribution: the grab/proc/eng reported are the display thread's work
        on the frames it picked up since the last draw, the display-path work
        that ran during this interval. gap = interval - that work = the
        non-display remainder: pacing wait, camera delivery latency, the UI
        thread's wait, GIL contention, host scheduling / page-fault pressure.
        """
        prev_time = self._last_live_draw
        self._last_live_draw = drawn_at
        if prev_time is not None:
            held_ms = since.held_ms
            stopped_ms = _stopped_ms(prev_time, drawn_at)
            interval_ms = (drawn_at - prev_time) * 1000.0 - held_ms - stopped_ms
            self._frame_interval_history.append(interval_ms)
        window = self._spike_interval_window
        if not since.settled:
            window.clear()
            self._spike_median_cache = None
            self._spike_min_samples = FRAME_SPIKE_RESTART_SAMPLES
            return
        if prev_time is None:
            return
        window.append(interval_ms)
        if len(window) < self._spike_min_samples:
            return
        median_ms = self._spike_median(drawn_at)
        threshold_ms = max(FRAME_SPIKE_FLOOR_MS, FRAME_SPIKE_RATIO * median_ms)
        if interval_ms <= threshold_ms:
            return
        if (drawn_at - self._slow_frame_last_log) < FRAME_SPIKE_LOG_MIN_GAP_S:
            return
        self._slow_frame_last_log = drawn_at
        compute_ms = since.grab_ms + since.proc_ms + since.eng_ms
        held_note = f' held={held_ms:.0f}ms' if held_ms > 0 else ''
        stopped_note = f' stopped={stopped_ms:.0f}ms' if stopped_ms > 0 else ''
        logger.warning(
            f'[SLOW FRAME] interval={interval_ms:.0f}ms (median={median_ms:.0f}ms) | '
            f'camera={since.camera_ms:.0f}ms skipped={since.skipped} '
            f'ui_wait={ui_wait_ms:.0f}ms window={self._window_state()} | '
            f'display grab={since.grab_ms:.1f}ms proc={since.proc_ms:.1f}ms '
            f'eng={since.eng_ms:.1f}ms (={compute_ms:.1f}ms) '
            f'gap={interval_ms - compute_ms:.0f}ms{held_note}{stopped_note}'
        )

    def _camera_settled(self, imaging) -> bool:
        """Whether the camera has stayed settled since the last frame judged.

        False while a camera-side change (exposure, gain, LED, frame size,
        ...) is still switching over, read from the API's
        ``changes_in_force``, the capture's own answer to whether a frame
        starting now counts. Also False when a change was recorded since the
        previous call, even one already in force: a protocol's channel change
        lands inside a capture's hold, when the live view draws nothing, and
        is in force before the next drawn frame, so a read of the state alone
        never sees it and the new channel's cadence is judged against the old
        one's. The changes are compared by when each was recorded
        (``recorded_changes``), so a second change of the same source differs.
        Stage motion is left out of both: a move leaves the frame cadence
        alone, so the slow-frame check keeps judging while the stage jogs.
        """
        motion = FrameValidity.MOTION_SOURCES
        recorded = {
            source: change.written_ns
            for source, change in imaging.recorded_changes().items()
            if source not in motion
        }
        previous = self._changes_at_last_frame
        self._changes_at_last_frame = recorded
        in_force = imaging.changes_in_force(exclude_sources=tuple(motion))
        return in_force and (previous is None or recorded == previous)

    def _spike_median(self, now):
        """Median of the recent OK-frame-interval window, cached.

        The baseline shifts slowly, so recomputing the median every frame would
        re-sort the window on the GIL-bound render path for no benefit. Refresh
        at most every FRAME_SPIKE_MEDIAN_REFRESH_S; statistics.median averages the
        two middle samples on an even-length window (no upper-middle bias).
        """
        if (
            self._spike_median_cache is None
            or (now - self._spike_median_refresh) >= FRAME_SPIKE_MEDIAN_REFRESH_S
        ):
            self._spike_median_cache = statistics.median(self._spike_interval_window)
            self._spike_median_refresh = now
        return self._spike_median_cache

    # _pull_next_frame, update_scopedisplay, _schedule_next retired in Stage B1.
    # The dedicated scope_display_thread owns the FPS-paced loop; this widget
    # provides _render_one_frame as the loop body (one iteration = one frame).
    # FPS pacing, generation, hold-deadline all live on the thread.
    pass

    @staticmethod
    def _eng_stats_due(open_channel, use_bullseye, now, last_time, interval=0.5):
        """Whether engineering stats should be computed this frame.

        open_channel is None when every channel accordion is collapsed, so the
        stats are off-screen. Gate the whole compute on it -- not just the UI
        dispatch -- so mean / std / focus do not run on hidden frames.
        """
        if open_channel is None or use_bullseye:
            return False
        return now - last_time >= interval

    @staticmethod
    def _engineering_stats(image):
        """Mean and std for the engineering panel, on a stride-4 view of the frame.

        The numbers are ``image_utils.image_statistics``', the one routine a
        saved still's statistics come from. A full numpy pass over a 1900x1900
        frame cost 55-125 ms on the field hosts (numpy widens to float64 for
        std), on the render thread, twice a second -- each one a stutter the
        slow-frame instrument then reports.
        The histogram and the contrast stretcher subsample the same frame the
        same way; for a display label the difference is in the first decimal.
        """
        stats = image_utils.image_statistics(image[::4, ::4])
        return round(stats.mean, 2), round(stats.standard_deviation, 2)

    @staticmethod
    def _focus_score_enabled(ctx):
        """Whether the per-frame Vollath focus score is enabled.

        Read live each frame so the engineering-tab toggle takes effect
        without a restart; a value cached on the first frame would freeze at
        whatever the setting was when the first frame arrived.
        """
        return bool(ctx is not None and ctx.settings['focus_score_enabled'])

    @staticmethod
    def _debug_perf_enabled(ctx):
        """Whether [PERF] instrumentation is enabled (settings.debug_mode).

        Read live each frame so a runtime debug_mode change takes effect. The
        previous first-frame cache froze at whatever debug_mode was when the
        first frame arrived -- if that was before settings finished loading it
        stuck at False and [PERF] never logged even after debug_mode went on.
        """
        return bool(ctx is not None and ctx.settings['debug_mode'])

    def set_engineering_ui(self, mean, stddev, af_score, open_channel):
        ctx = _app_ctx.ctx
        open_channel_control = ctx.image_settings.channel_control_lookup(channel=open_channel)
        # The channel accordion can collapse between the worker-thread compute
        # that scheduled this update and the main-thread callback firing, in
        # which case the channel is no longer resolvable and there is nothing
        # on screen to update.
        if open_channel_control is None:
            return
        new_mean_text = f'Mean: {mean}'
        if open_channel_control.ids['image_stats_mean_id'].text != new_mean_text:
            open_channel_control.ids['image_stats_mean_id'].text = new_mean_text
        new_stddev_text = f'StdDev: {stddev}'
        if open_channel_control.ids['image_stats_stddev_id'].text != new_stddev_text:
            open_channel_control.ids['image_stats_stddev_id'].text = new_stddev_text
        new_af_text = f'AF Score: {af_score}'
        if open_channel_control.ids['image_af_score_id'].text != new_af_text:
            open_channel_control.ids['image_af_score_id'].text = new_af_text

    def set_camera_disconnected_display(self):
        # Edge-logged so the post-mortem shows the moment the user was given
        # the no-camera indicator (the only on-screen signal of a lost camera;
        # there is no popup). Fires once per connected->absent transition, not
        # per frame, because the display thread posts it only on that change.
        logger.info('Camera display: showing no-camera indicator to user (camera_connected=False)')
        gui_logger.display('LIVE_VIEW', 'no camera')
        self.source = build_file('data/icons/camera_to_USB.png')

    def source_clear(self, restored):
        """Show the live view. ``restored`` is whether the camera came back
        after being absent; a display that starts with a camera shows the
        live view silently."""
        if restored:
            logger.info('Camera display: camera available, live view restored')
            gui_logger.display('LIVE_VIEW', 'live')
        self.source = ''

    def _render_one_frame(
        self,
        *,
        open_channel,
        generation=0,
        intentional_wait_ms=0.0,
    ):
        """Render one display frame. Called by ScopeDisplayThread per iteration.

        Returns a status code from scope_display_thread (STATUS_OK /
        STATUS_EMPTY / STATUS_DUPLICATE / STATUS_NOT_READY); the loop uses
        the status to decide whether to fan out to frame listeners and how
        to pace the next iteration. Self-rearming via Clock.schedule_once
        is RETIRED -- the loop owns pacing now.

        intentional_wait_ms is the time the loop deliberately spent not
        rendering before this call (protocol / derived-image holds, user
        pause); the timing instruments exclude it so intended freezes are
        not reported as latency.
        """
        from _lumascope.modules.scope_display_thread import (
            STATUS_OK,
            STATUS_EMPTY,
            STATUS_DUPLICATE,
            STATUS_NOT_READY,
        )

        # Accumulate intended waits toward the next live frame drawn BEFORE any
        # early return, so a hold followed by an empty/not-ready iteration is
        # still excluded when the next draw is judged.
        self._note_held(intentional_wait_ms)

        ctx = _app_ctx.ctx

        # At shutdown the thread can dequeue here after ctx / ctx.scope
        # has been torn down. Early-return rather than fail on the
        # scope's read below.
        if ctx is None or ctx.scope is None:
            return STATUS_NOT_READY

        camera_present = Board.CAMERA not in ctx.scope.unconnected_parts
        if camera_present != self._camera_presence_posted:
            was_absent = self._camera_presence_posted is False
            self._camera_presence_posted = camera_present
            if camera_present:
                ScopeSession.post_state_to_ui(
                    (self, 'camera_indicator'),
                    lambda r=was_absent: self.source_clear(r),
                )
            else:
                # Drop the render buffers so a reconnect at a different
                # camera resolution doesn't retain the old allocation
                # (swapping 2K->4K->2K otherwise leaks ~60 MB per cycle).
                self._bullseye_rgb_buf = None
                self._display_8bit_buf = None
                # A reconnected camera's handler counts its frames from one
                # again, so the last ordinal shown names no frame of it, and
                # the last frame picked up is not its frame to count from.
                self._last_frame_seq = None
                self._last_pickup = None
                ScopeSession.post_state_to_ui(
                    (self, 'camera_indicator'),
                    lambda: self.set_camera_disconnected_display(),
                )
        if not camera_present:
            return STATUS_NOT_READY

        # Likely not an IO call as image will be stored in buffer
        t_grab_start = time.monotonic()
        # Reuse one 8-bit LUT buffer across frames so the 12->8 conversion
        # in buffered_image does not allocate a fresh ~W*H array
        # every frame on the 30 fps preview. tobytes() below copies before
        # the next frame overwrites it, so a single slot is safe (same
        # pattern as the bullseye buffer). Only this preview thread owns
        # and passes this buffer; the histogram (main thread) passes none.
        #
        # Skip a frame already shown: the buffer hands back the same frame
        # until the next arrives, and its ordinal names it. Never the wall
        # time, which can repeat between two frames. The read is told the
        # ordinal, so a frame already shown is never converted or drawn.
        image, frame = ctx.scope.imaging.buffered_image(
            force_to_8bit=True,
            out_8bit=self._display_8bit_buf,
            unless_seq=self._last_frame_seq,
        )
        if image is None:
            return STATUS_EMPTY if frame is None else STATUS_DUPLICATE
        if image.size == 0:
            return STATUS_EMPTY
        self._last_frame_seq = frame.seq

        # Record the full-resolution frame size for coordinate math before any
        # preview downscale. Both the bullseye and the mono preview derive from
        # this frame; click-to-center and the cursor readouts convert against
        # the full-resolution sensor pixels, not the downscaled display texture.
        self._full_res_frame_wh = (image.shape[1], image.shape[0])

        # (Re)allocate the reusable buffer to match the frame so the NEXT
        # frame's conversion writes into it. The 8-bit camera path returns
        # its own buffer and never uses this; the cost is one idle buffer.
        if (
            image.ndim == 2
            and image.dtype == np.uint8
            and (self._display_8bit_buf is None or self._display_8bit_buf.shape != image.shape)
        ):
            self._display_8bit_buf = np.empty(image.shape, dtype=np.uint8)
        t_grab_end = time.monotonic()

        t_eng_stats = 0
        # Display-path compute for THIS frame; set by whichever render branch runs
        # (mono downscale, or the bullseye transform when its rate cap lets it
        # render). Stays 0 when a rate cap skips the render -- there was no work.
        proc_ms = 0.0
        # The draw of this frame posted to the UI thread; None when the
        # bullseye's rate cap skips its render.
        live_post = None
        if ctx.session.engineering_mode:
            # Frame validity indicator: update every frame (lightweight canvas op)
            fv_valid = ctx.scope.imaging.changes_in_force()
            ScopeSession.post_state_to_ui(
                (self, 'validity_dot'), lambda v=fv_valid: self._update_validity_dot(v)
            )

            # Engineering stats: 2x per second (time-based, not frame-based)
            now_eng = time.monotonic()
            if self._eng_stats_due(
                open_channel, self.use_bullseye, now_eng, self._eng_stats_last_time
            ):
                self._eng_stats_last_time = now_eng
                t_eng_start = time.monotonic()
                mean, stddev = self._engineering_stats(image)
                # The Vollath focus score is the costly per-frame stat; the
                # engineering-tab "Focus Score" toggle suppresses it.
                # Display-only -- autofocus scores its own frames
                # independently and is unaffected.
                if self._focus_score_enabled(ctx):
                    af_score = autofocus_functions.focus_function(
                        image=image, skip_score_logging=True
                    )
                else:
                    af_score = 'off'
                t_eng_stats = time.monotonic() - t_eng_start

                ScopeSession.post_state_to_ui(
                    (self, 'engineering_stats'),
                    lambda: self.set_engineering_ui(mean, stddev, af_score, open_channel),
                )

        if self.use_bullseye:
            now_be = time.monotonic()
            if now_be - self._bullseye_last_time >= self._bullseye_min_interval:
                self._bullseye_last_time = now_be
                t_process_start = now_be  # bullseye render is this frame's process stage
                image_bullseye = self.transform_to_bullseye_prealloc(image=image)
                # Downscale the RGB bullseye to ~widget size before the blit, so
                # it no longer blits full-resolution every frame (the same
                # main-thread upload ceiling the mono path avoids). categorical:
                # the bullseye is a false-color contour map, so nearest-neighbor
                # keeps the thin pure-color iso-intensity lines instead of
                # area-averaging them toward black.
                display_bullseye = self._downscale_for_blit(image_bullseye, categorical=True)
                # tobytes() copies the (possibly downscaled) frame: when no
                # downscale applies this decouples from the reused bullseye
                # buffer the next frame overwrites; when it does, it copies the
                # fresh cv2.resize output. Either way the bytes are stable for
                # the coalesced main-thread blit.
                bullseye_bytes = display_bullseye.tobytes()
                proc_ms = (time.monotonic() - t_process_start) * 1000.0
                bullseye_shape = display_bullseye.shape
                g = generation

                def live_post(b=bullseye_bytes, s=bullseye_shape, gen=g):
                    self.create_and_set_bullseye_texture(b, s, gen)

        if not self.use_bullseye:
            t_process_start = time.monotonic()
            if self.use_live_image_histogram_equalization:
                image = self._contrast_stretcher.update(image)

            # Downscale to ~widget size on this worker thread so the main-thread
            # blit uploads far fewer bytes. The full-resolution blit of a
            # large-sensor frame is the live-view FPS ceiling (it serializes
            # against capture/convert on the GIL); displayed pixels are
            # unchanged because the GPU was scaling the oversized texture down
            # to the widget anyway. Stats above used the full-resolution image.
            display_image = self._downscale_for_blit(image)

            # Convert to bytes on worker thread, blit on main thread
            image_bytes = display_image.tobytes()
            t_process_end = time.monotonic()
            proc_ms = (t_process_end - t_process_start) * 1000.0
            image_shape = display_image.shape
            g = generation

            def live_post(b=image_bytes, s=image_shape, gen=g):
                self.create_and_set_texture(b, s, gen, held=None)

        # Add this frame to the record the next live draw is judged by before
        # its draw is posted, so the UI thread never draws a frame the record
        # does not hold yet. Only reached on STATUS_OK -- a genuinely new frame,
        # past the duplicate gate. grab/eng are set in both render paths; proc
        # by whichever render branch ran.
        self._note_pickup(
            frame,
            settled=self._camera_settled(ctx.scope.imaging),
            posted_at=time.monotonic() if live_post is not None else None,
            grab_ms=(t_grab_end - t_grab_start) * 1000.0,
            proc_ms=proc_ms,
            eng_ms=t_eng_stats * 1000.0,
        )
        if live_post is not None:
            # The live frame is a state: the display thread produces a
            # full-frame byte buffer (~3.5 MB) per iteration, and one per post
            # piled up whenever the UI thread stalled (homing / tiling moves).
            # One waits, the newest; intermediate frames are dropped from the
            # display only, never from capture or save. The mono frame and the
            # bullseye are the same one waiting live frame.
            ScopeSession.post_state_to_ui((self, 'live_frame'), live_post)

        # Performance instrumentation gated on settings.debug_mode, which
        # also puts the main log at DEBUG, so the [PERF] logger.debug
        # below reaches it.
        if not self.use_bullseye and self._debug_perf_enabled(ctx):
            self._perf_grab_times.append(t_grab_end - t_grab_start)
            self._perf_process_times.append(t_process_end - t_process_start)
            now_perf = time.monotonic()
            if now_perf - self._perf_log_last_time >= self._perf_log_interval:
                self._perf_log_last_time = now_perf
                n = len(self._perf_grab_times)
                if n > 0:
                    avg_grab = sum(self._perf_grab_times) / n * 1000
                    avg_proc = sum(self._perf_process_times) / n * 1000
                    max_grab = max(self._perf_grab_times) * 1000
                    max_proc = max(self._perf_process_times) * 1000
                    kivy_fps = Clock.get_fps()
                    kivy_rfps = Clock.get_rfps()
                    display_fps = self.display_fps()
                    waits = list(self._perf_ui_waits)
                    avg_ui_wait = sum(waits) / len(waits) if waits else 0
                    max_ui_wait = max(waits) if waits else 0
                    capture_fps = ctx.scope.imaging.delivered_rate.frame_rate_fps
                    logger.debug(
                        f'[PERF] capture={capture_fps:.1f} display={display_fps:.1f} '
                        f'kivy={kivy_fps:.0f}/{kivy_rfps:.0f} FPS | '
                        f'grab={avg_grab:.1f}ms(max {max_grab:.1f}) '
                        f'proc={avg_proc:.1f}ms(max {max_proc:.1f}) '
                        f'ui_wait={avg_ui_wait:.1f}ms(max {max_ui_wait:.0f}) eng={t_eng_stats * 1000:.1f}ms'
                    )
                self._perf_grab_times.clear()
                self._perf_process_times.clear()
                self._perf_ui_waits.clear()

        return STATUS_OK

    # _schedule_next retired; ScopeDisplayThread loop owns pacing.

    def full_resolution_frame_size(self):
        """(width, height) of the most-recent full-resolution camera frame.

        Coordinate math that scales display offsets by the per-sensor-pixel size
        (click-to-center, the cursor pixel/plate readouts) must use this, NOT
        self.texture_size: the live preview texture is downscaled to ~widget
        size before the blit, so texture_size is smaller than the sensor frame
        and would make those conversions under-report by the downscale factor.
        Falls back to texture_size before the first frame is rendered.
        """
        if self._full_res_frame_wh is not None:
            return self._full_res_frame_wh
        return self.texture_size

    def _current_preview_target(self):
        """Display-thread estimate of the on-screen live-image size in pixels.

        The base widget box (cached on the main thread by _on_size_changed) is
        scaled UP by the zoom factor of the enclosing Scatter, so a zoomed-in or
        1:1 view is never downscaled below what it actually shows -- at 1:1 the
        scale equals sensor/widget, so the target reaches sensor size and the
        decimation factor falls to 1 (full-resolution blit). Zoom-out is clamped
        to 1.0 (keep widget-size detail rather than over-shrinking). Reads are
        plain attribute fetches of numeric Kivy properties; a one-frame-stale
        value during an active zoom self-corrects on the next frame.
        """
        parent = self.parent
        scale = getattr(parent, 'scale', 1.0) if parent is not None else 1.0
        return image_utils.scaled_preview_target(self._preview_target_wh, scale)

    def _downscale_for_blit(self, image, *, categorical=False):
        """Prepare a preview frame for the blit.

        Default: return the full-resolution frame unchanged and let the GPU
        minify it to the widget on upload. The upload is a small fraction of a
        core and its cost does not grow as the frame gets larger than the
        widget, whereas a host ``cv2.resize`` at a fractional contain-fit ratio
        costs roughly a full core. The ``preview_host_downscale`` setting turns
        the host resize back on for machines where the full-res upload is not
        smooth; ``categorical`` then selects nearest-neighbor for the false-color
        bullseye contour map vs bilinear for a continuous-tone frame."""
        ctx = _app_ctx.ctx
        if ctx is None or not ctx.settings['preview_host_downscale']:
            self._log_preview_downscale(image.shape, image.shape, None)
            return image
        target = self._current_preview_target()
        out = image_utils.decimate_for_preview(image, target, categorical=categorical)
        self._log_preview_downscale(image.shape, out.shape, target)
        return out

    def _log_preview_downscale(self, src_shape, dst_shape, target):
        """Record the active preview-downscale factor once per change.

        Makes a log bundle self-sufficient: the next bench run shows whether the
        live preview is downscaling and by how much, without inferring it from
        frame-rate alone. Called every frame; logs only when the src->dst
        mapping changes (widget resize, zoom, or downscale turning on/off)."""
        key = (src_shape, dst_shape)
        if key == self._preview_downscale_logged:
            return
        self._preview_downscale_logged = key
        if dst_shape == src_shape:
            reason = (
                'GPU minifies on upload (preview_host_downscale off)'
                if target is None
                else 'frame already <= display target'
            )
            logger.info(
                f'[LVP Main  ] Preview host-downscale OFF (uploading full '
                f'resolution {src_shape[1]}x{src_shape[0]}) -- {reason}'
            )
        else:
            logger.info(
                f'[LVP Main  ] Preview downscale ON: {src_shape[1]}x{src_shape[0]} -> '
                f'{dst_shape[1]}x{dst_shape[0]} (display target {target})'
            )

    def create_and_set_bullseye_texture(self, image_bytes, shape, generation=0):
        if generation != self._current_generation():
            return  # Stale callback from previous start/stop cycle
        if self._protocol_hold_in_force():
            self._drop_waiting_post()
            return  # a held frame is on screen for its time
        size = (shape[1], shape[0])
        # Mirror the mono path's caching -- only allocate a new GDI texture
        # when the frame size changes; otherwise blit into the existing
        # one. Pre-cache fix: at the 15 fps bullseye cap this leaked
        # ~54k texture objects per hour.
        if (
            not hasattr(self, '_bullseye_texture')
            or self._bullseye_texture is None
            or self._bullseye_texture.size != size
        ):
            self._bullseye_texture = Texture.create(size=size, colorfmt='rgb')
            # The frame's row 0 is its top, a texture's is its bottom: flipped
            # once, where it is made.
            self._bullseye_texture.flip_vertical()
            # Nearest sampling both ways: the bullseye LUT is a topographic map,
            # mostly black with thin pure-color iso-intensity bands. Linear
            # minification would blend those one-pixel contour lines toward black
            # and erase the focus aid, so the GPU must sample exact label colors.
            self._bullseye_texture.min_filter = 'nearest'
            self._bullseye_texture.mag_filter = 'nearest'
        self._bullseye_texture.blit_buffer(image_bytes, colorfmt='rgb', bufferfmt='ubyte')
        self.texture = self._bullseye_texture
        _app_ctx.ctx.viewer.show_drawn('rgb')
        self.frames_shown += 1
        self.canvas.ask_update()
        self._count_display_fps()
        self._judge_live_draw(time.monotonic())
        # _schedule_next retired; ScopeDisplayThread loop owns pacing.

    def _current_generation(self):
        """Return the active display generation from the thread, or 0
        if the thread hasn't spawned yet. Used by texture-blit callbacks
        to discard callbacks from a previous start/stop cycle."""
        ctx = _app_ctx.ctx
        thread = getattr(ctx, 'scope_display_thread', None) if ctx else None
        return thread.generation if thread is not None else 0

    def _hold_from_now(self, held_s, label):
        """Keep live frames off the screen for ``held_s`` seconds, from now, holding ``label``."""
        ctx = _app_ctx.ctx
        thread = getattr(ctx, 'scope_display_thread', None) if ctx else None
        if thread is not None:
            thread.bump_protocol_hold(held_s, label=label)

    def _protocol_hold_in_force(self):
        """Whether a held frame is still due its time on screen, from the
        thread that keeps the deadline; False before the thread exists."""
        ctx = _app_ctx.ctx
        thread = getattr(ctx, 'scope_display_thread', None) if ctx else None
        return thread is not None and thread.protocol_hold_in_force

    def create_and_set_texture(self, image_bytes, shape, generation=0, *, held):
        """Put a mono frame on the screen. ``held`` is None for a live-view
        frame, which the display rate counts and a hold keeps off the screen,
        and a held frame's ``HeldFrame`` (a saved image), which it does not
        count."""
        live = held is None
        if generation != self._current_generation():
            return  # Stale callback from previous start/stop cycle
        if live and self._protocol_hold_in_force():
            self._drop_waiting_post()
            return  # a held frame is on screen for its time
        if not live:
            # Its time on screen is counted from here: the wait for a slow
            # UI thread does not come out of it.
            self._hold_from_now(held.seconds, held.label)
        size = (shape[1], shape[0])
        if (
            not hasattr(self, '_mono_texture')
            or self._mono_texture is None
            or self._mono_texture.size != size
        ):
            # mipmap=True so the GPU minifies a larger-than-widget frame with a
            # prefiltered pyramid (trilinear) instead of aliasing. blit_buffer
            # regenerates the pyramid each frame (mipmap_generation defaults on).
            self._mono_texture = Texture.create(size=size, colorfmt='luminance', mipmap=True)
            # The frame's row 0 is its top, a texture's is its bottom: flipped
            # once, where it is made.
            self._mono_texture.flip_vertical()
        self._mono_texture.blit_buffer(image_bytes, colorfmt='luminance', bufferfmt='ubyte')
        self.texture = self._mono_texture
        _app_ctx.ctx.viewer.show_drawn('luminance', None if live else held.channel)
        self.frames_shown += 1
        self.canvas.ask_update()
        if live:
            self._count_display_fps()
            self._judge_live_draw(time.monotonic())
        # _schedule_next retired; ScopeDisplayThread loop owns pacing.

    def hold_protocol_saved_image(
        self, image, frames_summed, frame_significant_bits, frame_white_bits, *, held
    ):
        """Show the most-recent protocol-saved image and hold it; on the run's thread, which goes on.

        Called by the GUI's ``frame_captured`` handler on the run's thread,
        once a captured frame's write has been handed to the run's writer.
        Bumps the hold deadline to ``now + held.seconds`` so the live
        preview's pull loop pauses long enough for the save to be visible,
        and hands the render to the display thread, so the run does not
        wait for it: there the frame is rendered to 8 bits as a JPG save
        renders it and pushed to the display texture (the user sees the
        actual saved frame, not a stale live grab). A run that saves faster
        than the display renders has only its newest frame rendered. The
        next protocol save bumps the deadline forward again -- there's no
        added delay anywhere, only a minimum-visible-time floor on the
        most-recent saved frame.

        Args:
            image: numpy.ndarray, the captured frame as saved, read-only.
            frames_summed: How many frames ``image`` holds; a sum is shown
                against one frame's white, brighter.
            frame_significant_bits: The depth of each frame, as delivered.
            frame_white_bits: The depth whose full scale one frame is white at.
            held: The frame's ``HeldFrame``, its seconds on screen and its
                channel; the caller's, which knows what the frame is.
        """
        if image is None or getattr(image, 'size', 0) == 0:
            return
        # Held from the post as well as the draw: a live frame already
        # rendering when the hold began is posted after this one, and the
        # live blit draws nothing while the hold is in force.
        self._hold_from_now(held.seconds, held.label)
        _app_ctx.ctx.scope_display_thread.render_held(
            lambda: self._show_saved_frame(
                image, frames_summed, frame_significant_bits, frame_white_bits, held=held
            ),
            category='frame_captured',
        )

    def _show_saved_frame(
        self, image, frames_summed, frame_significant_bits, frame_white_bits, *, held
    ):
        """Render a run's saved frame as a JPG save renders it and post it; on the display thread."""
        arr = image_utils.convert_sum_to_8bit(
            image, frames_summed, frame_significant_bits, white_bits=frame_white_bits
        )
        shape = arr.shape
        data = arr.tobytes()
        gen = self._current_generation()
        self.post_held_frame(
            lambda b=data, s=shape, g=gen: self.create_and_set_texture(
                b, s, generation=g, held=held
            )
        )

    def post_held_frame(self, show):
        """Post ``show``, which draws a held frame, to the UI thread; from any thread.

        A run's saved frame and post-processing's derived image are one
        state: each holds a whole frame's bytes, and a run captures faster
        than a held-up UI thread draws, so the newest waiting replaces the
        one before it.

        Args:
            show: Called with no arguments on the UI thread.
        """
        ScopeSession.post_state_to_ui((self, 'held_frame'), show)

    def hold_derived_image(self, image, significant_bits, *, held_s, label):
        """Show a derived post-processing image for ``held_s`` seconds in the central viewer.

        ``label`` is what the status line says is shown while it is held,
        None for an image the line does not name.

        This path is intentionally separate from the live-camera render loop
        and uses the same bounded display hold as a saved protocol frame, so
        a just-created output is visible before live frames resume.
        """
        if image is None or getattr(image, 'size', 0) == 0:
            return
        from ui.image_utils_kivy import image_to_texture

        display = image
        if display.dtype != np.uint8:
            display = image_utils.convert_to_8bit(display, significant_bits)
        self._hold_from_now(held_s, label)
        self.texture = image_to_texture(display)
        _app_ctx.ctx.viewer.show_drawn('bgr')
        self.canvas.ask_update()

    def _count_display_fps(self):
        """Record a live frame drawn (called on the main thread after its blit)."""
        now = time.monotonic()
        draws = self._display_draw_times
        draws.append(now)
        while draws and draws[0] < now - 1.0:
            draws.popleft()

    def display_fps(self) -> float:
        """The live frames drawn in the last second, counted when asked.

        Read from any thread: the window is copied before it is counted,
        because the main thread appends to it while it is read. A display
        paused or stalled has nothing in the window and reads 0.
        """
        since = time.monotonic() - 1.0
        return float(sum(1 for t in list(self._display_draw_times) if t >= since))
