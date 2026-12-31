# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The live camera image: a QOpenGLWidget that draws the newest delivered frame.

Where the frame comes from: ``scope.imaging.add_frame_listener``, a push:
the camera's delivery thread calls it once per stored frame with the shared,
read-only ``Frame`` record. A loop that polled ``imaging.buffered_image``
would convert each 12-bit frame to 8 bits on the CPU, copy it to bytes and
post the bytes to the UI thread, all in Python, holding the interpreter for
each step. Here the listener only keeps the record and asks
Qt for a repaint, a few microseconds of Python on the camera's thread
against its 24 ms budget; nothing polls. No frame is converted in Python
but for the bullseye map, which draws a new picture. The paint uploads the
frame's pixels to a texture (8-bit as R8, 12- or 16-bit in a uint16
container as R16), with the scale bar a
capture of the frame carries when the setting asks for it: the API draws it
into a copy (``imaging.pixels_with_scale_bar``), and otherwise hands back
the frame's own pixels. The fragment shader does what the Kivy path does on
the CPU or in its shader: the scale from the frame's significant bits to
full white, the black and white points (the live contrast stretch's,
computed on a sample of the frame), the channel's false color, the
crosshair, engineering mode's frame-validity dot. The interpreter is held for the listener and the paint's handful
of calls; the texture upload goes through ctypes, which lets go of it (see
``_upload``), and Qt's own drawing and the compositor run in C++ without it.

The repaint request is a queued signal, not a post to LVP's UI queue: what
crosses threads is "draw the newest frame", which the widget's ``update()``
coalesces by itself, and the frame record is read at the paint, so a paint
never shows an older frame than the newest stored. Events and states that
must run in order with other posts still go through the one queue, posted
with ``ScopeSession.post_to_ui`` or ``post_state_to_ui``.

What the Kivy display does that this one does not yet: a reduced preview
for slow GPUs (``preview_host_downscale``). There are no user flips or rotations
in the Kivy display to port: its only flip is the texture's row order, which
the quad's texture coordinates take here.
"""

from __future__ import annotations

import collections
import ctypes
import dataclasses
import logging
import sys
import threading
import time
from typing import TYPE_CHECKING

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, QTimer, Signal, Slot
from PySide6.QtGui import QMouseEvent, QOpenGLContext, QShowEvent, QSurfaceFormat, QWheelEvent
from PySide6.QtOpenGL import (
    QOpenGLBuffer,
    QOpenGLShader,
    QOpenGLShaderProgram,
    QOpenGLTexture,
    QOpenGLVertexArrayObject,
)
from PySide6.QtOpenGLWidgets import QOpenGLWidget

from _lumascope.modules import capture_overlays, channel_record, gui_logger, image_utils
from _lumascope.modules.config_helpers import FrameMark, FramesSince, StepTimes
from _lumascope.modules.contrast_stretcher import ContrastStretcher
from _lumascope.modules.scope_session import ScopeSession
from _lumascope.modules.scope_parts import Board
from qt import gestures
from qt.wheel import Notches

if TYPE_CHECKING:
    from lumascope import SettingsChanged, ShownChannel
    from _lumascope.drivers.camera import Frame

logger = logging.getLogger('LVP.qt.live_view')

# GL enums the paint passes by number, to QOpenGLFunctions and to the ctypes upload.
_GL_COLOR_BUFFER_BIT = 0x00004000
_GL_TRIANGLE_STRIP = 0x0005
_GL_FLOAT = 0x1406
_GL_VENDOR = 0x1F00
_GL_RENDERER = 0x1F01
_GL_VERSION = 0x1F02
_GL_TEXTURE_2D = 0x0DE1
_GL_RED = 0x1903
_GL_RGB = 0x1907
_GL_UNSIGNED_BYTE = 0x1401
_GL_UNSIGNED_SHORT = 0x1403
_GL_UNPACK_ALIGNMENT = 0x0CF5
_GL_UNPACK_ALIGNMENT_DEFAULT = 4


def _gl_function(context: QOpenGLContext, name: str, *argtypes) -> ctypes._CFuncPtr:
    """The context's ``name`` as a ctypes function, whose calls run with the interpreter lock let go."""
    address = context.getProcAddress(name.encode())
    if not address:
        raise RuntimeError(f"the live view's OpenGL context has no {name}")
    return ctypes.CFUNCTYPE(None, *argtypes)(address)


# Kivy's live stretch: the window of frames it averages over, and the
# percent of pixels clipped at each end.
_STRETCH = {'window_len': 3, 'bottom_pct': 0.3, 'top_pct': 0.3}
# The black and white points of a frame drawn unstretched.
_FULL_RANGE = (0.0, 1.0)

# The zoom range the Kivy viewer allows, and its wheel steps.
ZOOM_MIN = 1.0
ZOOM_MAX = 100.0
ZOOM_IN_STEP = 1.1
ZOOM_OUT_STEP = 0.8
# Ctrl+wheel focuses, as Kivy's viewer: the last notch's jog is sent once the
# wheel has rested this long, and a notch inside the inertia window after the
# one before scales the jog up, to at most twice.
SCROLL_Z_SETTLE_MS = 50
SCROLL_INERTIA_S = 0.15
SCROLL_SPEED_MAX = 2.0
# Kivy's 'ctrl' is the Control key on every platform; Qt on macOS names the
# Command key Control and the Control key Meta.
FOCUS_MODIFIER = (
    Qt.KeyboardModifier.MetaModifier
    if sys.platform == 'darwin'
    else Qt.KeyboardModifier.ControlModifier
)

# How many paints the latency figures are taken over, and how many the
# percentiles the session's metrics log are.
_LATENCY_WINDOW = 120
_INTERVAL_WINDOW = 600

# The frame-validity dot, in the view's own pixels at any zoom, as Kivy draws
# it at zoom 1: its radius, and its center's distance from the image's top and
# right edges.
VALIDITY_DOT_RADIUS_PX = 10
VALIDITY_DOT_MARGIN_PX = 20
_DOT_VALID = (0.0, 1.0, 0.0)
_DOT_SETTLING = (1.0, 0.0, 0.0)

_VERTEX_SHADER = """
#version 330 core
in vec2 position;
out vec2 uv;
uniform vec2 extent;
uniform vec2 offset;
void main() {
    // The quad is the image, corners at -1..1, row 0 at the top: the
    // frame's first row is the texture's first row, so v runs top-down.
    uv = vec2((position.x + 1.0) * 0.5, (1.0 - position.y) * 0.5);
    gl_Position = vec4(position * extent + offset, 0.0, 1.0);
}
"""

_FRAGMENT_SHADER = """
#version 330 core
in vec2 uv;
out vec4 fragment;
uniform sampler2D image;
uniform int layout_kind;      // 0 mono, 1 rgb
uniform float to_full_scale;  // container full scale over the frame's own
uniform float black;
uniform float white;
uniform vec3 color;          // the channel's shown color; gray is (1, 1, 1)
uniform bool crosshair;
uniform vec2 line_uv;         // one widget pixel, in texture coordinates
uniform float dot_radius;     // the validity dot's, in widget pixels; 0 draws none
uniform float dot_margin;     // its center from the image's top and right edges
uniform vec3 dot_color;
void main() {
    vec4 texel = texture(image, uv);
    vec3 rgb;
    if (layout_kind == 0) {
        float v = clamp((texel.r * to_full_scale - black) / (white - black), 0.0, 1.0);
        rgb = v * color;
    } else {
        rgb = texel.rgb;
    }
    if (crosshair) {
        // Kivy's crosshairs: a line through the center each way, and four
        // rings about it an eighth of the image's smaller side apart, in
        // image pixels, so they zoom with the image as Kivy's do.
        vec2 size = vec2(textureSize(image, 0));
        float r = length((uv - 0.5) * size);
        float spacing = min(size.x, size.y) / 8.0;
        float ring = clamp(round(r / spacing), 1.0, 4.0) * spacing;
        if (abs(uv.x - 0.5) < line_uv.x || abs(uv.y - 0.5) < line_uv.y
                || abs(r - ring) < line_uv.x * size.x) {
            rgb = mix(rgb, vec3(1.0), 0.6);
        }
    }
    vec2 from_corner = vec2(1.0 - uv.x, uv.y) / line_uv;
    if (distance(from_corner, vec2(dot_margin)) < dot_radius) {
        rgb = mix(rgb, dot_color, 0.8);
    }
    fragment = vec4(rgb, 1.0);
}
"""


# The OpenGL the live view's shaders are written for (``#version 330 core``):
# the version the window asks for, and the least it can draw with.
GL_VERSION_NEEDED = (3, 3)


def request_gl_format() -> None:
    """Ask for an OpenGL 3.3 core context with no multisampling; before the QApplication is built.

    No multisampling, as the Kivy host: the live image is a photograph with
    no aliased edges, and MSAA only adds GPU cost. A swap interval of 1 so
    a paint waits for the display's refresh rather than tearing.
    """
    fmt = QSurfaceFormat()
    fmt.setVersion(*GL_VERSION_NEEDED)
    fmt.setProfile(QSurfaceFormat.OpenGLContextProfile.CoreProfile)
    fmt.setSamples(0)
    fmt.setSwapInterval(1)
    QSurfaceFormat.setDefaultFormat(fmt)


@dataclasses.dataclass(frozen=True)
class LiveViewStats:
    """The live view's own figures, as of the call.

    Attributes:
        display_fps: New frames drawn in the last second.
        frames_drawn: New frames drawn since the view started.
        frames_heard: Frames the listener was handed since the view started.
        heard_to_paint_ms: The listener's hand-over to the start of the paint
            that drew the frame: (median, 95th percentile, maximum) over the
            last paints, or None before any.
        arrival_to_swap_ms: The frame's arrival at the driver
            (``Frame.arrived_ns``) to the swap of the paint that drew it,
            on the scope's steady clock: (median, 95th percentile, maximum),
            or None before any.
        paint_ms: The paint's own Python and GL calls, upload included:
            (median, 95th percentile, maximum), or None.
    """

    display_fps: float
    frames_drawn: int
    frames_heard: int
    heard_to_paint_ms: tuple[float, float, float] | None
    arrival_to_swap_ms: tuple[float, float, float] | None
    paint_ms: tuple[float, float, float] | None


def _spread(values: collections.deque) -> tuple[float, float, float] | None:
    if not values:
        return None
    ordered = sorted(values)
    return (
        ordered[len(ordered) // 2],
        ordered[min(len(ordered) - 1, int(len(ordered) * 0.95))],
        ordered[-1],
    )


class _NumberedTimes:
    """A step's times by the number of the paint or draw each is of, read as those past a number.

    The last ``_INTERVAL_WINDOW`` are kept for the percentiles. The longest
    past any number is kept however long ago: ``_longest`` holds only times
    no later one reached, longest first, so it stays a few entries long.
    """

    def __init__(self) -> None:
        self._last: collections.deque[tuple[int, float]] = collections.deque(
            maxlen=_INTERVAL_WINDOW
        )
        self._longest: collections.deque[tuple[int, float]] = collections.deque()

    def add(self, number: int, ms: float) -> None:
        self._last.append((number, ms))
        while self._longest and self._longest[-1][1] <= ms:
            self._longest.pop()
        self._longest.append((number, ms))

    def percentiles(self, past: int = 0) -> dict[str, float]:
        """``p50``, ``p95`` and ``p99`` of the ``n`` kept times past ``past``, and ``max`` of all of them; empty with none."""
        times = sorted(ms for number, ms in self._last if number > past)
        if not times:
            return {}

        def at(share: float) -> float:
            return times[min(len(times) - 1, int(len(times) * share))]

        return {
            'p50': at(0.50),
            'p95': at(0.95),
            'p99': at(0.99),
            'max': next(ms for number, ms in self._longest if number > past),
            'n': len(times),
        }

    def step(self, past: int) -> StepTimes | None:
        figures = self.percentiles(past)
        return StepTimes(figures['p50'], figures['max']) if figures else None


@dataclasses.dataclass(frozen=True)
class _Held:
    """A frame shown in place of the live view until ``until`` (monotonic s)."""

    image: np.ndarray
    white_bits: int
    channel: str | None
    until: float
    label: str | None
    # Counted per hold, so a hold replacing another is always uploaded:
    # the replaced one's id() may be the new one's.
    number: int


class LiveView(QOpenGLWidget):
    """The live image, zoomable and pannable, in the shown channel's color.

    ``start()`` subscribes to the camera's frames and ``stop()`` ends it;
    both on the UI thread. ``stats()`` is the benchmark's read.
    """

    # Emitted from the camera's thread; queued onto the UI thread's update().
    _repaint = Signal()
    # The sensor pixel under the cursor, or (-1, -1) off the image.
    cursorPixelChanged = Signal(int, int)
    # Where the image is drawn moved: a zoom, a pan, Fit, 1:1 or a new frame size.
    placementChanged = Signal()
    # The crosshairs came on or went off, whichever control asked.
    crosshairsChanged = Signal(bool)

    def __init__(self, session: ScopeSession, parent=None) -> None:
        super().__init__(parent)
        self._session = session
        self._scope = session.scope
        self.setMinimumSize(320, 240)
        self.setMouseTracking(True)
        self._repaint.connect(self.update, Qt.ConnectionType.QueuedConnection)
        self.frameSwapped.connect(self._swapped)

        # Written by the camera's thread, read by the paint: one reference
        # each, so a read sees a whole record.
        self._latest: Frame | None = None
        self._latest_heard_ns = 0
        # When the first repaint not yet painted was asked for, None with none
        # asked: one field, so a time is never read beside another ask's flag.
        self._asked_ns: int | None = None
        self._frames_heard = 0

        # The UI thread's own state.
        self._held: _Held | None = None
        self._holds_shown = 0
        # The person's Freeze, as Kivy's display pause: read by the camera's
        # thread, written here. The color the frozen picture keeps, as
        # Kivy's paused shader does through a channel switch.
        self._frozen = False
        self._frozen_color = channel_record.GRAY
        self._uploaded_key: object = None
        self._texture: QOpenGLTexture | None = None
        self._texture_shape: tuple = ()
        self._layout_kind = 0
        self._to_full_scale = 1.0
        self._image_wh = (0, 0)
        self._color = channel_record.GRAY
        # The black and white points of the frame in the texture, as
        # fractions of its full scale.
        self._black, self._white = _FULL_RANGE
        self._crosshair = False
        # Whether a frame counted as of the live frame drawn last, for the
        # validity dot; None when that was not in engineering mode.
        self._frame_counts: bool | None = None
        # Live contrast stretching: the person's choice, and the stretcher
        # while it is on. None while off, so turning it on starts a fresh
        # window of frames.
        self._stretcher: ContrastStretcher | None = None
        # The bullseye focus map, drawn in place of each live frame while on,
        # into one reused buffer.
        self._bullseye = False
        self._bullseye_buf: np.ndarray | None = None
        self._zoom = 1.0
        self._pan = QPointF(0.0, 0.0)  # in NDC units
        self._drag_from: QPointF | None = None
        self._cursor_fraction: tuple[float, float] | None = None
        # Ctrl+wheel's jog: the last notch's (steps, coarse), sent when the wheel rests.
        self._scroll_z_pending: tuple[float, bool] | None = None
        self._scroll_last_s = 0.0
        self._notches = Notches()
        self._scroll_z_settle = QTimer(self)
        self._scroll_z_settle.setSingleShot(True)
        self._scroll_z_settle.setInterval(SCROLL_Z_SETTLE_MS)
        self._scroll_z_settle.timeout.connect(self._flush_scroll_z)
        self._program: QOpenGLShaderProgram | None = None
        self._vao: QOpenGLVertexArrayObject | None = None
        self._vbo: QOpenGLBuffer | None = None
        self._tex_sub_image: ctypes._CFuncPtr | None = None
        self._generate_mipmap: ctypes._CFuncPtr | None = None
        self.gl_description: str = ''

        # Figures: draws in the last second, and the latency windows.
        self._draw_times: collections.deque = collections.deque()
        self._frames_drawn = 0
        self._heard_to_paint = collections.deque(maxlen=_LATENCY_WINDOW)
        self._arrival_to_swap = collections.deque(maxlen=_LATENCY_WINDOW)
        self._paint_ms = collections.deque(maxlen=_LATENCY_WINDOW)
        self._draw_intervals = _NumberedTimes()
        # When the last live frame was drawn, for the interval to the next;
        # None once live frames stopped being due (a held picture, a freeze,
        # the view hidden), so that time is not read as a slow frame.
        self._last_live_draw: float | None = None
        self._painted_arrival_ns: int | None = None
        # The asked paints that reached the screen, counted, and their steps.
        self._paints = 0
        self._wait_steps = _NumberedTimes()
        self._paint_steps = _NumberedTimes()
        self._swap_steps = _NumberedTimes()
        # The asked paint not yet handed to the screen, as (ready to paint,
        # begun, ended) in steady ns: a swap comes for every drawing of the
        # window, so it is taken once.
        self._painted: tuple[int, int, int] | None = None
        self._last_swapped_ns = 0
        self._figures_lock = threading.Lock()

    # ---- the camera's side ----

    def _on_frame(self, frame: Frame) -> None:
        """The frame listener, on the camera's delivery thread: keep the record, ask for one repaint.

        Frozen, the record is kept and no repaint asked, so the picture
        stays the last one drawn and the one drawn when let go is the newest.
        """
        self._latest = frame
        self._latest_heard_ns = self._session.host_steady_ns()
        self._frames_heard += 1
        if self._frozen:
            return
        if self._asked_ns is None:
            self._asked_ns = self._latest_heard_ns
            self._repaint.emit()

    # ---- lifecycle, on the UI thread ----

    def start(self) -> None:
        """Subscribe to the camera's frames and follow the shown channel's color."""
        self._session.add_shown_channel_listener(self._shown_channel_moved)
        self._session.add_settings_listener(self._settings_changed)
        self._follow_color()
        self.follow_camera()

    def follow_camera(self) -> None:
        """Listen to the camera while it is connected; called at start and by the window's readout tick.

        Whether the view is listening is the API's alone: the add is
        idempotent and the remove a no-op for a listener not added, so each
        tick asks again. A camera absent at bring-up or gone away, and a
        listener the API removed for raising or overrunning its budget, are
        listened to again at the next tick the camera is connected.
        """
        if Board.CAMERA not in self._scope.unconnected_parts:
            self._scope.imaging.add_frame_listener(self._on_frame, name='qt live view')
            gui_logger.display('LIVE_VIEW', 'live')
        else:
            self._scope.imaging.remove_frame_listener(self._on_frame)
            gui_logger.display('LIVE_VIEW', 'camera disconnected')

    def stop(self) -> None:
        """Unsubscribe from the camera and the session; before the session's shutdown."""
        self._session.remove_shown_channel_listener(self._shown_channel_moved)
        self._session.remove_settings_listener(self._settings_changed)
        self._scope.imaging.remove_frame_listener(self._on_frame)

    def release_gl(self) -> None:
        """Free the texture and buffers while the view's context still exists, made current to free them.

        Called by the host before it deletes the window, and as the context
        is about to go when a reparenting gives the widget a new one, whose
        ``initializeGL`` then builds them again and the next paint uploads
        the frame afresh. A texture still held when the interpreter ends is
        freed with no context, which the driver cannot do.
        """
        logger.info(
            f'[LVP Qt    ] live view GL released (texture held: {self._texture is not None})'
        )
        self.makeCurrent()
        self._uploaded_key = None
        self._texture_shape = ()
        if self._texture is not None:
            self._texture.destroy()
            self._texture = None
        if self._vbo is not None:
            self._vbo.destroy()
            self._vbo = None
        # The wrappers are the widget's children: deleted here, or each new
        # context's ``initializeGL`` would leave the last ones behind.
        if self._vao is not None:
            self._vao.destroy()
            self._vao.deleteLater()
            self._vao = None
        if self._program is not None:
            self._program.deleteLater()
            self._program = None
        self.doneCurrent()

    # ---- what is drawn ----

    def show_held(
        self,
        image: np.ndarray,
        white_bits: int,
        *,
        seconds: float,
        channel: str | None,
        label: str | None,
    ) -> None:
        """Show ``image`` in place of the live view for ``seconds``: a run's saved frame, a derived image.

        Args:
            image: Mono (H, W) uint8 or uint16, or (H, W, 3) uint8 in RGB order, as LVP
                holds every color image in memory.
            white_bits: The depth whose full scale is drawn white; a value past it is white.
            seconds: How long it stays before live frames are drawn again.
            channel: The channel a mono frame was taken for, drawn in that
                channel's color; None for a live-colored or a color image.
            label: What the status line says is shown while it is held
                (``named_hold``), as Kivy's named hold; None for none. A hold
                replaces the one before it, its label with it.
        """
        self._holds_shown += 1
        self._held = _Held(
            np.ascontiguousarray(image),
            white_bits,
            channel,
            time.monotonic() + seconds,
            label,
            self._holds_shown,
        )
        self.update()
        # The hold ends at a paint; with no live frame arriving to ask for
        # one, the hold asks at its own end.
        QTimer.singleShot(int(seconds * 1000) + 1, self, self.update)

    @property
    def named_hold(self) -> tuple[str, float] | None:
        """What a named hold holds and its seconds left, while it is in force; else None."""
        held = self._held
        if held is None or held.label is None:
            return None
        left_s = held.until - time.monotonic()
        if left_s <= 0:
            return None
        return held.label, left_s

    @property
    def frozen(self) -> bool:
        """Whether the person froze the live picture (Freeze)."""
        return self._frozen

    def set_frozen(self, frozen: bool) -> None:
        """Freeze the live picture on the frame drawn last, or let new frames be drawn again.

        The display's alone, as Kivy's Freeze: the LEDs, captures,
        recordings and runs carry on as they were. A frame held while
        frozen (a run's saved still) is drawn, and stays until the picture
        is let go, as nothing live replaces it. Let go, the newest frame is
        drawn, and the intervals between frames start over, so the freeze is
        not counted as a slow frame.
        """
        if frozen:
            self._frozen_color = self._color
        else:
            self._last_live_draw = None
        self._frozen = frozen
        self.update()

    def set_crosshairs(self, shown: bool) -> None:
        """Draw the crosshairs or not; the person's click is recorded by the control that asked."""
        if shown == self._crosshair:
            return
        self._crosshair = shown
        self.update()
        self.crosshairsChanged.emit(shown)

    def set_contrast_stretch(self, on: bool) -> None:
        """Stretch each live frame's contrast to its own range, as Kivy's Live Image Contrast Stretching."""
        self._stretcher = ContrastStretcher(**_STRETCH) if on else None
        self.update()

    def set_bullseye(self, shown: bool) -> None:
        """Draw the bullseye focus map in place of each live frame, as Kivy's Enable Bullseye Mode."""
        self._bullseye = shown
        self._uploaded_key = None
        self.update()

    @property
    def bullseye_shown(self) -> bool:
        """Whether the bullseye map is drawn, so a still asks for its marked copy as Kivy's does."""
        return self._bullseye

    def _drawn(
        self, image: np.ndarray, significant_bits: int, white_bits: int
    ) -> tuple[np.ndarray, int, tuple[float, float]]:
        """A live frame as it is drawn, with the depth it is white at and its black and white points: the bullseye map while on, else stretched while the setting is on and no run holds the scope.

        The bullseye map is the API's (``capture_overlays.transform_to_bullseye``)
        of the frame at 8 bits, RGB, so it is drawn untinted; Kivy draws no
        stretch under it. Kivy's stretch: one ``ContrastStretcher``'s window,
        off while a run, a home or a diagnostic holds the scope, so a run's
        frames are shown as they are saved. The frame is drawn as it is,
        the shader stretching it between the window's two points.
        """
        if self._bullseye:
            self._bullseye_buf = capture_overlays.transform_to_bullseye(
                image_utils.convert_to_8bit(image, significant_bits, white_bits=white_bits),
                out=self._bullseye_buf,
            )
            return self._bullseye_buf, 8, _FULL_RANGE
        stretcher = self._stretcher
        held = stretcher is not None and self._session.controls_lock.run_named is not None
        if stretcher is not None:
            gui_logger.display('LIVE_EQUALIZATION', 'off while the scope is held' if held else 'on')
        if stretcher is None or held:
            return image, white_bits, _FULL_RANGE
        full_scale = float((1 << white_bits) - 1)
        return image, white_bits, stretcher.window(image, full_scale)

    def _judge_validity(self) -> None:
        """Whether a frame arriving now counts, read as a new live frame is drawn and kept until the next."""
        if not self._session.engineering_mode:
            self._frame_counts = None
            return
        self._frame_counts = self._scope.imaging.changes_in_force()
        gui_logger.display('FRAME_VALID_DOT', 'valid' if self._frame_counts else 'settling')

    @property
    def crosshairs_shown(self) -> bool:
        """Whether the crosshairs are drawn, so a still asks for its marked copy as Kivy's does."""
        return self._crosshair

    def fit(self) -> None:
        """Show the whole image, centered."""
        self._zoom = 1.0
        self._pan = QPointF(0.0, 0.0)
        gui_logger.display('VIEW_ZOOM', 'fit')
        self.placementChanged.emit()
        self.update()

    def one_to_one(self) -> None:
        """Show one camera pixel on one screen pixel, centered; nothing before a frame is drawn.

        At zoom 1 the image is fitted whole; the zoom that makes it 1:1 is the
        image's width over the width it is fitted to, in the screen's device
        pixels, as Kivy's ``one2one_image``. An image smaller than the view is
        shown smaller than fitted.
        """
        width, height = self._image_wh
        if width == 0 or height == 0 or self.width() == 0 or self.height() == 0:
            return
        fitted_width = min(self.width(), self.height() * width / height)
        self._zoom = width / (fitted_width * self.devicePixelRatioF())
        self._pan = QPointF(0.0, 0.0)
        gui_logger.display('VIEW_ZOOM', 'one-to-one')
        self.placementChanged.emit()
        self.update()

    @property
    def zoom(self) -> float:
        return self._zoom

    def image_rect(self) -> QRectF:
        """Where the image is drawn, in this widget's pixels from its top left, after the zoom and pan; the whole widget before a frame."""
        extent_x, extent_y = self._extent()
        width, height = self.width(), self.height()
        left = (self._pan.x() - extent_x + 1.0) / 2.0 * width
        top = (1.0 - (self._pan.y() + extent_y)) / 2.0 * height
        return QRectF(left, top, extent_x * width, extent_y * height)

    @property
    def image_size(self) -> tuple[int, int]:
        """The (width, height) of the frame drawn last, in sensor pixels; (0, 0) before one."""
        return self._image_wh

    @property
    def shown_frame_seq(self) -> int | None:
        """The ``seq`` of the live frame the view's picture holds; None while a held frame, or nothing, is drawn.

        Read on the UI thread; after ``frameSwapped``, the frame that swap
        put on the screen. Frozen, it stays the frame drawn last.
        """
        key = self._uploaded_key
        return key[1] if isinstance(key, tuple) and key[0] == 'live' else None

    @property
    def cursor_fraction(self) -> tuple[float, float] | None:
        """The cursor as fractions of the shown frame, row 0 at the top; None off the image."""
        return self._cursor_fraction

    def stats(self) -> LiveViewStats:
        """The view's figures now; from any thread."""
        with self._figures_lock:
            since = time.monotonic() - 1.0
            return LiveViewStats(
                display_fps=float(sum(1 for t in list(self._draw_times) if t >= since)),
                frames_drawn=self._frames_drawn,
                frames_heard=self._frames_heard,
                heard_to_paint_ms=_spread(self._heard_to_paint),
                arrival_to_swap_ms=_spread(self._arrival_to_swap),
                paint_ms=_spread(self._paint_ms),
            )

    def last_frame_description(self) -> dict | None:
        """The newest delivered frame's shape, type, depth and brightest and mean value; None before one.

        Reads the whole frame: for a check or a benchmark's record, never per frame.
        """
        frame = self._latest
        if frame is None:
            return None
        image = frame.image
        return {
            'shape': list(image.shape),
            'dtype': image.dtype.str,
            'significant_bits': frame.significant_bits,
            'max': int(image.max()),
            'mean': float(image.mean()),
            'seq': frame.seq,
        }

    def display_fps(self) -> float:
        """New frames drawn in the last second (``DisplayRates``, for the session's metrics)."""
        return self.stats().display_fps

    def frame_interval_percentiles_ms(self) -> dict[str, float]:
        """The intervals between drawn frames since the view started, ``p50``, ``p95``, ``p99``, ``max`` and ``n`` (``DisplayRates``)."""
        with self._figures_lock:
            return self._draw_intervals.percentiles()

    def frames_since(self, mark: FrameMark | None) -> FramesSince:
        """What was painted since the reading that answered ``mark``, and where each paint's time went (``DisplayRates``); from any thread."""
        since = mark or FrameMark(paints=0, live_draws=0)
        with self._figures_lock:
            return FramesSince(
                mark=FrameMark(paints=self._paints, live_draws=self._frames_drawn),
                paints=self._paints - since.paints,
                wait=self._wait_steps.step(since.paints),
                paint=self._paint_steps.step(since.paints),
                swap=self._swap_steps.step(since.paints),
                intervals_ms=self._draw_intervals.percentiles(since.live_draws),
            )

    # ---- color ----

    def _shown_channel_moved(self, shown: ShownChannel) -> None:
        ScopeSession.post_state_to_ui((self, 'color'), lambda: self._follow_color())

    def _settings_changed(self, changed: SettingsChanged) -> None:
        ScopeSession.post_state_to_ui((self, 'color'), lambda: self._follow_color())

    def _follow_color(self) -> None:
        """Draw live frames in the shown channel's color: its display color with false color on, gray without."""
        channel = self._session.shown_channel.channel
        self._color = self._color_of(channel)
        gui_logger.display('VIEW_FALSE_COLOR', channel_record.format_display_color(self._color))
        self.update()

    def _color_of(self, channel: str) -> tuple[float, float, float]:
        false_color = self._session.channel_settings(channel).false_color
        return channel_record.shown_color(channel, false_color, self._session.channel_colors)

    # ---- GL ----

    def initializeGL(self) -> None:
        context = QOpenGLContext.currentContext()
        context.aboutToBeDestroyed.connect(self.release_gl)
        gl = context.functions()
        fmt = context.format()
        self.gl_description = (
            f'OpenGL {fmt.majorVersion()}.{fmt.minorVersion()} '
            f'{gl.glGetString(_GL_VERSION)} | {gl.glGetString(_GL_VENDOR)} | '
            f'{gl.glGetString(_GL_RENDERER)}'
        )
        logger.info(f'[LVP Qt    ] live view context: {self.gl_description}')
        self._tex_sub_image = _gl_function(
            context,
            'glTexSubImage2D',
            ctypes.c_uint,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_uint,
            ctypes.c_uint,
            ctypes.c_void_p,
        )
        self._generate_mipmap = _gl_function(context, 'glGenerateMipmap', ctypes.c_uint)

        program = QOpenGLShaderProgram(self)
        if not program.addShaderFromSourceCode(QOpenGLShader.ShaderTypeBit.Vertex, _VERTEX_SHADER):
            raise RuntimeError(f'live view vertex shader: {program.log()}')
        if not program.addShaderFromSourceCode(
            QOpenGLShader.ShaderTypeBit.Fragment, _FRAGMENT_SHADER
        ):
            raise RuntimeError(f'live view fragment shader: {program.log()}')
        if not program.link():
            raise RuntimeError(f'live view shader link: {program.log()}')
        self._program = program

        self._vao = QOpenGLVertexArrayObject(self)
        self._vao.create()
        self._vao.bind()
        corners = np.array([-1, -1, 1, -1, -1, 1, 1, 1], dtype=np.float32)
        self._vbo = QOpenGLBuffer(QOpenGLBuffer.Type.VertexBuffer)
        self._vbo.create()
        self._vbo.bind()
        self._vbo.allocate(corners.tobytes(), corners.nbytes)
        program.bind()
        location = program.attributeLocation('position')
        program.enableAttributeArray(location)
        program.setAttributeBuffer(location, _GL_FLOAT, 0, 2, 0)
        program.release()
        self._vbo.release()
        self._vao.release()

    def _texture_for(self, image: np.ndarray) -> QOpenGLTexture:
        """The texture ``image`` is uploaded into: kept while its shape and type stay, else made anew."""
        shape = (image.shape, image.dtype.str)
        if self._texture is not None and self._texture_shape == shape:
            return self._texture
        if self._texture is not None:
            self._texture.destroy()
        height, width = image.shape[:2]
        texture = QOpenGLTexture(QOpenGLTexture.Target.Target2D)
        if image.ndim == 3:
            texture.setFormat(QOpenGLTexture.TextureFormat.RGB8_UNorm)
        elif image.dtype == np.uint16:
            texture.setFormat(QOpenGLTexture.TextureFormat.R16_UNorm)
        else:
            texture.setFormat(QOpenGLTexture.TextureFormat.R8_UNorm)
        texture.setSize(width, height)
        # A frame larger than the view is minified through mipmaps, as the
        # Kivy texture is, so it does not alias; color images (a bullseye
        # map) keep exact pixels.
        if image.ndim == 3:
            texture.setMipLevels(1)
            texture.setMinMagFilters(QOpenGLTexture.Filter.Nearest, QOpenGLTexture.Filter.Nearest)
        else:
            texture.setMipLevels(texture.maximumMipLevels())
            texture.setMinMagFilters(
                QOpenGLTexture.Filter.LinearMipMapLinear, QOpenGLTexture.Filter.Linear
            )
        texture.setWrapMode(QOpenGLTexture.WrapMode.ClampToEdge)
        texture.allocateStorage()
        self._texture = texture
        self._texture_shape = shape
        return texture

    def _upload(self, image: np.ndarray, white_bits: int) -> None:
        """Copy ``image`` into the texture and rebuild its mipmaps, with the interpreter free for both calls.

        The two GL calls go through ctypes, not ``QOpenGLTexture.setData``:
        PySide6 keeps the interpreter lock for the whole of a wrapped C++
        call, and the copy of a full frame into the driver is milliseconds
        (``qt/bench/upload_gil.py`` measures each path), during which every
        other Python thread, the camera's among them, would wait. A ctypes
        foreign call lets go of the lock for its length. ``image`` is held by
        this frame's reference until the call returns, and the driver has
        copied the pixels by then.
        """
        texture = self._texture_for(image)
        height, width = image.shape[:2]
        if image.ndim == 3:
            pixel_format, pixel_type = _GL_RGB, _GL_UNSIGNED_BYTE
            self._to_full_scale = 1.0
        elif image.dtype == np.uint16:
            pixel_format, pixel_type = _GL_RED, _GL_UNSIGNED_SHORT
            self._to_full_scale = 65535.0 / float((1 << white_bits) - 1)
        else:
            pixel_format, pixel_type = _GL_RED, _GL_UNSIGNED_BYTE
            self._to_full_scale = 255.0 / float((1 << white_bits) - 1)
        gl = QOpenGLContext.currentContext().functions()
        texture.bind()
        gl.glPixelStorei(_GL_UNPACK_ALIGNMENT, 1)
        self._tex_sub_image(
            _GL_TEXTURE_2D, 0, 0, 0, width, height, pixel_format, pixel_type, image.ctypes.data
        )
        gl.glPixelStorei(_GL_UNPACK_ALIGNMENT, _GL_UNPACK_ALIGNMENT_DEFAULT)
        if texture.mipLevels() > 1:
            self._generate_mipmap(_GL_TEXTURE_2D)
        texture.release()
        if (width, height) != self._image_wh:
            self._image_wh = (width, height)
            self.placementChanged.emit()

    def _extent(self) -> tuple[float, float]:
        """The image's half-size in NDC at this zoom: contain-fit in the widget."""
        width, height = self._image_wh
        if width == 0 or height == 0 or self.width() == 0 or self.height() == 0:
            return 1.0, 1.0
        view_aspect = self.width() / self.height()
        image_aspect = width / height
        if image_aspect > view_aspect:
            return self._zoom, self._zoom * view_aspect / image_aspect
        return self._zoom * image_aspect / view_aspect, self._zoom

    def showEvent(self, event: QShowEvent) -> None:
        # An ask made while hidden waited for the person, not for the thread.
        self._asked_ns = None
        self._last_live_draw = None
        super().showEvent(event)

    def paintGL(self) -> None:
        # The ask first, so it is never later than the paint that answers it.
        asked_ns, self._asked_ns = self._asked_ns, None
        begun = self._session.host_steady_ns()
        frame = self._latest
        heard_ns = self._latest_heard_ns

        held = self._held
        if held is not None and not self._frozen and time.monotonic() >= held.until:
            self._held = held = None
        drew_live = False
        if held is not None:
            self._last_live_draw = None
            key = ('held', held.number)
            if key != self._uploaded_key:
                self._upload(held.image, held.white_bits)
                self._black, self._white = _FULL_RANGE
                self._uploaded_key = key
                self._layout_kind = 1 if held.image.ndim == 3 else 0
            color = self._color_of(held.channel) if held.channel is not None else self._color
        elif frame is not None and self._frozen:
            # The texture holds the frame drawn last; nothing new is uploaded.
            color = self._frozen_color
        elif frame is not None:
            key = ('live', frame.seq)
            if key != self._uploaded_key:
                # The bar a capture of this frame carries, when the setting
                # asks for it; the frame's own pixels otherwise, which can be
                # a non-contiguous view.
                image = self._scope.imaging.pixels_with_scale_bar(frame)
                image, white_bits, points = self._drawn(
                    image, frame.significant_bits, frame.white_bits
                )
                if not image.flags.c_contiguous:
                    image = np.ascontiguousarray(image)
                self._upload(image, white_bits)
                self._black, self._white = points
                self._uploaded_key = key
                self._layout_kind = 1 if image.ndim == 3 else 0
                self._judge_validity()
                drew_live = True
            color = self._color
        else:
            color = self._color

        gl = QOpenGLContext.currentContext().functions()
        gl.glClearColor(0.0, 0.0, 0.0, 1.0)
        gl.glClear(_GL_COLOR_BUFFER_BIT)
        if self._texture is not None and self._program is not None:
            extent_x, extent_y = self._extent()
            program = self._program
            program.bind()
            self._texture.bind(0)
            program.setUniformValue1i(program.uniformLocation('image'), 0)
            program.setUniformValue1i(program.uniformLocation('layout_kind'), self._layout_kind)
            program.setUniformValue1f(program.uniformLocation('to_full_scale'), self._to_full_scale)
            program.setUniformValue1f(program.uniformLocation('black'), self._black)
            program.setUniformValue1f(program.uniformLocation('white'), self._white)
            program.setUniformValue(program.uniformLocation('color'), *color)
            program.setUniformValue1i(program.uniformLocation('crosshair'), int(self._crosshair))
            ratio = self.devicePixelRatioF()
            program.setUniformValue(
                program.uniformLocation('line_uv'),
                1.0 / max(1.0, extent_x * self.width() * ratio),
                1.0 / max(1.0, extent_y * self.height() * ratio),
            )
            # No dot on a held picture: it is no frame arriving now.
            counts = self._frame_counts if held is None else None
            radius = 0.0 if counts is None else VALIDITY_DOT_RADIUS_PX * ratio
            program.setUniformValue1f(program.uniformLocation('dot_radius'), radius)
            program.setUniformValue1f(
                program.uniformLocation('dot_margin'), VALIDITY_DOT_MARGIN_PX * ratio
            )
            program.setUniformValue(
                program.uniformLocation('dot_color'), *(_DOT_VALID if counts else _DOT_SETTLING)
            )
            program.setUniformValue(program.uniformLocation('extent'), extent_x, extent_y)
            program.setUniformValue(program.uniformLocation('offset'), self._pan.x(), self._pan.y())
            self._vao.bind()
            gl.glDrawArrays(_GL_TRIANGLE_STRIP, 0, 4)
            self._vao.release()
            self._texture.release()
            program.release()

        ended = self._session.host_steady_ns()
        # From the last swap where that is later: a frame that arrives during
        # a paint asks at once, and that paint and swap are not its wait.
        self._painted = (
            None if asked_ns is None else (max(asked_ns, self._last_swapped_ns), begun, ended)
        )
        with self._figures_lock:
            self._paint_ms.append((ended - begun) / 1e6)
            if drew_live:
                self._frames_drawn += 1
                now = time.monotonic()
                if self._last_live_draw is not None:
                    self._draw_intervals.add(
                        self._frames_drawn, (now - self._last_live_draw) * 1000.0
                    )
                self._last_live_draw = now
                self._draw_times.append(now)
                while self._draw_times and self._draw_times[0] < now - 1.0:
                    self._draw_times.popleft()
                self._heard_to_paint.append((begun - heard_ns) / 1e6)
                self._painted_arrival_ns = frame.arrived_ns
            else:
                self._painted_arrival_ns = None

    @Slot()
    def _swapped(self) -> None:
        """The window reached the screen: the steps of the paint it carried, and the arrival-to-swap figure of the live frame drawn."""
        swapped = self._last_swapped_ns = self._session.host_steady_ns()
        painted, self._painted = self._painted, None
        arrived, self._painted_arrival_ns = self._painted_arrival_ns, None
        with self._figures_lock:
            if arrived is not None:
                self._arrival_to_swap.append((swapped - arrived) / 1e6)
            if painted is not None:
                ready, begun, ended = painted
                self._paints += 1
                self._wait_steps.add(self._paints, (begun - ready) / 1e6)
                self._paint_steps.add(self._paints, (ended - begun) / 1e6)
                self._swap_steps.add(self._paints, (swapped - ended) / 1e6)

    def resizeGL(self, w: int, h: int) -> None:
        gui_logger.display('LIVE_VIEW_SIZE', f'{w}x{h}')

    # ---- zoom, pan and the cursor ----

    def _to_ndc(self, point: QPointF) -> QPointF:
        return QPointF(
            2.0 * point.x() / max(1, self.width()) - 1.0,
            1.0 - 2.0 * point.y() / max(1, self.height()),
        )

    def wheelEvent(self, event: QWheelEvent) -> None:
        notches = self._notches.read(event)
        if notches == 0:
            return
        if event.modifiers() & FOCUS_MODIFIER:
            self._scroll_focus(
                notches > 0, bool(event.modifiers() & Qt.KeyboardModifier.ShiftModifier)
            )
            return
        # The wheel zooms about the cursor, a step per notch.
        at = self._to_ndc(event.position())
        for _ in range(abs(notches)):
            self._zoom_about(at, notches > 0)

    def zoom_step(self, zoom_in: bool) -> None:
        """One wheel notch of zoom, in or out, about the view's center: the zoom keys'."""
        self._zoom_about(QPointF(0.0, 0.0), zoom_in)

    def _zoom_about(self, point: QPointF, zoom_in: bool) -> None:
        """One step of zoom within its range, the image point at ``point`` (NDC) staying there."""
        factor = ZOOM_IN_STEP if zoom_in else ZOOM_OUT_STEP
        zoom = min(ZOOM_MAX, max(ZOOM_MIN, self._zoom * factor))
        if zoom == self._zoom:
            return
        scale = zoom / self._zoom
        self._pan = QPointF(
            point.x() - (point.x() - self._pan.x()) * scale,
            point.y() - (point.y() - self._pan.y()) * scale,
        )
        if zoom == ZOOM_MIN:
            self._pan = QPointF(0.0, 0.0)
        self._zoom = zoom
        gui_logger.display('VIEW_ZOOM', f'{zoom:.2f}')
        self.placementChanged.emit()
        self.update()

    def _scroll_focus(self, up: bool, coarse: bool) -> None:
        """Ctrl+wheel: jog Z by the last notch, once the wheel rests; not offered without a Z motor.

        Only the last notch's jog is sent, never a sum, so nothing is left
        to move once the person stops and a turn back takes effect at once.
        A notch soon after the one before is a faster scroll and jogs
        further, up to twice. The step is the objective's, asked when the
        jog is sent, where an unknown objective is refused as the jog
        buttons' is.
        """
        if not self._scope.capabilities.has_focus:
            return
        now = time.monotonic()
        since = now - self._scroll_last_s
        self._scroll_last_s = now
        speed = (
            min(SCROLL_SPEED_MAX, SCROLL_INERTIA_S / since) if 0 < since < SCROLL_INERTIA_S else 1.0
        )
        self._scroll_z_pending = (speed if up else -speed, coarse)
        self._scroll_z_settle.start()

    def _flush_scroll_z(self) -> None:
        pending, self._scroll_z_pending = self._scroll_z_pending, None
        if pending is None:
            return
        steps, coarse = pending
        # Recorded where the settled wheel becomes a request, once per jog
        # sent, so a Z move in the log has the gesture that asked for it.
        gui_logger.button('SCROLL_FOCUS', f'{steps:+.2f} steps, {"coarse" if coarse else "fine"}')
        gestures.jog(self._session, 'Z', steps, coarse)

    def _fraction_at(self, point: QPointF) -> tuple[float, float] | None:
        """Where ``point`` falls on the shown image, as fractions from its top left; None off it or before a frame."""
        here = self._to_ndc(point)
        extent_x, extent_y = self._extent()
        fx = (here.x() - self._pan.x() + extent_x) / (2.0 * extent_x)
        fy = 1.0 - (here.y() - self._pan.y() + extent_y) / (2.0 * extent_y)
        width, _height = self._image_wh
        if width > 0 and 0.0 <= fx <= 1.0 and 0.0 <= fy <= 1.0:
            return fx, fy
        return None

    def _center_on(self, point: QPointF) -> None:
        """A right click: center the stage on the point clicked, as Kivy's; not offered without XY or while locked."""
        session = self._session
        if not gestures.xy_gestures_offered(session):
            gui_logger.button(
                'SCOPE_CLICK_TO_CENTER', 'unavailable: no XY stage or controls locked'
            )
            return
        at = self._fraction_at(point)
        if at is None:
            return
        x_fraction, y_fraction = at
        gui_logger.button(
            'SCOPE_CLICK_TO_CENTER', f'x_fraction={x_fraction:.4f} y_fraction={y_fraction:.4f}'
        )
        motion = self._scope.motion
        gestures.submit_move(
            session, 'SCOPE_CLICK_TO_CENTER', lambda: motion.start_center_on(x_fraction, y_fraction)
        )

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._drag_from = self._to_ndc(event.position())
        elif event.button() == Qt.MouseButton.RightButton:
            self._center_on(event.position())

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if self._drag_from is not None:
            gui_logger.display('VIEW_PAN', f'{self._pan.x():.3f},{self._pan.y():.3f}')
        self._drag_from = None

    def mouseDoubleClickEvent(self, event: QMouseEvent) -> None:
        self.fit()

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        here = self._to_ndc(event.position())
        if self._drag_from is not None and self._zoom > ZOOM_MIN:
            self._pan = QPointF(
                self._pan.x() + here.x() - self._drag_from.x(),
                self._pan.y() + here.y() - self._drag_from.y(),
            )
            self._drag_from = here
            self.placementChanged.emit()
            self.update()
        at = self._fraction_at(event.position())
        width, height = self._image_wh
        if at is not None:
            fx, fy = at
            self._cursor_fraction = at
            self.cursorPixelChanged.emit(
                min(int(fx * width), width - 1), min(int(fy * height), height - 1)
            )
        else:
            self._cursor_fraction = None
            self.cursorPixelChanged.emit(-1, -1)

    def leaveEvent(self, event) -> None:
        self._cursor_fraction = None
        self.cursorPixelChanged.emit(-1, -1)
