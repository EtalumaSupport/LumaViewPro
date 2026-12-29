# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""
Simulated Camera -- drop-in replacement for PylonCamera / IDSCamera.

No camera hardware required. Generates synthetic images, tracks all
camera state (exposure, gain, binning, frame size, pixel format), and
supports the full Camera ABC interface.
"""

import collections
import dataclasses
from dataclasses import dataclass
import math
import threading
import time
import random
from collections.abc import Callable, Mapping
from typing import ClassVar

import cv2
import numpy as np

from _lumascope.lib.log_helpers import log_camera_event
from _lumascope.drivers import host_clock
from _lumascope.drivers.camera import (
    AutoGainProfile,
    NOTHING_OWED,
    Camera,
    CameraNodeValue,
    FrameGrid,
    HandOver,
    ImageHandlerBase,
    copy_oriented,
    link_info,
    orientation_owed,
    sum_of_averaged,
)
from _lumascope.drivers.camera_profiles import simulated_profile
from _lumascope.drivers.exceptions import (
    CameraNoAnswerError,
    CameraReadFailedError,
    CameraSetupFailedError,
    CameraStreamStartFailedError,
    CameraStreamStopFailedError,
    CameraWriteFailedError,
    HardwareError,
    _PartAbsentError,
)
from _lumascope.drivers.registry import camera_registry
from _lumascope.drivers.simulated_specimen import (
    DRIFT_STEPS,
    UNNAMED_LIGHT,
    Form,
    ImageSlide,
    NOMINAL_UM_PER_PX,
    Lit,
    RonchiRuling,
    Slide,
    defocus_blur_um,
    in_focus,
    light_by_form,
    the_slide,
)

# camera.log hookup: simulator records the same per-driver SDK-call
# trace that real drivers (pyloncamera/idscamera/fx2driver) write, so
# sim-mode runs produce a populated logs/camera.log for verification.
from _lumascope.lib.log_helpers import camera_logger as _cam_log
from _lumascope.lib.log_helpers import VERBOSE


@dataclass(frozen=True)
class SimulatedStall:
    """A stall of one part of a simulated scope: when it begins and how long it lasts.

    Built where it is asked for (a launch argument, a test), so a stall that
    cannot happen is refused there.

    Attributes:
        after_s: Seconds from the moment it is applied until the stall begins.
        for_s: How long the stall lasts, in seconds.

    Raises:
        ValueError: ``after_s`` is negative or ``for_s`` is not positive,
            either NaN included.
    """

    after_s: float
    for_s: float

    def __post_init__(self):
        # Asked as what holds, so a NaN, which fails every comparison, fails it.
        if not (self.after_s >= 0 and self.for_s > 0):
            raise ValueError(
                f'a stall starts at 0 s or later and lasts more than 0 s; got '
                f'after_s={self.after_s}, for_s={self.for_s}'
            )


# The LED current a camera built with no scope around it is lit at.
REFERENCE_ILLUMINATION_MA = 10.0

# The light per mA-second at unity gain when no scope says which layer
# is lit: it puts the camera's own defaults (10 ms, 1 dB, the reference
# current) at brightness 1.0, the specimen at its own grey levels.
UNWIRED_LIGHT_PER_MA_S = 1.0 / (0.010 * 10.0 ** (1.0 / 20.0) * REFERENCE_ILLUMINATION_MA)


@dataclass(frozen=True)
class SensorExposure:
    """What one simulated frame was exposed under: the settings the sensor
    applied when its exposure started, which is what its pixels show.

    A write reaches the camera's register at once -- the frame's chunk
    reports the register -- but a frame already started comes out under the
    settings it started with. This record is that difference made
    readable: a frame's chunk can name the new gain while this names the
    gain its pixels were made at.

    Attributes:
        frame_id: The camera's frame counter, as the frame's ``FrameID``
            chunk carries it.
        started_ticks: The camera's clock when the exposure started, as the
            frame's ``Timestamp`` chunk carries it.
        exposure_ms: The exposure applied.
        gain_db: The gain applied.
        black_level: The black level applied.
        illumination_ma: The LED current lighting the sample, summed over
            the lit addresses; 0 for an unlit field.
        light: The light on the sample per second of exposure at unity
            gain: every lit channel's and the light from outside the scope;
            0 for an unlit field. In the simulator's own scale: the exposure
            in s, times the gain as a factor, times this is the frame's
            brightness, 1.0 the specimen at its own gray levels.
        light_by_channel: The light each lit channel puts on the sample per
            second of exposure at unity gain: each of its lit addresses'
            current times its layer's light per mA-second, summed, keyed by
            the channel's name and whether its field is bright;
            ``UNNAMED_LIGHT`` keys the light of a camera with no scope
            around it, which names no channel. Empty for an unlit field.
            Not published: what a slide drawn per channel or per field
            reads.
        outside_light_ma: The light from outside the scope on the sample,
            as the camera's reference LED lit at this current would make
            it; 0 when there is none (``SimulationAPI.light_outside``).
        x_um: The stage's X when the exposure started; None on a scope
            with no X axis.
        y_um: The stage's Y, likewise.
        z_um: Z when the exposure started; None on a scope with no focus axis.
        z_end_um: Z when the exposure ended (the next frame's start, or the
            frame's own end when the host started the next one late); None
            until then, and on a scope with no focus axis.
        numerical_aperture: The numerical aperture of the objective the
            frame was focused through; None when no objective is known.
        pixel_size_um: The objective's image scale the frame was drawn at,
            micrometers of stage per sensor pixel at binning 1; None when no
            objective or no optics are known, and the frame is drawn at the
            scene's nominal scale.
    """

    frame_id: int
    started_ticks: int
    exposure_ms: float
    gain_db: float
    black_level: float
    illumination_ma: float
    light_by_channel: Mapping[Lit, float]
    outside_light_ma: float
    x_um: float | None
    y_um: float | None
    z_um: float | None
    z_end_um: float | None
    numerical_aperture: float | None
    pixel_size_um: float | None
    # Derived as the record is built, never given, so it cannot disagree
    # with the light it sums.
    light: float = dataclasses.field(init=False)

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            'light',
            sum(self.light_by_channel.values()) + self.outside_light_ma * UNWIRED_LIGHT_PER_MA_S,
        )


@dataclass(frozen=True)
class _DrawingRegisters:
    """The registers a frame's drawing reads, as they stood when the frame was handed over.

    The drawing runs on the delivery thread, after the frame is numbered and
    off the camera's lock, so a register written meanwhile -- the test
    pattern and the focal plane can be written while streaming -- never
    reaches a frame numbered before the write.

    Attributes:
        height: The frame's height in post-binning pixels.
        width: The frame's width in post-binning pixels.
        pixel_format: The format the frame is drawn in.
        binning: The binning it is drawn at.
        binning_mode: How the sensor combines a binned block's pixels:
            ``'Sum'`` or ``'Average'``, the first mode its profile lists.
        averaged_pixels: How many sensor pixels each drawn pixel averages,
            which the driver's copy multiplies back
            (``Camera.averaged_pixels``).
        test_pattern: What it shows (``set_test_pattern``).
        focal_z_um: Where the sample is in focus (``set_focal_z``).
        reverse_rows: The sensor reverses its rows at readout (``ReverseY``).
        reverse_columns: The sensor reverses its columns at readout
            (``ReverseX``).
    """

    height: int
    width: int
    pixel_format: str
    binning: int
    binning_mode: str
    averaged_pixels: int
    test_pattern: str
    focal_z_um: float
    reverse_rows: bool
    reverse_columns: bool

    @property
    def signal_per_pixel(self) -> int:
        """How many sensor pixels' signal one binned pixel carries: the whole
        block's when the sensor sums it, one pixel's when it averages it."""
        return {'Sum': self.binning * self.binning, 'Average': 1}[self.binning_mode]

    @property
    def sensor_bits(self) -> int:
        """The depth the frame leaves the sensor at. One averaged and delivered
        in 8 bits leaves it at 10, as an IDS U3-34L's does, so the average
        keeps the steps its multiply brings back."""
        if self.pixel_format == 'Mono12':
            return 12
        return 10 if self.pixel_format == 'Mono10' or self.averaged_pixels > 1 else 8


@dataclass(frozen=True)
class SimulatedReverseNode:
    """One of the simulated sensor's reverse nodes (``ReverseY``, ``ReverseX``), as a body has it.

    A body that lacks the node is declared None in its place
    (``SimulatedCamera.REVERSE_NODES``).

    Attributes:
        writable: The camera takes a write of it; False is a read-only node.
        value: What it holds before connect writes it.
        fails: None, or how the connect-time orientation meets it failing:
            ``'read'``, its read raises; ``'access'``, the ask whether it is
            writable raises; ``'write'``, its write raises; ``'not_taken'``,
            its write answers and the node keeps its value.
    """

    writable: bool = True
    value: bool = False
    fails: str | None = None


# A frame the sensor has numbered, on its way to the delivery thread: the
# handler that numbered it, its hand-over, what it was exposed under, the
# registers it is drawn from, its depth, and its chunks.
_Numbered = tuple[
    ImageHandlerBase, HandOver, SensorExposure, _DrawingRegisters, int, dict[str, int | float]
]


class _Stream:
    """One start-to-stop of a simulated camera's stream: its stop, its two
    threads, and the numbered frames between them.

    Each start makes its own, so a stop ends only the stream it was made
    for: a stream stopped and restarted from a frame callback, on the
    delivery thread, leaves the old stream's threads to end on its event
    while the new stream runs, and a drawing that outlives the stop's join
    stores nothing.
    """

    # Numbered frames waiting to be drawn. Past it the oldest is dropped, its
    # number left unused, as a camera's buffer pool overwrites a buffer the
    # host has not taken: a delivery that falls behind drops frames and
    # never holds back the sensor.
    QUEUE_FRAMES = 2

    def __init__(self) -> None:
        self.stop = threading.Event()
        self.threads: tuple[threading.Thread, ...] = ()
        self._numbered: collections.deque[_Numbered] = collections.deque(maxlen=self.QUEUE_FRAMES)
        self._ready = threading.Condition()

    def put(self, numbered: _Numbered) -> None:
        """Queue a numbered frame for the delivery thread, dropping the oldest past the bound."""
        with self._ready:
            self._numbered.append(numbered)
            self._ready.notify()

    def take(self) -> _Numbered | None:
        """The oldest numbered frame, waiting for one; None once the stream is stopped."""
        with self._ready:
            while not self._numbered and not self.stop.is_set():
                self._ready.wait()
            if self.stop.is_set():
                return None
            return self._numbered.popleft()

    def end(self) -> None:
        """Stop the stream: both its threads end at their next look at it."""
        self.stop.set()
        with self._ready:
            self._ready.notify_all()


@dataclass
class _AutoLoop:
    """The simulated camera's auto-gain and auto-exposure loop while it runs.

    Attributes:
        target_brightness: The brightness it drives the field to, in the
            simulator's own scale (``SensorExposure.light``).
        exposure_us: The shortest and the longest exposure it may hold.
        gain_db: The lowest and the highest gain it may hold.
        profile: Which of the two it moves first.
        once: It ends itself where it settles, as a body's ``Once`` does.
        next_frame: The first frame started under what it last wrote: the
            one it measures next.
    """

    target_brightness: float
    exposure_us: tuple[float, float]
    gain_db: tuple[float, float]
    profile: AutoGainProfile
    once: bool
    next_frame: int

    def split(self, exposure_gain: float) -> tuple[float, float]:
        """The exposure (us) and the gain (dB) whose product is nearest ``exposure_gain``.

        The order Basler documents for each ``AutoFunctionProfile``: under
        ``MINIMIZE_GAIN`` gain stays at its lower bound until the exposure
        reaches its upper one, under ``MINIMIZE_EXPOSURE`` the exposure
        stays at its lower bound until gain reaches its upper one.
        """
        shortest, longest = self.exposure_us
        lowest, highest = self.gain_db
        if self.profile == AutoGainProfile.MINIMIZE_EXPOSURE:
            gain = min(max(_db(exposure_gain / shortest), lowest), highest)
            return min(max(exposure_gain / _factor(gain), shortest), longest), gain
        exposure = min(max(exposure_gain / _factor(lowest), shortest), longest)
        return exposure, min(max(_db(exposure_gain / exposure), lowest), highest)


def _factor(gain_db: float) -> float:
    """A gain in dB as the factor it multiplies the signal by."""
    return 10.0 ** (gain_db / 20.0)


def _db(factor: float) -> float:
    """``_factor``'s inverse, to a billionth of a dB: a gain held at a bound reads as the bound."""
    return round(20.0 * math.log10(factor), 9)


class _SensorInput:
    """A value the simulated sensor applies to the exposures started after it changes.

    Every assignment is recorded in the input's history as changed now, so a
    write site added later cannot leave a change the sensor never sees.
    ``take`` records one with the time its owner says it changed.

    Args:
        name: The input's name in the camera's history, which
            ``_start_exposure`` reads it by.
    """

    def __init__(self, name: str) -> None:
        self.name = name

    def __set_name__(self, owner: type, attribute: str) -> None:
        self._slot = f'_input{attribute}'

    def __get__(self, obj, objtype=None):
        if obj is None:
            return self
        return obj.__dict__[self._slot]

    def __set__(self, obj: 'SimulatedCamera', value: object) -> None:
        self.take(obj, value, None)

    def take(self, obj: 'SimulatedCamera', value: object, changed_ns: int | None) -> None:
        """Set the input on ``obj``, changed at ``changed_ns`` (None for now)."""
        obj.__dict__[self._slot] = value
        obj._input_changed(self.name, value, changed_ns)


def _binned(drawn: np.ndarray, h: int, w: int, binning: int) -> np.ndarray:
    """``drawn``, made at binning 1, at ``h`` x ``w``: each block of ``binning`` x
    ``binning`` pixels its mean. What a sensor that sums the block adds is its
    signal, which the light carries (``_DrawingRegisters.signal_per_pixel``)."""
    if binning == 1:
        return drawn
    return cv2.resize(drawn, (w, h), interpolation=cv2.INTER_AREA)


def _focus_target_drawing(h: int, w: int) -> np.ndarray:
    """The focus target as drawn, ``h`` x ``w`` sensor pixels, before the optics.

    Edges at several spatial frequencies, so Vollath F4 (and other focus
    metrics) produce a smooth, peaked response as it is defocused.
    """
    img = np.zeros((h, w), dtype=np.float32)

    # Grid of fine lines (high frequency -- most sensitive to defocus)
    grid_spacing = 8
    img[::grid_spacing, :] = 255 * 0.4
    img[:, ::grid_spacing] = 255 * 0.4

    # Scattered bright spots (simulates point-like features)
    rng = np.random.RandomState(42)  # deterministic
    n_spots = max(20, (h * w) // 5000)
    ys = rng.randint(0, h, n_spots)
    xs = rng.randint(0, w, n_spots)
    for y, x in zip(ys, xs, strict=False):
        y0 = max(0, y - 2)
        y1 = min(h, y + 3)
        x0 = max(0, x - 2)
        x1 = min(w, x + 3)
        img[y0:y1, x0:x1] = 255 * 0.8

    # Medium-frequency checkerboard (16px blocks)
    block = 16
    yy = np.arange(h) // block
    xx = np.arange(w) // block
    checker = (yy[:, None] + xx[None, :]) % 2
    img += checker * 255 * 0.2
    return np.clip(img, 0, 255).astype(np.uint8)


def _gaussian_blur(image: np.ndarray, sigma: float) -> np.ndarray:
    """``image`` blurred by a Gaussian of ``sigma`` pixels, in ``image``'s dtype.

    A wide blur is made on a reduced copy and enlarged back: past a few
    pixels of sigma the fine detail it would keep is gone anyway, and a
    full-size kernel that wide costs tens of milliseconds a frame. The
    copy is reduced and blurred in floating point and rounded once: an
    8-bit copy rounded at each step moved a far frame's mean by two gray
    levels, and a frame on the focus score's floor is ranked by its mean.
    A blur as wide as the frame leaves only its mean.
    """
    if sigma <= 0.0:
        return image
    h, w = image.shape
    if sigma >= max(h, w):
        return np.full(image.shape, np.rint(image.mean()), dtype=image.dtype)
    work = image.astype(np.float32)
    if sigma <= 8.0:
        blurred = cv2.GaussianBlur(work, (0, 0), sigma)
    else:
        factor = sigma / 8.0
        small = cv2.resize(
            work,
            (max(1, round(w / factor)), max(1, round(h / factor))),
            interpolation=cv2.INTER_AREA,
        )
        small = cv2.GaussianBlur(small, (0, 0), 8.0)
        blurred = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
    top = np.iinfo(image.dtype).max
    return np.clip(np.rint(blurred), 0, top).astype(image.dtype)


@camera_registry.register('sim', priority=100, is_simulator=True)
class SimulatedCamera(Camera):
    _SENSOR = simulated_profile().native_resolution
    MODEL_NAME = simulated_profile().model_name
    SERIAL_NUMBER = 'SIM-CAM-001'
    FIRMWARE_VERSION = 'SIM-FW-1.0'

    TIMING_FAST: ClassVar[dict] = {'grab_delay': 0.0}
    TIMING_REALISTIC: ClassVar[dict] = {'grab_delay': 0.005}  # ~5ms USB transfer overhead

    # How many frames the sensor has started, and not yet delivered, when a
    # setting is written at the delivery ceiling's period: they come out
    # under the settings they started with. The simulated camera's own
    # constant, never the gate's skip count or the timing record (b) runs
    # on: coupled to either, a test of the gate passes by construction. One
    # is the depth of the frame exposing, which comes out under the state
    # it started with; frames held between the hand-over and the store are
    # the simulated backlog's.
    #
    # A frame leaves the pipeline its own period after it starts, plus the
    # rest of the pipeline at the ceiling's period. Measured on this
    # camera with no other lag, at most two frames delivered after a write
    # still show the old state at this depth (the second when the
    # sensor loop starts an exposure late, at the time it was due):
    # the shipped count, the a2A3536's measured LED and gain counts. At two,
    # three did, which no shipped count covers.
    SENSOR_PIPELINE_FRAMES = 1

    # The chunks every frame carries, as a Basler body's enabled chunks.
    CHUNKS: ClassVar[tuple[str, ...]] = ('FrameID', 'Timestamp', 'ExposureTime', 'Gain')

    # The sensor's inputs, each recorded in its history when it changes:
    # the registers, Z, the stage's (X, Y), the light as (the lit
    # current summed over the lit addresses, the light each lit channel
    # makes, by its name), and a light from outside the scope, which no
    # scope input tells.
    _exposure_us = _SensorInput('exposure_us')
    _gain = _SensorInput('gain_db')
    _black_level = _SensorInput('black_level')
    _z_position = _SensorInput('z_um')
    _stage_xy = _SensorInput('stage_xy')
    _illumination = _SensorInput('illumination')
    _outside_light = _SensorInput('outside_light_ma')
    _SCOPE_INPUTS: ClassVar[dict[str, str]] = {
        'z_um': '_z_position',
        'stage_xy': '_stage_xy',
        'illumination': '_illumination',
    }

    REFERENCE_ILLUMINATION_MA = REFERENCE_ILLUMINATION_MA
    _UNWIRED_LIGHT_PER_MA_S = UNWIRED_LIGHT_PER_MA_S

    # How many delivered frames' exposure records the camera keeps for
    # ``exposed_under``: a bound on memory, far more than a capture's wait
    # or a test's look back covers.
    EXPOSURE_RECORDS_KEPT = 256

    # The auto loop's pace: at each step it covers this share of the way to
    # its target, as a ratio. The bench's loop (daA3840-45um, a 4 times light
    # change) met the steady rule 45 frames after the change to dim and 33
    # after the change to bright, 1.5 to 4.9 % from where it settled; at a
    # quarter the simulated one meets it in about 30 either way, about 3 %
    # from it, never passing its target.
    _AUTO_LOOP_SHARE = 0.25
    # How far from its target one step takes the field to be, at most, as a
    # ratio: a dark field gives the loop no ratio, and a saturated picture
    # reads no brighter than full scale however bright the field.
    _AUTO_LOOP_FARTHEST = 4.0
    # Within this of its target, as a fraction, the loop holds still.
    _AUTO_LOOP_SETTLED = 0.005

    # The camera's own clock: nanosecond ticks, as a Basler USB3 body's.
    TIMESTAMP_TICK_HZ = 1_000_000_000

    # Free-run delivery ceiling in frames per second. A real camera's
    # sensor readout and link bandwidth bound its frame rate however
    # short the exposure; without a ceiling the simulator free-runs at
    # 1/exposure (1000 fps at 1 ms), which no camera delivers.
    _MAX_DELIVERY_FPS = 40.0

    # Where the sample sits, nominally: the height bring-up places the stage
    # at, as an operator focusing by eye would.
    _NOMINAL_FOCAL_Z_UM = 5000.0

    # The numerical aperture a camera built with no scope around it renders
    # with: there is no objective to ask, and its focus still has to fall
    # off on either side of the plane for a standalone test of it. A 10x's,
    # drawn at the nominal scale.
    _UNWIRED_NUMERICAL_APERTURE = 0.3

    # The sensor's reverse nodes, by name; None for a node the body lacks.
    # Its native readout order is the drawn frame's columns reversed, its
    # rows in the drawn order: ReverseX restores the columns, and ReverseY
    # puts row 0 at the top of the picture. A test declares another body by
    # replacing this table before the camera is built; the connect-time
    # orientation (``orientation_owed``) meets it as a real body's nodes.
    REVERSE_NODES: ClassVar[dict[str, SimulatedReverseNode | None]] = {
        'ReverseY': SimulatedReverseNode(),
        'ReverseX': SimulatedReverseNode(),
    }

    # The nodes a write can be refused on (refuse_write), each by the setter
    # the API writes it through.
    WRITABLE_NODES: ClassVar[dict[str, str]] = {
        'gain': 'gain',
        'exposure': 'exposure_t',
        'auto_exposure': 'auto_exposure_t',
        'frame_size': 'set_frame_size',
        'binning': 'set_binning_size',
        'pixel_format': 'set_pixel_format',
        'black_level': 'set_black_level',
        'auto_gain': 'auto_gain',
        'auto_gain_once': 'auto_gain_once',
    }
    # What a write the camera does not simply take answers, by name, as a
    # real driver's does: it raises its refusal; or raises because the camera
    # left the bus during the write; or is not answered in time while the
    # camera stays on the bus; or lands and answers nothing, the read-back
    # after it failing (``unreported``).
    REFUSED_WRITE_ANSWERS: ClassVar[tuple[str, ...]] = (
        'raise',
        'removed',
        'no_answer',
        'unreported',
    )
    # The answers no real driver gives for a node: a frame-size write always
    # answers the window it delivers.
    _ANSWERS_NO_DRIVER_GIVES: ClassVar[dict[str, frozenset[str]]] = {
        'frame_size': frozenset({'unreported'}),
    }
    # The nodes a read can be failed on (refuse_read), each by the member
    # the real drivers read it through. A failed read raises
    # CameraReadFailedError on Pylon and IDS alike; the FX2 reads no node.
    FAILED_READS: ClassVar[dict[str, str]] = {
        'gain': 'get_gain',
        'exposure': 'get_exposure_t',
        'frame_size': '_hardware_frame_size',
        'frame_grid': '_frame_grid',
        'binning': 'get_binning_size',
        'pixel_format': 'get_pixel_format',
        'pixel_formats': 'get_supported_pixel_formats',
        'black_level': 'get_black_level',
        'black_level_range': 'read_black_level_range',
        'frame_rate': 'get_resulting_frame_rate',
        'minimum_exposure': '_read_min_exposure',
        'auto_gain': 'get_auto_gain_mode',
        'auto_exposure': 'get_auto_exposure_mode',
        'grabbing': '_is_grabbing',
    }
    # How a read fails: the read's raise, or that raise with the camera gone
    # from the bus during the read.
    FAILED_READ_ANSWERS: ClassVar[tuple[str, ...]] = ('failed', 'removed')
    # How a refused stop fails: the stop's raise, or that raise with the
    # camera gone from the bus during the stop.
    FAILED_STOP_ANSWERS: ClassVar[tuple[str, ...]] = ('failed', 'removed')

    def __init__(
        self,
        width: int = _SENSOR['width'],
        height: int = _SENSOR['height'],
        scope_inputs: Callable[[], dict[str, tuple[object, int | None]]] | None = None,
        numerical_aperture_func: Callable[[], float | None] | None = None,
        pixel_size_func: Callable[[], float | None] | None = None,
        focal_spread_um: float = 0.0,
        timing: str = 'fast',
        on_bus: bool = True,
        slide: Slide | RonchiRuling | ImageSlide = Slide.CELLS,
        conversion_gain_mode: bool = False,
        drift: bool = False,
    ):
        # Whether the camera is on the bus for connect() to find: False is a
        # camera unplugged before the scope came up, which no connect finds.
        self._on_bus = on_bus
        # Whether the body has a switchable conversion gain, as an IDS on
        # firmware 3.95 and some Basler bodies do; the stock dart has none,
        # so the default camera has none. The mode is held, not drawn: the
        # simulated noise is the same in both.
        self._has_conversion_gain_mode = conversion_gain_mode
        self._conversion_gain_mode = 'Low'
        # Each input's values as it changed, oldest first: (host monotonic
        # ns, the value from then on), by input name.
        self._input_history: dict[str, collections.deque] = {}
        self._lock = threading.RLock()
        # Native (unbinned) sensor size -- the fixed ceiling. _width/_height
        # below are the CURRENT frame size in post-binning (displayed) pixels,
        # matching the Pylon driver's convention: set_frame_size takes the
        # post-binning ROI, and the grabbed image is exactly that size (the
        # sensor delivers native/binning pixels). At binning 1 the frame
        # equals the native size.
        self._native_width = width
        self._native_height = height
        self._width = width
        self._height = height

        self._exposure_us = 10_000.0  # 10 ms in microseconds
        self._gain = 1.0
        self._black_level = 0.0
        self._pixel_format = 'Mono8'
        self._binning = 1
        self._grabbing = False
        # How many starts in a row are refused (refuse_start).
        self._refused_starts = 0
        # How many stops in a row are refused (refuse_stop), and how.
        self._refused_stops = 0
        self._refused_stop_answer = 'failed'
        # How long the next stop takes (slow_next_stop), in seconds; 0 for a stop at once.
        self._next_stop_s = 0.0
        # The auto-gain and auto-exposure loop; None while neither runs.
        self._auto_loop: _AutoLoop | None = None
        # The gain bounds an arm that states none keeps: the last arm's.
        self._auto_gain_min = 0.0
        self._auto_gain_max = 20.0
        self._auto_exposure_enabled = False

        # The camera's clock: it counts from the camera's power-up, here its
        # construction, as a real body's counts from its own, so it reads as
        # the camera's uptime. That epoch is unrelated to the host's clock, so
        # a mapping between the two still has to be measured, as on a body.
        self._clock_offset_ns = -host_clock.steady_ns()
        # What the last latch_clock latched; 0, as a body's value node
        # reads before its first latch.
        self._latched_ticks = 0
        # The camera's frame counter: one per exposure started.
        self._frames_started = 0
        # How many frames handed over wait on the way to the store before
        # the oldest reaches it: a host backlog (``delay_delivery``). 0
        # stores each frame as it is handed over.
        self._backlog_frames = 0
        # Chunks the next frames arrive without, each with how many frames
        # are left to lose it (``withhold_chunk``).
        self._withheld_chunks: dict[str, int] = {}
        # What each recently delivered frame was exposed under, by its
        # FrameID, oldest first (``exposed_under``).
        self._exposure_records: collections.OrderedDict[int, SensorExposure] = (
            collections.OrderedDict()
        )

        # A real camera free-runs: while it is grabbing, frames arrive on the
        # SDK's own thread whether or not anyone reads them, and a reader gets
        # the latest one. The simulator does the same on its stream's two
        # threads: the sensor thread starts and numbers each frame on the
        # camera's own schedule, and the delivery thread draws it and stores
        # it in the shared image handler. A simulator that made a frame only
        # when one was read showed a frame count that stood still while
        # nothing read it, so a stream that had died and a stream nobody was
        # watching looked the same. None while not streaming.
        self._stream: _Stream | None = None
        # A stretch of host steady time (ns) in which the stream delivers
        # nothing while the camera stays connected and grabbing: the silent
        # stall a real camera's USB link or grab loop can fall into. None
        # when no stall is set. See hold_frames.
        self._held_window: tuple[int, int] | None = None

        # Synthetic image state -- can be set externally for test scenarios
        # 'specimen', 'black', 'white', 'noise', 'focus_target'.
        # 'specimen' is the no-pattern-requested state; anything unrecognized
        # renders it too, with a warning.
        self._test_pattern = 'specimen'

        # The slide on the stage, imaged for the camera's life; each drift
        # step's last in-focus frame cut from it, reused while the stage, the
        # scale and the frame are unchanged; and each source's last defocused
        # frame, reused while Z, the objective, the frame and where it was cut
        # are unchanged. Each cache entry is a (key, value) pair, rebuilt when
        # its key changes. The drawing, on the delivery thread, is their
        # writer; ``_disconnect`` and ``set_focal_z`` also rebind them to an
        # empty dict from other threads, which never changes the dict a
        # drawing holds, and a defocused entry's key carries its blur, so a
        # stale entry is never served.
        self._specimen = the_slide(slide)
        # The steps the slide is cut at, a frame each: the drift's circle,
        # or the center alone for a still slide.
        self._drift_steps = DRIFT_STEPS if drift else ((0, 0),)
        self._specimen_cut: dict[tuple[int, str | None], tuple] = {}
        self._drift_index = 0
        self._defocused: dict[tuple[str, Form], tuple] = {}
        self._focus_target_cache: tuple | None = None

        # Z-dependent focus. The sample's true plane is drawn once, within
        # focal_spread_um of the nominal height: a simulated scope passes a
        # spread, so every session needs a real autofocus; a camera built
        # on its own is in focus at the nominal height. set_focal_z fixes it.
        self._z_position = self._NOMINAL_FOCAL_Z_UM
        self._focal_z = self._NOMINAL_FOCAL_Z_UM + random.uniform(-focal_spread_um, focal_spread_um)
        # The stage's X and Y, told by set_stage_xy so the field follows
        # them; (None, None) holds the field still, as on a scope with no
        # XY stage.
        self._stage_xy = (None, None)
        # The light on the sample, told by set_illumination: the lit current
        # summed over the lit addresses, and the light it makes, under the
        # light no channel names. A camera constructed on its own with no scope
        # around it renders as though the field were lit at the reference
        # current.
        self._illumination = (
            self.REFERENCE_ILLUMINATION_MA,
            {UNNAMED_LIGHT: self.REFERENCE_ILLUMINATION_MA * self._UNWIRED_LIGHT_PER_MA_S},
        )
        # The light from outside the scope, told by set_outside_light: none.
        self._outside_light = 0.0
        # Optional: the scope's Z, stage and light, each with when its owner
        # recorded it changing (None when it cannot say), read as each
        # exposure starts; on a scope they replace what the setters told.
        self._scope_inputs = scope_inputs
        # Optional: auto-query the objective's numerical aperture; None when
        # no objective is known.
        self._numerical_aperture_func = numerical_aperture_func
        # Optional: auto-query the objective's image scale (um of stage per
        # pixel at binning 1); None when no objective or no optics are known.
        self._pixel_size_func = pixel_size_func

        # The timing preset is the one setter of the transfer time.
        self.set_timing_mode(timing)

        # Let the base class call connect()
        super().__init__()

    def set_timing_mode(self, mode: str) -> None:
        """Switch timing mode: 'fast' or 'realistic'.

        Args:
            mode: One of ``'fast'``, ``'realistic'``.

        Raises:
            ValueError: ``mode`` is not a known preset.
        """
        if mode == 'realistic':
            preset = self.TIMING_REALISTIC
        elif mode == 'fast':
            preset = self.TIMING_FAST
        else:
            raise ValueError(f"Unknown timing mode: {mode!r}. Use 'fast' or 'realistic'.")
        self._grab_delay = preset['grab_delay']
        self._timing_mode = mode

    # ------------------------------------------------------------------
    # Connection
    # ------------------------------------------------------------------
    def _connect(self) -> bool:
        """Mark the simulated camera as active and load its profile.

        Returns:
            bool: True; False for a camera built off the bus, left
                inactive, as a real driver that finds no camera answers.

        Raises:
            CameraSetupFailedError: The simulated body's set-up failed (an
                injected node fault); connect() then releases it.
        """
        if not self._on_bus:
            log_camera_event('[CAM Sim   ] No camera on the bus')
            return False
        with self._lock:
            self.active = True
            self.model_name = self.MODEL_NAME
            self._device_serial = self.SERIAL_NUMBER
            self._device_firmware = self.FIRMWARE_VERSION
            self._device_removed = False

            # Found and open from here, as a real driver's camera after its
            # open: a fault is the set-up's, told as the real drivers tell it.
            try:
                self._load_profile()
                self.init_camera_config()
            except HardwareError as e:
                raise CameraSetupFailedError(
                    f'simulated camera found, its set-up failed: {type(e).__name__}: {e}'
                ) from e
            # The camera stamps each frame on its own clock, read at connect
            # as the Pylon driver reads its body's tick rate.
            self.timestamp_tick_frequency_hz = self.TIMESTAMP_TICK_HZ
            self.cam_image_handler = ImageHandlerBase()
            # connect() returns CONFIGURED but NOT grabbing; the single
            # start fires later via open_and_start() (the start gate).

            log_camera_event(f'[CAM Sim   ] Connected: {self.model_name} ({self._device_serial})')
            log_camera_event(
                f'[SimCamera ] The simulated sample is in focus at Z {self._focal_z:.1f} um'
            )
            return True

    def _disconnect(self) -> bool:
        """Mark the simulated camera as disconnected and let go of what it drew.

        Returns:
            bool: True when the camera was active before this call,
                False when it was already disconnected.
        """
        with self._lock:
            if not self.active:
                return False
            self._grabbing = False
            self.active = None
            log_camera_event('[CAM Sim   ] Disconnected')
        # Stop acquisition OUTSIDE self._lock (mirroring stop_grabbing): the
        # sensor thread starts and numbers frames under self._lock, so joining
        # it while holding that lock stalls the full join timeout whenever a
        # frame is due to start or leave.
        self._stop_acquisition()
        # A disconnected camera keeps no frame it cut. Its scope and the
        # scope's API modules refer to each other, so the camera goes only at
        # the collector's full pass, and its cut frames would go with it
        # then, not now. The drawn tiles are the process's sample's, capped
        # at its 512 (about 36 MB) however many cameras come and go.
        self._specimen_cut = {}
        self._defocused = {}
        return True

    # ------------------------------------------------------------------
    # Config
    # ------------------------------------------------------------------
    def init_camera_config(self) -> None:
        """Reset simulated camera to default config (Mono8, 10 ms, gain=1, bin=1)."""
        if not self.active:
            return
        self._pixel_format = 'Mono8'
        self._exposure_us = 10_000.0  # 10 ms
        self._gain = 1.0
        # Reset at every connect, as the real bodies reload their Default
        # user set.
        self._black_level = 0.0
        self._auto_loop = None
        self._auto_exposure_enabled = False
        self._binning = 1
        self._conversion_gain_mode = 'Low'
        # The orientation, in its place after the user set, as the real
        # drivers set it: a failure raises to the registry, and the camera
        # does not come up.
        self.owed_reverse = NOTHING_OWED
        self._reverse = {
            name: node.value for name, node in self.REVERSE_NODES.items() if node is not None
        }
        self.owed_reverse = orientation_owed(
            self._read_reverse, self._reverse_is_writable, self._write_reverse
        )

    def _read_reverse(self, name: str) -> CameraNodeValue | None:
        """The reverse node ``name``'s value; None for a node the body lacks.

        Raises:
            CameraReadFailedError: The body's node is declared to fail its read.
        """
        node = self.REVERSE_NODES.get(name)
        if node is None:
            return None
        if node.fails == 'read':
            raise CameraReadFailedError(f'simulated {name} node read failed')
        return CameraNodeValue(self._reverse[name], '')

    def _reverse_is_writable(self, name: str) -> bool:
        """Whether the body takes a write of the reverse node ``name``.

        Raises:
            CameraReadFailedError: The body's node is declared to fail its access.
        """
        node = self.REVERSE_NODES[name]
        if node.fails == 'access':
            raise CameraReadFailedError(f'simulated {name} node access failed')
        return node.writable

    def _write_reverse(self, name: str, value: bool) -> None:
        """Write the reverse node ``name``; a node declared ``'not_taken'`` keeps its value.

        Raises:
            CameraWriteFailedError: The body's node is declared to fail its write.
        """
        node = self.REVERSE_NODES[name]
        if node.fails == 'write':
            raise CameraWriteFailedError(f'simulated {name} node write failed')
        if node.fails != 'not_taken':
            self._reverse[name] = value

    # ------------------------------------------------------------------
    # Grabbing
    # ------------------------------------------------------------------
    def _is_grabbing(self) -> bool:
        """Return whether the simulated camera is currently acquiring.

        Returns:
            bool: True when ``start_grabbing()`` has been called and
                ``stop_grabbing()`` has not.
        """
        return self._grabbing

    def _start_grabbing(self) -> None:
        """Begin acquiring frames in the simulator.

        Raises:
            CameraStreamStartFailedError: A start ``refuse_start`` refused;
                the camera stays connected and not grabbing.
        """
        with self._lock:
            if self._refused_starts > 0:
                self._refused_starts -= 1
                raise CameraStreamStartFailedError(
                    'The camera stream did not start: simulated StartGrabbing refused'
                )
            self._grabbing = True
            log_camera_event('[CAM Sim   ] start_grabbing')
        self._start_acquisition()

    def _stop_grabbing(self) -> None:
        """Stop acquiring frames in the simulator, timed as a real driver times its SDK's stop.

        Raises:
            CameraStreamStopFailedError: A stop ``refuse_stop`` refused.
        """
        started_ns = host_clock.steady_ns()
        with self._lock:
            refused = self._refused_stops > 0
            if refused:
                self._refused_stops -= 1
                answer = self._refused_stop_answer
        if refused:
            self._refuse_the_stop(answer)
        with self._lock:
            self._grabbing = False
            stall_s, self._next_stop_s = self._next_stop_s, 0.0
            log_camera_event('[CAM Sim   ] stop_grabbing')
        if stall_s > 0:
            time.sleep(stall_s)
        # The camera's stop alone is timed, never the joins of the simulator's
        # own threads that follow, as IDS times its SDK's stop and not its joins.
        self._record_stop((host_clock.steady_ns() - started_ns) / 1e9)
        self._stop_acquisition()

    def _refuse_the_stop(self, answer: str) -> None:
        """A stop the camera did not take, as the Basler's failed ``StopGrabbing``:
        no frame reaches the host, the camera still says it grabs, and the
        stop raises untimed, as a real driver's failed stop is."""
        self._stop_acquisition()
        if answer == 'removed':
            self.leave_bus()
        log_camera_event('[CAM Sim   ] stop_grabbing refused (%s)', answer)
        raise CameraStreamStopFailedError(
            f'The camera stream did not stop: simulated StopGrabbing refused ({answer})'
        )

    def _start_acquisition(self) -> None:
        """Start a stream, its sensor and delivery threads, unless one is running."""
        if self._stream is not None and not self._stream.stop.is_set():
            return
        stream = _Stream()
        stream.threads = (
            threading.Thread(
                target=self._sensor_loop, args=(stream,), name='SimCameraSensor', daemon=True
            ),
            threading.Thread(
                target=self._delivery_loop, args=(stream,), name='SimCameraDelivery', daemon=True
            ),
        )
        self._stream = stream
        for thread in stream.threads:
            thread.start()

    def _stop_acquisition(self) -> None:
        """Stop the running stream and join its two threads, each with a short timeout.

        A listener that stops grabbing from inside its own frame callback runs
        on the delivery thread, which cannot join itself; the stream's own
        stop ends it once the callback returns, and stores nothing more.
        """
        stream = self._stream
        self._stream = None
        if stream is None:
            return
        stream.end()
        for thread in stream.threads:
            if thread is not threading.current_thread():
                thread.join(timeout=2.0)

    def leave_bus(self) -> None:
        """The camera leaves the bus, as a real one is marked when its
        device is removed, and is torn down as a real one is."""
        self._handle_device_lost()

    @classmethod
    def answers_for(cls, node: str) -> tuple[str, ...]:
        """The refused-write answers ``node`` can be given: those a real driver gives for it."""
        never = cls._ANSWERS_NO_DRIVER_GIVES.get(node, frozenset())
        return tuple(a for a in cls.REFUSED_WRITE_ANSWERS if a not in never)

    def refuse_write(self, node: str, answer: str, count: int = 1) -> None:
        """The next ``count`` writes of ``node`` answer ``answer``.

        Args:
            node: One of ``WRITABLE_NODES``.
            answer: One of ``REFUSED_WRITE_ANSWERS``: ``'raise'`` raises
                ``CameraWriteFailedError``, as a real driver's failed node
                write does; ``'removed'`` takes the camera off the bus and
                raises it, as a camera pulled during the write does;
                ``'no_answer'`` raises ``CameraNoAnswerError`` as a write
                the camera did not answer in time, leaving it on the bus.
                Each of those moves nothing. ``'unreported'`` makes the
                write and answers nothing, as a real driver whose read-back
                failed after the write took.
            count: How many writes in a row meet it, 1 or more: a write
                sent again at once meets the second.

        Raises:
            ValueError: ``node`` or ``answer`` is not one of those, or the
                answer is one no real driver gives for that node.
        """
        if node not in self.WRITABLE_NODES:
            raise ValueError(f'{node!r} is not one of {tuple(self.WRITABLE_NODES)}')
        taken = self.answers_for(node)
        if answer not in taken:
            raise ValueError(f'{answer!r} is not one of {taken} for {node!r}')
        setter = self.WRITABLE_NODES[node]

        # The refusal stands in for the setter on this camera for ``count``
        # writes: the last of them takes it away again, so the next reaches
        # the node.
        left = [count]

        def refused(*args, **kwargs):
            left[0] -= 1
            if left[0] <= 0:
                vars(self).pop(setter, None)
            if answer == 'unreported':
                _cam_log.warning(f'[CAM Sim   ] {node} written; its read-back failed (simulated)')
                getattr(type(self), setter)(self, *args, **kwargs)
                return None
            _cam_log.warning(f'[CAM Sim   ] {node} write refused ({answer}, simulated)')
            if answer == 'removed':
                self.leave_bus()
                raise CameraWriteFailedError(
                    f'simulated {node} node write failed: the camera left the bus'
                )
            if answer == 'no_answer':
                raise CameraNoAnswerError(f'simulated {node} write: the camera did not answer')
            raise CameraWriteFailedError(f'simulated {node} node write failed')

        vars(self)[setter] = refused

    def allow_write(self, node: str) -> None:
        """Take back a ``refuse_write`` on ``node`` that no write has met yet."""
        vars(self).pop(self.WRITABLE_NODES[node], None)

    def refuse_read(self, node: str, answer: str, count: int = 1) -> None:
        """The next ``count`` reads of ``node`` raise ``CameraReadFailedError``,
        as the node's real driver does (``FAILED_READS``).

        The read logs nothing: a real driver's failed read is logged once,
        by the reporter where its flight stops.

        Args:
            node: One of ``FAILED_READS``.
            answer: One of ``FAILED_READ_ANSWERS``: ``'failed'``, the read
                raises; ``'removed'``, the camera taken off the bus first, as
                a camera pulled during the read is, then the read raises.
            count: How many reads in a row meet it, 1 or more.

        Raises:
            ValueError: ``node`` or ``answer`` is not one of those.
        """
        if node not in self.FAILED_READS:
            raise ValueError(f'{node!r} is not one of {tuple(self.FAILED_READS)}')
        if answer not in self.FAILED_READ_ANSWERS:
            raise ValueError(f'{answer!r} is not one of {self.FAILED_READ_ANSWERS}')
        getter = self.FAILED_READS[node]
        left = [count]

        def refused(*args, **kwargs):
            left[0] -= 1
            if left[0] <= 0:
                vars(self).pop(getter, None)
            if answer == 'removed':
                self.leave_bus()
            raise CameraReadFailedError(f'simulated {node} node read failed')

        vars(self)[getter] = refused

    def refuse_start(self, count: int = 1) -> None:
        """The next ``count`` starts raise ``CameraStreamStartFailedError``, as a
        real driver's start that does not take does; the camera stays on the bus."""
        with self._lock:
            self._refused_starts = count

    def refuse_stop(self, count: int = 1, answer: str = 'failed') -> None:
        """The next ``count`` stops raise ``CameraStreamStopFailedError``, as a
        real driver's stop that does not take does: no frame reaches the host
        after it, and the camera still says it grabs.

        Args:
            count: How many stops in a row are refused, 1 or more.
            answer: One of ``FAILED_STOP_ANSWERS``: ``'failed'``, the stop
                raises with the camera on the bus; ``'removed'``, the camera
                taken off the bus first, as a camera pulled during the stop is.

        Raises:
            ValueError: ``answer`` is not one of those.
        """
        if answer not in self.FAILED_STOP_ANSWERS:
            raise ValueError(f'{answer!r} is not one of {self.FAILED_STOP_ANSWERS}')
        with self._lock:
            self._refused_stops = count
            self._refused_stop_answer = answer

    def allow_stop(self) -> None:
        """Take back a ``refuse_stop`` that no stop has met yet."""
        with self._lock:
            self._refused_stops = 0

    def slow_next_stop(self, stop_s: float) -> None:
        """The next stop takes ``stop_s`` before it returns, as a 1.1.0 daA3840's stalled stop does."""
        with self._lock:
            self._next_stop_s = stop_s

    def allow_start(self) -> None:
        """Take back a ``refuse_start`` that no start has met yet."""
        with self._lock:
            self._refused_starts = 0

    def allow_read(self, node: str) -> None:
        """Take back a ``refuse_read`` on ``node`` that no read has met yet."""
        vars(self).pop(self.FAILED_READS[node], None)

    def hold_frames(self, stall: SimulatedStall) -> None:
        """Stall the stream as ``stall`` says, starting its clock now.

        The camera stays connected and grabbing throughout; only the frames
        stop. This is how a simulated scope shows what happens when a stream
        stops delivering, without hardware.
        """
        start = host_clock.steady_ns() + round(stall.after_s * 1e9)
        self._held_window = (start, start + round(stall.for_s * 1e9))
        log_camera_event(
            f'[CAM Sim   ] frames will stop in {stall.after_s:g} s for {stall.for_s:g} s '
            '(simulated stall)'
        )

    def release_frames(self) -> None:
        """End a stall set by ``hold_frames``, or take back one not yet begun."""
        self._held_window = None

    def delay_delivery(self, frames: int) -> None:
        """Hold ``frames`` handed-over frames on the way to the store from now on.

        A frame is stored only once ``frames`` more have been handed over
        behind it, as a frame waits in a driver's queue that has fallen
        behind: it is numbered and timed at its hand-over and stored later.
        0 stores each frame as it is handed over, and the frames still held
        are stored at once.
        """
        self._backlog_frames = frames

    def withhold_chunk(self, name: str, frames: int) -> None:
        """Deliver the next ``frames`` frames stored without their ``name`` chunk.

        As a Basler frame arrives whose chunk the driver could not read: the
        frame is delivered, and only that one fact of it is missing. A frame
        dropped on its way to the store is not one of them. 0 takes back a
        withholding no frame has met yet.
        """
        if name not in self.CHUNKS:
            raise ValueError(f'{name!r} is not one of {self.CHUNKS}')
        with self._lock:
            if frames > 0:
                self._withheld_chunks[name] = frames
            else:
                self._withheld_chunks.pop(name, None)

    def exposed_under(self, frame_id: int) -> SensorExposure | None:
        """What the delivered frame ``frame_id`` was exposed under; None for
        one this camera did not deliver or no longer keeps a record of."""
        with self._lock:
            return self._exposure_records.get(frame_id)

    def _frame_interval_s(self, exposure_us: float) -> float:
        """The free-run frame period at ``exposure_us``: the exposure, never
        shorter than the delivery ceiling's period. The pacing and the
        reported frame rate both read it, so the report cannot drift from
        the pacing."""
        return max(exposure_us / 1_000_000.0, 1.0 / self._MAX_DELIVERY_FPS)

    def get_resulting_frame_rate(self) -> float | None:
        if not self.active:
            return None
        return 1.0 / self._frame_interval_s(self._exposure_us)

    def get_link_info(self) -> dict | None:
        if not self.active:
            return None
        return link_info(transport='USB3')

    def _sensor_loop(self, stream: _Stream) -> None:
        """Start, expose and number one frame per frame interval while grabbing.

        The camera's side of the stream: it keeps the sensor's schedule and
        hands each numbered frame to the delivery thread (``_delivery_loop``),
        which draws and stores it. It never draws, carries or stores a frame
        and never waits on the delivery thread, so however long the host takes
        to draw a frame, a frame is numbered on the camera's own time, as a
        camera's is: a slow drawing delays when a frame is stored, or drops
        it, and never when it was numbered.

        The interval is the exposure, never shorter than the delivery
        ceiling's period (``_MAX_DELIVERY_FPS``). Frames start on a fixed
        schedule on the host's steady clock. A frame is started at the time
        it was due, however late the thread reaches it: its exposure start
        and the settings it is made under are read at that time, so two
        exposures never start less than an interval apart on the camera's
        clock. A loop that falls a whole interval behind starts the next
        frame at the time it found itself late and re-anchors there, never
        starting every frame it missed.

        A frame leaves the pipeline its own frame interval after it starts,
        plus ``SENSOR_PIPELINE_FRAMES - 1`` of the ceiling's periods, as the
        camera hands a frame over on its own time. It is numbered as it
        leaves (``hand_over``), with its chunks and the registers it is drawn
        from taken at the same moment under the camera's lock.

        A frame is exposed under the settings in force when it starts
        (``SensorExposure``), and the frames started and not yet out of the
        pipeline when a setting is written (``SENSOR_PIPELINE_FRAMES`` at
        the ceiling's period, fewer at a longer exposure) come out under the
        old settings, timed and rendered by them, and the new ones reach the
        output after them. Each frame carries the chunks a Basler body
        stamps: its counter and its exposure start on the camera's clock
        from the snapshot, and the exposure and gain from the register as
        the frame is tagged, so the chunk leads the content as it does on
        the bench.
        """
        try:
            self._run_sensor(stream)
        finally:
            # A sensor that has stopped -- grabbing ended, the camera left
            # the bus -- ends its stream, so the delivery thread does not
            # wait on frames that will never come.
            stream.end()

    def _run_sensor(self, stream: _Stream) -> None:
        next_due = host_clock.steady_ns()
        stalled = False
        # The frames started and not yet out of the pipeline, oldest first,
        # each with the time it leaves.
        in_flight: collections.deque = collections.deque()
        readout_ns = round((self.SENSOR_PIPELINE_FRAMES - 1) * 1e9 / self._MAX_DELIVERY_FPS)
        while True:
            handler = self.cam_image_handler
            if handler is None or not self._delivering(stream):
                return
            held = self._held_window
            now = host_clock.steady_ns()
            if held is not None and held[0] <= now < held[1]:
                # Stalled: nothing reaches the host, and the stream picks up
                # on its own schedule when the stall ends.
                if not stalled:
                    stalled = True
                    log_camera_event('[CAM Sim   ] simulated stall: frames stopped')
                if stream.stop.wait(
                    min(self._frame_interval_s(self._exposure_us), (held[1] - now) / 1e9)
                ):
                    return
                next_due = host_clock.steady_ns()
                continue
            if stalled:
                stalled = False
                log_camera_event('[CAM Sim   ] simulated stall: frames resumed')
            # The sensor's events are taken in the order they were due, so a
            # thread woken late to several moves the auto loop on the frame
            # that left before it starts the frame made under that move. Of
            # two due together the start goes first: it ends the exposure of
            # the frame leaving.
            if now >= next_due and not (in_flight and in_flight[0][1] < next_due):
                with self._lock:
                    started = self._start_exposure(next_due)
                    # The newest frame's exposure ends as this one starts.
                    if in_flight:
                        newest, leaves_at = in_flight[-1]
                        in_flight[-1] = (
                            dataclasses.replace(newest, z_end_um=started.z_um),
                            leaves_at,
                        )
                    # The frame's own exposure is the inter-frame interval,
                    # bounded below by the delivery ceiling.
                    interval_ns = round(self._frame_interval_s(started.exposure_ms * 1000.0) * 1e9)
                    in_flight.append((started, next_due + interval_ns + readout_ns))
                next_due = max(next_due + interval_ns, now)
                continue
            if not in_flight or in_flight[0][1] > now:
                wake_at = next_due if not in_flight else min(next_due, in_flight[0][1])
                if stream.stop.wait((wake_at - now) / 1e9):
                    return
                continue
            with self._lock:
                exposure, left_at = in_flight.popleft()
                if exposure.z_end_um is None:
                    # Its successor starts late, after this exposure ended.
                    self._read_scope_inputs()
                    exposure = dataclasses.replace(
                        exposure, z_end_um=self._input_at('z_um', left_at - readout_ns)
                    )
                # The frame is numbered and timed as it leaves the pipeline,
                # as a camera hands a frame over on its own time, and a write
                # is placed in the stream by the same count: a frame started
                # before a write is numbered before it.
                handed_over = handler.hand_over()
                registers = self._drawing_registers()
                # The depth is the format the frame was made under, as a real
                # camera's comes from its grab result; never a read of the
                # camera's node, which an injected read fault replaces.
                bits = self.delivered_significant_bits(registers.pixel_format)
                white = self.significant_bits_for_format(registers.pixel_format)
                chunks = {
                    'FrameID': exposure.frame_id,
                    'Timestamp': exposure.started_ticks,
                    'ExposureTime': self._exposure_us,
                    'Gain': self._gain,
                }
                # After the chunks: a frame reports what the loop held as it
                # was taken, and its own brightness moves the frames after it.
                self._step_auto_loop(exposure, left_at)
            stream.put((handler, handed_over, exposure, registers, bits, white, chunks))

    def _delivering(self, stream: _Stream) -> bool:
        """Whether ``stream`` may still number and store frames: it is not
        stopped, and the camera is grabbing and on the bus. A camera off the
        bus delivers nothing, as a removed one does: neither a frame it would
        number nor one already numbered and on its way to the store."""
        return not stream.stop.is_set() and self._grabbing and not self.is_device_removed()

    def _delivery_loop(self, stream: _Stream) -> None:
        """Draw, carry and store each frame the sensor numbers, in number order.

        The host's side of the stream, where a real host's SDK and driver do
        their work: the frame is drawn off the camera's lock from what it was
        exposed under and the registers it was numbered with, carried (the
        realistic preset's transfer), and stored through the image handler's
        ``_store_frame``, which counts it, buffers it with its depth and fires
        the per-frame callbacks on this thread. Nothing is stored once the
        stream is stopped or the camera has left the bus (``_delivering``).
        """
        # Frames drawn and on their way to the store, oldest first
        # (delay_delivery).
        on_the_way: collections.deque = collections.deque()
        while (numbered := stream.take()) is not None:
            handler, handed_over, exposure, registers, bits, white, chunks = numbered
            image = self._read_out(self._generate_image(exposure, registers), registers)
            # The transfer from a real camera to the host takes time after the
            # frame is exposed; the realistic preset charges it here, between
            # the frame being numbered and made and the host storing it.
            if self._grab_delay > 0 and stream.stop.wait(self._grab_delay):
                return
            # A stall that began while this frame was being made holds it
            # too: it had not reached the host, and nothing reaches the host
            # during a stall. Without this, the one frame in the making when
            # a stall is set arrives after it, so a stall set just before a
            # single grab sometimes delivers that grab a frame. Its number
            # is left unused, as a dropped frame's is.
            held = self._held_window
            if held is not None and held[0] <= host_clock.steady_ns() < held[1]:
                continue
            # The host has the frame here: it is stored once the backlog
            # behind it is handed over; with none it goes at once, and a
            # backlog taken back releases every frame it held.
            on_the_way.append((handed_over, image, bits, white, chunks, exposure))
            while len(on_the_way) > self._backlog_frames:
                if not self._delivering(stream):
                    return
                self._deliver(handler, *on_the_way.popleft())

    # ------------------------------------------------------------------
    # Frame size
    # ------------------------------------------------------------------
    def _deliver(
        self,
        handler: ImageHandlerBase,
        handed_over: HandOver,
        image: np.ndarray,
        bits: int,
        white: int,
        chunks: dict[str, int | float],
        exposure: SensorExposure,
    ) -> None:
        """Store one handed-over frame, and keep what it was exposed under.

        A withheld chunk (``withhold_chunk``) is taken off here, as the host
        has the frame: a driver fails to read a chunk of a frame that reaches
        it, so a frame dropped before the store spends no withholding.
        """
        with self._lock:
            chunks = dict(chunks)
            for name, left in list(self._withheld_chunks.items()):
                del chunks[name]
                if left > 1:
                    self._withheld_chunks[name] = left - 1
                else:
                    del self._withheld_chunks[name]
            self._exposure_records[exposure.frame_id] = exposure
            while len(self._exposure_records) > self.EXPOSURE_RECORDS_KEPT:
                self._exposure_records.popitem(last=False)
        # The simulated link is USB3 carrying the format unpacked, as a
        # Basler USB3 camera carries Mono12: the generated array is the
        # acquired window in its wire container.
        handler._store_frame(
            image,
            chunks,
            handed_over=handed_over,
            significant_bits=bits,
            white_bits=white,
            wire_bytes=image.nbytes,
        )

    def _frame_grid(self) -> FrameGrid:
        """Windows of 4 x 4 steps, up to the sensor at the current binning.

        Sizes are post-binning (displayed) pixels, so the ceiling is the native
        sensor size divided by the binning factor -- the same constraint Pylon
        enforces via ``Width.Max`` at the active binning.
        """
        return FrameGrid(
            step=(4, 4),
            max_size=(self._native_width // self._binning, self._native_height // self._binning),
        )

    def _set_hardware_window(self, plan) -> None:
        # A geometry change stops the stream, applies, and restarts it, as it
        # does on a real body (pixel format and binning below do the same), so
        # no frame made under the old setting is stored after the change.
        with self.update_camera_config(), self._lock:
            self._width = plan.acq_width
            self._height = plan.acq_height
            _cam_log.info(f'sim set_frame_size({self._width}x{self._height})')

    def get_max_frame_size(self) -> dict:
        """Return the maximum frame size at the current binning.

        Post-binning ceiling = native sensor size / binning, matching Pylon's
        binning-dependent ``Width.Max`` / ``Height.Max``.

        Returns:
            dict: ``{'width': int, 'height': int}``.
        """
        return {
            'width': self._native_width // self._binning,
            'height': self._native_height // self._binning,
        }

    def _hardware_frame_size(self) -> dict:
        return {'width': self._width, 'height': self._height}

    # ------------------------------------------------------------------
    # Pixel format
    # ------------------------------------------------------------------
    def set_pixel_format(self, pixel_format: str) -> None:
        """Set the simulated camera pixel format.

        Args:
            pixel_format: Format identifier (must be one its profile lists).

        Raises:
            CameraWriteFailedError: The format is not one its profile lists;
                nothing was set.
            CameraReadFailedError: The supported formats' read failed
                (``refuse_read('pixel_formats', ...)``); nothing was set.
        """
        # Through the list's reader, as the real drivers read it, so a failed
        # list read fails the write.
        if pixel_format not in self.get_supported_pixel_formats():
            raise CameraWriteFailedError(
                f'The camera does not offer the pixel format {pixel_format}; nothing was written'
            )
        with self.update_camera_config(), self._lock:
            self._pixel_format = pixel_format
            _cam_log.info(f'sim set_pixel_format({pixel_format})')

    # The shortest exposure the daA3840 takes at each depth, as both bench
    # bodies read it (2026-11-11: 14 us in Mono8 on firmware 1.1.0, 29 us in
    # Mono12 on 1.1.0 and 2.6.0): the floor moves with the format, as a real
    # body's does. A format deeper than 8 bits takes the 12-bit floor.
    _EXPOSURE_FLOOR_MS: ClassVar[dict[int, float]] = {8: 0.014, 12: 0.029}

    @property
    def min_exposure(self) -> float:
        """The shortest exposure the simulated camera takes in the format it holds, in ms."""
        return self._read_min_exposure()

    def _read_min_exposure(self) -> float:
        """``min_exposure``'s read, a method so that ``refuse_read`` can fail it."""
        depth = 8 if self.significant_bits_for_format(self._pixel_format) <= 8 else 12
        return self._EXPOSURE_FLOOR_MS[depth]

    def get_pixel_format(self) -> str:
        """Return the simulated camera's current pixel format.

        Returns:
            str: One of the profile's ``pixel_formats``.
        """
        return self._pixel_format

    def get_supported_pixel_formats(self) -> tuple:
        """Return the formats its profile lists.

        Returns:
            tuple: The profile's ``pixel_formats``.
        """
        return tuple(self.profile.pixel_formats)

    # ------------------------------------------------------------------
    # Exposure
    # ------------------------------------------------------------------
    def exposure_t(self, exposure_ms: float) -> float:
        """Set exposure time in milliseconds, returning the microseconds
        actually in effect.

        Refuses rather than silently no-opping when the simulator is
        inactive or the request is outside the range the profile declares,
        below its floor or above ``max_exposure``, as a real body's
        ExposureTime node does: the hardware value does not move on any of
        these paths.

        Args:
            exposure_ms: Exposure time in milliseconds.

        Raises:
            CameraWriteFailedError: No camera is active, or the request is
                outside the range.
        """
        if not self.active:
            raise CameraWriteFailedError(
                f'Exposure {exposure_ms} ms was not written: no camera is open'
            )
        low, high = self.min_exposure, self.max_exposure
        if (low is not None and exposure_ms < low) or exposure_ms > high:
            _cam_log.warning(
                f'sim ExposureTime.SetValue({exposure_ms}ms) REFUSED range=[{low}, {high}]ms'
            )
            raise CameraWriteFailedError(
                f'The camera did not take ExposureTime = {exposure_ms} ms: '
                f'outside [{low}, {high}] ms'
            )
        with self._lock:
            self._exposure_us = float(exposure_ms) * 1000.0
            _cam_log.log(
                VERBOSE,
                f'sim ExposureTime.SetValue({float(exposure_ms) * 1000.0:.0f}us) (={exposure_ms}ms)',
            )
            _cam_log.debug(f'[CAM Sim   ] Exposure set to {exposure_ms}ms')
            return self._exposure_us

    def get_exposure_t(self) -> float:
        """Return exposure time in milliseconds.

        Returns:
            float: Exposure in ms, or -1 when the simulator is not active.
        """
        if not self.active:
            return -1
        return self._exposure_us / 1000.0

    def auto_exposure_t(self, state: bool = True) -> None:
        """Enable or disable simulated auto-exposure.

        Off beside a running auto-gain, the loop moves the gain alone. On
        with no auto-gain running, the mode is held and nothing moves.

        Args:
            state: True to enable, False to disable.
        """
        self._auto_exposure_enabled = state

    # ------------------------------------------------------------------
    # Temperature
    # ------------------------------------------------------------------
    def get_all_temperatures(self) -> dict:
        """Return synthetic temperature telemetry.

        Returns:
            dict: ``{'sensor': 35.0, 'board': 40.0}``.

        Raises:
            HardwareError: No camera is active.
        """
        if not self.active:
            raise _PartAbsentError('Camera temperature read: no camera is active')
        return {'sensor': 35.0, 'board': 40.0}

    def supports_temperature(self) -> bool:
        return bool(self.active)

    def supports_clock_latch(self) -> bool:
        return bool(self.active)

    def latch_clock(self) -> None:
        with self._lock:
            self._latched_ticks = self.camera_clock_ticks()

    def latched_clock_ticks(self) -> int:
        with self._lock:
            return self._latched_ticks

    # ------------------------------------------------------------------
    # Binning
    # ------------------------------------------------------------------
    def _set_hardware_binning(self, size: int) -> None:
        """Set hardware binning factor for the simulator.

        Args:
            size: Binning factor (1-4 inclusive).

        Raises:
            CameraWriteFailedError: ``size`` is outside 1-4; nothing was set.
        """
        if size < 1 or size > 4:
            raise CameraWriteFailedError(
                f'Binning {size} is not offered (1 to 4); nothing was written'
            )
        with self.update_camera_config(), self._lock:
            self._binning = size
            # Frame is in post-binning pixels, so a larger binning shrinks the
            # post-binning ceiling (native / binning); clamp the current frame
            # down to it, the same way Pylon clamps Width to the reduced
            # Width.Max. The UI re-pushes set_frame_size after a binning change,
            # but isolated binning changes (no frame re-push) still stay valid.
            self._width = min(self._width, self._native_width // size)
            self._height = min(self._height, self._native_height // size)
            _cam_log.info(f'sim set_binning_size({size})')

    @property
    def averaged_pixels(self) -> int:
        """The binned block's pixels when its profile averages them, as an IDS U3-34L does."""
        return self._binning**2 if self.profile.binning_modes[0] == 'Average' else 1

    def get_binning_size(self) -> int:
        """Return the simulator's current binning factor.

        Returns:
            int: Binning factor (1 = no binning).
        """
        return self._binning

    # ------------------------------------------------------------------
    # Z-dependent focus simulation
    # ------------------------------------------------------------------
    def set_z_position(self, z: float) -> None:
        """Tell the sensor where Z stands now (um), for focus simulation.

        Exposures starting from now are focused at it.

        Args:
            z: Current Z stage position in micrometers.
        """
        with self._lock:
            self._z_position = float(z)

    def set_stage_xy(self, x_um: float | None, y_um: float | None) -> None:
        """Tell the sensor where the stage's X and Y stand now (um).

        The field follows them in exposures starting from now. None for an axis the scope lacks holds the field
        still along it.
        """
        with self._lock:
            self._stage_xy = (x_um, y_um)

    def set_illumination(self, lit_ma: float, light: float | None = None) -> None:
        """Tell the sensor the light on the sample now.

        Exposures starting from now are lit by it.

        Args:
            lit_ma: The LED current lighting the sample, summed over the lit
                addresses; 0 for an unlit field.
            light: Each lit address's current times its layer's light per
                mA-second, summed. None takes the current at the light of a
                camera with no scope around it. It names no channel, so a
                slide drawn per channel shows nothing under it, and the
                cells show as a dark field shows them.
        """
        if light is None:
            light = float(lit_ma) * self._UNWIRED_LIGHT_PER_MA_S
        with self._lock:
            self._illumination = (float(lit_ma), {UNNAMED_LIGHT: float(light)})

    def set_outside_light(self, illumination_ma: float) -> None:
        """Light the sample from outside the scope, from now on.

        As an illuminator LVP does not drive: exposures starting from now
        are lit by it as well as by the LEDs, as the camera's reference LED
        lit at ``illumination_ma`` would light them, and no scope input
        tells it. 0 puts it out.
        """
        with self._lock:
            self._outside_light = float(illumination_ma)

    def _input_changed(self, name: str, value: object, changed_ns: int | None) -> None:
        """Record that input ``name`` holds ``value``, changed at ``changed_ns``.

        ``changed_ns`` is the host monotonic time its owner recorded the
        change, or None for now. A value equal to the newest recorded is no
        change. A time no later than the newest record's is now: the value
        was seen to change since that record, and the owner's time is a
        change before it.
        """
        with self._lock:
            history = self._input_history.setdefault(name, collections.deque())
            if history and history[-1][1] == value:
                return
            now = host_clock.steady_ns()
            at = now if changed_ns is None else min(changed_ns, now)
            if history and at <= history[-1][0]:
                at = now
            history.append((at, value))

    def _input_at(self, name: str, at_ns: int) -> object:
        """Input ``name``'s value as it stood at ``at_ns``. Call with ``_lock`` held.

        The newest recorded no later than ``at_ns``, or the oldest kept when
        every record is newer. Records older than that one can never be read
        again and are dropped.
        """
        history = self._input_history[name]
        while len(history) > 1 and history[1][0] <= at_ns:
            history.popleft()
        return history[0][1]

    def _read_scope_inputs(self) -> None:
        """Take the scope's Z, stage and light, each with when it changed. Call with ``_lock`` held."""
        if self._scope_inputs is None:
            return
        for name, (value, changed_ns) in self._scope_inputs().items():
            if value is None:
                continue
            getattr(type(self), self._SCOPE_INPUTS[name]).take(self, value, changed_ns)

    def get_z_position(self) -> float:
        """Return the current Z position used for focus simulation.

        Returns:
            float: Z position in micrometers.
        """
        return self._z_position

    def set_focal_z(self, z: float) -> None:
        """Set the Z position (um) where the sample is in focus.

        Args:
            z: Focal Z position in micrometers.
        """
        self._focal_z = float(z)
        self._defocused = {}

    def get_focal_z(self) -> float:
        """Return the Z position (um) where the sample is in focus.

        Returns:
            float: Focal Z position in micrometers.
        """
        return self._focal_z

    def get_nominal_focal_z(self) -> float:
        """Return the Z position (um) the sample nominally sits at.

        Where bring-up places the stage, as an operator focusing by eye
        would: within the camera's focal spread of the true focus, which an
        autofocus then finds.

        Returns:
            float: Nominal sample Z position in micrometers.
        """
        return self._NOMINAL_FOCAL_Z_UM

    # ------------------------------------------------------------------
    # Image generation
    # ------------------------------------------------------------------
    def _make_focus_target(self, h: int, w: int, binning: int) -> np.ndarray:
        """The focus target in focus, ``h`` x ``w`` at ``binning``, in 8-bit gray levels.

        Drawn at binning 1 through the objective's in-focus resolution and
        binned, as the specimen is, so its features and their blur are in
        sensor pixels at every binning.
        """
        key = (h, w, binning)
        if self._focus_target_cache is not None and self._focus_target_cache[0] == key:
            return self._focus_target_cache[1]
        drawn = in_focus(_focus_target_drawing(h * binning, w * binning))
        target = _binned(drawn, h, w, binning)
        self._focus_target_cache = (key, target)
        return target

    def _specimen_frame(
        self,
        exposure: SensorExposure,
        registers: _DrawingRegisters,
        step: int,
        channel: str | None = None,
        form: Form = Form.EMITTED,
    ) -> tuple[np.ndarray, str, tuple]:
        """The in-focus specimen as this frame sees it at drift ``step``, its source, and where it was cut.

        The frame is a region of the sensor, centered on the stage where
        ``exposure`` started: drawn at binning 1 at the objective's scale,
        then binned, as the sensor bins its pixels. The drift, when the camera
        was built with it, moves it a binned pixel a step; a still slide is
        cut at the center every frame. A slide drawn per channel is cut for
        ``channel``, and one drawn per field in ``form``; its cut and blur
        are kept under the channel's name and the form, so one channel's or
        form's picture is never served for another's.
        """
        h, w, b = registers.height, registers.width, registers.binning
        place = (h, w, b, exposure.x_um, exposure.y_um, exposure.pixel_size_um)
        if self._specimen.per_channel:
            drawn_for = {'channel': channel}
        elif self._specimen.per_field:
            drawn_for = {'form': form}
        else:
            drawn_for = {}
        slot = (step, *drawn_for.values())
        cached = self._specimen_cut.get(slot)
        if cached is None or cached[0] != place:
            dy, dx = self._drift_steps[step]
            shift = (dy * b, dx * b)
            frame = self._specimen.view(
                exposure.x_um,
                exposure.y_um,
                h * b,
                w * b,
                exposure.pixel_size_um,
                shift=shift,
                **drawn_for,
            )
            frame = _binned(frame, h, w, b)
            cached = self._specimen_cut[slot] = (place, frame)
        source = ' '.join(['specimen', *(str(each) for each in slot)])
        return cached[1], source, place

    def _summed_frame(
        self,
        exposure: SensorExposure,
        registers: _DrawingRegisters,
        dtype,
        max_val: int,
        lights: Mapping[tuple[str | None, Form], float],
        picture: Callable[[str | None, Form], tuple[np.ndarray, str, tuple | None]],
    ) -> np.ndarray:
        """A frame of several pictures of the slide, each by its own light, summed.

        ``lights`` keys each picture by the channel it is drawn for and the
        form its light shows; ``picture`` gives the in-focus picture for a
        key, its source and where it was cut. Each picture is defocused by
        its own light's field and lit as ``_render_sample`` lights one, and
        the sum saturates once, at full scale.
        """
        total = np.zeros((registers.height, registers.width), dtype=np.float32)
        for (channel, form), light in lights.items():
            brightness = self._brightness(exposure, registers, light)
            if brightness <= 0.0:
                continue
            sharp, source, place = picture(channel, form)
            img = self._defocus(sharp, source, place, form, exposure, registers)
            total += img.astype(np.float32) * (max_val / 255.0 * brightness)
        return np.minimum(total, max_val).astype(dtype)

    def _lit_slide(
        self,
        exposure: SensorExposure,
        registers: _DrawingRegisters,
        dtype,
        max_val: int,
        picture: Callable[[str | None, Form], tuple[np.ndarray, str, tuple | None]],
    ) -> np.ndarray:
        """A frame of a slide not drawn per channel, as each field lighting it shows it.

        ``picture`` is ``_summed_frame``'s: a slide drawn per field gives a
        picture per form, one drawn one way the same picture for each. With
        both fields lit, each form's picture is blurred by its own field's
        law and the two summed; with one lit, or none, the frame is one
        picture lit in one step by all the light.
        """
        forms = self._lit_forms(exposure)
        if len(forms) > 1:
            lights = {(None, form): light for form, light in forms.items()}
            return self._summed_frame(exposure, registers, dtype, max_val, lights, picture)
        form = next(iter(forms), Form.EMITTED)
        sharp, source, place = picture(None, form)
        return self._render_sample(
            sharp,
            source,
            place,
            dtype,
            max_val,
            self._brightness(exposure, registers),
            form,
            exposure,
            registers,
        )

    def _lit_forms(self, exposure: SensorExposure) -> dict[Form, float]:
        """The light on each of the cells' forms: a bright field's on the transmitted form, every other on the emitted.

        The light from outside the scope names no channel, so it lights the
        cells as a dark field does.
        """
        lights = dict(exposure.light_by_channel)
        outside = exposure.outside_light_ma * self._UNWIRED_LIGHT_PER_MA_S
        lights[UNNAMED_LIGHT] = lights.get(UNNAMED_LIGHT, 0.0) + outside
        return light_by_form(lights)

    def camera_clock_ticks(self) -> int:
        """The camera's clock now, in ``TIMESTAMP_TICK_HZ`` ticks: what a latch of it answers."""
        return host_clock.steady_ns() + self._clock_offset_ns

    def _start_exposure(self, started_ns: int) -> SensorExposure:
        """Start a frame's exposure at ``started_ns``. Call with ``_lock`` held.

        The registers, Z, the stage and the light are each as they stood at
        the start, read against the time each changed (``_input_at``). The objective is asked here, as the frame
        starts: the glass in the light path is not a setting the sensor
        applies. An unknown objective is None, which renders in focus;
        unwired, the camera has a nominal numerical aperture, as a camera
        built with no scope around it must.

        Args:
            started_ns: The host steady time the frame was due to start,
                earlier than now when the sensor loop runs late.
        """
        self._read_scope_inputs()
        x_um, y_um = self._input_at('stage_xy', started_ns)
        illumination_ma, light_by_channel = self._input_at('illumination', started_ns)
        outside_light_ma = self._input_at('outside_light_ma', started_ns)
        if self._numerical_aperture_func is None:
            aperture = self._UNWIRED_NUMERICAL_APERTURE
        else:
            aperture = self._numerical_aperture_func()
        um_per_px = None if self._pixel_size_func is None else self._pixel_size_func()
        self._frames_started += 1
        return SensorExposure(
            frame_id=self._frames_started,
            started_ticks=started_ns + self._clock_offset_ns,
            exposure_ms=self._input_at('exposure_us', started_ns) / 1000.0,
            gain_db=self._input_at('gain_db', started_ns),
            black_level=self._input_at('black_level', started_ns),
            illumination_ma=illumination_ma,
            light_by_channel=dict(light_by_channel),
            outside_light_ma=outside_light_ma,
            x_um=x_um,
            y_um=y_um,
            z_um=self._input_at('z_um', started_ns),
            z_end_um=None,
            numerical_aperture=aperture,
            pixel_size_um=um_per_px,
        )

    def _start_auto_loop(
        self,
        target_brightness: float,
        min_gain_db: float | None,
        max_gain_db: float | None,
        ae_max_exposure_ms: float | None,
        ae_min_exposure_ms: float | None,
        profile: AutoGainProfile,
        once: bool,
    ) -> None:
        """Run the auto loop from the exposure and gain held now. Call with ``_lock`` held.

        The gain bounds are held inside the range the gain node declares: a
        real body's loop drives the same node a manual write does and cannot
        leave its range, so a caller whose bounds reach past the profile (a
        ``current.json`` carried over from a body with a higher ceiling)
        still gets a gain this camera accepts when it writes it back.
        """
        if min_gain_db is not None:
            self._auto_gain_min = min_gain_db
        if max_gain_db is not None:
            self._auto_gain_max = max_gain_db
        low = self.min_gain if self.min_gain is not None else self._auto_gain_min
        high = self.max_gain if self.max_gain is not None else self._auto_gain_max
        shortest = self._read_min_exposure() if ae_min_exposure_ms is None else ae_min_exposure_ms
        longest = self.max_exposure if ae_max_exposure_ms is None else ae_max_exposure_ms
        self._auto_loop = _AutoLoop(
            target_brightness=target_brightness,
            exposure_us=(shortest * 1000.0, longest * 1000.0),
            gain_db=(
                min(max(self._auto_gain_min, low), high),
                min(max(self._auto_gain_max, low), high),
            ),
            profile=profile,
            once=once,
            next_frame=self._frames_started + 1,
        )

    def _step_auto_loop(self, exposure: SensorExposure, finished_ns: int) -> None:
        """Let the running auto loop measure one finished frame and move. Call with ``_lock`` held.

        It measures only a frame made under what it last wrote, so it never
        corrects one error twice; the frame exposing as it writes is not, so
        it moves every second frame. It is counted in the sensor's frames
        and its writes are dated at the frame's end, so a loaded host does
        not change its path.

        It measures the light the sample gives, not the drawn picture: 1.0
        is the specimen at its own gray levels, whatever the specimen, and a
        test pattern does not move it.

        Args:
            exposure: What the finished frame was exposed under.
            finished_ns: The host steady time it left the sensor.
        """
        loop = self._auto_loop
        if loop is None or exposure.frame_id < loop.next_frame:
            return
        seen = self._brightness(exposure, self._drawing_registers())
        farthest = self._AUTO_LOOP_FARTHEST
        ratio = loop.target_brightness / seen if seen > 0.0 else farthest
        ratio = min(max(ratio, 1.0 / farthest), farthest)
        step = 1.0 if abs(ratio - 1.0) <= self._AUTO_LOOP_SETTLED else ratio**self._AUTO_LOOP_SHARE
        if not self._auto_exposure_enabled:
            # Auto-exposure turned off beside a running auto-gain: the gain
            # alone moves.
            loop = dataclasses.replace(loop, exposure_us=(self._exposure_us, self._exposure_us))
        exposure_us, gain_db = loop.split(self._exposure_us * _factor(self._gain) * step)
        if math.isclose(exposure_us, self._exposure_us) and math.isclose(
            gain_db, self._gain, abs_tol=1e-6
        ):
            if loop.once:
                self._auto_loop = None
                self._auto_exposure_enabled = False
            return
        type(self)._exposure_us.take(self, exposure_us, finished_ns)
        type(self)._gain.take(self, gain_db, finished_ns)
        self._auto_loop.next_frame = self._frames_started + 1

    def _blur_sigma_px(
        self, exposure: SensorExposure, registers: _DrawingRegisters, form: Form
    ) -> float:
        """The defocus blur ``exposure`` was made with by the light that shows ``form``, as a sigma in pixels.

        The scene's law (``defocus_blur_um``) at the frame's distance from
        focus, in the frame's pixels.
        """
        if exposure.z_um is None or exposure.numerical_aperture is None:
            # No focus axis to read (a manual scope is focused by hand), or
            # no objective known: there is no focus to model.
            return 0.0
        blur_um = defocus_blur_um(
            exposure.z_um - registers.focal_z_um, exposure.numerical_aperture, form
        )
        # Drawn at the nominal scale when no scale is known (``Specimen.view``).
        um_per_px = NOMINAL_UM_PER_PX if exposure.pixel_size_um is None else exposure.pixel_size_um
        # A binned pixel is larger, so the same blur spans fewer of them.
        return blur_um / um_per_px / registers.binning

    def _defocus(
        self,
        sharp: np.ndarray,
        source: str,
        place: tuple | None,
        form: Form,
        exposure: SensorExposure,
        registers: _DrawingRegisters,
    ) -> np.ndarray:
        """``sharp``, cut at ``place``, as the objective imaged it for ``exposure`` by the light that shows ``form``.

        Kept a slot per source and form: one picture lit by both fields is
        blurred once by each, never once per frame by each in turn.
        """
        sigma = self._blur_sigma_px(exposure, registers, form)
        key = (sharp.shape, registers.binning, round(sigma, 2), place)
        cached = self._defocused.get((source, form))
        if cached is not None and cached[0] == key:
            return cached[1]
        blurred = _gaussian_blur(sharp, sigma)
        self._defocused[source, form] = (key, blurred)
        return blurred

    def _render_sample(
        self,
        sharp: np.ndarray,
        source: str,
        place: tuple | None,
        dtype,
        max_val: int,
        brightness: float,
        form: Form,
        exposure: SensorExposure,
        registers: _DrawingRegisters,
    ) -> np.ndarray:
        """A sample frame: defocused by the light that shows ``form``, scaled to ``dtype`` and lit.

        Its signal follows exposure, gain, light and focus, and each pixel
        saturates at full scale on its own, as a sensor's does: the
        specimen's brightest parts first. Zero stays zero: no light reached
        the sample.
        """
        if brightness <= 0.0:
            return np.zeros(sharp.shape, dtype=dtype)
        img = self._defocus(sharp, source, place, form, exposure, registers)
        if dtype == np.uint16:
            scaled = img.astype(np.float32) * (max_val / 255.0 * brightness)
            return np.minimum(scaled, max_val).astype(dtype)
        if brightness != 1.0:
            # Saturates at 255.
            return cv2.convertScaleAbs(img, alpha=brightness)
        # A frame of its own: the cached one would be shared with every
        # frame after it, and a reader may write into what it was handed.
        return np.array(img)

    @staticmethod
    def _brightness(
        exposure: SensorExposure, registers: _DrawingRegisters, light: float | None = None
    ) -> float:
        """The fraction of the specimen's own gray levels ``exposure`` renders:
        exposure (s) x linear gain x the light on the sample x the pixels'
        signal a binned pixel carries; 1.0 shows the field as it is, above 1
        its bright parts saturate. ``light`` is one light's share of the
        sample's, all of it when None.

        A camera sees what the illumination gives it, so an unlit field is
        black however long the exposure or however high the gain. Without
        this the simulator could not produce a dark frame at all, and the
        whole class of illumination failures -- an LED that did not come
        on, a channel left dark through a run -- was reproducible only on
        a bench.

        Unwired, the sample is lit (``_start_exposure``): a camera built
        with no scope around it has no illumination to ask about, and
        rendering it black would make every standalone camera test describe
        a fault.

        The gain is held in dB, so it multiplies the signal by 10^(dB/20).
        A sensor that sums a binned block collects the block's light in one
        pixel, so it is brighter by the block's size, as the cameras are.
        """
        exposure_s = exposure.exposure_ms / 1000.0
        lit = exposure.light if light is None else light
        return exposure_s * _factor(exposure.gain_db) * lit * registers.signal_per_pixel

    def _drawing_registers(self) -> _DrawingRegisters:
        """The registers a frame's drawing reads, as they stand now. Call with ``_lock`` held."""
        return _DrawingRegisters(
            height=self._height,
            width=self._width,
            pixel_format=self._pixel_format,
            binning=self._binning,
            binning_mode=self.profile.binning_modes[0],
            averaged_pixels=self.averaged_pixels,
            test_pattern=self._test_pattern,
            focal_z_um=self._focal_z,
            reverse_rows=self._reverse.get('ReverseY', False),
            reverse_columns=self._reverse.get('ReverseX', False),
        )

    def _read_out(self, drawn: np.ndarray, registers: _DrawingRegisters) -> np.ndarray:
        """The frame the host receives from a drawn one: the sensor's readout, then the driver's copy.

        The sensor reads its columns out reversed from the drawn frame
        unless ``ReverseX`` restores them, and its rows in the drawn order
        unless ``ReverseY`` reverses them, as the frame's registers stood.
        The copy turns what the sensor owes (``copy_oriented``) and makes a
        binned block's average its sum (``sum_of_averaged``), as a real
        driver's does.
        """
        sensor = drawn[::-1] if registers.reverse_rows else drawn
        if not registers.reverse_columns:
            sensor = sensor[:, ::-1]
        frame = copy_oriented(sensor, self.owed_reverse)
        if registers.averaged_pixels == 1:
            return frame
        return sum_of_averaged(
            frame,
            registers.averaged_pixels,
            average_bits=registers.sensor_bits,
            delivered_bits=self.significant_bits_for_format(registers.pixel_format),
        )

    def _generate_image(self, exposure: SensorExposure, registers: _DrawingRegisters) -> np.ndarray:
        """Generate a synthetic image as ``exposure`` made it, at ``registers``' geometry and pattern.

        Reads no writable register of the camera's own, so it runs off the
        camera's lock while writes land.
        """
        h = registers.height
        w = registers.width
        pattern = registers.test_pattern

        max_val = (1 << registers.sensor_bits) - 1
        dtype = np.uint8 if registers.sensor_bits == 8 else np.uint16

        brightness = self._brightness(exposure, registers)
        if pattern == 'black':
            img = np.zeros((h, w), dtype=dtype)
        elif pattern == 'white':
            img = np.full((h, w), max_val, dtype=dtype)
        elif pattern == 'noise':
            img = np.random.randint(0, int(max_val * min(1.0, brightness)) + 1, (h, w), dtype=dtype)
        elif pattern == 'focus_target':
            target = self._make_focus_target(h, w, registers.binning)

            def picture(channel: str | None, form: Form) -> tuple[np.ndarray, str, None]:
                return target, 'focus_target', None

            img = self._lit_slide(exposure, registers, dtype, max_val, picture)
        else:
            # No specific pattern was asked for: the specimen.
            if pattern != 'specimen':
                _cam_log.warning(
                    f'[SimCamera ] Unknown test pattern {pattern!r} -- rendering the specimen field'
                )
            step = self._drift_index % len(self._drift_steps)
            self._drift_index += 1

            def picture(channel: str | None, form: Form) -> tuple[np.ndarray, str, tuple]:
                return self._specimen_frame(exposure, registers, step, channel, form)

            if self._specimen.per_channel:
                # The light from outside the scope names no channel, so it
                # shows nothing on a slide drawn per channel.
                lights = {
                    (lit.channel, lit.form): light
                    for lit, light in exposure.light_by_channel.items()
                }
                img = self._summed_frame(exposure, registers, dtype, max_val, lights, picture)
            else:
                img = self._lit_slide(exposure, registers, dtype, max_val, picture)

        if exposure.black_level:
            # The offset lifts every pixel, and a pixel lifted past full scale
            # saturates there, as a sensor's output does; the integer cast
            # would otherwise wrap a bright pixel to near zero.
            img = np.minimum(np.rint(img.astype(np.float32) + exposure.black_level), max_val)
            img = img.astype(dtype)
        return img

    # grab_new_capture() inherited from Camera: the delivery thread is the
    # only producer, as a real camera's SDK thread is, so a still capture
    # waits for the stream rather than making a frame of its own.

    # ------------------------------------------------------------------
    # Gain
    # ------------------------------------------------------------------
    def get_gain(self) -> float:
        """Return the simulated camera gain.

        Returns:
            float: Gain in dB, or -1 when the camera is not active.
        """
        if not self.active:
            return -1
        return self._gain

    def get_auto_gain_mode(self) -> str:
        """The simulated auto-gain mode, as a camera names it."""
        loop = self._auto_loop
        if loop is None:
            return 'Off'
        return 'Once' if loop.once else 'Continuous'

    def get_auto_exposure_mode(self) -> str:
        """The simulated auto-exposure mode, as a camera names it."""
        if not self._auto_exposure_enabled:
            return 'Off'
        return 'Once' if self._auto_loop is not None and self._auto_loop.once else 'Continuous'

    # ------------------------------------------------------------------
    # Black level: an offset in DN of the delivered pixel format, added to
    # every rendered frame, so the value reported is what the image shows.
    # ------------------------------------------------------------------
    _BLACK_LEVEL_RANGE = (0.0, 64.0)

    def supports_black_level(self) -> bool:
        return bool(self.active)

    def get_black_level(self) -> float | None:
        if not self.active:
            return None
        return self._black_level

    def read_black_level_range(self) -> tuple[float, float] | None:
        if not self.active:
            return None
        return self._BLACK_LEVEL_RANGE

    def set_black_level(self, value: float) -> float:
        """Set the simulated black level; refused outside its range, as a
        real node refuses. Returns as ``gain`` does.

        Raises:
            CameraWriteFailedError: No camera is active, or the value is
                outside the range.
        """
        if not self.active:
            raise CameraWriteFailedError(f'BlackLevel {value} was not written: no camera is open')
        low, high = self._BLACK_LEVEL_RANGE
        if not low <= float(value) <= high:
            raise CameraWriteFailedError(
                f'The camera did not take BlackLevel = {value}: outside [{low}, {high}]'
            )
        with self._lock:
            self._black_level = float(value)
        return float(value)

    # ------------------------------------------------------------------
    # Conversion gain: on a camera built with the mode, 'High' or 'Low',
    # back to 'Low' at every connect.
    # ------------------------------------------------------------------
    def supports_conversion_gain_mode(self) -> bool:
        return bool(self.active) and self._has_conversion_gain_mode

    def set_conversion_gain_mode(self, mode: str) -> None:
        """Set the conversion gain mode, as the Pylon driver's does.

        Raises:
            CameraWriteFailedError: No camera is active, the mode is neither
                ``'High'`` nor ``'Low'``, or the camera was built without the
                mode.
        """
        if not self.active:
            raise CameraWriteFailedError('BslConversionGainMode was not written: no camera is open')
        if not self._has_conversion_gain_mode:
            raise CameraWriteFailedError(
                'BslConversionGainMode was not written: the camera does not offer it'
            )
        if mode not in ('Low', 'High'):
            raise CameraWriteFailedError(
                f'Conversion gain mode {mode!r} is not offered (Low or High); nothing was written'
            )
        with self._lock:
            self._conversion_gain_mode = mode

    def gain(self, value: float) -> float:
        """Set the simulated camera gain.

        Refuses a value outside the range the profile declares,
        as a real body's gain node does, so a refused gain is reachable in
        the simulator and not only on a bench. The simulated gain does not
        move on a refusal.

        While auto-gain runs, the write is accepted and answered
        but the gain stays where the loop holds it: a Basler body takes a
        Gain write under GainAuto=Continuous, reads it back, and its loop
        takes the node back at its next update, so a value meant for the
        sensor must be written once the loop is off.

        Args:
            value: Gain in dB.

        Returns:
            float: See ``Camera.gain``.

        Raises:
            CameraWriteFailedError: No camera is active, or the value is
                outside the range.
        """
        if not self.active:
            raise CameraWriteFailedError(f'Gain {value} dB was not written: no camera is open')
        low, high = self.min_gain, self.max_gain
        if (low is not None and float(value) < low) or (high is not None and float(value) > high):
            raise CameraWriteFailedError(
                f'The camera did not take Gain = {value} dB: outside [{low}, {high}] dB'
            )
        with self._lock:
            if self._auto_loop is None:
                self._gain = float(value)
            _cam_log.log(VERBOSE, f'sim Gain.SetValue({float(value):.3f})')
            _cam_log.debug(f'[CAM Sim   ] Gain set to {value}')
        return float(value)

    def auto_gain(
        self,
        state: bool = True,
        target_brightness: float = 0.5,
        min_gain_db: float | None = None,
        max_gain_db: float | None = None,
        ae_max_exposure_ms: float | None = None,
        ae_min_exposure_ms: float | None = None,
        profile: AutoGainProfile = AutoGainProfile.MINIMIZE_GAIN,
    ) -> None:
        """Enable or disable simulated continuous auto-gain and auto-exposure.

        The two loops switch together, as a Basler body's ``GainAuto`` and
        ``ExposureAuto`` do. Enabled, the loop starts from the exposure and
        gain held and follows the light frame by frame while the camera
        grabs (``_step_auto_loop``); disabled, both stay where it left them.

        Args:
            state: True to enable, False to disable.
            target_brightness: Normalized brightness target (0.0-1.0).
            min_gain_db: Optional lower bound in dB.
            max_gain_db: Optional upper bound in dB.
            ae_max_exposure_ms: The exposure ceiling; None for the camera's longest.
            ae_min_exposure_ms: The exposure lower bound; None for its shortest.
            profile: Which axis the loop moves first.
        """
        with self._lock:
            self._auto_exposure_enabled = state
            if state:
                self._start_auto_loop(
                    target_brightness,
                    min_gain_db,
                    max_gain_db,
                    ae_max_exposure_ms,
                    ae_min_exposure_ms,
                    profile,
                    once=False,
                )
            else:
                self._auto_loop = None
            _cam_log.info(
                f'sim auto_gain(state={state}, target={target_brightness}, min_db={min_gain_db}, '
                f'max_db={max_gain_db}, ae_min_ms={ae_min_exposure_ms}, '
                f'ae_max_ms={ae_max_exposure_ms}, profile={profile})'
            )

    def auto_gain_once(
        self,
        state: bool = True,
        target_brightness: float = 0.5,
        min_gain_db: float | None = None,
        max_gain_db: float | None = None,
        ae_max_exposure_ms: float | None = None,
        ae_min_exposure_ms: float | None = None,
        profile: AutoGainProfile = AutoGainProfile.MINIMIZE_GAIN,
    ) -> None:
        """Run the simulated auto loop once, to where it settles.

        The loop ``auto_gain`` runs, turning itself off when it holds still
        or can go no further, as a Basler body's ``Once`` does. It runs on
        the frames after this returns.

        Args:
            state: True to run, False to no-op.
            target_brightness: Normalized brightness target (0.0-1.0).
            min_gain_db: Optional lower bound in dB.
            max_gain_db: Optional upper bound in dB.
            ae_max_exposure_ms: The exposure ceiling, as ``auto_gain``'s.
            ae_min_exposure_ms: The exposure lower bound, as ``auto_gain``'s.
            profile: As ``auto_gain``'s.
        """
        if state:
            with self._lock:
                self._auto_exposure_enabled = True
                self._start_auto_loop(
                    target_brightness,
                    min_gain_db,
                    max_gain_db,
                    ae_max_exposure_ms,
                    ae_min_exposure_ms,
                    profile,
                    once=True,
                )

    # ------------------------------------------------------------------
    # Test pattern
    # ------------------------------------------------------------------
    def set_test_pattern(self, enabled: bool = False, pattern: str = 'Black') -> None:
        """Enable or disable the simulator's test pattern generator.

        Args:
            enabled: True to enable the pattern, False to revert to the
                specimen field the live view normally shows.
            pattern: Pattern name (case-insensitive). Common values:
                ``'black'``, ``'white'``, ``'noise'``, ``'focus_target'``.
        """
        if enabled:
            self._test_pattern = pattern.lower()
        else:
            # Back to the specimen field, not a static ramp: turning a test
            # pattern OFF must restore what the view showed before it went on.
            self._test_pattern = 'specimen'
