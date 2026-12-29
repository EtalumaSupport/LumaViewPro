# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterator, Mapping
import contextlib
from dataclasses import dataclass
import enum
import re
import threading
import time
from types import MappingProxyType
from typing import Any, ClassVar

import cv2
import numpy as np

from _lumascope.lib import profile_trace
from _lumascope.lib.log_helpers import camera_logger as _cam_log
from _lumascope.lib.log_helpers import log_to, logger
from _lumascope.lib.log_helpers import VERBOSE
from _lumascope.lib.real_numbers import is_finite_number
from _lumascope.lib.sum_depth import summed_significant_bits

from _lumascope.drivers import host_clock
from _lumascope.drivers.aoi_geometry import AoiPlan, center_crop, plan_aoi
from _lumascope.drivers.camera_profiles import CameraProfile, lookup_profile
from _lumascope.drivers.exceptions import (
    CameraNoAnswerError,
    CameraReadFailedError,
    CameraStreamStartFailedError,
    CameraWriteFailedError,
    HardwareError,
)

default_max_exposure = 1_000  # in ms


@dataclass(frozen=True)
class FrameGrid:
    """The hardware windows a camera can acquire at its current binning, in displayed pixels.

    ``plan_aoi`` reads it: the legal sizes are ``size_min + k * step`` up to
    ``max_size``, and the legal offsets ``offset_min + k * offset_step``. A
    camera that centers its own window (``offset_step`` 1) is handed offsets
    it does not write; the crop centers on the window either way.
    """

    step: tuple[int, int]
    max_size: tuple[int, int]
    size_min: tuple[int, int] = (0, 0)
    offset_step: tuple[int, int] = (1, 1)
    offset_min: tuple[int, int] = (0, 0)
    bias: tuple[int, int] = (0, 0)


@dataclass(frozen=True)
class FrameWindow:
    """The window a camera acquires and the part of it the camera delivers.

    The acquired size travels with the crop, so a frame of any other size, made
    under a window no longer set, is recognized and not stored rather than
    cropped wrong. ``crop`` is ``(x0, y0, width, height)``, or None when the
    acquired window is the delivered one.
    """

    acquired_width: int
    acquired_height: int
    crop: tuple[int, int, int, int] | None

    @property
    def size(self) -> dict:
        """The delivered size, ``{'width', 'height'}``."""
        if self.crop is None:
            return {'width': self.acquired_width, 'height': self.acquired_height}
        return {'width': self.crop[2], 'height': self.crop[3]}

    @classmethod
    def from_plan(cls, plan: AoiPlan) -> 'FrameWindow':
        crop = (
            (plan.crop_x0, plan.crop_y0, plan.crop_width, plan.crop_height)
            if plan.needs_crop
            else None
        )
        return cls(plan.acq_width, plan.acq_height, crop)


@dataclass(frozen=True, slots=True)
class HandOver:
    """Where a driver first had a frame: its ordinal, its steady time and its wall time, taken together.

    A driver takes it from its handler (``ImageHandlerBase.hand_over``) at the
    point the frame leaves the camera's side -- the SDK callback, the poll
    thread, the end of the frame on the wire -- and carries it with the frame
    through whatever queue stands between there and the store. A change is
    placed in the frame stream by the same count, so a frame that was on its
    way when the change was made is numbered before it however long the
    host's queue held it.

    Attributes:
        seq: The handler's hand-over ordinal: unique, only rising, and may
            skip a number for a frame handed over but never stored.
        arrived_ns: The scope's steady clock (``ScopeSession.host_steady_ns``) at
            the hand-over.
        wall_ns: The host's wall clock (``time.time_ns()``) at the
            hand-over: the arrival a saved file states, taken at the same
            moment as ``arrived_ns`` so the two name one arrival on every
            camera.
    """

    seq: int
    arrived_ns: int
    wall_ns: int


@dataclass(frozen=True, slots=True, eq=False)
class Frame:
    """One delivered frame and the facts known when it was stored.

    The camera's frame store builds it once, as the frame arrives, and every
    reader -- a grab, a capture, the preview, each frame listener --
    holds that one record, so the pixels, the arrival number, the depth and
    the chunks it carries are always the same frame's. Read-only throughout:
    the pixels refuse a write and the chunks are a read-only mapping. Two
    records are equal only when they are the same delivery (identity).

    Attributes:
        image: The pixels, cropped to the camera's window, read-only.
        seq: Hand-over ordinal: how many frames this camera's handler had
            been handed when the driver first had this one.
            Only goes up, whatever the clocks do, and may skip a number for a
            frame handed over and never stored.
        stored: How many frames this camera's handler had stored, this one
            included. The
            frames stored between two records are the difference less one;
            the hand-over numbers overstate it by every frame never stored.
        arrived_ns: The scope's steady clock (``ScopeSession.host_steady_ns``) at
            the hand-over, where the driver first had the frame: a steady time
            to set against when a change was made.
        wall_ns: The host's wall clock (``time.time_ns()``) at the
            hand-over, the arrival a saved file states. It can step
            backwards; order by ``seq``.
        significant_bits: Payload depth of these pixels (12 for Mono12 in a
            uint16 container), from the frame's own format.
        white_bits: The depth whose full scale is white when the frame is
            shown: ``significant_bits``, or below it for a frame whose values
            pass one pixel's full scale.
        chunks: The camera's per-frame metadata (``ExposureTime``, ``Gain``,
            ``FrameID``, ``Timestamp`` on a Basler; ``FrameID`` alone on an
            IDS), or None for a camera that stamps none (FX2).
    """

    image: np.ndarray
    seq: int
    stored: int
    arrived_ns: int
    wall_ns: int
    significant_bits: int
    white_bits: int
    chunks: Mapping[str, int | float] | None


@dataclass(frozen=True, slots=True)
class CameraNodeValue:
    """One of the camera's named settings, as the camera answered a read of it.

    Attributes:
        value: The node's value. An enumeration's is its symbolic name
            (``'Mono8'``), not its number.
        unit: The unit the node states (``'dB'``, ``'us'``), or ``''`` for a
            node that states none.
    """

    value: int | float | bool | str
    unit: str


class AutoGainProfile(enum.StrEnum):
    """Which axis a camera's auto loop moves first toward its target.

    Attributes:
        MINIMIZE_GAIN: Exposure first; gain rises from its lower bound only
            once exposure is at its upper bound. Read noise stays lowest,
            at the cost of exposure time: transmitted light, which is bright.
        MINIMIZE_EXPOSURE: Gain first; exposure grows from its lower bound
            only once gain is at its upper bound. The light is on for the
            shortest time: emitted light, which bleaches.
    """

    MINIMIZE_GAIN = 'minimize_gain'
    MINIMIZE_EXPOSURE = 'minimize_exposure'


class CameraNodeHasNoValue(enum.StrEnum):
    """A named node the camera has that holds no value to read, by why.

    Decided by the node's type before its access is asked, so a category
    (which the SDK calls readable) and a command (which it does not) are
    named for what they are.

    Attributes:
        COMMAND: A command: it is executed, never read.
        CATEGORY: A category: it groups other nodes.
        REGISTER: A raw register block, read as bytes, not as a value.
        PORT: The port the nodes are read through.
        ENUM_ENTRY: One entry of an enumeration; the enumeration holds the
            value.
        NOT_READABLE_NOW: A value node the camera does not offer for reading
            in its present state, as when another setting disables it.
    """

    COMMAND = 'command'
    CATEGORY = 'category'
    REGISTER = 'register'
    PORT = 'port'
    ENUM_ENTRY = 'enum_entry'
    NOT_READABLE_NOW = 'not_readable_now'


def node_snapshot_value(
    read: Callable[[str], CameraNodeValue | CameraNodeHasNoValue | None], *names: str
) -> int | float | bool | str:
    """A diagnostic snapshot's entry for one setting: its value, or a string saying why there is none.

    ``read`` is the driver's reader of one name. The names are tried in
    order and the first value answered is the entry, so a setting a newer
    camera names one way and an older one another (``BslResultingAcquisitionFrameRate``,
    ``ResultingFrameRate``) is one entry. With no value, the entry names the
    last reason met: ``'<missing>'`` when no name is on the map,
    ``'<no value: <kind>>'`` for a node that holds none
    (``CameraNodeHasNoValue``), ``'<read err: <type>>'`` for a read that
    raised, the type the SDK's own. A snapshot lists every entry it can, so
    no read stops it; the reader itself raises.
    """
    entry = '<missing>'
    for name in names:
        try:
            answer = read(name)
        except HardwareError as e:
            sdk_error = e.__cause__ if isinstance(e, CameraReadFailedError) and e.__cause__ else e
            entry = f'<read err: {type(sdk_error).__name__}>'
            continue
        if answer is None:
            continue
        if isinstance(answer, CameraNodeHasNoValue):
            entry = f'<no value: {answer}>'
            continue
        return answer.value
    return entry


# The words naming the connect-time step that sets the frame's orientation.
ORIENTATION_STEP = 'the image orientation'


@dataclass(frozen=True)
class OwedReverse:
    """The reverses a camera's sensor did not take, which its copy of each frame applies.

    Every frame a driver delivers has row 0 at the top of the picture and
    column 0 at its left, as an image viewer, a TIFF and a JPEG draw it. A
    sensor that can reverse its rows (``ReverseY``) and its columns
    (``ReverseX``) delivers that order itself; an axis it cannot reverse is
    owed, and turned in the copy the driver already makes
    (``copy_oriented``).

    Attributes:
        rows: The frame's rows are turned in the copy.
        columns: The frame's columns are turned in the copy.
    """

    rows: bool = False
    columns: bool = False


NOTHING_OWED = OwedReverse()

# Each sensor reverse, by the node that sets it and the axis it turns.
_REVERSE_NODES = (('ReverseY', 'rows'), ('ReverseX', 'columns'))


def copy_oriented(
    array: np.ndarray, owed: OwedReverse, window: FrameWindow | None = None
) -> np.ndarray:
    """A C-contiguous copy of a delivered frame, with the reverses its sensor owes applied.

    The one place a frame's rows or columns are turned: nothing above the
    drivers turns a frame. ``window`` cuts the turned frame to its crop in
    the same copy (``ImageHandlerBase.window_to_cut``).
    """
    if owed.rows:
        array = array[::-1]
    if owed.columns:
        array = array[:, ::-1]
    if window is not None and window.crop is not None:
        array = center_crop(array, *window.crop)
    return np.array(array, order='C', copy=True)


def sum_of_averaged(
    average: np.ndarray, pixels: int, *, average_bits: int, delivered_bits: int
) -> np.ndarray:
    """A frame whose every pixel is the average of ``pixels`` sensor pixels, as their sum.

    For a sensor that averages a binned block where a summing one adds it, so
    binning brightens the image on both. A sum delivered in 8 bits clips at
    255; a deeper one keeps every value, up to its 16-bit container
    (``Camera.delivered_significant_bits`` is its depth).

    Args:
        average: The averaged frame, at the depth the sensor gave it.
        pixels: How many sensor pixels each average was taken over.
        average_bits: The depth of ``average``. A frame delivered in 8 bits
            is multiplied before it is reduced, so the steps the average
            holds below 8 bits are kept.
        delivered_bits: The depth one unbinned pixel is delivered at.
    """
    if delivered_bits <= 8:
        return cv2.convertScaleAbs(average, alpha=pixels / (1 << (average_bits - delivered_bits)))
    return cv2.multiply(average, pixels)


def orientation_owed(
    read: Callable[[str], CameraNodeValue | CameraNodeHasNoValue | None],
    writable: Callable[[str], bool],
    write: Callable[[str, bool], None],
) -> OwedReverse:
    """Set the sensor's reverses at connect; the axes it could not take, owed to the copy.

    For ``ReverseY`` and then ``ReverseX``, read through the driver's
    reader that raises on a failed read:

    - absent: owed;
    - present and writable: written True and read back; True is taken;
    - present and read-only: its value decides; True is taken (the sensor
      already reverses, so the copy must not turn it again), False owed.

    Anything else leaves the orientation unknown, and a camera whose frame
    could arrive either way up does not come up.

    Args:
        read: The driver's reader of one remote-device node
            (``read_node``'s answer: a value, why there is none, or None
            for a node the camera does not have).
        writable: Whether the camera takes a write of the named node.
        write: Writes the named node.

    Raises:
        CameraReadFailedError: A read of a node failed, or a node present
            holds no value to read; its words name the step and the node.
        CameraWriteFailedError: A write failed, or its read-back is not
            True; its words name the step and the node.
        CameraNoAnswerError: The camera did not answer a write; its words
            name the step and the node.
    """
    owed = {}
    for node, axis in _REVERSE_NODES:
        step = f'{ORIENTATION_STEP} ({node})'
        try:
            value = read(node)
            if value is None:
                owed[axis] = True
                continue
            if not isinstance(value, CameraNodeValue):
                raise CameraReadFailedError(
                    f'{node} is present and holds no value to read ({value})'
                )
            if not writable(node):
                owed[axis] = value.value is not True
                continue
            write(node, True)
            back = read(node)
        except (CameraReadFailedError, CameraWriteFailedError, CameraNoAnswerError) as e:
            raise type(e)(f'{step}: {e}') from e
        if not (isinstance(back, CameraNodeValue) and back.value is True):
            raise CameraWriteFailedError(f'{step}: written True, read back {back}')
        owed[axis] = False
    result = OwedReverse(**owed)
    _cam_log.info(
        f'[CAM Class ] {ORIENTATION_STEP}: '
        + ', '.join(
            f'{node} {"owed to the copy" if getattr(result, axis) else "taken"}'
            for node, axis in _REVERSE_NODES
        )
    )
    return result


class ImageHandlerBase:
    """Base class for camera image handlers (IDS and Pylon).

    Provides thread-safe storage of the latest frame, which every reader
    shares read-only, failure counting
    with auto-stop, and a consistent API for the Camera.grab() method.
    """

    MAX_CONSECUTIVE_FAILURES = 128

    def __init__(self):
        self._frame_lock = threading.Lock()
        # Signalled under the frame lock each time a frame is stored, so a
        # wait for the next stored frame sleeps until the store, not a poll.
        self._stored = threading.Condition(self._frame_lock)
        # The last stored frame, whole: its pixels, depth, chunks and number
        # travel together, so no reader can pair one frame's pixels with
        # another's facts. None until a frame is stored, and after a failed
        # grab or a reset.
        self._last_frame: Frame | None = None
        # Hand-over ordinal: how many frames the driver has handed this
        # handler, counted where it first had each, whatever thread that is.
        # Frame validity decides whether a frame predates a hardware write by
        # comparing these, so the value must be something that cannot run
        # backwards -- a wall clock can (DST, an NTP step, a VM resume), and a
        # settle count measured against a timestamp that jumped forward never
        # completes. Counted at the hand-over, not the store, so a frame still
        # in a host queue when a write goes out is numbered before it.
        self._frames_handed_over = 0
        # How many frames were stored, and the bytes they took on the link,
        # counted together so the wire rate is measured over the same frames
        # as the frame rate.
        self._frames_stored = 0
        self._bytes_delivered = 0
        self._failed_grabs = 0
        # The camera's window, pushed here by the camera (set_frame_size, a
        # binning change, a rebuilt handler). None stores every frame as it
        # arrives.
        self.frame_window: FrameWindow | None = None
        self._frames_of_another_window = 0
        self._reported_window: FrameWindow | None = None
        # Per-frame consumers (manual record today; per-frame plugins later).
        # Snapshotted-then-released under _frame_lock at _store_frame time so
        # a slow callback never holds the SDK thread.
        self._frame_callbacks: list = []
        # Grab-arrival census. This is the ONE site every driver funnels
        # through, and it fires whether or not a listener is attached -- the
        # only way to learn whether the camera keeps delivering during a
        # protocol run, when the record listener is unregistered and nothing
        # downstream would notice a stalled stream. Batched because a per-row
        # write here would land inside the interval it times. Arrivals are a
        # property of the camera rather than of a recording: this instance
        # outlives every recording and keeps firing between them, so rows
        # correlate to a recording by timestamp against a recording-scoped
        # trace rather than by an id carried here.
        self._arrival_trace = profile_trace.BatchTrace(
            'camera_arrival_trace.csv',
            'ts_ms,interarrival_ms,n_listeners,fanout_ms,significant_bits,frame_bytes',
            profile_trace.NO_RECORDING,
        )
        self._last_arrival_t = None

    def hand_over(self) -> HandOver:
        """Number a frame the driver has just had from the camera, and time it
        on the steady clock and the wall clock.

        Called once per frame where the driver first has it, before any queue
        between there and ``_store_frame``. A frame handed over and then
        dropped (displaced, damaged, of another window) leaves its number
        unused; nothing reads the numbers as consecutive.
        """
        with self._frame_lock:
            self._frames_handed_over += 1
            return HandOver(self._frames_handed_over, host_clock.steady_ns(), host_clock.wall_ns())

    @property
    def frames_delivered(self) -> int:
        """How many frames the driver has handed this handler since construction.

        Read at the moment a hardware write is issued, this is the ordinal of
        the last frame the driver already had -- so a later frame can be told
        apart from one that was already in flight, including one still in a
        host queue on its way to the store.
        """
        with self._frame_lock:
            return self._frames_handed_over

    @property
    def delivered_counts(self) -> tuple[int, int]:
        """``(frames, wire bytes)`` this handler has stored since construction.

        Read together under the lock, so a rate taken from two readings
        counts the bytes of exactly the frames it counts. A store that has
        stopped while frames are still handed over stops these, so a wedged
        store stage reads as a stalled stream.
        """
        with self._frame_lock:
            return self._frames_stored, self._bytes_delivered

    def get_last_image(self) -> Frame | None:
        """The last stored frame, or None when there is none. Thread-safe.

        The record is the one the store built, shared with every other reader;
        its pixels are read-only, so a caller that draws on them draws on its
        own copy. The next frame replaces the record, never changes it.

        On a stalled stream this keeps returning the last stored frame, so a
        live preview can freeze without an error surfacing here. Capture and
        autofocus paths must not rely on this method for freshness: they go
        through grab_new_capture(), which waits for a frame stored after the
        call (``wait_for_frame_after``), and a summed capture additionally requires each
        frame's arrival ordinal to exceed the one before it.
        """
        with self._frame_lock:
            return self._last_frame

    def wait_for_frame_after(self, since: int, timeout_s: float) -> bool:
        """True once more than ``since`` frames are stored; False on timeout.

        ``since`` is a stored count (``delivered_counts[0]``), never the
        hand-over ordinal: a frame handed over before the call but still on
        its way to the store would satisfy an ordinal, and the capture would
        take the frame stored before it asked. A frame handed over and not
        stored (made under another window) does not end the wait.
        """
        deadline = time.monotonic() + timeout_s
        with self._stored:
            while self._frames_stored <= since:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return False
                self._stored.wait(remaining)
            return True

    def reset(self) -> None:
        """Clear frame buffer and failure counter.

        Deliberately leaves ``_frames_handed_over`` alone. It is an ordinal, not
        buffer state: restarting it would let a frame arriving after a reset
        carry a lower number than one that arrived before, which is exactly
        the backwards step the ordinal exists to rule out. The buffered
        frame's own ordinal clears with the frame it describes.
        """
        with self._frame_lock:
            self._last_frame = None
        self._failed_grabs = 0

    def register_frame_callback(self, cb: Callable[[Frame], None]) -> None:
        """Register a per-frame callback fired after every successful grab.

        Callback signature: ``cb(frame)``, the stored ``Frame``. Runs on the
        worker thread that processes SDK callbacks (Pylon
        ``PylonImageGrabWorker`` for Stage B of the OnImageGrabbed split
        / IDS grab loop / simulated delivery thread). The Pylon SDK's native grab
        thread (``PylonImageGrab``) only enqueues to Stage B and does
        not fire callbacks directly. Callbacks MUST NOT block -- they
        share the worker thread with the next frame. Heavy work (file IO,
        image conversion) belongs on an executor; the callback's job is
        fast decision + enqueue.

        Registration is idempotent for the same callable.
        """
        with self._frame_lock:
            if cb not in self._frame_callbacks:
                self._frame_callbacks.append(cb)

    def unregister_frame_callback(self, cb) -> None:
        """Remove a callback registered via ``register_frame_callback``.

        No-op when ``cb`` is not currently registered.
        """
        with self._frame_lock, contextlib.suppress(ValueError):
            self._frame_callbacks.remove(cb)

    def window_to_cut(self, shape: tuple[int, ...]) -> FrameWindow | None:
        """The window a driver cuts a frame of ``shape`` to in the copy it makes, or None.

        None when the frame is delivered whole, or was made under another
        window, which ``_store_frame`` judges. A driver that cuts hands the
        window on as ``cut_to``.
        """
        window = self.frame_window
        if window is None or window.crop is None:
            return None
        if tuple(shape[:2]) != (window.acquired_height, window.acquired_width):
            return None
        return window

    def _store_frame(
        self,
        image,
        chunks: dict[str, int | float] | None = None,
        *,
        cut_to: FrameWindow | None = None,
        handed_over: HandOver,
        significant_bits: int,
        white_bits: int,
        wire_bytes: int,
    ) -> Frame | None:
        """Called by subclass when a new frame is successfully grabbed.

        Args:
            image: numpy array (already copied from SDK buffer).
            chunks: optional per-frame metadata dict, what the camera says
                of this frame (``Frame.chunks``). None for a camera that says
                nothing.
            cut_to: The window the driver's copy already cut ``image`` to
                (``window_to_cut``); None for a frame as acquired.
            handed_over: The frame's ``hand_over()``, taken where the driver
                first had it -- REQUIRED, so no frame is stored without the
                ordinal and steady time a change is set against, and none is
                numbered or timed by when a host queue let it through.
            significant_bits: payload depth of THIS frame -- REQUIRED, so a frame
                can never be buffered without the depth needed to interpret it.
                The subclass derives it from the frame itself (the grab result's
                pixel type, or the delivered array's container width for cameras
                that deliver true container-depth frames), so the depth and the
                pixels stay together and a later format switch cannot make the
                buffered frame's depth read wrong.
            white_bits: the depth whose full scale THIS frame is shown white
                at (``Frame.white_bits``) -- REQUIRED, so a driver whose
                values pass one pixel's full scale cannot leave them shown
                against the wider range, dark.
            wire_bytes: the bytes THIS frame took on the link -- REQUIRED, so
                the wire rate cannot be left uncounted for a driver. The
                transport's own figure for the frame (the grab result's
                payload, the buffer's filled size, the bytes the stream
                carried), never the host array's size: a packed format is
                smaller on the link than in memory, and the link carries the
                whole acquired window before any crop below.

        A frame its driver did not cut is cropped to the camera's window
        here, the one place every driver's frames are stored; a frame of
        another size than the window acquires, or cut to another window, was
        made under a window no longer set and is not stored. The crop is a
        copy: a view would be copied again by each reader that needs its
        rows together, and would keep the pixels outside it in memory.

        The stored frame is read-only: one array reaches every listener, the
        preview and a capture, so a write by any of them would change the
        pixels the others hold. numpy lets the array that owns the data be
        made writeable again, so no production code does
        (tests/guards/test_no_frame_is_made_writeable_again.py).

        Returns:
            The stored ``Frame``, the record every reader is handed; None when
            the frame was made under another window and is not stored.
        """
        window = self.frame_window
        if window is not None:
            if cut_to is not None:
                acquired = (cut_to.acquired_height, cut_to.acquired_width)
                current = cut_to == window
            else:
                acquired = image.shape[:2]
                current = acquired == (window.acquired_height, window.acquired_width)
            if not current:
                self._skip_frame_of_another_window(acquired, window)
                return None
            if cut_to is None and window.crop is not None:
                image = np.array(center_crop(image, *window.crop), order='C', copy=True)
        image.flags.writeable = False
        _tracing = profile_trace.ENABLE_PROFILE_TRACE
        if _tracing:
            _arrive_t = time.perf_counter()
            _gap_ms = (
                -1.0
                if self._last_arrival_t is None
                else (_arrive_t - self._last_arrival_t) * 1000.0
            )
            self._last_arrival_t = _arrive_t
        chunks = MappingProxyType(dict(chunks)) if chunks is not None else None
        with self._frame_lock:
            self._frames_stored += 1
            self._bytes_delivered += wire_bytes
            frame = Frame(
                image=image,
                seq=handed_over.seq,
                stored=self._frames_stored,
                arrived_ns=handed_over.arrived_ns,
                wall_ns=handed_over.wall_ns,
                significant_bits=significant_bits,
                white_bits=white_bits,
                chunks=chunks,
            )
            self._last_frame = frame
            cbs = list(self._frame_callbacks)
            self._stored.notify_all()
        self._failed_grabs = 0
        # Snapshot under lock + invoke outside: a callback that takes >0
        # microseconds never extends the SDK thread's lock hold past the
        # storage write. One failing callback can't block its peers.
        _fanout_t = time.perf_counter() if _tracing else None
        for cb in cbs:
            try:
                cb(frame)
            except Exception as e:  # noqa: BLE001 -- each frame callback, a consumer of ours
                _cam_log.exception(f'[CAM Class ] frame callback raised: {e}')
        if _tracing:
            self._arrival_trace.add(
                [
                    f'{time.time() * 1000.0:.3f}',
                    f'{_gap_ms:.3f}',
                    len(cbs),
                    f'{(time.perf_counter() - _fanout_t) * 1000.0:.3f}',
                    significant_bits,
                    getattr(image, 'nbytes', 0),
                ]
            )
        return frame

    def _skip_frame_of_another_window(self, acquired: tuple[int, int], window: FrameWindow) -> None:
        """Count a frame made under another window, said once per window."""
        self._frames_of_another_window += 1
        if self._reported_window is not window:
            self._reported_window = window
            _cam_log.info(
                f'[CAM Class ] a {acquired[1]}x{acquired[0]} frame arrived for the '
                f'{window.acquired_width}x{window.acquired_height} window: made before the '
                f'window changed, not stored ({self._frames_of_another_window} so far)'
            )

    def _record_failure(self):
        """Called by subclass when a grab fails; the subclass logs it with its cause.

        Returns True if the failure count has reached MAX_CONSECUTIVE_FAILURES,
        indicating the caller should stop grabbing.
        """
        with self._frame_lock:
            self._last_frame = None
        self._failed_grabs += 1
        return self._failed_grabs >= self.MAX_CONSECUTIVE_FAILURES


# The SDKs' names for a link, as the one vocabulary a caller compares: Basler's
# device class, GenICam's DeviceTLType. A name not listed passes through as the
# SDK gave it rather than being guessed into one of these.
_TRANSPORT_NAMES = {
    'BaslerUsb': 'USB3',
    'BaslerGigE': 'GigE',
    'USB3Vision': 'USB3',
    'GigEVision': 'GigE',
}


def declared_speed(value: float, genicam_unit: str) -> tuple[float, str] | None:
    """A GenICam speed node's value with the unit the node declares, or None.

    A node that declares no unit (GenICam's empty string; a daA3840-45um's
    DeviceLinkSpeed) gives a number no caller can read, so it is no speed.
    """
    return (value, genicam_unit) if genicam_unit else None


def link_info(
    *,
    transport: str | None = None,
    link_speed: tuple[float, str] | None = None,
    packet_size_bytes: int | None = None,
    inter_packet_delay_ticks: int | None = None,
    host_address: str | None = None,
) -> dict:
    """The one shape of a camera's link report; None where the camera does
    not report a field. ``transport`` is mapped to 'USB3' / 'GigE' / 'USB2'
    where the SDK's name is a known one.

    ``link_speed`` is the negotiated speed and its unit, taken together so
    a speed never arrives without one. It is carried in the unit the camera
    declares, never converted: Basler's DeviceLinkSpeed is in a unit that
    varies by model (bits per second on newer bodies), so a fixed
    conversion would be wrong on some.

    ``host_address`` is the IPv4 address of the host adapter a GigE camera
    streams to, as the camera's SDK reports it.
    """
    speed, unit = link_speed if link_speed is not None else (None, None)
    return {
        'transport': _TRANSPORT_NAMES.get(transport, transport),
        'link_speed': speed,
        'link_speed_unit': unit,
        'packet_size_bytes': packet_size_bytes,
        'inter_packet_delay_ticks': inter_packet_delay_ticks,
        'host_address': host_address,
    }


def no_hardware_auto_mode(driver: str, member: str, mode: str) -> NotImplementedError:
    """The error an auto-mode member raises on a camera with no such mode.

    Its profile declares the mode absent and the API reads the profile
    before any auto-mode call, so reaching one of these members is a caller
    that skipped that read. An answer here would be a lie: nothing was
    written, and there is no loop to report on.
    """
    return NotImplementedError(
        f'{driver} {member}: this camera has no hardware {mode}; '
        'the API reads the camera profile and never asks'
    )


class Camera(ABC):
    # Color + native bit depth contract surfaced through scope.capabilities.
    # Drivers override as needed: True for true color cameras (Bayer / 3-channel
    # sensors); 8-bit for a camera that streams only 8 bits (the Classic's
    # MT9P031); 16-bit container for sensors that pack Mono10 /
    # Mono12 / Mono16 into uint16 buffers (Pylon family). The container width
    # rather than the wire-level payload bits: downstream allocators size
    # buffers to the container, not the payload.
    is_color_native: bool = False
    native_bit_depth: int = 16
    # The parts of the connect-time configuration (``init_camera_config``)
    # the camera did not take, by name; bring-up reports them. Empty for a
    # driver with no such configuration, and before it runs.
    config_not_applied: tuple[str, ...] = ()
    # The reverses this camera's sensor did not take at connect, which its
    # copy of each frame applies (``orientation_owed``, ``copy_oriented``).
    # Read by the copy alone.
    owed_reverse: OwedReverse = NOTHING_OWED
    # How many sensor pixels each delivered pixel is the average of, which
    # the driver multiplies back to their sum (``sum_of_averaged``); 1 for a
    # camera that is not binned, or that sums its binned pixels itself.
    averaged_pixels: int = 1

    def __init__(self):
        self._state_lock = threading.Lock()
        # CAM-3: serializes the entire stop/yield/start critical section
        # of update_camera_config() so two threads can't both be inside it
        # at once. update_camera_config() can yield arbitrarily long
        # configuration work (set_pixel_format, set_frame_size,
        # init_camera_config), so this is a separate lock from
        # _state_lock -- _state_lock holds for ms, _lifecycle_lock can
        # hold for seconds.
        self._lifecycle_lock = threading.RLock()
        # One teardown at a time: the scope's and the camera's own removal
        # teardown both call disconnect(), on different threads. Its own
        # lock, because the SDK's removal callback takes _state_lock and
        # every driver's teardown takes _lifecycle_lock inside it.
        self._teardown_lock = threading.Lock()
        # True while a teardown runs (under _state_lock): the handle is
        # dying, so a connect() must not take it for a live one and a
        # presence probe has no device to look for.
        self._disconnecting = False
        self._active = False
        self.cam_image_handler: ImageHandlerBase | None = None
        self.model_name = None
        self._device_removed = False
        self._async_teardown_started = False
        self._device_serial = None
        self._device_firmware = None
        # Camera-side timestamp tick rate (Hz). Set by the driver at init
        # if the camera supports a Timestamp chunk; None for cameras
        # without chunk timestamps (downstream code skips per-frame
        # camera-tick metadata when None).
        self.timestamp_tick_frequency_hz: int | None = None
        self.profile: CameraProfile = CameraProfile()
        # Re-entrancy depth for ``update_camera_config()`` (CAM-4).
        # Protected by ``_state_lock``; only the outermost level
        # toggles the grab loop.
        self._update_config_depth = 0
        # ``one_grab_restart()``'s nesting level, and whether a write inside
        # it stopped the grab and left the restart to its end. Both change
        # only under _lifecycle_lock.
        self._one_restart_depth = 0
        self._restart_owed = False

        # The window set_frame_size planned, None until one is; the handler
        # holds the same one, to cut each frame to it.
        self._frame_window: FrameWindow | None = None

        # Start gate: the camera-lifecycle split. connect() returns the
        # camera CONFIGURED but NOT grabbing; streaming begins exactly once
        # via open_and_start() (the configure-complete -> start transition).
        # The latch is per-INSTANCE (set here, never a class attribute, so a
        # reconnect's fresh camera always starts CLOSED) and is read/written
        # under _lifecycle_lock so gate checks stay coherent with the grab
        # loop's stop/start. CLOSED at construction; OPEN after release.
        self._grab_gate_open = False
        # Whether the grab is wanted: set by start_grabbing, cleared by
        # stop_grabbing, so a camera that is wanted and not grabbing stopped
        # when nobody asked (see grab_wanted).
        self._grab_wanted = False
        # The start that did not take when the grab restarted after a
        # configuration write; held only while the grab is wanted, and written
        # with it by _want_grab and _hold_failed_restart alone (see failed_restart).
        self._failed_restart: CameraStreamStartFailedError | None = None
        # The session's longest stop that returned, in seconds, written only by
        # _record_stop (see longest_stop_s); None until a stop is recorded.
        self._longest_stop_s: float | None = None

        self.connect()
        # `found` is a derived property (below) that reads `active`, so it
        # reflects connect()'s outcome here AND stays correct across a later
        # disconnect / same-instance reconnect -- no stale one-time snapshot to
        # refresh (it used to be assigned once here and never recomputed).

    @property
    def active(self) -> Any:
        """Thread-safe access to camera active state.

        Three-state semantics:
          False  -- not connected (initial state)
          <obj>  -- connected camera instance (truthy; e.g. pylon.InstantCamera)
          None   -- disconnected or a connect failed (after a removal this
                    lags ``is_device_removed()``, which _mark_disconnected sets;
                    the handle is released later, by disconnect())

        Returns:
            False, the connected camera instance, or None.
        """
        with self._state_lock:
            return self._active

    @active.setter
    def active(self, value) -> None:
        """Set the active-state value under the state lock."""
        with self._state_lock:
            self._active = value

    @property
    def found(self) -> bool:
        """Whether the driver found its hardware -- derived from `active`.

        Registry contract: drivers signal "I couldn't find my hardware" via
        `found=False`, and `src/_lumascope/drivers/registry.py::create('auto')` skips such
        instances and tries the next candidate (a driver that finds no camera
        of its kind returns False from connect() without raising, so without
        this the registry would return the empty instance and FX2 never gets a
        turn -- the LS620 first-bring-up failure). Deriving it from
        `active`'s three-state semantics (False=initial, <obj>=connected,
        None=disconnected) keeps it current after a disconnect / reconnect
        instead of the old once-in-__init__ snapshot that went stale.
        """
        return self._active not in (False, None)

    def _reset_lifecycle_state(self) -> None:
        """Close the start gate, want no grab, and drop the handler's last frame.

        Run by disconnect() after the driver's own teardown, whatever that
        did: a removal can null `active` while the gate is still open, and a
        disconnected camera wants no grab and has no frame to answer with.
        `found` needs no reset -- it is derived from `active`, which the
        driver has already nulled by then. The gate is written under
        _lifecycle_lock, coherent with open_and_start's stop/start, and the
        frame under the handler's own lock.
        """
        with self._lifecycle_lock:
            self._grab_gate_open = False
        self._want_grab(False)
        handler = self.cam_image_handler
        if handler is not None:
            handler.reset()

    def __del__(self):
        # Subclass __init__ may raise before super().__init__() runs, leaving
        # a partially constructed instance whose _state_lock + _active never
        # got set. Python
        # still runs __del__ on the partial object; the hasattr gate
        # short-circuits to a clean no-op instead of firing a misleading
        # "__del__ disconnect failed: no attribute _state_lock" warning.
        if not hasattr(self, '_state_lock'):
            return
        try:
            with self._state_lock:
                is_active = bool(self._active)
            if is_active:
                self.disconnect()
        except Exception as e:  # noqa: BLE001 -- __del__
            _cam_log.warning(f'[CAM Class ] __del__ disconnect failed: {e}')

    def is_device_removed(self) -> bool:
        """Return whether the camera was marked as physically removed.

        Returns:
            bool: True after ``_mark_disconnected`` has been invoked.
        """
        with self._state_lock:
            return self._device_removed

    def _mark_disconnected(self):
        """Atomically mark camera as disconnected.

        Safe to call from any thread (including SDK callbacks). Sets
        the device-removed flag synchronously so subsequent state
        queries early-return; the actual Python-side release of the
        SDK handle (``self._active = None``) is deliberately deferred
        to ``disconnect()`` on the async-teardown daemon thread.

        Dropping ``self._active`` here would fire the C++ device
        wrapper's destructor synchronously on whichever thread called
        us. When that thread is the SDK callback thread (the inline
        disconnect fast-path from OnImageGrabbed), the destructor's
        SDK teardown calls race the SDK's concurrent in-flight grab
        work and trigger a native abort. The disconnect() path on the
        async-teardown daemon thread does the same SDK teardown in a
        safe Python-owned context after StopGrabbing has drained the
        in-flight work.
        """
        was_connected = False
        with self._state_lock:
            was_connected = self._active is not None and not self._device_removed
            self._device_removed = True
        if was_connected:
            _cam_log.error('[CAM Class ] Camera disconnected')

    def _handle_device_lost(self) -> None:
        """Mark the camera removed, then schedule its teardown off this thread.

        The one step for a camera that is gone, called by whatever has the
        definite evidence of it: an SDK's removal callback, a presence check,
        a grab path's ceiling, a stream that ended. A stream wedged beyond
        recovery exits here too, as a clean disconnect. Safe from any thread,
        and idempotent: a second call finds the camera marked and its
        teardown under way; one during a disconnect already under way is
        marked, and its teardown waits for that one and finds nothing left.
        """
        self._mark_disconnected()
        self._schedule_async_teardown()

    def _schedule_async_teardown(self) -> None:
        """Run disconnect() on a daemon thread of its own, once per removal.

        Called by ``_handle_device_lost`` on the thread that noticed the
        removal: an SDK callback, a presence probe, a grab loop. None of those
        threads may tear the camera down itself -- an SDK callback that closes
        its own device deadlocks or aborts natively, and a grab loop cannot
        join itself -- so the teardown runs here, after a short delay that
        lets the caller return first.

        One-shot while a teardown is in flight: a second trigger (a callback
        racing a probe) is a no-op. The latch re-arms when the teardown ends,
        so a removal after a later reconnect is torn down too; a trigger
        arriving after the teardown still finds the camera marked removed.
        """
        with self._state_lock:
            if self._async_teardown_started:
                return
            self._async_teardown_started = True

        def _run_teardown():
            try:
                time.sleep(0.05)
                _cam_log.info('[CAM Class ] removal teardown: calling disconnect()')
                self.disconnect()
            except BaseException as e:  # noqa: BLE001 -- the removal teardown thread's boundary
                # Nothing above this daemon thread can act on the failure, so
                # it is reported here, where an operator reading the log sees
                # that the camera was not released cleanly.
                _cam_log.warning(f'[CAM Class ] removal teardown failed: {type(e).__name__}: {e}')
            finally:
                with self._state_lock:
                    self._async_teardown_started = False

        threading.Thread(
            target=_run_teardown, name=f'{type(self).__name__}RemovalTeardown', daemon=True
        ).start()

    def _apply_config_steps(
        self,
        steps: list[tuple[str, Callable[[], object]]],
    ) -> tuple[str, ...]:
        """Run each connect-time configuration step; the names of those not applied.

        A step not applied -- it raised the camera's failure, through the
        driver's own readers and writers (``HardwareError``) or a lookup that
        calls the SDK directly (``_SDK_ERRORS``) -- is logged and named, and
        the next step still runs: one failed write must not leave every later
        setting at the camera's own default, and is not evidence the camera is
        gone (only a definite removal signal marks it so). A defect of ours
        leaves as itself.
        """
        failed = []
        for name, step in steps:
            try:
                step()
            except (HardwareError, *self._SDK_ERRORS) as e:
                _cam_log.error(f'[CAM Class ] init_camera_config: {name} not applied: {e}')
                failed.append(name)
        return tuple(failed)

    def connect(self) -> bool:
        """Connect to the camera hardware.

        False only when no camera of this driver's kind is reachable, with
        ``self._active`` left False or None: the registry reads ``self.found``
        and tries the next driver. A camera that is found and cannot be
        opened or set up is not an absence: the driver raises a typed fault,
        which the registry ranks above every driver that found nothing and
        the bring-up tells as that camera's failure:
        ``CameraUsbOpenFailedError`` (or its own) up to the open,
        ``CameraSetupFailedError`` for anything that fails after it, so the
        person is never sent to the cable for a camera that answered.

        What the driver opened before it raised is released here, by its own
        teardown, before the raise goes on: the constructor connects, so a
        connect that raises leaves its caller no instance to release, and
        the bring-up keeps the raise (with the driver and its opened camera
        in its traceback) for the rest of the session.

        Returns:
            bool: True on success; False when no camera is reachable.

        Raises:
            CameraUsbOpenFailedError: A camera was found and could not be
                opened (or the driver's own typed fault).
            CameraSetupFailedError: A camera was found and opened, and
                setting it up failed.
        """
        try:
            return self._connect()
        except BaseException:
            self.disconnect()
            raise

    @abstractmethod
    def _connect(self) -> bool:
        """The driver's own connect, run by connect(), which releases what it
        opened when it raises: the driver's failure path raises, and leaves
        the release to its ``_disconnect``.

        Returns:
            bool: True on success; False when no camera is reachable.
        """
        pass

    def disconnect(self) -> bool:
        """Disconnect from the camera hardware and release resources.

        One teardown runs at a time: a call on another thread while one runs
        (the scope's close and the camera's own removal teardown) waits for
        it, then finds nothing left.

        Returns:
            bool: True on success.
        """
        with self._teardown_lock:
            with self._state_lock:
                self._disconnecting = True
            try:
                try:
                    return self._disconnect()
                finally:
                    self._reset_lifecycle_state()
            finally:
                with self._state_lock:
                    self._disconnecting = False

    @abstractmethod
    def _disconnect(self) -> bool:
        """The driver's own teardown, run by disconnect() inside its flight,
        which then resets the start gate and the last frame. It returns
        holding no lock of the driver's.

        Returns:
            bool: True on success.
        """
        pass

    def is_connected(self) -> bool:
        """Return whether the camera is found and not removed.

        Read from the driver's own flags with no SDK call: the API's
        connection reads ask it per displayed frame, and a grab stop can
        hold the SDK for seconds. Asking changes nothing: a removal is
        marked only where its evidence is (``_mark_disconnected``), never
        by a question.

        Returns:
            bool: True when the driver holds an open camera (``found``)
                not marked removed (``is_device_removed``).
        """
        return self.found and not self.is_device_removed()

    @contextlib.contextmanager
    def update_camera_config(self) -> Iterator[None]:
        """Cross-thread-safe, re-entrant guard around the camera grab loop.

        Combines the CAM-3 (cross-thread serialization) and CAM-4
        (nested-from-same-thread) fixes into a single mechanism:

          - ``_lifecycle_lock`` (RLock) holds for the full
            stop/yield/start critical section so two threads can't both
            be mutating the grab loop simultaneously, and the same
            thread can re-enter without deadlock.
          - ``_update_config_depth`` counts the nesting level so only
            the OUTERMOST call toggles the grab loop. Inner re-entries
            are no-ops on the SDK side. Counter mutates only while we
            hold the RLock, so no separate lock is required.
          - ``camera.log`` :enter / :exit lines emit on every level so
            nested patterns (init_camera_config wrapping
            set_pixel_format) stay visible in diagnostic logs.

        The entry's grab-state read and stop come before the body, so a read
        or a stop that fails there raises before anything is written; after a
        stop that failed the grab is not restarted, since it was never known
        stopped, and is not wanted, as after any stop (``stop_grabbing``),
        the raise its one report. The exit's restart
        runs after the body's writes, so a write that took is never told it
        failed by the restart after it: a restart that raises
        ``CameraStreamStartFailedError`` leaves the grab wanted and is kept as
        ``failed_restart``, which the imaging API's stream check reports, and
        a body that raised keeps its own exception. Inside
        ``one_grab_restart()`` the restart is left to that block's end.
        """
        with self._lifecycle_lock:
            self._update_config_depth += 1
            depth = self._update_config_depth
            was_grabbing = False
            _cam_log.info(f'update_camera_config:enter depth={depth}')
            try:
                if depth == 1 and self.is_grabbing():
                    self.stop_grabbing()
                    was_grabbing = True
                yield
            finally:
                self._update_config_depth -= 1
                end_depth = self._update_config_depth
                restarts = was_grabbing and end_depth == 0
                left_to_the_block = restarts and self._one_restart_depth > 0
                if left_to_the_block:
                    self._restart_owed = True
                elif restarts:
                    self._restart_after_a_write()
                _cam_log.info(
                    f'update_camera_config:exit depth={depth} '
                    f'restarted={restarts and not left_to_the_block}'
                )

    @contextlib.contextmanager
    def one_grab_restart(self) -> Iterator[None]:
        """Run several configuration writes with at most one stop and restart of the grab.

        It stops nothing itself: the first write inside that needs the grab
        stopped stops it (``update_camera_config``), later ones find it
        stopped, and it restarts here, at the end, whether or not the block
        raised. Writes that change nothing leave the grab running. A restart
        that does not take is held as ``failed_restart``, as after one write.
        No frame arrives between the first such write and the end. Holds
        ``_lifecycle_lock`` throughout, so no other thread's write or
        teardown runs inside it.
        """
        with self._lifecycle_lock:
            self._one_restart_depth += 1
            try:
                yield
            finally:
                self._one_restart_depth -= 1
                if self._one_restart_depth == 0 and self._restart_owed:
                    self._restart_owed = False
                    self._restart_after_a_write()

    def _restart_after_a_write(self) -> None:
        """Restart the grab a configuration write stopped, holding a restart that does not take."""
        try:
            self.start_grabbing()
        except CameraStreamStartFailedError as fault:
            _cam_log.warning(f'the grab restart after a camera write did not take: {fault}')
            self._hold_failed_restart(fault)

    def open_and_start(self) -> bool:
        """Release the start gate: begin streaming exactly once.

        The single configure-complete -> start transition. ``connect()``
        leaves the camera configured but NOT grabbing (gate CLOSED); this
        opens the gate and fires the one ``start_grabbing()``.

        Flag-idempotent: a no-op when the gate is already OPEN, so the two
        bring-up release sites (startup + reconnect, which fire ~0.3s
        apart) cannot double-start -- this does NOT rely on
        ``start_grabbing`` idempotency. Restarting an already-released
        camera after a deliberate stop is the primitive ``start_grabbing``
        path, not this one.

        The gate is opened BEFORE the start, so even if the start fails the
        camera is RELEASED -- a later restart can recover it instead of the
        gate stranding CLOSED (a permanently blank live view). The start
        itself is not wrapped here: a start that does not take raises its
        fault, and the caller reports it.

        Returns:
            bool: True when this call released the gate and fired the
                start; False when the gate was already open (no-op). The
                return lets a caller distinguish "start just attempted"
                from "already released" without a second SDK poll, so an
                ensure-running wrapper does not immediately re-start a
                device whose start just failed.
        """
        with self._lifecycle_lock:
            if self._grab_gate_open:
                return False
            self._grab_gate_open = True
            self.start_grabbing()
            return True

    @abstractmethod
    def init_camera_config(self) -> None:
        """Apply the camera's startup configuration after connect().

        Subclasses set pixel format, default frame size, exposure, gain,
        binning, etc. Called inside ``update_camera_config()`` so the
        grab loop is paused while configuration is in progress.
        """
        pass

    def start_grabbing(self) -> None:
        """Begin acquiring frames into the image handler.

        Records the grab as wanted before the driver starts it, so a start
        that does not take reads as a grab that stopped on its own. A start
        that raises did not start: the grab is no longer wanted and the
        fault goes to the caller, who reports it, so the stream check does
        not report the same failure again as a stall.
        """
        self._want_grab(True)
        try:
            self._start_grabbing()
        except BaseException:
            self._want_grab(False)
            raise

    def stop_grabbing(self) -> None:
        """Stop acquiring frames and release any pending buffers.

        Records the grab as not wanted before the driver stops it, so the
        stop -- a caller's, or a frame-size or binning change's for its whole
        length -- never reads as one the camera made itself. A stop that
        raises leaves the grab not wanted too: it was asked to stop, and the
        fault goes to the caller, who reports it, so the stream check does
        not report the same failure again as a stall.

        Raises:
            CameraStreamStopFailedError: The driver's stop failed; the camera
                may still be acquiring.
        """
        self._want_grab(False)
        self._stop_grabbing()

    @property
    def grab_wanted(self) -> bool:
        """Whether the grab was started and not since asked to stop.

        A camera whose grab is wanted and not running stopped when nobody
        asked: Pylon's SDK after ``OnGrabError``, a grab thread that died, a
        start that did not take.
        """
        with self._state_lock:
            return self._grab_wanted

    @property
    def failed_restart(self) -> CameraStreamStartFailedError | None:
        """The start that did not take when the grab restarted after a configuration write.

        Kept while the grab is still wanted, so the stream check reports it in
        its own words rather than as a stall; None after any start or stop
        since. Reading it changes nothing.
        """
        with self._state_lock:
            return self._failed_restart

    @property
    def longest_stop_s(self) -> float | None:
        """The longest the camera took to stop its grab this session, in seconds.

        Measured by the driver around its SDK's own stop, for every stop that
        returned, whoever asked for it; a stop that raised is an unplug's or a
        fault's and is not counted. Never cleared, so a stalled stop followed
        by fast ones still reads. None while no stop is recorded. Reading it
        changes nothing.
        """
        with self._state_lock:
            return self._longest_stop_s

    @property
    def resets_at_connect(self) -> bool:
        """Whether this camera was reset when it connected, so restarting LumaViewPro resets it again."""
        return False

    @property
    def clock_ticks_before_reset(self) -> int | CameraReadFailedError | None:
        """The camera's clock read just before its reset at this connect, or that read's failure.

        A reset restarts the camera's clock, so the time the camera had been
        running when LumaViewPro connected is read before it, in the camera's
        ticks. Kept only when the reset ran; None for a camera not reset at
        connect, or one with no clock latch. Reading it changes nothing.
        """
        return None

    def _record_stop(self, elapsed_s: float) -> None:
        """Count a stop that returned after ``elapsed_s`` seconds toward ``longest_stop_s``."""
        with self._state_lock:
            if self._longest_stop_s is None or elapsed_s > self._longest_stop_s:
                self._longest_stop_s = elapsed_s

    def _want_grab(self, wanted: bool) -> None:
        """Record whether the grab is wanted; every start or stop clears a failed restart."""
        with self._state_lock:
            self._grab_wanted = wanted
            self._failed_restart = None

    def _hold_failed_restart(self, fault: CameraStreamStartFailedError) -> None:
        """Keep the grab wanted, holding the restart that did not take."""
        with self._state_lock:
            self._grab_wanted = True
            self._failed_restart = fault

    @abstractmethod
    def _start_grabbing(self) -> None:
        """The driver's own start, run by start_grabbing()."""
        pass

    @abstractmethod
    def _stop_grabbing(self) -> None:
        """The driver's own stop, run by stop_grabbing().

        Raises:
            CameraStreamStopFailedError: The SDK's stop failed, so the camera
                may still be acquiring.
        """
        pass

    def is_grabbing(self) -> bool:
        """Return whether the camera is currently acquiring.

        The removal latch is read here, before the driver is asked, so a
        camera gone in the window before its teardown answers False on
        every driver, its handle still held, and is never asked a read it
        cannot answer.

        Returns:
            bool: True when the driver reports an active grab loop; False
                when the camera is not connected or was declared removed.

        Raises:
            CameraReadFailedError: The driver did not answer the grab state.
                The camera is kept.
        """
        if self.is_device_removed():
            return False
        return self._is_grabbing()

    @abstractmethod
    def _is_grabbing(self) -> bool:
        """The driver's own grab-state read, run by is_grabbing() for a camera not declared removed.

        Returns:
            bool: True when the SDK reports an active grab loop; False when
                the camera is not connected.

        Raises:
            CameraReadFailedError: The SDK did not answer the grab state.
                The camera is kept.
        """
        pass

    def set_frame_size(self, w: int, h: int) -> dict:
        """Deliver frames of exactly ``w`` x ``h``: acquire the next window up and crop back.

        A camera sets its window on a grid, so a size off it cannot be
        acquired. The window planned is the next legal one up, centered, and
        every stored frame is cropped back to the request (``_store_frame``).
        The window is recorded before the hardware is written, so a frame
        made under the old window after the write is not stored at the old
        size. Only a request within one grid step of the camera's maximum
        comes back smaller: no legal window holds it.

        Args:
            w: Frame width in pixels.
            h: Frame height in pixels.

        Returns:
            The delivered size ``{'width': int, 'height': int}``, so a caller
            records it without a read-back.

        Raises:
            CameraReadFailedError: A read the write needs failed (the grid,
                or the grab state the driver's config guard reads), before
                anything was written; the window held before is kept.
            CameraWriteFailedError: No camera is open, so nothing was
                written; or what the driver's window write raises
                otherwise (a camera that did not answer it raises
                ``CameraNoAnswerError``), after which frames are stored as
                they arrive until a window is set.
        """
        grid = self._frame_grid()
        if grid is None:
            raise CameraWriteFailedError(f'Frame size {w}x{h} was not written: no camera is open')
        target = (int(w), int(h))
        plan = plan_aoi(
            target=target,
            step=grid.step,
            max_size=grid.max_size,
            offset_step=grid.offset_step,
            size_min=grid.size_min,
            offset_min=grid.offset_min,
            bias=grid.bias,
        )
        window = FrameWindow.from_plan(plan)
        held = self._frame_window
        self._set_frame_window(window)
        try:
            self._set_hardware_window(plan)
        except CameraReadFailedError:
            # Every driver reads before its first write, so nothing was sent
            # and the camera still acquires the window held before.
            self._set_frame_window(held)
            raise
        except Exception:
            # A write that raised may have set some of the window or none of
            # it, so the window recorded is not known to be the camera's.
            self._set_frame_window(None)
            raise
        if (plan.crop_width, plan.crop_height) != target:
            _cam_log.warning(
                f'[CAM Class ] set_frame_size delivers {plan.crop_width}x{plan.crop_height}, '
                f'smaller than the {target[0]}x{target[1]} asked for: no window on the '
                f'camera grid holds it'
            )
        _cam_log.info(
            f'[CAM Class ] set_frame_size {target[0]}x{target[1]}: acquires '
            f'{plan.acq_width}x{plan.acq_height}, crop {window.crop}'
        )
        return window.size

    def _set_frame_window(self, window: FrameWindow | None) -> None:
        """Record the window and hand it to the handler that stores frames."""
        self._frame_window = window
        handler = self.cam_image_handler
        if handler is not None:
            handler.frame_window = window

    @abstractmethod
    def _frame_grid(self) -> FrameGrid | None:
        """The windows this camera can acquire now; None when it is not connected.

        Raises:
            CameraReadFailedError: The camera did not answer the read.
        """

    @abstractmethod
    def _set_hardware_window(self, plan: AoiPlan) -> None:
        """Acquire ``plan.acq_width`` x ``plan.acq_height``, centered.

        Raises:
            CameraReadFailedError: A read the write needs failed; nothing was
                written.
            CameraWriteFailedError: The camera did not take a write, or no
                camera is open.
            CameraNoAnswerError: The camera did not answer a write.
        """

    @abstractmethod
    def get_max_frame_size(self) -> dict:
        """Return the maximum supported frame size.

        Returns:
            dict: ``{'width': int, 'height': int}``; ``{}`` when the camera
                is not connected.

        Raises:
            CameraReadFailedError: The camera did not answer the read, a
                timeout included. The camera is kept.
        """
        pass

    def get_frame_size(self) -> dict | None:
        """Return the size of the frames the camera delivers.

        Returns:
            dict: ``{'width': int, 'height': int}``: the window's delivered
                size, or the camera's own window while none is set; ``None``
                when the camera is not connected.

        Raises:
            CameraReadFailedError: The camera did not answer the read, a
                timeout included. The camera is kept.
        """
        acquired = self._hardware_frame_size()
        window = self._frame_window
        if not acquired or window is None:
            return acquired
        return window.size

    @abstractmethod
    def _hardware_frame_size(self) -> dict | None:
        """The window the camera acquires, ``{'width', 'height'}``; None when not connected.

        Raises:
            CameraReadFailedError: The camera did not answer the read.
        """

    @abstractmethod
    def set_pixel_format(self, pixel_format: str) -> None:
        """Set the camera pixel format.

        Every setter of a named setting answers a failure one way, as this
        one: it raises; a setter that returns has done what it was asked.

        Args:
            pixel_format: Format identifier (e.g. ``'Mono8'``,
                ``'Mono12'``).

        Raises:
            CameraWriteFailedError: The camera does not offer it or did not
                take it, or no camera is open.
            CameraNoAnswerError: The camera did not answer a write, or a
                read it needs.
            CameraReadFailedError: A read the write needs failed; nothing
                was written.
        """
        pass

    @abstractmethod
    def get_pixel_format(self) -> str | None:
        """Return the current camera pixel format.

        Returns:
            The format identifier (e.g. ``'Mono8'``), or ``None`` when the
            camera is not connected.

        Raises:
            CameraReadFailedError: The camera did not answer the read, a
                timeout included. The camera is kept.
        """
        pass

    @abstractmethod
    def get_supported_pixel_formats(self) -> tuple:
        """Return all pixel formats this camera can be set to.

        Returns:
            tuple: Format identifier strings supported by the SDK; ``()``
                when the camera is not connected.

        Raises:
            CameraReadFailedError: The camera did not answer the read, a
                timeout included. The camera is kept.
        """
        pass

    @staticmethod
    def format_significant_bits(pixel_format: str | None, fallback: int) -> int:
        """Payload bit count named by a Mono-style GenICam format string.

        ``Mono12`` -> 12, ``Mono10`` -> 10, ``Mono8`` -> 8 (the FIRST digit
        run in the format name). Returns ``fallback`` when the format is
        None (failed read / inactive) or carries no digits. Scope: the
        base-class depth rule for the shipping mono fleet -- drivers whose
        format vocabulary breaks the first-digits-are-depth assumption
        (IDS packed wire names like Mono12g24IDS, any future color
        vocabulary like YCbCr422_8) keep their own parsers and override
        ``significant_bits_for_format`` instead of feeding names here.
        """
        match = re.search(r'(\d+)', pixel_format or '')
        return int(match.group(1)) if match else fallback

    def significant_bits_for_format(self, pixel_format: str | None) -> int:
        """Payload depth this driver DELIVERS for a given pixel-format name.

        The override hook for the depth rule: the base implementation
        derives from the format name; drivers whose delivered depth does
        not follow the format string (IDS's packed wire names; a
        converting driver could deliver a fixed depth) override this so
        every depth consumer -- including the API layer, which calls this
        with its held format so a transient format read cannot change the
        answer -- honors the driver's word.
        """
        return self.format_significant_bits(pixel_format, self.native_bit_depth)

    def delivered_significant_bits(self, pixel_format: str | None) -> int:
        """The depth of the frames delivered now in ``pixel_format``.

        ``significant_bits_for_format``, one pixel's, but for a frame made
        the sum of the pixels its sensor averaged: its values pass one
        pixel's full scale, which stays its white. An 8-bit frame is 8 bits
        either way, the sum clipped.
        """
        bits = self.significant_bits_for_format(pixel_format)
        return bits if bits <= 8 else summed_significant_bits(self.averaged_pixels, bits)

    @abstractmethod
    def exposure_t(self, exposure_ms: float) -> float | None:
        """Set exposure time and report the value actually in effect.

        A driver may not be able to honor the request exactly: the node
        has an increment it snaps to, or a row-time grid it quantizes onto.
        The range is the API's to judge; a driver never moves a request
        into it. The caller records a chunk-match
        target from the return, so a driver that reports the request
        instead of what it applied makes every subsequent frame fail the
        match and be rejected forever.

        Args:
            exposure_ms: Requested exposure time in milliseconds.

        Returns:
            float: Microseconds now in effect -- what the hardware will
                stamp into frame chunk data. Returned on the no-write
                path too (a short-circuited write still leaves that
                value in effect).
            None: Applied, but the effective value is unknown -- drivers
                that cannot report one. The caller falls back to the
                request.

        Raises:
            CameraWriteFailedError: The camera does not offer it or did not
                take it, or no camera is open.
            CameraNoAnswerError: The camera did not answer a write, or a
                read it needs.
            CameraReadFailedError: A read the write needs failed; nothing
                was written.
        """
        pass

    @abstractmethod
    def get_exposure_t(self) -> float:
        """Return the current exposure time.

        Returns:
            float: Exposure time in milliseconds; ``-1`` when the camera is
                not connected.

        Raises:
            CameraReadFailedError: The camera did not answer the read, a
                timeout included. The camera is kept.
        """
        pass

    def auto_exposure_t(self, state: bool = True) -> None:
        """Enable or disable hardware auto-exposure.

        Args:
            state: True to enable, False to disable.

        Raises:
            NotImplementedError: Always, on a camera with no hardware
                auto-exposure (``no_hardware_auto_mode``).
            CameraWriteFailedError: The camera does not offer it or did not
                take it, or no camera is open.
            CameraNoAnswerError: The camera did not answer a write, or a
                read it needs.
            CameraReadFailedError: A read the write needs failed; nothing
                was written.
        """
        raise no_hardware_auto_mode(type(self).__name__, 'auto_exposure_t', 'auto-exposure')

    @property
    def device_serial(self) -> str | None:
        """The serial number the camera reported at connect, or None."""
        return self._device_serial

    @property
    def device_firmware(self) -> str | None:
        """The firmware version the camera reported at connect, or None."""
        return self._device_firmware

    @abstractmethod
    def get_all_temperatures(self) -> dict:
        """Read all available camera temperature sensors.

        Returns:
            dict: Sensor-name-keyed temperatures in degrees Celsius.
                Empty only for a camera with no temperature sensor
                (``supports_temperature`` False), never for a read that
                failed.

        Raises:
            HardwareError: No camera is active, or a sensor the camera
                lists could not be read.
        """
        pass

    def supports_temperature(self) -> bool:
        """Whether the camera has a temperature sensor to read.

        Raises:
            HardwareError: The probe failed.
        """
        return False

    # The camera's own clock, the one its Timestamp chunk counts in
    # (``timestamp_tick_frequency_hz``), read at a moment the host chooses.
    # The latch and the read of what it latched are two members so a caller
    # can time the latch alone: the read after it takes time of its own
    # that is not part of the moment latched.

    def supports_clock_latch(self) -> bool:
        """Whether the camera can latch its clock for the host to read.

        Raises:
            HardwareError: The probe failed.
        """
        return False

    def latch_clock(self) -> None:
        """Latch the camera's clock now. Called only when ``supports_clock_latch`` is True.

        Raises:
            HardwareError: The camera did not take the latch.
        """
        raise NotImplementedError(f'{type(self).__name__} has no clock latch')

    def latched_clock_ticks(self) -> int:
        """The clock the last ``latch_clock`` latched, in the camera's ticks.

        Raises:
            HardwareError: The read failed.
        """
        raise NotImplementedError(f'{type(self).__name__} has no clock latch')

    def node_maps(self) -> tuple[str, ...]:
        """The maps of named settings ``read_node`` reads, by this driver's names for them.

        A camera's settings are read by the camera's own names (GenICam
        nodes: ``Gain``, ``DeviceTemperature``), and the SDK holds them on
        several maps -- the camera's own, the stream's, the SDK's view of
        the camera -- which differ by vendor, so each driver names its own.
        Empty for a camera with no named settings, whose ``read_node`` is
        never called.
        """
        return ()

    def read_node(self, name: str, node_map: str) -> CameraNodeValue | CameraNodeHasNoValue | None:
        """Read one named setting from one of ``node_maps()``, live.

        Called only with a camera active, ``node_map`` one of
        ``node_maps()``, and ``name`` an identifier. A node that a selector
        indexes (``DeviceTemperature`` under ``DeviceTemperatureSelector``)
        reads at the selector's present entry.

        Returns:
            ``CameraNodeValue`` for a node holding a value;
            ``CameraNodeHasNoValue`` for a node the map has that holds none;
            None when the map has no node of that name.

        Raises:
            CameraReadFailedError: The camera or its SDK did not answer the
                read.
        """
        raise NotImplementedError(f'{type(self).__name__} has no named settings')

    def _node(self, name: str, node_map: str = 'device'):
        """The SDK's node of this name on one of ``node_maps()``, or None when the map has none.

        The driver's one lookup: whether the camera offers a node is decided
        here and nowhere else, so every reader and writer of a named setting
        finds it the same way. An SDK failure propagates as the SDK's own
        exception, for the reader or the writer to classify. Called only with
        a camera active.
        """
        raise NotImplementedError(f'{type(self).__name__} has no named settings')

    # The value ``write_node`` is given to run a command node (``UserSetLoad``,
    # ``BslCenterX``) rather than set a value on one.
    RUN: ClassVar[object] = enum.Enum('_Command', 'RUN').RUN

    # The SDK's own exception base: every failure of an SDK call. A driver
    # with named settings names its SDK's; anything else a write raises is
    # ours and leaves as itself.
    _SDK_ERRORS: ClassVar[tuple[type[BaseException], ...]] = ()

    def write_node(
        self, name: str, value: object, node_map: str = 'device', *, if_present: bool = False
    ) -> bool | None:
        """Write one named setting on one of ``node_maps()``: the driver's one write.

        Every setter is a sequence of these and the reads it needs, so a
        write lands or fails the same way whichever setter makes it, and a
        new brand's driver fills in ``_node``, ``_put`` and ``_is_timeout``.
        ``value`` is ``Camera.RUN`` for a command node.

        With ``if_present``, a node the camera does not offer is a fact of
        the body, not a failure: nothing is written and False is answered.

        Returns:
            None once written; with ``if_present``, True once written and
            False when the camera does not offer the node.

        Raises:
            CameraWriteFailedError: No camera is open (a teardown racing the
                write), the node map or the node's lookup failed, the camera
                does not offer the node, or it refused or failed the write;
                the words name the node and carry the SDK's own.
            CameraNoAnswerError: The camera did not answer the write in
                time, so whether it was applied is not known; or did not
                answer the node's lookup in time.
        """
        if not self.active:
            raise CameraWriteFailedError(f'{name} was not written: no camera is open')
        try:
            node = self._node(name, node_map)
        except (CameraReadFailedError, *self._SDK_ERRORS) as e:
            # A write's failure, never a read's: a setter's earlier writes may
            # have landed, and a read failure tells its caller nothing was sent.
            words = f'{name} was not written: its lookup failed: {type(e).__name__}: {e}'
            if not isinstance(e, CameraReadFailedError) and self._is_timeout(e):
                raise CameraNoAnswerError(words) from e
            raise CameraWriteFailedError(words) from e
        if node is None:
            if if_present:
                _cam_log.info(f'[CAM Class ] {name} not offered by this camera; not written')
                return False
            raise CameraWriteFailedError(f'{name} was not written: the camera does not offer it')
        try:
            _cam_log.log(VERBOSE, f'{type(self).__name__} {name} <- {value!r}')
            self._put(node, value)
        except self._SDK_ERRORS as e:
            if self._is_timeout(e):
                raise CameraNoAnswerError(
                    f'The camera did not answer the write of {name} = {value!r}: '
                    f'{type(e).__name__}: {e}'
                ) from e
            raise CameraWriteFailedError(
                f'The camera did not take {name} = {value!r}: {type(e).__name__}: {e}'
            ) from e
        return True if if_present else None

    def _put(self, node, value: object) -> None:
        """Give ``node`` its value through the SDK, or run it for ``Camera.RUN``.

        The driver's part of ``write_node``. An SDK failure propagates.
        """
        raise NotImplementedError(f'{type(self).__name__} has no named settings')

    def _is_timeout(self, error: BaseException) -> bool:
        """Whether an SDK failure is the camera not answering in time."""
        raise NotImplementedError(f'{type(self).__name__} has no named settings')

    def _bounds(self, name: str, node_map: str = 'device') -> tuple[float, float]:
        """The ``(minimum, maximum)`` the node of this name takes now, read from the camera.

        For a setter that clamps to a bound or opens a limit to one.

        Raises:
            CameraReadFailedError: The read failed, no camera is open, or the
                camera does not offer the node.
            CameraNoAnswerError: The camera did not answer the read in time.
        """
        return self._read_part(name, node_map, self._limits_of, 'range')

    def _entries(self, name: str, node_map: str = 'device') -> tuple[str, ...]:
        """The entries the enumeration node of this name offers now, by name.

        Raises:
            CameraReadFailedError: The read failed, no camera is open, or the
                camera does not offer the node.
            CameraNoAnswerError: The camera did not answer the read in time.
        """
        return self._read_part(name, node_map, self._entries_of, 'entries')

    def _offers(self, name: str, node_map: str = 'device') -> bool:
        """Whether the camera offers the node of this name, for a setter whose writes depend on it.

        Raises:
            CameraReadFailedError: The lookup failed, or no camera is open.
            CameraNoAnswerError: The camera did not answer it in time.
        """
        return self._read_part(name, node_map, lambda _node: True, 'node', absent=False)

    def _read_part(
        self, name: str, node_map: str, part: Callable, what: str, *, absent: object = RUN
    ):
        """``part(node)`` for the node of this name, failing as ``_bounds`` says.

        ``absent`` is the answer for a node the camera does not offer; left
        out, that raises.
        """
        if not self.active:
            raise CameraReadFailedError(f"{name}'s {what} were not read: no camera is open")
        try:
            node = self._node(name, node_map)
            if node is None:
                if absent is not self.RUN:
                    return absent
                raise CameraReadFailedError(
                    f"{name}'s {what} were not read: the camera does not offer it"
                )
            return part(node)
        except self._SDK_ERRORS as e:
            if self._is_timeout(e):
                raise CameraNoAnswerError(
                    f"The camera did not answer a read of {name}'s {what}: {type(e).__name__}: {e}"
                ) from e
            raise CameraReadFailedError(
                f"The camera did not answer a read of {name}'s {what}: {type(e).__name__}: {e}"
            ) from e

    def _limits_of(self, node) -> tuple[float, float]:
        """A node's ``(minimum, maximum)`` through the SDK (``_bounds``'s driver part)."""
        raise NotImplementedError(f'{type(self).__name__} has no named settings')

    def _entries_of(self, node) -> tuple[str, ...]:
        """An enumeration node's offered entries through the SDK (``_entries``'s driver part)."""
        raise NotImplementedError(f'{type(self).__name__} has no named settings')

    def _read_back(
        self, name: str, value: object, *, unit: Callable[[float], float] = float
    ) -> float | None:
        """What the node of this name holds after a write of ``value`` it took, in ``unit``.

        A setter that reports the value in effect reads it back, since a node
        may snap the value to its increment. A read that fails follows a
        write the camera took, so it is not a refusal: it answers None, with
        a WARNING, and the value in effect is unconfirmed. So does a value
        ``unit`` cannot convert (``CameraReadFailedError``).
        """
        try:
            answer = self.read_node(name, 'device')
            if isinstance(answer, CameraNodeValue):
                applied = unit(float(answer.value))
                log_to(
                    logger,
                    _cam_log,
                    level='debug',
                    message=f'[CAM Class ] {name} set to {applied} (requested {unit(value)})',
                )
                return applied
        except CameraReadFailedError as e:
            _cam_log.warning(
                f'[CAM Class ] {name} {value} written but the read-back failed; '
                f'the value in effect is unconfirmed: {e}'
            )
            return None
        _cam_log.warning(
            f'[CAM Class ] {name} {value} written but it reads back no value ({answer}); '
            f'the value in effect is unconfirmed'
        )
        return None

    def _held_before_a_write(self, name: str, node_map: str = 'device') -> object | None:
        """What the node of this name holds now, for a setter that may skip its write.

        None when it is not known: no camera is open, the read failed, or the
        node holds no value. The write then goes and its own answer decides.
        """
        if not self.active:
            return None
        try:
            answer = self.read_node(name, node_map)
        except CameraReadFailedError as e:
            logger.debug(f'[CAM Class ] {name} not read before its write; writing: {e}')
            return None
        return answer.value if isinstance(answer, CameraNodeValue) else None

    def _already(
        self, name: str, value: object, *, within: float = 0.0, node_map: str = 'device'
    ) -> bool:
        """Whether the camera holds ``value`` in the node of this name now.

        A setter asks it to skip a write that would change nothing (a write
        some bodies take only with the grab stopped, or one sent per frame).
        A number is held when it is within ``within`` of the value (equal,
        at 0). A value not known (``_held_before_a_write``) answers False.
        """
        held = self._held_before_a_write(name, node_map)
        if held is None:
            return False
        if isinstance(value, str) or isinstance(held, str) or not within:
            return held == value
        return abs(float(held) - float(value)) < within

    def _held_near(
        self, name: str, value: float, *, within: float, unit: Callable[[float], float] = float
    ) -> float | None:
        """What the camera holds in the node of this name, in ``unit``, when a write of
        ``value`` would change nothing; None when the write is due.

        ``_already`` for a setter that answers the value in effect: a camera
        sets a number on steps of its own, so the held value is the answer,
        not the ``value`` it is within ``within`` (in ``unit``) of. A value
        not known, or one ``unit`` cannot convert, answers None.
        """
        held = self._held_before_a_write(name)
        if not is_finite_number(held):
            return None
        try:
            in_effect = unit(float(held))
        except CameraReadFailedError as e:
            logger.debug(f'[CAM Class ] {name} not known before its write; writing: {e}')
            return None
        if abs(in_effect - unit(value)) >= within:
            return None
        _cam_log.log(VERBOSE, f'{type(self).__name__} {name} already {held}; not written')
        return in_effect

    def get_sdk_info(self) -> dict:
        """Return the camera SDK provenance label for diagnostic snapshots.

        Driver-neutral so the diagnostic collector can stamp whichever SDK
        actually produced a snapshot instead of assuming Pylon. The base
        returns an unknown SDK; SDK-backed drivers override with the real
        name + version.

        Returns:
            dict: ``{'name': <sdk name or None>, 'version': <str or None>}``.
        """
        return {'name': None, 'version': None}

    def _load_profile(self):
        """Load the camera profile based on model_name.

        Called by subclass connect() after model_name is known. Subclasses
        may then call _query_dynamic_capabilities() to fill the fields their
        SDK reports (pixel formats, pixel pitch). The gain and exposure
        ranges are not filled: a driver whose camera reports them answers
        them from the camera when asked (``min_exposure``, ``max_exposure``,
        ``min_gain``, ``max_gain``).
        """
        self.profile = lookup_profile(self.model_name)
        logger.info(
            f'[CAM Class ] Loaded profile: {self.profile.model_name} '
            f'(sensor={self.profile.sensor}, driver={self.profile.driver})'
        )

    def _query_dynamic_capabilities(self):  # noqa: B027 -- optional no-op hook; subclasses override only if needed, abstractmethod would force needless overrides
        """Query SDK for dynamic values and merge into profile.

        Subclasses override it to read from the SDK what the profile cannot
        document for every body (pixel formats, pixel pitch). The base
        implementation is a no-op.
        """
        pass

    @property
    def max_exposure(self) -> float | None:
        """Maximum exposure cap in milliseconds, or None if a camera reports none.

        The profile's documented ceiling (``profile.exposure_max_us``). A
        driver whose camera reports its range overrides this to read the
        camera, since the range moves with the readout.
        """
        if self.profile and self.profile.exposure_max_us:
            return self.profile.exposure_max_us / 1000.0
        return float(default_max_exposure)

    @property
    def min_exposure(self) -> float | None:
        """Minimum exposure floor in milliseconds, or None if undeclared.

        The profile's documented floor (``profile.exposure_min_us``), an
        optional field, so None when the profile carries none. A driver
        whose camera reports its range overrides this to read the camera:
        the floor moves with the pixel format, the binning and the camera's
        firmware.
        """
        if self.profile and self.profile.exposure_min_us:
            return self.profile.exposure_min_us / 1000.0
        return None

    @property
    def max_gain(self) -> float | None:
        """Maximum gain cap in dB, or None if the profile declares none.

        The profile's documented ceiling (``profile.gain.total_max_db``). A
        driver whose camera reports its range overrides this to read it
        (Pylon, IDS), or answers its own (FX2).
        """
        if self.profile and self.profile.gain and self.profile.gain.total_max_db is not None:
            return float(self.profile.gain.total_max_db)
        return None

    @property
    def min_gain(self) -> float | None:
        """Minimum gain in dB, or None if the profile declares none.

        The profile's documented floor (``profile.gain.total_min_db``),
        overridden as ``max_gain`` is. A missing floor is
        not a floor of zero, and a caller checking a request against one
        must be able to tell that it has no floor to check.
        """
        if self.profile and self.profile.gain and self.profile.gain.total_min_db is not None:
            return float(self.profile.gain.total_min_db)
        return None

    def get_resulting_frame_rate(self) -> float | None:
        """Read the frame rate the camera reports its current settings
        allow, live, in frames per second.

        The camera's own figure, not a measurement: what was delivered is
        counted from the frames stored (``delivered_counts``). The default
        describes a camera that reports none.

        Returns:
            float | None: Frames per second; None when the camera reports
                none.

        Raises:
            HardwareError: The camera reports one and the read failed.
        """
        return None

    def get_link_info(self) -> dict | None:
        """Read the camera's link, live: ``{transport, link_speed,
        link_speed_unit, packet_size_bytes, inter_packet_delay_ticks,
        host_address}``
        (``link_info``), None where
        the camera does not report a field. The default describes a camera
        that reports none.

        Returns:
            dict | None: The link; None when the camera is inactive.

        Raises:
            HardwareError: A field the camera reports could not be read.
        """
        if not self.active:
            return None
        return link_info()

    def set_binning_size(self, size: int) -> None:
        """Set hardware binning factor.

        A change of binning resizes the frames the camera makes, so the
        window set before it no longer fits them: frames are stored as they
        arrive until a frame size is set at the new binning. The factor
        both axes already hold writes nothing.

        Args:
            size: Binning factor (1, 2, 4, ...).

        Raises:
            CameraReadFailedError: A read the write needs failed (the binning
                now, or the grab state the driver's config guard reads),
                before anything was written; the window is kept.
            What the driver's binning write raises otherwise (a camera that
            did not answer it raises ``CameraNoAnswerError``); frames are
            then stored as they arrive until a frame size is set.
        """
        if self._binning_axes() == (size, size):
            # A binning write may move the window (IDS zeroes its centering
            # offsets), and a frame whose size did not change is not written
            # again to re-center it: the frame would be of another part of
            # the sensor, saved with no error. Both axes: one left at another
            # factor by a write refused between them is written again.
            return
        try:
            self._set_hardware_binning(size)
        except CameraReadFailedError:
            # Every driver reads before its first write, so nothing was sent.
            raise
        except Exception:
            # The camera may hold the new binning, the old, or one axis of
            # each, so the window set before is not known to fit its frames.
            self._set_frame_window(None)
            raise
        self._set_frame_window(None)

    def _binning_axes(self) -> tuple[int, int]:
        """The vertical and horizontal binning factors the camera holds, read once.

        A camera that bins both axes as one answers its one factor twice; a
        driver whose camera writes the axes apart reads each.

        Raises:
            CameraReadFailedError: The camera did not answer the read.
        """
        size = self.get_binning_size()
        return (size, size)

    @abstractmethod
    def _set_hardware_binning(self, size: int) -> None:
        """Write the binning factor to the camera.

        Raises:
            CameraWriteFailedError: The camera does not offer the factor or
                did not take it, or no camera is open.
            CameraNoAnswerError: The camera did not answer a write.
        """

    @abstractmethod
    def get_binning_size(self) -> int:
        """Return the current hardware binning factor.

        Returns:
            int: Binning factor (1 = no binning); 1 when the camera is not
                connected (no camera means no binning).

        Raises:
            CameraReadFailedError: The camera did not answer the read, a
                timeout included. The camera is kept.
        """
        pass

    @property
    def frames_delivered(self) -> int:
        """Frames the driver has handed this camera's handler since it was built.

        Read when a hardware register is written, this names the last frame
        the driver already had, so a frame handed to frame validity later can
        be told apart from one that was already in flight when the write went
        out, a frame still in a host queue included. Returns 0 before a
        handler exists -- no frame has arrived, which is what the number
        means.
        """
        handler = self.cam_image_handler
        return handler.frames_delivered if handler is not None else 0

    @property
    def delivered_counts(self) -> tuple[int, int]:
        """``(frames, wire bytes)`` this camera has delivered since the handler was built.

        The imaging API's delivered and wire rates are the change in these
        between two readings. ``(0, 0)`` before a handler exists.
        """
        handler = self.cam_image_handler
        return handler.delivered_counts if handler is not None else (0, 0)

    def grab(self) -> Frame | None:
        """The camera's last stored frame, or None when there is none.

        The record the store built, whole: pixels, arrival ordinal, depth and
        chunks are one frame's, so frame validity, the depth checks and a
        capture's record all describe the frame returned here. On a stalled
        stream this keeps returning the last frame; a capture that needs a
        frame made after it asked goes through ``grab_new_capture``.
        """
        with self._state_lock:
            if self._active is None or self._device_removed:
                return None
        handler = self.cam_image_handler
        if handler is None:
            return None
        return handler.get_last_image()

    def register_frame_callback(self, cb: Callable[[Frame], None]) -> None:
        """Register a per-frame callback, called ``cb(frame)``.

        Held by the frame handler the camera's connect built, so a camera with
        no handler, which delivers no frame, takes none. Idempotent for the
        same callable.
        """
        handler = self.cam_image_handler
        if handler is not None:
            handler.register_frame_callback(cb)

    def unregister_frame_callback(self, cb: Callable[[Frame], None]) -> None:
        """Unregister a callback; no-op when it is not registered."""
        handler = self.cam_image_handler
        if handler is not None:
            handler.unregister_frame_callback(cb)

    def grab_new_capture(self, timeout_s: float) -> Frame | None:
        """Grab a fresh capture-quality frame, waiting if necessary.

        Used by the still-capture path to guarantee the returned frame
        arrived after the call (not a stale live-preview frame). It may
        still have been exposed before the call: frames already in the
        camera's pipeline arrive first, however many there are, so a frame
        that must reflect a change is taken after frame validity has
        drained them (``ImagingAPI.capture_still``).

        It waits on the handler's store and never drives the camera's stream:
        the driver's own thread stays the stream's one consumer, and the store
        keeps its last frame through the wait for every other reader.

        Args:
            timeout_s: Maximum wait in seconds.

        Returns:
            The stored ``Frame`` that arrived after the call, or None when
            none arrived within ``timeout_s`` or the camera is gone.
        """
        handler = self.cam_image_handler
        if handler is None:
            return None
        if not handler.wait_for_frame_after(handler.delivered_counts[0], timeout_s):
            return None
        return self.grab()

    @abstractmethod
    def get_gain(self) -> float:
        """Return the current camera gain.

        Returns:
            float: Gain in dB; ``-1`` when the camera is not connected.

        Raises:
            CameraReadFailedError: The camera did not answer the read, a
                timeout included. The camera is kept.
        """
        pass

    @abstractmethod
    def gain(self, value: float) -> float | None:
        """Set the camera gain, and report the gain now in effect.

        The caller records the answer in its camera cache, as the
        frame-validity chunk target and as the value its listeners hear. A
        driver may not be able to honor the request exactly -- a node that
        clamps to its range, a register that quantizes -- so a driver that
        answered only "applied" would leave all three naming a gain the
        sensor is not at, and on a camera that reports gain in chunk data
        every subsequent frame would then fail the match. So a driver that
        can tell a refusal from a success says which, and when it applied
        the value it says what it applied.

        Args:
            value: Gain in dB.

        Returns:
            float: The gain in dB the hardware now holds, including when
                the write was skipped because it already held it.
            None: Applied, but the value in effect could not be read back
                (the write took and the confirming read failed).

        Raises:
            CameraWriteFailedError: The camera does not offer it or did not
                take it, or no camera is open.
            CameraNoAnswerError: The camera did not answer a write, or a
                read it needs.
            CameraReadFailedError: A read the write needs failed; nothing
                was written.
        """
        pass

    def supports_conversion_gain_mode(self) -> bool:
        """Whether the camera has a switchable sensor conversion gain.

        Raises:
            HardwareError: The probe failed.
        """
        return False

    def supports_line_noise_reduction(self) -> bool:
        """Whether the camera has the line-noise-reduction filter.

        Raises:
            HardwareError: The probe failed.
        """
        return False

    def set_conversion_gain_mode(self, mode: str) -> None:
        """Set the sensor conversion gain mode, ``'High'`` or ``'Low'``.

        Called only when ``supports_conversion_gain_mode`` is True.

        Raises:
            CameraWriteFailedError: The camera does not offer it or did not
                take it, or no camera is open.
            CameraNoAnswerError: The camera did not answer a write, or a
                read it needs.
            CameraReadFailedError: A read the write needs failed; nothing
                was written.
        """
        raise NotImplementedError(f'{type(self).__name__} offers no conversion gain mode')

    def set_line_noise_reduction(self, enabled: bool, strength: float = 0.5) -> None:
        """Turn the line-noise-reduction filter on at ``strength`` (0.0-1.0), or off.

        Called only when ``supports_line_noise_reduction`` is True.

        Raises:
            CameraWriteFailedError: The camera does not offer it or did not
                take it, or no camera is open.
            CameraNoAnswerError: The camera did not answer a write, or a
                read it needs.
            CameraReadFailedError: A read the write needs failed; nothing
                was written.
        """
        raise NotImplementedError(f'{type(self).__name__} offers no line noise reduction')

    # Black level is the camera's own offset parameter, in the camera's own
    # units (Basler's step in DN differs by model and sensor bit depth; IDS
    # states DN of the current format), never converted to output DN here:
    # no probe supplies the factor. The defaults describe a camera that
    # neither reports nor offers one; each driver overrides what it has.

    def supports_black_level(self) -> bool:
        """Whether the black level can be set on this camera.

        Raises:
            HardwareError: The probe failed.
        """
        return False

    def get_black_level(self) -> float | None:
        """Read the black level in effect, live.

        Returns:
            float | None: The camera's black level parameter; None when the
                camera does not report one.

        Raises:
            HardwareError: The camera reports one and the read failed.
        """
        return None

    def read_black_level_range(self) -> tuple[float, float] | None:
        """Read the settable black level range, live: it can change with the
        pixel format.

        Returns:
            tuple[float, float] | None: ``(minimum, maximum)``; None when the
                black level cannot be set.

        Raises:
            HardwareError: The read failed.
        """
        return None

    def set_black_level(self, value: float) -> float | None:
        """Set the black level, and report the value now in effect.

        Called only when ``supports_black_level`` is True and ``value`` is
        inside ``read_black_level_range``. Returns as ``gain`` does.

        Raises:
            CameraWriteFailedError: The camera does not offer it or did not
                take it, or no camera is open.
            CameraNoAnswerError: The camera did not answer a write, or a
                read it needs.
            CameraReadFailedError: A read the write needs failed; nothing
                was written.
        """
        raise NotImplementedError(f'{type(self).__name__} offers no black level setting')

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
        """Enable or disable continuous auto-gain, with auto-exposure.

        The camera's gain and exposure loops switch together (Pylon's
        ``GainAuto`` and ``ExposureAuto``), so the API records both.

        Args:
            state: True to enable, False to disable.
            target_brightness: Normalized brightness target (0.0-1.0).
            min_gain_db: Optional lower bound in dB.
            max_gain_db: Optional upper bound in dB.
            ae_max_exposure_ms: Optional per-channel-class upper bound (ms)
                on the exposure auto-exposure may drive to. Honored where
                the driver supports auto-exposure bounds; ignored otherwise.
            ae_min_exposure_ms: Optional lower bound (ms) on that exposure;
                None for the camera's own shortest. Honored as the upper.
            profile: Which axis the loop moves first.

        Raises:
            NotImplementedError: Always, on a camera with no hardware
                auto-gain (``no_hardware_auto_mode``).
            CameraWriteFailedError: The camera does not offer it or did not
                take it, or no camera is open.
            CameraNoAnswerError: The camera did not answer a write, or a
                read it needs.
            CameraReadFailedError: A read the write needs failed; nothing
                was written.
        """
        raise no_hardware_auto_mode(type(self).__name__, 'auto_gain', 'auto-gain')

    def get_auto_gain_mode(self) -> str:
        """Read the camera's auto-gain mode from the camera: ``'Off'``,
        ``'Once'`` or ``'Continuous'``, as GenICam's ``GainAuto`` names them.

        Raises:
            NotImplementedError: Always, on a camera with no hardware
                auto-gain (``no_hardware_auto_mode``).
            HardwareError: The camera did not answer the read.
        """
        raise no_hardware_auto_mode(type(self).__name__, 'get_auto_gain_mode', 'auto-gain')

    def get_auto_exposure_mode(self) -> str:
        """Read the camera's auto-exposure mode from the camera, named as
        ``get_auto_gain_mode`` names it.

        Raises:
            NotImplementedError: Always, on a camera with no hardware
                auto-exposure (``no_hardware_auto_mode``).
            HardwareError: The camera did not answer the read.
        """
        raise no_hardware_auto_mode(type(self).__name__, 'get_auto_exposure_mode', 'auto-exposure')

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
        """Run a single auto-gain iteration.

        Args:
            state: True to run, False to no-op.
            target_brightness: Normalized brightness target (0.0-1.0).
            min_gain_db: Optional lower bound in dB.
            max_gain_db: Optional upper bound in dB.
            ae_max_exposure_ms: Optional per-channel-class exposure upper
                bound (ms); honored where the driver supports it.
            ae_min_exposure_ms: Optional exposure lower bound (ms), as
                ``auto_gain``'s.
            profile: Which axis the loop moves first.

        Raises:
            NotImplementedError: Always, on a camera with no hardware
                auto-gain (``no_hardware_auto_mode``).
            CameraWriteFailedError: The camera does not offer it or did not
                take it, or no camera is open.
            CameraNoAnswerError: The camera did not answer a write, or a
                read it needs.
            CameraReadFailedError: A read the write needs failed; nothing
                was written.
        """
        raise no_hardware_auto_mode(type(self).__name__, 'auto_gain_once', 'auto-gain')

    def set_test_pattern(self, enabled: bool = False, pattern: str = 'Black') -> None:
        """Enable or disable the SDK's test pattern generator.

        Writes the ``TestPattern`` node: the named entry when enabled,
        ``'Off'`` when not; the frames delivered after it carry it. The IDS
        U3-34L0XCP-M offers Off / Black / White / ColorBar /
        ColorBarVertical / Gray / LightGrey, the Basler daA3840-45um Off /
        Black / White / Testimage1 / Testimage2 / Testimage3 (both
        bench-read); an entry the body does not offer is refused by the SDK.

        Args:
            enabled: True to enable the pattern, False to disable.
            pattern: Pattern name (SDK-specific; e.g. ``'Black'``).

        Raises:
            CameraWriteFailedError: The camera does not offer it or did not
                take it, or no camera is open.
            CameraNoAnswerError: The camera did not answer a write, or a
                read it needs.
            CameraReadFailedError: A read the write needs failed; nothing
                was written.
        """
        self.write_node('TestPattern', pattern if enabled else 'Off')
