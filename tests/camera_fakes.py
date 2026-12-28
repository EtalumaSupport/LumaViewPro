# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""Bare camera-driver instances for behavioral driver tests.

These build REAL driver objects (via __new__, no SDK connect) with a
controllable fake camera attached, so tests drive production methods
and assert observable behavior -- return values, raises, disconnect
marks, enqueue decisions -- instead of grepping driver source text.
Pairs with tests/pypylon_stub.py, which makes the handler classes
constructible in the first place.
"""

from __future__ import annotations

import dataclasses
import logging
import threading
import time
from types import MappingProxyType
from unittest.mock import DEFAULT, MagicMock

from _lumascope.drivers import host_clock
from _lumascope.drivers.camera import Camera, Frame, ImageHandlerBase
from tests.pypylon_stub import PlaceholderParameter


def _base_state(cam):
    """Seed a ``__new__``-built driver with the base state, by the real ``Camera.__init__`` minus its connect.

    The base constructor is the one writer of that state, so a field it
    gains reaches every fake; hand-kept copies drifted (the Pylon fake
    lacked ``_device_removed``, so its disconnect at GC raised inside
    whichever test was running).

    The fake is disconnected when the test that built it ends. One left
    connected is disconnected by its ``__del__`` at a later collection, and
    a fake marked removed, or with a handle that lacks a teardown call,
    logs a WARNING then, inside whichever test is running.
    """
    from tests.scope_fakes import disconnect_when_the_test_ends

    cam.connect = lambda: None
    Camera.__init__(cam)
    del cam.connect
    disconnect_when_the_test_ends(cam)
    return cam


def bare_pylon_camera():
    """PylonCamera with a fake SDK camera attached.

    `cam.active` is a MagicMock standing in for the pylon
    InstantCamera, so tests set side_effects on its node accessors.

    Built via ``__new__`` with the base state seeded by ``_base_state``.
    ``IsGrabbing()`` is forced False so the
    REAL ``update_camera_config()`` runs -- its stop/start bounce is a
    no-op while not grabbing, which lets tests count genuine restart
    churn instead of mocking the bounce away.
    """
    from _lumascope.drivers import pyloncamera

    cam = _base_state(pyloncamera.PylonCamera.__new__(pyloncamera.PylonCamera))
    cam.active = MagicMock()
    cam.active.IsGrabbing.return_value = False
    # Set by __init__, which __new__ skips: no pixel format read yet, and
    # no PYLON_CAMEMU, so a real Basler.
    cam._pixel_format_cache = None
    cam._use_camera_emulation = False
    cam._mark_disconnected = MagicMock()
    # At GC, __del__ calls disconnect(), which blocks up to 2s in
    # _wait_for_acquisition_idle against the MagicMock; stub it so plain
    # fakes tear down fast.
    cam._wait_for_acquisition_idle = MagicMock(return_value=True)
    from pypylon import genicam

    # The body's reverse nodes, typed; a name removed is a node it lacks,
    # for which pypylon's GetNode answers a placeholder.
    cam.reverse_nodes = _reverse_nodes(genicam.IBoolean)
    reverses = tuple(cam.reverse_nodes)

    # The body's gain and exposure nodes, answering a daA3840's ranges in
    # Mono8 (0-48 dB, 14 us - 10 s), so a range read meets numbers, as on a
    # real body. A test replaces one to give another range.
    cam.range_nodes = {
        'Gain': _float_node(genicam, 0.0, 48.0),
        'ExposureTime': _float_node(genicam, 14.0, 10_000_000.0),
    }
    for name, node in cam.range_nodes.items():
        setattr(cam.active, name, node)

    # Any other name is the camera attribute's node, as on pypylon, where
    # ``camera.<Name>`` and ``GetNodeMap().GetNode('<Name>')`` are one node:
    # a test sets a node's answer on the attribute and the driver's lookup
    # finds it.
    def get_node(name):
        if name in reverses and name not in cam.reverse_nodes:
            return PlaceholderParameter(name)
        if name in cam.range_nodes:
            return cam.range_nodes[name]
        if name in cam.reverse_nodes:
            return cam.reverse_nodes[name]
        return getattr(cam.active, name)

    cam.active.GetNodeMap.return_value.GetNode.side_effect = get_node
    for getter in _NODE_MAP_GETTERS:
        contains_what_get_node_answers(getattr(cam.active, getter).return_value)
    # The buffer pool, read by number at the configuration, and the frame
    # handler a connect builds before it configures the camera.
    instant_camera = cam.active.GetInstantCameraNodeMap.return_value
    instant_camera.GetNode.return_value.GetValue.return_value = 10
    cam.cam_image_handler = pyloncamera.ImageHandler(cam)
    return cam


# The instant camera's node maps, each a MagicMock on the fake handle.
_NODE_MAP_GETTERS = (
    'GetNodeMap',
    'GetTLNodeMap',
    'GetStreamGrabberNodeMap',
    'GetInstantCameraNodeMap',
)


def contains_what_get_node_answers(nodemap: MagicMock) -> None:
    """Make a MagicMock node map's ``Contains`` answer as pypylon's does: True
    unless its ``GetNode`` answers a placeholder for the name.

    It follows whatever ``GetNode`` answers at the time, so a test that sets
    a new ``side_effect`` keeps the map's ``Contains`` in step; a ``GetNode``
    with no function behind it (a fixed node, or a raise) is a map holding
    every name, and its ``GetNode`` answers the lookup.
    """

    def contains(name):
        answer = nodemap.GetNode.side_effect
        if not callable(answer):
            return True
        return not isinstance(answer(name), PlaceholderParameter)

    nodemap.Contains.side_effect = contains


class _Ranged:
    """A range node's ``GetMin`` and ``GetMax``, from its ``Min`` and ``Max``, with no fixed increment."""

    def GetMin(self):
        return self.Min

    def GetMax(self):
        return self.Max

    def GetIncMode(self):
        from pypylon import genicam

        return genicam.noIncrement


def _float_node(genicam, low: float, high: float) -> MagicMock:
    """A float node reporting ``low`` to ``high``, with no fixed increment."""
    node = MagicMock()
    node.GetMin.return_value = low
    node.GetMax.return_value = high
    node.GetIncMode.return_value = genicam.noIncrement
    return node


def _reverse_nodes(boolean_node) -> dict:
    """A body's ``ReverseY`` and ``ReverseX``: typed, writable, holding False,
    as the connect-time orientation meets a real body's. A test replaces one
    (an absent node is a name removed, for the Pylon map; a read-only one is
    built ``writable=False``)."""
    return {name: boolean_node(False, writable=True) for name in ('ReverseY', 'ReverseX')}


def disconnectable_pylon_camera():
    """bare_pylon_camera prepared so the REAL disconnect() can run.

    Grab-loop, idle-wait, and Stage B worker internals are stubbed so
    tests can drive disconnect() end-to-end and assert the SDK teardown
    calls (Close / DetachDevice / DestroyDevice) and state transitions
    on the fake handle.
    """
    cam = bare_pylon_camera()
    cam.is_grabbing = lambda: False
    cam.stop_grabbing = MagicMock()
    cam._wait_for_acquisition_idle = MagicMock(return_value=True)
    cam._stop_image_grab_worker = MagicMock(return_value=True)
    return cam


def init_configurable_pylon_camera():
    """bare_pylon_camera prepared so the REAL init_camera_config() can
    run.

    The sub-setters it fans out to (chunks, pixel format, gain,
    exposure, frame size, AG init) are stubbed, leaving the UserSet /
    acquisition-mode / trigger SDK writes observable on the fake
    camera handle.
    """
    cam = bare_pylon_camera()
    cam.is_grabbing = lambda: False
    cam._use_camera_emulation = True
    for name in (
        '_enable_validity_chunks',
        '_read_timestamp_tick_frequency',
        'set_pixel_format',
        'auto_gain',
        'gain',
        'exposure_t',
        'set_frame_size',
        'init_auto_gain_focus',
    ):
        setattr(cam, name, MagicMock())
    return cam


class FakeDiagNode:
    """Nodemap node returning a queued sequence of values (last repeats)."""

    def __init__(self, *values):
        self._values = list(values)

    def GetValue(self):
        if len(self._values) > 1:
            return self._values.pop(0)
        return self._values[0]


class RecordingNodeMap:
    """GetNode-style nodemap that records every requested node name.

    A missing name is one ``Contains`` answers False for and ``GetNode`` a
    placeholder for, as pypylon's map does; present names return a
    FakeDiagNode. A name is recorded when the map is asked whether it holds
    it. Pass FakeDiagNode instances as values for multi-read sequences
    (e.g. pre/post counter reads).
    """

    def __init__(self, values=None):
        self.requested = []
        self._values = dict(values or {})

    def Contains(self, name):
        self.requested.append(name)
        return self._values.get(name) is not None

    def GetNode(self, name):
        value = self._values.get(name)
        if value is None:
            return PlaceholderParameter(name)
        return value if isinstance(value, FakeDiagNode) else FakeDiagNode(value)


def diag_snapshot_pylon_camera(camera_values=None, grabber_values=None):
    """bare_pylon_camera wired so the REAL read_diagnostic_snapshot()
    can run: recording nodemaps on the camera and stream-grabber sides
    so tests can assert which nodes were probed and what the snapshot
    reported for them."""
    cam = bare_pylon_camera()
    nodemap = RecordingNodeMap(camera_values)
    grabber_nodemap = RecordingNodeMap(grabber_values)
    cam.active.GetNodeMap.return_value = nodemap
    cam.active.GetStreamGrabberNodeMap.return_value = grabber_nodemap
    return cam, nodemap, grabber_nodemap


def nodemaps_answer_attributes(cam):
    """Make the fake camera's device and stream-grabber nodemaps hand back
    the nodes its attributes hold, as pypylon's do: ``camera.<Name>`` and
    ``camera.GetNodeMap().GetNode('<Name>')`` are one node, as are
    ``camera.StreamGrabber.<Name>`` and the stream grabber map's. A test
    then sets a node's answer on the attribute and the driver finds it by
    either path."""
    cam.active.GetNodeMap.return_value.GetNode.side_effect = lambda name: getattr(cam.active, name)
    cam.active.GetStreamGrabberNodeMap.return_value.GetNode.side_effect = lambda name: getattr(
        cam.active.StreamGrabber, name
    )
    return cam


def stats_poll_pylon_camera():
    """bare_pylon_camera prepared so one REAL _stats_poller_loop cycle
    runs deterministically: the live fps / temperature reads return plain
    values (tests override per-node mocks as needed)."""
    cam = nodemaps_answer_attributes(bare_pylon_camera())
    cam.active.BslResultingAcquisitionFrameRate.GetValue.return_value = 30.0
    cam.active.TemperatureState.GetValue.return_value = 'Ok'
    return cam


def run_one_stats_poll(cam):
    """Drive exactly one iteration of the real _stats_poller_loop:
    the stop event reports not-set once, then set."""
    ev = MagicMock()
    ev.wait.side_effect = [False, True]
    cam._stats_poller_stop = ev
    cam._stats_poller_loop()


class WriteRecorderNode:
    """Chunk-config style node recording every value written to it."""

    def __init__(self):
        self.writes = []

    def SetValue(self, value):
        self.writes.append(value)


def chunk_config_pylon_camera(advertised):
    """bare_pylon_camera wired so the REAL _enable_validity_chunks()
    can run: ChunkSelector advertises ``advertised`` entry names, and
    ChunkModeActive / ChunkSelector / ChunkEnable record their Value
    writes for sequence assertions."""
    cam = bare_pylon_camera()
    cam.is_grabbing = lambda: False
    fake = cam.active
    fake.ChunkModeActive = WriteRecorderNode()
    fake.ChunkSelector = WriteRecorderNode()
    fake.ChunkSelector.GetSymbolics = lambda: list(advertised)
    fake.ChunkEnable = WriteRecorderNode()
    return cam


class FakeAutoRoiCamera:
    """Stateful AutoFunction-ROI simulator enforcing the Basler node
    interdependency that bit the dart family: Width/Height.Max shrink
    while an offset is applied, each Offset.Max is the sensor extent
    minus the CURRENT ROI size, and SetValue outside [0, Max] raises
    like the SDK. Records every write in .calls as (node, value);
    final geometry readable via .roi = (w, h, off_x, off_y)."""

    def __init__(
        self,
        sensor_w=3536,
        sensor_h=2624,
        roi_w_cap=None,
        roi_h_cap=None,
        initial_offset_x=0,
        initial_offset_y=0,
    ):
        cam = self
        self.calls = []
        self._sensor_w = sensor_w
        self._sensor_h = sensor_h
        self._off_x = initial_offset_x
        self._off_y = initial_offset_y
        self._roi_w = sensor_w - initial_offset_x
        self._roi_h = sensor_h - initial_offset_y
        self._roi_w_cap = roi_w_cap if roi_w_cap is not None else sensor_w
        self._roi_h_cap = roi_h_cap if roi_h_cap is not None else sensor_h

        class _Sensor(_Ranged):
            Min = 0

            def __init__(self, maximum):
                self.Max = maximum

        class _Recorder:
            def __init__(self, name):
                self._name = name
                # No value yet: no write is skipped as already made.
                self._value = float('nan')

            def SetValue(self, value):
                cam.calls.append((self._name, value))
                self._value = value

            def GetValue(self):
                return self._value

        class _GainLimit(_Ranged, _Recorder):
            Min = 0.0
            Max = 24.0

        class _WidthNode(_Ranged):
            Min = 0

            @property
            def Max(self):
                return min(cam._roi_w_cap, cam._sensor_w - cam._off_x)

            def SetValue(self, value):
                if not 0 <= value <= self.Max:
                    raise RuntimeError(
                        f'AutoFunctionROIWidth.SetValue({value}) out of range (Max={self.Max})'
                    )
                cam._roi_w = value
                cam.calls.append(('AutoFunctionROIWidth', value))

        class _HeightNode(_Ranged):
            Min = 0

            @property
            def Max(self):
                return min(cam._roi_h_cap, cam._sensor_h - cam._off_y)

            def SetValue(self, value):
                if not 0 <= value <= self.Max:
                    raise RuntimeError(
                        f'AutoFunctionROIHeight.SetValue({value}) out of range (Max={self.Max})'
                    )
                cam._roi_h = value
                cam.calls.append(('AutoFunctionROIHeight', value))

        class _OffsetXNode(_Ranged):
            Min = 0

            @property
            def Max(self):
                return cam._sensor_w - cam._roi_w

            def SetValue(self, value):
                if not 0 <= value <= self.Max:
                    raise RuntimeError(
                        f'AutoFunctionROIOffsetX.SetValue({value}) out of range (Max={self.Max})'
                    )
                cam._off_x = value
                cam.calls.append(('AutoFunctionROIOffsetX', value))

        class _OffsetYNode(_Ranged):
            Min = 0

            @property
            def Max(self):
                return cam._sensor_h - cam._roi_h

            def SetValue(self, value):
                if not 0 <= value <= self.Max:
                    raise RuntimeError(
                        f'AutoFunctionROIOffsetY.SetValue({value}) out of range (Max={self.Max})'
                    )
                cam._off_y = value
                cam.calls.append(('AutoFunctionROIOffsetY', value))

        self.Width = _Sensor(sensor_w)
        self.Height = _Sensor(sensor_h)
        self.AutoFunctionROISelector = _Recorder('AutoFunctionROISelector')
        self.AutoTargetBrightness = _Recorder('AutoTargetBrightness')
        self.AutoFunctionProfile = _Recorder('AutoFunctionProfile')
        self.AutoGainLowerLimit = _GainLimit('AutoGainLowerLimit')
        self.AutoGainUpperLimit = _GainLimit('AutoGainUpperLimit')
        self.AutoFunctionROIWidth = _WidthNode()
        self.AutoFunctionROIHeight = _HeightNode()
        self.AutoFunctionROIOffsetX = _OffsetXNode()
        self.AutoFunctionROIOffsetY = _OffsetYNode()
        self.AutoFunctionROIUseBrightness = _Recorder('AutoFunctionROIUseBrightness')

        class _ExposureLimit(_Ranged, _Recorder):
            """An AutoExposureTime limit, in us, refusing a value that would
            put the lower limit above the upper, as the SDK refuses it."""

            Min = 20.0
            Max = 10_000_000.0

            def __init__(self, name, value, below=None):
                super().__init__(name)
                self._value = value
                self._below = below

            def SetValue(self, value):
                lower, upper = (
                    (value, self._partner._value) if self._below else (self._partner._value, value)
                )
                if lower > upper:
                    raise RuntimeError(
                        f'{self._name}.SetValue({value}) out of range: lower {lower} '
                        f'above upper {upper}'
                    )
                super().SetValue(value)

        # Held from an earlier arm: the sensor minimum and a 0.5 ms ceiling.
        self.AutoExposureTimeLowerLimit = _ExposureLimit(
            'AutoExposureTimeLowerLimit', 20.0, below=True
        )
        self.AutoExposureTimeUpperLimit = _ExposureLimit('AutoExposureTimeUpperLimit', 500.0)
        self.AutoExposureTimeLowerLimit._partner = self.AutoExposureTimeUpperLimit
        self.AutoExposureTimeUpperLimit._partner = self.AutoExposureTimeLowerLimit
        self.GainAuto = _Recorder('GainAuto')
        self.ExposureAuto = _Recorder('ExposureAuto')

    def GetNodeMap(self):
        """The camera's node map: its attributes are its nodes, as pypylon's
        ``camera.<Name>`` and ``GetNodeMap().GetNode('<Name>')`` are one node."""
        camera = self

        class _NodeMap:
            def Contains(self, name):
                return hasattr(camera, name)

            def GetNode(self, name):
                return getattr(camera, name)

        return _NodeMap()

    @property
    def roi(self):
        return (self._roi_w, self._roi_h, self._off_x, self._off_y)


def _the_handles_teardown_members(fake: FakeAutoRoiCamera) -> FakeAutoRoiCamera:
    """``fake`` with the InstantCamera members a disconnect reaches: never
    grabbing, and a close and a release that take."""
    fake.IsGrabbing = lambda: False
    fake.Close = lambda: None
    fake.DestroyDevice = lambda: None
    fake.DetachDevice = lambda: None
    return fake


def auto_roi_pylon_camera(**kwargs):
    """bare_pylon_camera whose active handle is a FakeAutoRoiCamera,
    so the REAL init_auto_gain_focus() can run against the enforced
    ROI node interdependencies."""
    cam = bare_pylon_camera()
    cam.active = _the_handles_teardown_members(FakeAutoRoiCamera(**kwargs))
    return cam


# The nodes a bare IDS body lacks, though its stand-in nodemap answers every
# other name: the conversion-gain node, as firmware 3.93 lacks it, so a
# readout write has no mode to keep unless a test plants the node.
IDS_NODES_A_BARE_BODY_LACKS = frozenset({'HighConversionGain'})


def bare_ids_camera():
    """IDSCamera analog of bare_pylon_camera: fake remote_nodemap +
    data_stream.

    Seeds the same base state (``_base_state``) and forces
    ``data_stream.IsGrabbing()`` False so the REAL
    ``update_camera_config()`` runs its no-op bounce. ``data_stream`` is
    required because ``is_grabbing()`` reads it.
    """
    from _lumascope.drivers import idscamera

    cam = _base_state(idscamera.IDSCamera.__new__(idscamera.IDSCamera))
    cam.active = True
    cam.remote_nodemap = MagicMock()
    cam.data_stream = MagicMock()
    cam.data_stream.IsGrabbing.return_value = False
    cam._mark_disconnected = MagicMock()
    cam._pixel_format_cache = None
    # The DeviceLost registration __init__ starts empty, which disconnect's
    # unregister reads first.
    cam.device_manager = None
    cam._device_lost_callback = None
    cam._device_lost_callback_handle = None
    # The presence check's state, as __init__ starts it.
    cam._last_presence_probe = 0.0
    cam._absence_confirmations = 0
    # Capability values __init__ resolves from the nodemap at connect: the
    # analog gain selector entry and the max binning factor. Seeded so gain() /
    # set_binning_size run against real state on a __new__-built fake.
    cam._gain_selector = None
    cam._max_binning = 2
    cam._profile_is_generic = False
    # Framing state, seeded as __init__ would so set_frame_size /
    # get_frame_size run against real state.
    cam._sensor_max = None
    cam._offset_min = (0, 0)
    from ids_peak import ids_peak

    # The body's reverse nodes, typed; a name removed is a node it lacks.
    cam.reverse_nodes = _reverse_nodes(ids_peak.BooleanNode)
    reverses = tuple(cam.reverse_nodes)
    cam.remote_nodemap.HasNode.side_effect = lambda name: (
        name in cam.reverse_nodes
        if name in reverses
        else False
        if name in IDS_NODES_A_BARE_BODY_LACKS
        else DEFAULT
    )
    cam.remote_nodemap.FindNode.side_effect = lambda name: cam.reverse_nodes.get(name, DEFAULT)
    return cam


def bare_fx2_camera():
    """The real FX2Camera over the simulated FX2 device, as the scope builds it.

    Constructed, not connected through a scope: its start gate is closed and
    it is not grabbing until ``open_and_start()``. Disconnected when the test
    ends.
    """
    from _lumascope.drivers import fx2driver
    from _lumascope.drivers.simulated_fx2 import SimulatedFX2
    from tests.scope_fakes import disconnect_when_the_test_ends

    cam = fx2driver.FX2Camera(connection=SimulatedFX2().connect())
    disconnect_when_the_test_ends(cam)
    return cam


def bare_image_handler():
    """ImageHandler wired to a bare PylonCamera parent, Stage B mocked.

    Drives the REAL Stage A callback (OnImageGrabbed / OnImagesSkipped)
    with controllable fake grab results; handler._worker is a MagicMock
    so enqueue decisions are observable and Stage B stays out of scope.
    """
    from _lumascope.drivers import pyloncamera

    parent = bare_pylon_camera()
    parent._schedule_async_teardown = MagicMock()
    handler = pyloncamera.ImageHandler(parent)
    handler._worker = MagicMock()
    return handler, parent


def bare_grab_worker():
    """_PylonImageGrabWorker with a bare parent and a spied failure
    counter, for driving Stage B classification directly."""
    from _lumascope.drivers import pyloncamera
    from _lumascope.drivers.camera import ImageHandlerBase

    parent = bare_pylon_camera()
    base = ImageHandlerBase()
    base._record_failure = MagicMock(return_value=False)
    worker = pyloncamera._PylonImageGrabWorker(parent, base)
    return worker, base


def grab_a_frame_made_after_now(cam, timeout_s: float = 5.0) -> Frame:
    """Read a frame a free-running simulated camera exposed under every change made before this call.

    The simulated sensor shows a change in the exposures starting after
    it, and frames already started come out after the call under the state
    they started with. So a frame shows what was set before the call exactly
    when its exposure started after the call, which its ``Timestamp`` chunk
    says on the camera's clock. Returns the first stored frame that did.
    """
    applied_from = cam.camera_clock_ticks()
    handler = cam.cam_image_handler
    deadline = time.monotonic() + timeout_s
    while True:
        seen = handler.delivered_counts[0]
        remaining = deadline - time.monotonic()
        assert remaining > 0 and handler.wait_for_frame_after(seen, remaining), (
            f'the camera stored no frame exposed after the change within {timeout_s} s'
        )
        frame = cam.grab()
        assert frame is not None, 'the camera stopped before its frame could be read'
        if frame.chunks['Timestamp'] >= applied_from:
            return frame


def delivered_frame(
    image,
    chunks=None,
    *,
    seq: int = 1,
    stored: int | None = None,
    significant_bits: int | None = None,
    white_bits: int | None = None,
    arrived_ns: int | None = None,
    wall_ns: int | None = None,
) -> Frame:
    """A ``Frame`` as the camera's store hands it to a listener, for a test that delivers by hand.

    Built the way ``ImageHandlerBase._store_frame`` builds one: read-only
    pixels (a read-only view, so the caller's array stays its own) and
    read-only chunks. ``stored`` defaults to ``seq`` (every frame handed
    over was stored); ``significant_bits`` to the container width
    and ``white_bits`` to ``significant_bits``;
    ``arrived_ns`` and ``wall_ns`` to the host's clocks now.
    """
    view = image.view()
    view.flags.writeable = False
    if significant_bits is None:
        significant_bits = image.dtype.itemsize * 8
    return Frame(
        image=view,
        seq=seq,
        stored=stored if stored is not None else seq,
        arrived_ns=arrived_ns if arrived_ns is not None else host_clock.steady_ns(),
        wall_ns=wall_ns if wall_ns is not None else host_clock.wall_ns(),
        significant_bits=significant_bits,
        white_bits=white_bits if white_bits is not None else significant_bits,
        chunks=MappingProxyType(dict(chunks)) if chunks is not None else None,
    )


def fx2_stream(handler: ImageHandlerBase | None = None):
    """An FX2 byte stream started for ``handler`` (a handler of its own by default).

    Started the way ``_FX2Connection.start_stream`` starts the stream, so each
    frame it ends is numbered by that handler's ``hand_over``: the transport
    feeds only a started stream.
    """
    from _lumascope.drivers import fx2driver

    stream = fx2driver._ByteStream()
    stream.restart((handler if handler is not None else ImageHandlerBase()).hand_over)
    return stream


def frames_carrying(monkeypatch, driver, pixels) -> None:
    """Every frame ``driver`` hands a grab carries the pixels ``pixels()`` returns.

    A stand-in by design for content the simulator cannot be told to make (a
    dark frame, a blown one, a sequence): the frame is still the camera's own
    -- its arrival number, times, depth and chunks -- with only its image
    swapped, read-only as a stored image is. Only ``grab`` is swapped: the
    simulated camera's ``grab_new_capture`` reads its frame through it, so a
    swap of both would draw two arrays for one frame. A test that runs the
    preview or an auto-gain lock beside it would draw from ``pixels`` too.
    """
    real_grab = driver.grab

    def carrying(frame):
        if frame is None:
            return None
        image = pixels().view()
        image.flags.writeable = False
        return dataclasses.replace(frame, image=image)

    monkeypatch.setattr(driver, 'grab', lambda: carrying(real_grab()))


class _StreamStopped(logging.Handler):
    """Set when the simulated camera says its stream has stopped.

    The sensor loop says so at the top of its first stalled pass, after any
    frame it had in hand is stored, so from then on the buffer holds one
    frame until the stall ends.
    """

    def __init__(self):
        super().__init__()
        self.stopped = threading.Event()

    def emit(self, record):
        if 'simulated stall: frames stopped' in record.getMessage():
            self.stopped.set()


@dataclasses.dataclass(frozen=True)
class BufferedAtCapture:
    """The frame the stall's capture took, and the buffer's sequence number read straight after it."""

    captured: object
    seq: int


def stall_with_a_frame_buffered(
    scope, for_s: float = 600.0, wait_s: float = 10.0
) -> BufferedAtCapture:
    """Stall a simulated scope's stream with a frame in its buffer, which then stays put.

    A capture first, so the buffer holds a frame; then the stall, returned
    from once the sensor says it has stopped. ``scope.simulation.clear()``
    lifts it. What the capture took and the buffer held then are returned,
    so a test reading the buffer later can say whether it found that frame,
    an earlier one, or one delivered after the capture.
    """
    captured = scope.imaging.capture_image(force_to_8bit=False)
    _image, frame = scope.imaging.buffered_image(force_to_8bit=False)
    at_capture = BufferedAtCapture(captured, frame.seq)
    watcher = _StreamStopped()
    logger = logging.getLogger('LVP')
    logger.addHandler(watcher)
    try:
        scope.simulation.stall_stream(0.0, for_s)
        assert watcher.stopped.wait(wait_s), 'the simulated stream never stopped'
    finally:
        logger.removeHandler(watcher)
    return at_capture


def bundled_libusb_in_use(monkeypatch) -> None:
    """The FX2's gate decided with the bundled libusb in use, for a test that stands in for pyusb and usb1.

    The tests' stub pyusb loads no library, so a gate decided in the test
    process reads it refused; a test whose stand-in libraries play a host
    where it loaded says so here, before its first library call.
    """
    from _lumascope.drivers import fx2driver

    monkeypatch.setattr(
        fx2driver,
        '_FX2_GATE',
        fx2driver._Fx2Gate(
            library_path='/stand-in/libusb-1.0.dylib',
            library_refusal=None,
            refusal_words=None,
            library_version=None,
        ),
    )
