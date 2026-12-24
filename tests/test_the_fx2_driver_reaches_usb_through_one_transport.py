# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The FX2 driver reaches USB through one transport, and its stream has one buffer.

Before, the camera called the USB libraries itself and wrote the connection's
private routing state, so nothing short of libusb and a real device could run
it. On Windows the camera read the WinUSB reader's own bytearray and took from
it by replacing it with a new one, so after the first take the reader kept
filling an object the parser no longer read: no frame was stored after the
first, and the reader's buffer grew by the stream's rate. Now the connection
owns the stream, every reader hands its packets to it, and the transport
moves control onto the stream's handle and back.
"""

from __future__ import annotations

import ast
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from _lumascope.drivers import fx2driver
from _lumascope.drivers.camera import ImageHandlerBase
from _lumascope.drivers.exceptions import (
    CameraStreamStartFailedError,
    CameraStreamStopFailedError,
)
from _lumascope.drivers.usb_driver_binding import DeviceBinding
from tests import usb_stub
from tests.camera_fakes import bundled_libusb_in_use, fx2_stream

DRIVER = Path(__file__).resolve().parent.parent / 'src/_lumascope/drivers' / 'fx2driver.py'


# ---------------------------------------------------------------------------
# The grab loop stores the frames a reader appends
# ---------------------------------------------------------------------------

W = H = 100
_BODY = bytes(fx2driver.frame_layout(W, H).frame_bytes)
# One well-formed frame as the device sends it: the delimiter, then the frame
# in packets of two transactions, the last one short.
_STEP = 2 * fx2driver.ISO_TRANSACTION_SIZE
_FRAME = [fx2driver.FRAME_DELIM] + [_BODY[i : i + _STEP] for i in range(0, len(_BODY), _STEP)]


def test_the_grab_loop_stores_every_frame_a_reader_hands_on_after_its_first_take():
    stream = fx2_stream()
    cam = object.__new__(fx2driver.FX2Camera)
    cam._fx2 = SimpleNamespace(
        stream=stream, take_gone_report=lambda: False, off_the_bus=lambda: False
    )
    cam._grabbing = True
    cam._width, cam._height = W, H
    cam.stream_stats = fx2driver.StreamStats()
    stored = []
    cam.cam_image_handler = SimpleNamespace(
        _store_frame=lambda image, handed_over, significant_bits, white_bits, wire_bytes: (
            stored.append(image.shape)
        )
    )

    loop = threading.Thread(target=cam._grab_loop, daemon=True)
    loop.start()
    for _ in range(40):
        for packet in _FRAME:
            stream.packet(packet)  # the reader's only way in
        time.sleep(0.005)
    deadline = time.monotonic() + 2.0
    while len(stored) < 40 and time.monotonic() < deadline:
        time.sleep(0.01)
    cam._grabbing = False
    loop.join(2.0)

    # Every one: a frame ends in its own last packet, not at the next delimiter.
    assert len(stored) == 40
    assert set(stored) == {(H, W)}


# ---------------------------------------------------------------------------
# Control moves onto the stream's handle while it runs, and back after
# ---------------------------------------------------------------------------


class _PyusbDevice(usb_stub.Device):
    """A pyusb device: records the vendor requests sent to it."""

    def __init__(self, events, name):
        super().__init__()
        self._events, self._name = events, name

    def is_kernel_driver_active(self, interface):
        return False

    def set_configuration(self):
        pass

    def ctrl_transfer(self, request_type, request, value, index, data, timeout=None):
        self._events.append((self._name, request))
        return len(data)


class _IsoHandle:
    """A python-libusb1 device handle: records control writes and transfer submits."""

    def __init__(self, events):
        self._events = events
        self.drained = False

    def kernelDriverActive(self, interface):
        return False

    def claimInterface(self, interface):
        pass

    def setInterfaceAltSetting(self, interface, alt):
        pass

    def getTransfer(self, iso_packets):
        def cancel():
            self.drained = True

        return SimpleNamespace(
            setIsochronous=lambda *a, **kw: None,
            submit=lambda: self._events.append(('iso', 'submit')),
            cancel=cancel,
            isSubmitted=lambda: not self.drained,
        )

    def controlWrite(self, request_type, request, value, index, data, timeout=None):
        self._events.append(('iso', request))
        return len(data)

    def releaseInterface(self, interface):
        pass

    def close(self):
        pass


class _Context:
    def __init__(self, handle):
        self._handle = handle

    def open(self):
        return self

    def openByVendorIDAndProductID(self, vid, pid):
        return self._handle

    def handleEventsTimeout(self, tv):
        if self._handle.drained:
            raise RuntimeError('no events left')  # ends stop_stream's drain
        time.sleep(0.005)

    def close(self):
        pass


# python-libusb1's own ``USBError``, which is not an ``OSError``: the class the
# driver's USB family names, so the stand-in library below raises it too.
_Usb1Error = fx2driver.usb1.USBError


def _connection_on_libusb(
    monkeypatch,
    events,
    transport=fx2driver._LibusbTransport,
    claim=lambda dev, i: None,
    dispose=lambda dev: None,
):
    """A real _FX2Connection on a real ``transport``, over stand-in libraries.

    The first device found is ``first``; the one the transport reopens after
    the stream stops is ``second``, which stays on the bus for every later
    look. Windows' transport reads its driver
    bindings through SetupAPI, absent off Windows; here it binds none.
    """
    bundled_libusb_in_use(monkeypatch)
    # a stand-in by design: SetupAPI, absent off Windows; each identity's
    # device plugged in on LumaViewPro's driver, so none is refused.
    monkeypatch.setattr(
        '_lumascope.drivers.windows_usb.device_bindings',
        lambda identity: [
            DeviceBinding(
                instance_id=f'{identity}\\5&1&0&1',
                present=True,
                service='WinUSB',
                provider='Etaluma',
                inf='oem7.inf',
                version=None,
                date=None,
                problem_code=None,
                problem_status=None,
                location=None,
                parent=None,
                interface_guids=None,
                ours=True,
                unreadable=(),
            )
        ],
    )
    on_the_bus = [_PyusbDevice(events, 'first'), _PyusbDevice(events, 'second')]

    def find(**kw):
        return on_the_bus.pop(0) if len(on_the_bus) > 1 else on_the_bus[0]

    handle = _IsoHandle(events)
    monkeypatch.setattr(
        fx2driver,
        'usb',
        SimpleNamespace(
            core=SimpleNamespace(
                find=find,
                USBError=OSError,
                USBTimeoutError=TimeoutError,
                NoBackendError=ValueError,
            ),
            util=SimpleNamespace(claim_interface=claim, dispose_resources=dispose),
        ),
    )
    monkeypatch.setattr(
        fx2driver,
        'usb1',
        SimpleNamespace(
            USBContext=lambda: _Context(handle),
            TRANSFER_COMPLETED=object(),
            TRANSFER_CANCELLED=object(),
            USBError=_Usb1Error,
            USBErrorTimeout=TimeoutError,
        ),
    )
    return fx2driver._FX2Connection(transport())


# Each host's transport: Windows streams through libusb as macOS and Linux do.
_EVERY_HOST = pytest.mark.parametrize(
    'transport', [fx2driver._LibusbTransport, fx2driver._WinUsbTransport], ids=['libusb', 'windows']
)


@_EVERY_HOST
def test_control_goes_through_the_stream_while_it_runs_and_back_after(monkeypatch, transport):
    events = []
    conn = _connection_on_libusb(monkeypatch, events, transport)
    write = fx2driver.VR_I2C_WRITE

    conn.i2c_write(fx2driver.I2C_LED, [0xFF])
    conn.start_stream(ImageHandlerBase().hand_over)
    conn.i2c_write(fx2driver.I2C_LED, [0xFF])
    conn.stop_stream()
    conn.i2c_write(fx2driver.I2C_LED, [0xFF])

    controls = [e for e in events if e[1] != 'submit']
    assert controls == [
        ('first', write),
        ('iso', fx2driver.VR_START_STREAMING),
        ('iso', write),
        ('iso', fx2driver.VR_STOP_STREAMING),
        ('second', write),
    ]


@_EVERY_HOST
def test_the_iso_transfers_are_pending_before_the_device_starts_streaming(monkeypatch, transport):
    """On Windows the WinUSB reader sent START while its thread was still
    submitting its reads, so the device could stream into no read."""
    events = []
    conn = _connection_on_libusb(monkeypatch, events, transport)
    conn.start_stream(ImageHandlerBase().hand_over)
    conn.stop_stream()

    start = events.index(('iso', fx2driver.VR_START_STREAMING))
    submits = [i for i, e in enumerate(events) if e == ('iso', 'submit')]
    assert len(submits) == fx2driver.ISO_NUM_TRANSFERS
    assert max(submits) < start


# ---------------------------------------------------------------------------
# The drivers reach no USB library and no connection private state
# ---------------------------------------------------------------------------


@_EVERY_HOST
def test_a_classic_another_program_holds_is_refused_at_its_open_and_never_written_to(
    monkeypatch, transport
):
    """A claim refused as ACCESS (the Classic held by another program, as an
    LS620 answered on macOS) fails the open as the camera's open failure,
    and nothing reaches the device: past a refused claim the host still
    passes control requests, and the sensor set-up resets the holder's camera.
    The handle the refused steps opened is released."""
    from _lumascope.drivers.exceptions import CameraUsbOpenFailedError

    def held(dev, interface):
        raise OSError(13, 'Access denied (insufficient permissions)')

    events, released = [], []
    with pytest.raises(CameraUsbOpenFailedError, match='Access denied'):
        _connection_on_libusb(monkeypatch, events, transport, claim=held, dispose=released.append)
    assert events == []
    assert [d._name for d in released] == ['first']


def test_a_connection_that_cannot_connect_closes_its_transport_and_raises_its_own_error():
    import pytest

    class NoDevice:
        closed = False

        @staticmethod
        def bindings(identity):
            return None

        def find(self, pid):
            raise RuntimeError('no FX2 on the bus')

        def close(self):
            NoDevice.closed = True

    with pytest.raises(RuntimeError, match='no FX2 on the bus'):
        fx2driver._FX2Connection(NoDevice())
    assert NoDevice.closed


# ---------------------------------------------------------------------------
# A start that fails leaves nothing open, whatever step it failed at
# ---------------------------------------------------------------------------


def test_a_stream_start_the_fx2_does_not_answer_is_a_start_that_failed(monkeypatch):
    """START is sent while the stream is being set up; a timeout on it is a
    stream that did not start, the one fault ``enable_streaming`` declares
    for a camera still present, as the Pylon and IDS starts answer it."""
    events = []
    conn = _connection_on_libusb(monkeypatch, events)
    handle = _IsoHandle(events)

    def start_unanswered(request_type, request, value, index, data, timeout=None):
        if request == fx2driver.VR_START_STREAMING:
            raise fx2driver.usb1.USBErrorTimeout('LIBUSB_ERROR_TIMEOUT [-7]')
        return len(data)

    handle.controlWrite = start_unanswered
    monkeypatch.setattr(fx2driver.usb1, 'USBContext', lambda: _Context(handle))

    with pytest.raises(CameraStreamStartFailedError, match='LIBUSB_ERROR_TIMEOUT') as raised:
        conn.start_stream(ImageHandlerBase().hand_over)

    assert raised.value.reason == 'camera_stream_start_failed'


def test_a_failed_start_whose_undo_stop_is_refused_raises_the_start(monkeypatch):
    """The start's undo sends STOP; a camera that refuses it there does not
    replace the start's failure, which is what the caller is told."""
    events = []
    conn = _connection_on_libusb(monkeypatch, events)
    handle = _IsoHandle(events)

    def refuse_start_and_stop(request_type, request, value, index, data, timeout=None):
        if request in (fx2driver.VR_START_STREAMING, fx2driver.VR_STOP_STREAMING):
            raise _Usb1Error(f'LIBUSB_ERROR_PIPE [-9] on 0x{request:02X}')
        return len(data)

    handle.controlWrite = refuse_start_and_stop
    monkeypatch.setattr(fx2driver.usb1, 'USBContext', lambda: _Context(handle))

    with pytest.raises(CameraStreamStartFailedError) as raised:
        conn.start_stream(ImageHandlerBase().hand_over)

    assert f'0x{fx2driver.VR_START_STREAMING:02X}' in str(raised.value)


def test_a_device_gone_before_its_stream_handle_opens_is_a_start_that_failed(monkeypatch):
    """The transport's own fault for a device that left the bus between the
    find and the stream's open is a stream that did not start, never a
    class ``enable_streaming`` does not declare."""
    conn = _connection_on_libusb(monkeypatch, [])
    monkeypatch.setattr(fx2driver.usb1, 'USBContext', lambda: _Context(None))

    with pytest.raises(CameraStreamStartFailedError, match='left the bus') as raised:
        conn.start_stream(ImageHandlerBase().hand_over)

    assert raised.value.reason == 'camera_stream_start_failed'


def test_a_libusb_start_whose_claim_fails_closes_the_handle_and_context_it_opened(monkeypatch):
    """A claim that raised left the opened handle unstored and the context
    open, so nothing ever closed either. The interface was never claimed, so
    its release is refused, as libusb refuses it; the handle closes anyway."""
    events = []
    conn = _connection_on_libusb(monkeypatch, events)
    handle = _IsoHandle(events)
    closed = []

    def refuse_claim(interface):
        raise _Usb1Error('LIBUSB_ERROR_BUSY')

    def refuse_release(interface):
        raise _Usb1Error('LIBUSB_ERROR_NOT_FOUND')

    handle.claimInterface = refuse_claim
    handle.releaseInterface = refuse_release
    handle.close = lambda: closed.append('handle')

    class Context(_Context):
        def close(self):
            closed.append('context')

    monkeypatch.setattr(fx2driver.usb1, 'USBContext', lambda: Context(handle))

    with pytest.raises(CameraStreamStartFailedError, match='BUSY'):
        conn.start_stream(ImageHandlerBase().hand_over)

    assert sorted(closed) == ['context', 'handle']


def test_a_libusb_start_whose_context_does_not_open_raises_its_own_failure(monkeypatch):
    """With no context opened, the stop that undoes the start has nothing
    to close; it used to raise AttributeError on the missing context in
    place of the start's own error."""
    conn = _connection_on_libusb(monkeypatch, [])

    def no_context():
        raise _Usb1Error('LIBUSB_ERROR_NO_MEM')

    monkeypatch.setattr(fx2driver.usb1, 'USBContext', no_context)

    with pytest.raises(CameraStreamStartFailedError, match='NO_MEM'):
        conn.start_stream(ImageHandlerBase().hand_over)


def test_a_defect_in_a_libusb_start_leaves_as_itself_and_the_start_is_undone(monkeypatch):
    """Only the USB library's failure is a stream that did not start; the
    driver's own defect leaves as itself, and the start is undone either way."""
    events = []
    conn = _connection_on_libusb(monkeypatch, events)
    handle = _IsoHandle(events)
    closed = []

    def defect(interface):
        raise TypeError('a defect in the stream set-up')

    handle.claimInterface = defect
    handle.close = lambda: closed.append('handle')

    class Context(_Context):
        def close(self):
            closed.append('context')

    monkeypatch.setattr(fx2driver.usb1, 'USBContext', lambda: Context(handle))

    with pytest.raises(TypeError, match='a defect in the stream set-up'):
        conn.start_stream(ImageHandlerBase().hand_over)

    assert sorted(closed) == ['context', 'handle']


def _pump(monkeypatch, failure):
    """A libusb transport streaming on a context whose first event call raises ``failure``.

    The second call ends the stream, so a pump that rides the failure out returns.
    """
    _connection_on_libusb(monkeypatch, [])
    transport = fx2driver._LibusbTransport()
    calls = []

    def handle_events(tv):
        calls.append(tv)
        if len(calls) == 1:
            raise failure
        transport._streaming = False

    transport._ctx = SimpleNamespace(handleEventsTimeout=handle_events)
    transport._streaming = True
    return transport, calls


def test_the_event_pump_rides_out_a_libusb_failure(monkeypatch):
    transport, calls = _pump(monkeypatch, _Usb1Error('LIBUSB_ERROR_IO'))

    transport._usb_event_loop()

    assert len(calls) == 2


def test_a_defect_in_the_event_pump_ends_it_as_itself(monkeypatch):
    transport, calls = _pump(monkeypatch, TypeError('a defect in the event pump'))

    with pytest.raises(TypeError, match='a defect in the event pump'):
        transport._usb_event_loop()
    assert len(calls) == 1


_USB_NAMES = {'usb', 'usb1', 'windows_usb'}


def _driver_classes():
    tree = ast.parse(DRIVER.read_text())
    return {
        node.name: node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name in ('FX2Camera', 'FX2LEDController')
    }


def test_the_guard_sees_both_driver_classes():
    assert set(_driver_classes()) == {'FX2Camera', 'FX2LEDController'}


def test_neither_fx2_driver_names_a_usb_library():
    found = []
    for name, cls in _driver_classes().items():
        for node in ast.walk(cls):
            if isinstance(node, ast.Name) and node.id in _USB_NAMES:
                found.append(f'{name}:{node.lineno} {node.id}')
            elif isinstance(node, ast.ImportFrom | ast.Import):
                found.append(f'{name}:{node.lineno} import')
    assert found == []


def test_neither_fx2_driver_reaches_the_connections_private_state():
    found = []
    for name, cls in _driver_classes().items():
        for node in ast.walk(cls):
            if (
                isinstance(node, ast.Attribute)
                and node.attr.startswith('_')
                and isinstance(node.value, ast.Attribute)
                and node.value.attr == '_fx2'
            ):
                found.append(f'{name}:{node.lineno} _fx2.{node.attr}')
    assert found == []


# ---------------------------------------------------------------------------
# The stream's start and stop are bounded, and a stop not taken is said
# ---------------------------------------------------------------------------


class _TimedIsoHandle(_IsoHandle):
    """An ``_IsoHandle`` that records the timeout each control write was given."""

    def __init__(self, events):
        super().__init__(events)
        self.timeouts = {}

    def controlWrite(self, request_type, request, value, index, data, timeout=0):
        self.timeouts[request] = timeout
        return super().controlWrite(request_type, request, value, index, data, timeout)


def test_the_streams_start_and_stop_wait_no_longer_than_any_control_write(monkeypatch):
    # libusb1's default, 0, waits forever, and the stop runs at the close.
    events = []
    conn = _connection_on_libusb(monkeypatch, events)
    handle = _TimedIsoHandle(events)
    monkeypatch.setattr(fx2driver.usb1, 'USBContext', lambda: _Context(handle), raising=False)

    conn.start_stream(ImageHandlerBase().hand_over)
    conn.stop_stream()

    assert handle.timeouts == {
        fx2driver.VR_START_STREAMING: fx2driver.CONTROL_TIMEOUT_MS,
        fx2driver.VR_STOP_STREAMING: fx2driver.CONTROL_TIMEOUT_MS,
    }


def _stream_whose_stop_is_refused(monkeypatch):
    """A connection streaming on a handle that refuses STOP, as python-libusb1 does."""
    events = []
    conn = _connection_on_libusb(monkeypatch, events)
    handle = _IsoHandle(events)

    def refuse_the_stop(request_type, request, value, index, data, timeout=0):
        if request == fx2driver.VR_STOP_STREAMING:
            raise _Usb1Error('LIBUSB_ERROR_PIPE [-9]')
        return len(data)

    handle.controlWrite = refuse_the_stop
    monkeypatch.setattr(fx2driver.usb1, 'USBContext', lambda: _Context(handle), raising=False)
    conn.start_stream(ImageHandlerBase().hand_over)
    return conn


def test_a_stop_the_camera_on_the_bus_did_not_take_raises(monkeypatch):
    """A STOP the camera did not take leaves it maybe streaming: the stop
    raises, naming the request and the library's words, once the host's
    side is released, so the next stop has nothing left to do."""
    conn = _stream_whose_stop_is_refused(monkeypatch)

    with pytest.raises(CameraStreamStopFailedError, match=r'VR_STOP_STREAMING.*LIBUSB_ERROR_PIPE'):
        conn.stop_stream()

    assert conn.removed is False
    conn.stop_stream()


def test_a_stop_refused_by_a_device_off_the_bus_is_its_removal(monkeypatch):
    """A device that has left the bus cannot take STOP and streams nothing:
    its refusal is reported as the removal, not raised as a stop that failed."""
    conn = _stream_whose_stop_is_refused(monkeypatch)
    removed = []
    conn.on_removed = removed.append
    monkeypatch.setattr(fx2driver.usb.core, 'find', lambda **kw: None)
    monkeypatch.setattr(fx2driver._FX2Connection, 'CONFIRM_GAP_S', 0.0)

    conn.stop_stream()

    assert conn.removed is True
    assert removed == ['off the bus on two probes after a refused STOP']


def test_a_start_that_raised_is_tried_again_by_the_next_start():
    cam = object.__new__(fx2driver.FX2Camera)
    cam._state_lock = threading.Lock()
    cam._grab_wanted = False
    cam._grabbing = False
    cam._grab_thread = None
    cam.stream_stats = fx2driver.StreamStats()
    cam.cam_image_handler = ImageHandlerBase()
    cam._grab_loop = lambda: None
    starts = []

    def start_stream(hand_over):
        starts.append(len(starts))
        if len(starts) == 1:
            raise OSError('the start was not answered')

    cam._fx2 = SimpleNamespace(start_stream=start_stream)

    with pytest.raises(OSError):
        cam.start_grabbing()
    cam.start_grabbing()

    assert starts == [0, 1], 'the second start was skipped as already grabbing'


def test_a_stop_the_camera_did_not_take_leaves_the_grab_not_wanted_and_its_thread_joined():
    """The camera's stop raises the connection's failure once its grab
    thread is joined and its counts taken, and the grab is not wanted: the
    raise is the one report of the failed stop."""
    cam = object.__new__(fx2driver.FX2Camera)
    cam._state_lock = threading.Lock()
    cam._grab_wanted = False
    cam._grabbing = False
    cam._grab_thread = None
    cam.stream_stats = fx2driver.StreamStats()
    cam.cam_image_handler = ImageHandlerBase()
    cam._grab_loop = lambda: None

    def refuse_the_stop():
        raise CameraStreamStopFailedError('The camera stream did not stop: VR_STOP_STREAMING')

    # a stand-in by design: the connection, whose refused STOP the tests
    # above drive through the real one; the subject is the camera above it.
    cam._fx2 = SimpleNamespace(
        start_stream=lambda hand_over: None, stop_stream=refuse_the_stop, stream=fx2_stream()
    )
    cam.start_grabbing()

    with pytest.raises(CameraStreamStopFailedError, match='VR_STOP_STREAMING'):
        cam.stop_grabbing()

    assert cam.grab_wanted is False
    assert cam._grab_thread is None
