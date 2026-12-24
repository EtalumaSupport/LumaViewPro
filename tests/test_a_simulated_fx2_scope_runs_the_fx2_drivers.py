# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""A simulated LS620 or LS560 runs the production FX2 drivers over a simulated FX2.

Before, the simulator stood an EL-0940-shaped Python LED board and a generic
simulated camera in for every FX2 model: 1920x1200 with auto gain, so a
simulated LS560 showed an Auto Gain checkbox the real one does not have, and
no FX2 code path ran without hardware. Now both tiers build ``FX2Camera`` and
``FX2LEDController`` on one simulated device, which takes the firmware upload,
answers the sensor and LED writes as the wire carries them, and streams
frames at the bench's period that are black unless its LED peripheral holds a
channel lit.
"""

from __future__ import annotations

import threading
import time

import numpy as np
import pytest

from _lumascope.drivers import fx2driver
from _lumascope.drivers.fx2driver import FX2Camera, FX2LEDController
from _lumascope.drivers.simulated_fx2 import (
    TRANSFER_S,
    SimulatedFX2Device,
    bytes_per_transfer,
)
from _lumascope.modules.lumascope_api.simulation import SimulatedScope
from _lumascope.modules.scope_parts import Board
from _lumascope.modules.scope_session import ScopeSession
from tests.settings_fixtures import complete_settings

# Each model's simulated FX2 scope (`session`) is built once a run, on one
# worker, not again on each worker that draws one of these tests (`--dist
# loadgroup`, in the pytest addopts).
pytestmark = pytest.mark.xdist_group('test_a_simulated_fx2_scope_runs_the_fx2_drivers')

SCOPES = [
    pytest.param((model, tier), id=f'{model}-{tier}')
    for model in ('LS620', 'LS560')
    for tier in ('fast', 'firmware')
]


# parametrize-justified: each model and tier is its own module-scoped session
@pytest.fixture(scope='module', params=SCOPES)
def session(request):
    model, tier = request.param
    settings = complete_settings()
    settings['microscope'] = model
    settings['simulator_tier'] = tier
    session = ScopeSession.create(settings, simulate=True)
    yield session
    session.shutdown()


def _device(session) -> SimulatedFX2Device:
    return session.scope._led_driver._fx2._transport.device


@pytest.mark.slow
def test_the_scope_runs_the_fx2_drivers_on_the_device_it_uploaded(session):
    scope = session.scope
    assert isinstance(scope._camera_driver, FX2Camera)
    assert isinstance(scope._led_driver, FX2LEDController)
    assert scope._camera_driver._fx2 is scope._led_driver._fx2
    device = _device(session)
    assert device.uploads == 1
    assert device.pid == fx2driver.PID_APP


@pytest.mark.slow
def test_the_camera_is_the_fx2s_mt9p031(session):
    caps = session.scope.capabilities
    camera = session.scope._camera_driver
    assert caps.camera_model == 'MT9P031-LS620'
    assert camera.get_max_frame_size() == {'width': 1900, 'height': 1900}
    assert camera.get_supported_pixel_formats() == ('Mono8',)
    assert camera.max_gain == pytest.approx(42.1442, abs=1e-4)  # 128x, DS Table 15
    assert camera.max_exposure == 1000.0
    assert caps.camera_supports_auto_gain is False


@pytest.mark.slow
def test_a_frame_is_black_with_nothing_lit_and_shows_the_field_with_bf_lit(session):
    scope = session.scope
    # The capture a caller makes after an LED change: frame validity drains
    # the frames already in the pipeline, however many there are.
    scope.illumination.leds_off()
    dark = scope.imaging.capture_still(accept_dark=True, timeout_s=2.0).image
    # The saved 1900 x 1900 frame, refitted to 1700 on the LS560 (its lens).
    side = {'LS620': 1900, 'LS560': 1700}[scope.channel_identity.model]
    assert dark is not None and dark.shape == (side, side)
    assert dark.max() == 0

    # At the driver's own default exposure: bring-up puts BF's stored
    # exposure on the camera, and how bright the field reads is not what
    # this asks.
    scope.camera.set_exposure_ms(FX2Camera.DEFAULT_EXPOSURE_MS)
    scope.illumination.led_on('BF', 100)
    try:
        lit = scope.imaging.capture_still(timeout_s=2.0).image
    finally:
        scope.illumination.leds_off()
    assert lit.mean() > 20


@pytest.mark.slow
def test_a_delivered_frame_carries_the_specimen_row_0_at_the_top(session, monkeypatch):
    # Through the production driver and parser: each specimen row carries its
    # index. The specimen is drawn with row 0 at the bottom of the picture
    # (simulated_specimen's view), so a frame delivered with row 0 at the top
    # counts down. A frame the sensor read the other way counts up.
    scope = session.scope
    device = _device(session)

    def numbered_rows(w, h):
        return np.repeat((np.arange(h) % 251).astype(np.uint8)[:, None], w, axis=1)

    # Frames rendered before the swap are black (nothing is lit, and a valid
    # frame says so), and more than one can still be in the pipeline when the
    # grab loop runs behind: the first frame that is not black is the first
    # rendered after it.
    scope.illumination.leds_off()
    assert scope.imaging.capture_still(accept_dark=True, timeout_s=2.0).image.max() == 0
    monkeypatch.setattr(device, '_pixels', numbered_rows)
    for _ in range(10):
        frame = scope.imaging.capture_image()
        if frame.max() > 0:
            break
    assert frame.max() > 0, 'no frame rendered after the swap arrived in 10 frames'
    steps = np.diff(frame[:, 0].astype(np.int16)) % 251
    assert (steps == 250).all(), steps[:8]


@pytest.mark.slow
def test_a_stored_frame_counts_the_bytes_it_took_on_the_link(session):
    # The link carries the whole layout -- the rows the parser skips included --
    # and the delimiter before it; the stored array is only the window.
    camera = session.scope._camera_driver
    session.scope.imaging.capture_image()
    frames_0, bytes_0 = camera.delivered_counts
    session.scope.imaging.capture_image()
    frames_1, bytes_1 = camera.delivered_counts
    assert frames_1 > frames_0
    wire = (
        len(fx2driver.FRAME_DELIM)
        + fx2driver.frame_layout(camera._width, camera._height).frame_bytes
    )
    assert (bytes_1 - bytes_0) == (frames_1 - frames_0) * wire


@pytest.mark.slow
def test_a_stop_of_the_grab_is_recorded_for_the_slow_stop_judge(session):
    # A Classic's stop counts toward longest_stop_s as every other driver's
    # does, so the session's slow-stop notice can state it; the stop and the
    # start go through the API the hosts use.
    imaging = session.scope.imaging
    imaging.disable_streaming()
    try:
        stop_s = session.scope._camera_driver.longest_stop_s
        assert stop_s is not None and stop_s >= 0.0
    finally:
        imaging.enable_streaming()
    assert imaging.read_streaming()


@pytest.mark.slow
def test_840_ma_reaches_the_peripheral_as_0xfe(session):
    session.scope._led_driver.led_on(3, 840)
    try:
        assert _device(session).leds.commands[-1] == ('D', 0xFE)
    finally:
        session.scope._led_driver.leds_off()


@pytest.mark.slow
def test_blue_reaches_the_peripheral_as_c(session):
    session.scope._led_driver.led_on(0, 100)
    try:
        assert _device(session).leds.commands[-1][0] == 'C'
    finally:
        session.scope._led_driver.leds_off()


def test_a_classic_another_program_holds_is_refused_and_never_written_to():
    # What an LS620 answered on macOS with its FX2 held: the open is refused
    # with ACCESS. A sensor set-up past it would reset the holder's camera.
    settings = complete_settings()
    settings['microscope'] = 'LS620'
    session = ScopeSession.create(
        settings,
        simulate=True,
        simulated_scope=SimulatedScope(classic_held_by_another_program=True),
    )
    try:
        parts = {p.board: p for p in session.bring_up_record.parts}
        assert parts[Board.CAMERA].reason == 'camera_not_initialized'
        assert parts[Board.LED].reason == 'fx2_failed'
        device = session.scope.simulation._camera.device
        assert device.uploads == 0
        assert device.sensor.registers == SimulatedFX2Device().sensor.registers
        assert device.leds.commands == []
    finally:
        session.shutdown()


# ---------------------------------------------------------------------------
# The device model, without a scope
# ---------------------------------------------------------------------------


def _running_device() -> SimulatedFX2Device:
    from _lumascope.drivers.simulated_fx2 import SimulatedFX2

    sim = SimulatedFX2()
    sim.connect()
    return sim.device


def test_a_0xff_brightness_is_a_new_preamble_and_the_command_is_lost():
    device = _running_device()
    for byte in (0xFF, ord('D'), 0x40, 0xFF, ord('D'), 0xFF):
        device.vendor_out(fx2driver.VR_I2C_WRITE, 0, fx2driver.I2C_LED, bytes([byte]))
    assert device.leds.commands == [('D', 0x40)]
    assert device.leds.lost_commands == 1
    assert device.leds.brightness[ord('D')] == 0x40


def test_a_long_exposure_stretches_the_frame():
    # Past H + 25 rows of shutter the sensor adds blanking rows: the frame is
    # SW + 1 rows (VBMIN = SW - H + 1).
    device = _running_device()
    device.sensor.write(bytes([fx2driver.REG_COL_SIZE, 0x03, 0xEB]))  # 1003, the driver's w + 3
    device.sensor.write(bytes([fx2driver.REG_ROW_SIZE, 0x03, 0xE9]))
    device.sensor.write(bytes([fx2driver.REG_EXPOSURE, 0x07, 0xD0]))  # 2000 rows
    assert device.sensor.frame_period_s() == pytest.approx(2001 * fx2driver.row_time_s(1003))


def test_the_stream_arrives_a_transfer_of_the_wires_bytes_at_a_time_frames_back_to_back():
    # A whole frame delivered at once left the grab loop spinning on a
    # frame's worth of bytes with no delimiter after it, a core at 100%; a
    # transfer always full bunched a small window's frames seconds apart.
    device = _running_device()
    device.sensor.write(bytes([fx2driver.REG_COL_SIZE, 0, 103]))  # the driver writes w + 3
    device.sensor.write(bytes([fx2driver.REG_ROW_SIZE, 0, 81]))
    frame_bytes = len(fx2driver.FRAME_DELIM) + fx2driver.frame_layout(100, 80).frame_bytes
    packets: list[tuple[float, bytes]] = []
    two_frames = threading.Event()

    def sink(data: bytes) -> None:
        packets.append((time.monotonic(), data))
        if sum(len(p) for _t, p in packets) > 2 * frame_bytes:
            two_frames.set()

    device.attach(sink)
    device.vendor_out(fx2driver.VR_START_STREAMING, 0, 0, b'')
    try:
        assert two_frames.wait(5.0)
    finally:
        device.stop()
    per_transfer = bytes_per_transfer(100, 80, device.sensor.frame_period_s())
    assert per_transfer < frame_bytes
    # The packets the wire carries: the delimiter alone, whole transactions,
    # and the frame's short last packet.
    short = (frame_bytes - len(fx2driver.FRAME_DELIM)) % (2 * fx2driver.ISO_TRANSACTION_SIZE)
    assert {len(p) for _t, p in packets} <= {4, 2 * fx2driver.ISO_TRANSACTION_SIZE, short}
    # A frame's packets come over several transfers, not at once.
    first = [t for t, _p in packets[: len(packets) // 2]]
    assert first[-1] - first[0] >= TRANSFER_S
    stream = b''.join(p for _t, p in packets)
    assert stream.find(fx2driver.FRAME_DELIM, 1) == frame_bytes


def test_a_window_change_lets_the_frame_in_flight_finish_in_its_own_period():
    # The sensor finishes the frame it is reading at that frame's rate. Paced
    # at the new, smaller window's rate, a 1900-wide frame took about 17 s.
    device = _running_device()
    device.sensor.write(bytes([fx2driver.REG_COL_SIZE, 0x07, 0x6F]))  # 1903, the driver's w + 3
    device.sensor.write(bytes([fx2driver.REG_ROW_SIZE, 0x07, 0x6D]))  # 1901
    old_period_s = device.sensor.frame_period_s()
    delimiters: list[float] = []
    second = threading.Event()

    def sink(data: bytes) -> None:
        if data == fx2driver.FRAME_DELIM:
            delimiters.append(time.monotonic())
            if len(delimiters) == 2:
                second.set()

    device.attach(sink)
    device.vendor_out(fx2driver.VR_START_STREAMING, 0, 0, b'')
    try:
        deadline = time.monotonic() + 5.0
        while not delimiters and time.monotonic() < deadline:
            time.sleep(0.001)
        assert delimiters
        device.sensor.write(bytes([fx2driver.REG_COL_SIZE, 0, 103]))
        device.sensor.write(bytes([fx2driver.REG_ROW_SIZE, 0, 81]))
        assert second.wait(10 * old_period_s)
    finally:
        device.stop()
    assert delimiters[1] - delimiters[0] < 1.5 * old_period_s


def _write(device, register, value):
    device.vendor_out(
        fx2driver.VR_I2C_WRITE, 0, fx2driver.I2C_SENSOR, bytes([register, value >> 8, value & 0xFF])
    )


def _light_bf(device, brightness):
    for byte in (0xFF, ord('D'), brightness):
        device.vendor_out(fx2driver.VR_I2C_WRITE, 0, fx2driver.I2C_LED, bytes([byte]))


def _frame_means(device, count, *, at_start=None, at_end=None) -> list[float]:
    """The mean level of a stream's first ``count`` frames.

    ``at_start`` runs as frame 1 starts to arrive and ``at_end`` as its last
    bytes do, both on the stream's own thread, so where in the frame a change
    falls does not depend on how busy the host is.
    """
    frame_bytes = fx2driver.frame_layout(*device.sensor.window()).frame_bytes
    frames: list[bytearray] = []
    done = threading.Event()

    def sink(data: bytes) -> None:
        if data == fx2driver.FRAME_DELIM:
            frames.append(bytearray())
            if len(frames) == 2 and at_start is not None:
                at_start()
            return
        frames[-1].extend(data)
        if len(frames[-1]) == frame_bytes:
            if len(frames) == 2 and at_end is not None:
                at_end()
            if len(frames) == count:
                done.set()

    device.attach(sink)
    device.vendor_out(fx2driver.VR_START_STREAMING, 0, 0, b'')
    try:
        assert done.wait(20.0)
    finally:
        device.stop()
    return [float(np.frombuffer(bytes(f), dtype=np.uint8).mean()) for f in frames[:count]]


def _device_at(shutter_rows) -> SimulatedFX2Device:
    device = _running_device()
    _write(device, fx2driver.REG_COL_SIZE, 1003)  # the driver writes w + 3
    _write(device, fx2driver.REG_ROW_SIZE, 1001)
    _write(device, fx2driver.REG_EXPOSURE, shutter_rows)
    return device


@pytest.mark.slow
def test_an_exposure_shows_two_frames_after_the_one_it_is_written_in_and_a_gain_one():
    # The data sheet's shutter width (DS_F p29), and the LS720's record: a
    # median of two frames for the exposure, one for the gain. Frame 0 began
    # its exposure before the LED was lit; frame 1 is the first lit one.
    device = _device_at(100)
    _light_bf(device, 0x40)
    exposed = _frame_means(device, 5, at_start=lambda: _write(device, fx2driver.REG_EXPOSURE, 200))
    assert exposed[1] == exposed[2] > 0
    assert exposed[3] == exposed[4] == pytest.approx(2 * exposed[1], rel=0.1)

    device = _device_at(100)
    _light_bf(device, 0x40)
    assert device.sensor.gain() == 1.0
    gained = _frame_means(
        device, 4, at_start=lambda: _write(device, fx2driver.REG_GLOBAL_GAIN, 0x10)
    )
    assert gained[1] > 0
    assert gained[2] == gained[3] == pytest.approx(2 * gained[1], rel=0.1)


@pytest.mark.slow
def test_a_frame_shows_the_light_that_was_lit_when_its_exposure_began():
    # A row collects light before it is read out, so an LED changed once the
    # next frame's exposure has begun is that frame's stale light: the LS720's
    # record counts one frame or two by where in the frame the LED changed.
    device = _device_at(200)  # a fifth of the frame: begun late in the one before
    before = _frame_means(device, 4, at_start=lambda: _light_bf(device, 0x40))
    assert before[0] == before[1] == 0
    assert before[2] > 0 and before[3] > 0

    device = _device_at(1000)  # nearly the whole frame: long begun as the one before ends
    after = _frame_means(device, 4, at_end=lambda: _light_bf(device, 0x40))
    assert after[0] == after[1] == after[2] == 0
    assert after[3] > 0


@pytest.mark.parametrize('window', [(1900, 1900), (1000, 1000)], ids=['1900x1900', '1000x1000'])
def test_a_frames_bytes_take_its_period_on_the_wire(window):
    w, h = window
    period_s = fx2driver.frame_time_s(w + 3, h + 1, 1)
    frame_bytes = len(fx2driver.FRAME_DELIM) + fx2driver.frame_layout(w, h).frame_bytes
    transfers = frame_bytes / bytes_per_transfer(w, h, period_s)
    assert transfers * TRANSFER_S == pytest.approx(period_s)


def test_a_frame_is_as_long_as_the_parser_accepts():
    device = _running_device()
    device.sensor.write(bytes([fx2driver.REG_COL_SIZE, 0, 103]))  # the driver writes w + 3
    device.sensor.write(bytes([fx2driver.REG_ROW_SIZE, 0, 81]))
    frame = device.frame()
    assert len(frame) == fx2driver.frame_layout(100, 80).frame_bytes
    packets = device.packets()
    assert packets[0] == fx2driver.FRAME_DELIM
    assert sum(map(len, packets[1:])) == len(frame)


def test_a_request_the_device_does_not_model_raises():
    device = _running_device()
    with pytest.raises(ValueError, match='no request'):
        device.vendor_out(fx2driver.VR_INIT_GPIF, 0, 0, b'')
    with pytest.raises(ValueError, match='no I2C device'):
        device.vendor_out(fx2driver.VR_I2C_WRITE, 0, 0x50, b'\x00')


def test_an_led_write_of_more_than_one_byte_raises_and_lights_nothing():
    # The driver sends the LED command a byte at a time; nothing records what
    # the LED controller makes of a longer write.
    device = _running_device()
    with pytest.raises(ValueError, match='no record'):
        device.vendor_out(
            fx2driver.VR_I2C_WRITE, 0, fx2driver.I2C_LED, bytes([0xFF, ord('D'), 0x40])
        )
    assert not any(device.leds.brightness.values())


def test_an_image_that_is_not_the_shipped_firmware_is_refused():
    device = SimulatedFX2Device()
    device.vendor_out(fx2driver.VR_ANCHOR_DLD, 0xE600, 0, b'\x01')
    device.vendor_out(fx2driver.VR_ANCHOR_DLD, 0, 0, b'\x02\x00\x00')
    with pytest.raises(RuntimeError, match='not the shipped firmware'):
        device.vendor_out(fx2driver.VR_ANCHOR_DLD, 0xE600, 0, b'\x00')
    assert device.pid == fx2driver.PID_BOOT


@pytest.mark.slow
def test_the_fx2_led_controller_reports_no_firmware_version(session):
    # It has no firmware of its own; the scope's model names it an FX2 scope.
    info = session.scope.diagnostics.led_info
    assert info.firmware_version is None
    assert info.firmware_date is None


@pytest.mark.slow
def test_the_support_report_says_the_led_diagnostics_are_not_supported(session):
    from _lumascope.modules.tech_support_report import FirmwareDiagnostics

    assert session.scope.diagnostics.led_info.command_set is None
    answer = FirmwareDiagnostics(scope=session.scope).get_led_info()
    assert answer.startswith('Not supported on this LED board'), answer
