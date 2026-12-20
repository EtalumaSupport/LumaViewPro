# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""Unit tests for ``src/_lumascope/drivers/fx2driver.py`` -- Lumascope Classic FX2 port.

No hardware required. All USB access is mocked via ``_FX2Connection.get``
being monkeypatched to return a ``MagicMock``. Tests cover:

- Registry wiring (camera + LED registry entries)
- Shared-connection invariant (FX2Camera and FX2LEDController share one handle)
- LED ASCII byte mapping (project-memory directive: integer->ASCII stays in driver)
- ``available_channels`` values
- Pure math: gain dB<->register round-trip, digital clamp audit fix, exposure math
- Frame delimiter parser (synthetic bytes)
- Camera ABC conformance (all abstract methods satisfied)
- LEDBoardProtocol duck-type conformance
- **Thin-translator regression**: FX2LEDController must return sentinels
  from state queries even after ``led_on``, proving no client-side state
- ``CameraProfile`` lookup for MT9P031 / LS620 / LS560 / LS460 / LS720
- ``scopes.json`` shape for the two Classic models added in Stage 3

The test file mocks heavy dependencies (kivy, lvp_logger, pyusb, libusb1)
at module load time so the driver can import cleanly on a dev machine
without pyusb installed.
"""

from __future__ import annotations

import json
import logging
import sys
import threading
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

# Heavy deps (kivy, usb, usb1, ...) are mocked by
# tests/conftest.py at module-import time. The _FX2Connection.get()
# monkeypatch in fixtures below ensures tests never touch real USB.

import pytest

from _lumascope.drivers import fx2driver
from _lumascope.drivers.exceptions import (
    BoardPortFailedError,
    CameraSetupFailedError,
    CameraStreamStopFailedError,
    CameraWriteFailedError,
    _PartAbsentError,
)
from _lumascope.drivers.registry import (
    DeclinedDriver,
    DriverRegistry,
    _NoLiveDriverError,
    camera_registry,
    led_registry,
)
from _lumascope.drivers.protocols import LEDBoardProtocol
from _lumascope.drivers.camera_profiles import lookup_profile
from tests.log_capture import records_of
from tests.stock_channels import LED0, LED1, LED2


REPO_ROOT = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def fake_fx2_conn(monkeypatch):
    """Patch _FX2Connection.get() to return a MagicMock.

    Setup: reset the real singleton (in case a prior test left state),
    install the fake getter, yield the MagicMock.

    Teardown: restore the real class state.

    Also neutralizes the streaming-start paths. ``FX2Camera.__init__``
    calls ``connect()`` -> ``start_grabbing()`` -> the connection's
    ``start_stream``, which, under a MagicMock'd libusb1/winusb, records ~16 xfer
    callbacks holding a bound-method ref back to the camera. The
    MagicMock's call-args store makes that a cycle the GC can't break
    (~210 MB leaked per FX2Camera() instance). Tests in this file
    never exercise the streaming loop, so a no-op patch is safe here.
    Any future test that DOES want to exercise streaming should use a
    dedicated fixture that wires up a real-enough stream source.
    """
    fx2driver._FX2Connection.release()

    fake = MagicMock(name='_FX2Connection_fake')
    # Each LED byte is one I2C write, answered with the count written.
    fake.i2c_write.return_value = 1
    monkeypatch.setattr(
        fx2driver._FX2Connection,
        'get',
        classmethod(lambda cls: fake),
    )
    monkeypatch.setattr(fx2driver.FX2Camera, 'start_grabbing', lambda self: None)
    monkeypatch.setattr(fx2driver.FX2Camera, 'stop_grabbing', lambda self: None)

    yield fake

    fx2driver._FX2Connection.release()


# ---------------------------------------------------------------------------
# Registry wiring
# ---------------------------------------------------------------------------


class TestRegistryWiring:
    """FX2 is registered in both camera and LED registries, on every host.

    Its library is loaded at the first reach for a Classic, not at import,
    so whether it can run is the try's to find (``TestAGateThatRefusesDeclinesAtTheTry``).
    """

    def test_fx2_in_camera_registry(self):
        assert 'fx2' in camera_registry.registered_names()

    def test_fx2_in_led_registry(self):
        assert 'fx2' in led_registry.registered_names()

    def test_camera_entry_is_fx2_camera_class(self):
        cls = camera_registry.get('fx2')
        assert cls is fx2driver.FX2Camera

    def test_led_entry_is_fx2_led_controller_class(self):
        cls = led_registry.get('fx2')
        assert cls is fx2driver.FX2LEDController


def _decline_at_the_try(monkeypatch, gate):
    """What a registry holding one FX2-backed driver records when 'auto' tries it under ``gate``.

    Returns:
        The registry's fallback, or None when the driver came up.
    """
    monkeypatch.setattr(fx2driver, '_FX2_GATE', gate)
    registry = DriverRegistry('camera')

    # a stand-in by design: the subject is the registry's record of the
    # gate's answer; the FX2's own connect asks the same ``_library``.
    @registry.register('fx2', priority=80)
    class AsksTheLibrary:
        def __init__(self):
            fx2driver._library()
            self.found = True

    try:
        registry.create('auto')
    except _NoLiveDriverError as no_live:
        return no_live.fallback
    return None


class TestAGateThatRefusesDeclinesAtTheTry:
    """A bundled libusb that cannot be used declines the FX2 drivers when they
    are tried: recorded as a decline with its reason and words, never ranked
    as a driver that failed, so a camera not found says which driver did not
    load, as it did when the decline was found at import."""

    def test_an_unavailable_fx2_is_declined_with_its_reason(self, monkeypatch):
        fallback = _decline_at_the_try(
            monkeypatch,
            fx2driver._Fx2Gate(
                library_path=None,
                library_refusal='libusb-package is not installed',
                refusal_words=fx2driver._LIBRARY_NOT_LOADED,
                library_version=None,
            ),
        )
        assert fallback.declined == (
            DeclinedDriver(
                'fx2',
                'bundled libusb not in use: libusb-package is not installed',
                fx2driver._LIBRARY_NOT_LOADED,
            ),
        )
        assert (fallback.tried, fallback.detail, fallback.cause) == ((), '', 'no_driver')


# ---------------------------------------------------------------------------
# LED channel -> I2C ASCII byte mapping (project-memory directive)
# ---------------------------------------------------------------------------


class TestLEDChannelMapping:
    """The integer -> ASCII byte translation must stay inside the driver.

    Memory rule: "The integer-to-ASCII mapping must stay inside the driver,
    not leak into the API." These tests verify the values.
    """

    def test_ch0_blue_maps_to_ascii_C(self):
        assert fx2driver._CH_TO_I2C[0] == 0x43  # 'C'

    def test_ch1_green_maps_to_ascii_B(self):
        assert fx2driver._CH_TO_I2C[1] == 0x42  # 'B'

    def test_ch2_red_maps_to_ascii_A(self):
        assert fx2driver._CH_TO_I2C[2] == 0x41  # 'A'

    def test_ch3_bf_maps_to_ascii_D(self):
        assert fx2driver._CH_TO_I2C[3] == 0x44  # 'D'

    def test_no_fifth_channel(self):
        """The FX2 peripheral controller only supports 4 channels.
        The driver must not expose more like the EL-0940 LEDBoard does.
        """
        assert len(fx2driver._CH_TO_I2C) == 4


# ---------------------------------------------------------------------------
# Pure math: gain dB <-> register
# ---------------------------------------------------------------------------


class TestGainMath:
    """Gain conversion is pure math -- testable without hardware."""

    @pytest.mark.parametrize('db', [0.0, 3.0, 6.0, 9.0, 12.0, 18.0, 24.0, 30.0, 36.0, 42.0])
    def test_round_trip_within_half_dB(self, db):
        reg = fx2driver._gain_db_to_register(db)
        _, back = fx2driver._register_to_gain_db(reg)
        assert abs(back - db) < 0.5, f'dB round-trip failed: {db} -> 0x{reg:04X} -> {back}'

    def test_zero_db_is_unity_gain(self):
        reg = fx2driver._gain_db_to_register(0.0)
        mult, db = fx2driver._register_to_gain_db(reg)
        assert abs(mult - 1.0) < 0.001
        assert abs(db) < 0.001

    def test_digital_clamp_respects_120_max(self):
        """Audit fix: digital_val must clamp at 120, not 127.

        Per RR_A, Digital_Gain legal values are [0, 120]. The LVC
        reference clamped to 127 which is outside the documented
        range. Verify we stay at or below 120 even for extreme
        requests.
        """
        # Request something way above max (1000x = 60 dB)
        reg = fx2driver._gain_db_to_register(60.0)
        digital_val = (reg >> 8) & 0x7F
        assert digital_val <= 120, (
            f'digital_val {digital_val} exceeds audit-corrected legal max 120'
        )

    def test_negative_db_clamped_to_unity(self):
        reg = fx2driver._gain_db_to_register(-10.0)
        _, back = fx2driver._register_to_gain_db(reg)
        assert back >= 0.0

    def test_analog_only_below_4x(self):
        """<= 4x gain should use analog-only (multiplier=0, digital=0)."""
        reg = fx2driver._gain_db_to_register(6.0)  # 2x
        analog_mult = (reg >> 6) & 1
        digital_val = (reg >> 8) & 0x7F
        assert analog_mult == 0
        assert digital_val == 0


# ---------------------------------------------------------------------------
# Pure math: exposure rows
# ---------------------------------------------------------------------------


class TestExposureMath:
    """Exposure formula: SW = (tEXP + SO x 2 x tPIXCLK) / tROW, at the window's row."""

    def test_50ms_round_trip_within_one_row(self):
        column_size = fx2driver.IMG_WIDTH + 1
        rows = fx2driver.shutter_width_for(0.050, column_size)
        back = fx2driver.exposure_s(rows, column_size)
        assert abs(back - 0.050) < fx2driver.row_time_s(column_size), (
            f'50ms -> {rows} rows -> {back * 1000}ms (should be within 1 row of target)'
        )

    def test_max_rows_is_max_exposure(self):
        assert fx2driver.MAX_EXPOSURE_ROWS == 65535

    def test_the_shutter_width_lower_ceiling_is_the_data_sheets_at_the_full_window(self):
        max_ms = fx2driver.exposure_s(fx2driver.MAX_EXPOSURE_ROWS, fx2driver.IMG_WIDTH + 1) * 1000
        assert max_ms == pytest.approx(7934.6, abs=0.1)


# ---------------------------------------------------------------------------
# Frame delimiter parser
# ---------------------------------------------------------------------------


class TestFrameDelimiterParser:
    """The \\x01\\xfe\\x00\\xff delimiter pattern injected by GpifWaveform_Isr."""

    def test_delimiter_is_4_bytes(self):
        assert fx2driver.FRAME_DELIM == b'\x01\xfe\x00\xff'
        assert len(fx2driver.FRAME_DELIM) == 4

    def test_find_delimiter_at_known_offset(self):
        buf = bytearray(b'\xaa' * 100) + fx2driver.FRAME_DELIM + bytearray(b'\xbb' * 100)
        idx = buf.find(fx2driver.FRAME_DELIM)
        assert idx == 100

    def test_find_returns_negative_when_absent(self):
        buf = bytearray(b'\xaa' * 1000)
        assert buf.find(fx2driver.FRAME_DELIM) == -1

    def test_multiple_delimiters_finds_first(self):
        buf = (
            bytearray(b'\xaa' * 50)
            + fx2driver.FRAME_DELIM
            + bytearray(b'\xbb' * 50)
            + fx2driver.FRAME_DELIM
            + bytearray(b'\xcc' * 50)
        )
        assert buf.find(fx2driver.FRAME_DELIM) == 50


# ---------------------------------------------------------------------------
# Intel HEX parser
# ---------------------------------------------------------------------------


class TestIntelHexParser:
    """``parse_intel_hex`` is pure -- testable without USB or real firmware."""

    def test_parses_real_firmware(self):
        hex_path = REPO_ROOT / 'firmware' / 'LumascopeClassic.hex'
        data, end_addr = fx2driver.parse_intel_hex(str(hex_path))
        assert len(data) == 0x4000  # 16 KB 8051 program space
        assert end_addr > 0  # something was parsed
        assert end_addr <= 0x4000  # within program space
        assert data[end_addr:] == b'\xff' * (0x4000 - end_addr)  # tail unused = 0xFF

    def test_parses_fallback_firmware(self):
        hex_path = REPO_ROOT / 'firmware' / 'Lumascope600.hex'
        _, end_addr = fx2driver.parse_intel_hex(str(hex_path))
        assert end_addr > 0


# ---------------------------------------------------------------------------
# Camera ABC conformance
# ---------------------------------------------------------------------------


class TestFX2CameraABCConformance:
    """FX2Camera must satisfy every Camera abstract method."""

    def test_no_abstract_methods_remaining(self):
        assert fx2driver.FX2Camera.__abstractmethods__ == frozenset()

    def test_inherits_from_camera(self):
        from _lumascope.drivers.camera import Camera

        assert issubclass(fx2driver.FX2Camera, Camera)


# ---------------------------------------------------------------------------
# LEDBoardProtocol conformance
# ---------------------------------------------------------------------------


class TestFX2LEDProtocolConformance:
    """FX2LEDController must satisfy LEDBoardProtocol via duck typing."""

    def test_isinstance_check(self, fake_fx2_conn):
        led = fx2driver.FX2LEDController()
        assert isinstance(led, LEDBoardProtocol)


# ---------------------------------------------------------------------------
# FX2LEDController -- "thin command translator" regression guard
# ---------------------------------------------------------------------------


class TestFX2LEDThinTranslator:
    """The FX2 LED driver MUST NOT track LED state client-side.

    The LVC reference carried a ``led_ma`` dict that leaked the pre-4.1
    GUI's state-ownership model into the driver. In 4.1, the API owns
    state via ``Lumascope._led_owners``. These tests prove the new
    driver has no state bookkeeping:

    1. ``led_on`` writes the command and the driver answers no state query.
    2. The driver has no ``led_ma`` attribute (symbol-level regression guard).
    """

    def test_led_on_does_not_update_state_query(self, fake_fx2_conn):
        """The critical regression guard.

        Calling ``led_on(0, 100)`` must send I2C commands, and the driver
        must offer no state query to read back what it just did. If someone
        re-adds ``get_led_ma`` / ``is_led_on`` / ``get_led_state(s)``, a
        second store of LED state is back beside the API's.
        """
        led = fx2driver.FX2LEDController()
        led.led_on(0, 100)

        # The I2C command SHOULD have been sent (via fake conn.i2c_write)
        assert fake_fx2_conn.i2c_write.called, (
            'led_on should issue I2C writes through the FX2 connection'
        )

        for name in ('get_led_ma', 'is_led_on', 'get_led_state', 'led_states'):
            assert not hasattr(led, name), (
                f'the driver answers {name}; LED state belongs to the API'
            )

    def test_no_led_ma_attribute(self, fake_fx2_conn):
        """Symbol-level regression guard: the ``led_ma`` dict that the
        LVC reference driver carried must be absent in the new driver."""
        led = fx2driver.FX2LEDController()
        assert not hasattr(led, 'led_ma'), (
            'FX2LEDController.led_ma exists -- thin-translator rule violated'
        )


# ---------------------------------------------------------------------------
# available_channels (B3 integration)
# ---------------------------------------------------------------------------


class TestFX2LEDChannelDiscovery:
    """Post-B3 channel discovery -- `available_channels()` drives API validation
    and `ScopeCapabilities.led_addresses`.
    """

    def test_returns_four_integer_channels(self, fake_fx2_conn):
        led = fx2driver.FX2LEDController()
        assert led.available_channels() == (0, 1, 2, 3)


# ---------------------------------------------------------------------------
# Shared-connection invariant
# ---------------------------------------------------------------------------


class TestSharedConnectionInvariant:
    """FX2Camera and FX2LEDController must end up pointing at the SAME
    `_FX2Connection` singleton -- this is the whole point of the module-
    level singleton pattern, and is proven at the architecture level by
    TestRegistryAccommodatesCompositeHardware in test_driver_registry.py.
    Here we verify the real drivers satisfy it.
    """

    def test_camera_and_led_share_fx2_ref(self, fake_fx2_conn):
        led = fx2driver.FX2LEDController()
        cam = fx2driver.FX2Camera()
        assert led._fx2 is cam._fx2, 'camera and LED drivers must share the same _FX2Connection'

    def test_both_hold_same_fake(self, fake_fx2_conn):
        led = fx2driver.FX2LEDController()
        cam = fx2driver.FX2Camera()
        assert led._fx2 is fake_fx2_conn
        assert cam._fx2 is fake_fx2_conn


# ---------------------------------------------------------------------------
# FX2Camera profile loading + dynamic capabilities
# ---------------------------------------------------------------------------


class TestFX2FrameCallbackAdoption:
    """FX2 adopts the durable frame-callback contract: a callback registered
    before a reconnect survives the handler rebuild in connect()."""

    def test_reconnect_preserves_frame_callback(self, fake_fx2_conn):
        cam = fx2driver.FX2Camera()

        def _cb(frame):
            pass

        cam.register_frame_callback(_cb)
        assert _cb in cam.cam_image_handler._frame_callbacks

        # connect() rebuilds the handler (the reconnect path); the durable
        # registry must be re-applied onto the fresh handler.
        cam.connect()
        assert _cb in cam._registered_frame_callbacks
        assert _cb in cam.cam_image_handler._frame_callbacks


class TestFX2CameraProfile:
    """FX2Camera should load the MT9P031-LS620 profile and populate
    dynamic gain / exposure fields in ``_query_dynamic_capabilities``.
    """

    def test_profile_loads_on_connect(self, fake_fx2_conn):
        cam = fx2driver.FX2Camera()
        assert cam.model_name == 'MT9P031-LS620'
        assert cam.profile.driver == 'fx2'
        assert cam.profile.sensor == 'Aptina MT9P031'

    def test_the_camera_answers_its_ranges(self, fake_fx2_conn):
        cam = fx2driver.FX2Camera()
        assert cam.min_gain == 0.0
        assert cam.max_gain == pytest.approx(42.1442, abs=1e-4)  # 128x
        assert cam.min_exposure is not None
        assert cam.max_exposure is not None

    def test_the_maximum_exposure_is_the_drivers_1000ms_cap(self, fake_fx2_conn):
        """The camera answers the driver's 1000 ms cap, not the static
        MT9P031 register maximum (~7,366 ms): the UI
        exposure slider's maximum is the camera's, and the register maximum
        let users dial past the safe-frame ceiling."""
        cam = fx2driver.FX2Camera()
        assert cam.max_exposure == 1000.0

    def test_pixel_format_is_mono8_only(self, fake_fx2_conn):
        cam = fx2driver.FX2Camera()
        assert cam.get_pixel_format() == 'Mono8'
        assert cam.get_supported_pixel_formats() == ('Mono8',)

    def test_default_frame_size_is_1900x1900(self, fake_fx2_conn):
        cam = fx2driver.FX2Camera()
        assert cam.get_frame_size() == {'width': 1900, 'height': 1900}

    def test_set_frame_size_returns_delivered_geometry(self, fake_fx2_conn):
        cam = fx2driver.FX2Camera()
        # 999 is off the grid of 4: the sensor acquires 1000 and the frame is
        # cropped back.
        delivered = cam.set_frame_size(1000, 999)
        assert delivered == {'width': 1000, 'height': 999}
        assert cam.get_frame_size() == {'width': 1000, 'height': 999}

    def test_set_frame_size_register_failure_raises_keeps_geometry(self, fake_fx2_conn):
        cam = fx2driver.FX2Camera()
        cam.set_frame_size(1000, 996)
        fake_fx2_conn.sensor_reg_write.side_effect = CameraWriteFailedError('usb gone')
        # A window write the camera did not take raises, as the base contract
        # says, and leaves get_frame_size() at the geometry the sensor is
        # still running with.
        try:
            with pytest.raises(CameraWriteFailedError, match='500x500 window'):
                cam.set_frame_size(500, 500)
        finally:
            fake_fx2_conn.sensor_reg_write.side_effect = None
        assert cam.get_frame_size() == {'width': 1000, 'height': 996}

    def test_a_defect_in_the_window_write_leaves_as_itself(self, fake_fx2_conn):
        # Only the camera's write fault is a window the camera did not take;
        # anything else raised under the writes is the driver's own.
        cam = fx2driver.FX2Camera()
        fake_fx2_conn.sensor_reg_write.side_effect = TypeError('a defect in the window write')
        try:
            with pytest.raises(TypeError, match='a defect in the window write'):
                cam.set_frame_size(500, 500)
        finally:
            fake_fx2_conn.sensor_reg_write.side_effect = None

    def test_a_first_window_the_camera_does_not_take_fails_its_set_up_as_a_write_fault(
        self, fake_fx2_conn
    ):
        def refuse_the_window(reg, value):
            if reg == fx2driver.REG_ROW_START:
                raise CameraWriteFailedError('the window write was not taken')

        fake_fx2_conn.sensor_reg_write.side_effect = refuse_the_window

        with pytest.raises(CameraSetupFailedError, match='initial window') as raised:
            fx2driver.FX2Camera()

        assert raised.value.reason == 'camera_setup_failed'
        assert isinstance(raised.value.__cause__, CameraWriteFailedError)

    def test_max_frame_size_is_1900x1900(self, fake_fx2_conn):
        cam = fx2driver.FX2Camera()
        assert cam.get_max_frame_size() == {'width': 1900, 'height': 1900}

    def test_binning_returns_one(self, fake_fx2_conn):
        cam = fx2driver.FX2Camera()
        assert cam.get_binning_size() == 1

    @pytest.mark.parametrize(
        'call',
        [
            lambda cam: cam.auto_exposure_t(True),
            lambda cam: cam.auto_gain(True),
            lambda cam: cam.auto_gain_once(True),
        ],
    )
    def test_auto_features_raise_rather_than_answer(self, fake_fx2_conn, call):
        """MT9P031 has no hardware AE/AG, and its profile says so; the API
        reads the profile and never asks. An answer here would claim a write
        that never happened, so a caller that skipped that read fails loudly.
        """
        cam = fx2driver.FX2Camera()
        with pytest.raises(NotImplementedError, match='no hardware auto-'):
            call(cam)

    def test_a_camera_without_a_temperature_sensor_reports_no_temperatures(self, fake_fx2_conn):
        cam = fx2driver.FX2Camera()
        assert cam.get_all_temperatures() == {}

    def test_a_test_pattern_is_refused_and_nothing_written(self, fake_fx2_conn):
        """The MT9P031's pattern register is not wired; a call that answered
        would claim a pattern set or cleared that never was."""
        cam = fx2driver.FX2Camera()
        for enabled in (True, False):
            with pytest.raises(CameraWriteFailedError, match='test pattern is not offered'):
                cam.set_test_pattern(enabled, 'Black')


# ---------------------------------------------------------------------------
# camera_profiles.py registration
# ---------------------------------------------------------------------------


class TestCameraProfileRegistration:
    """The MT9P031 profile must be discoverable by the sensor name, the
    one key camera_profiles.py registers for it: FX2Camera sets the same
    model_name on every Classic model.
    """

    @pytest.mark.parametrize(
        'lookup_key',
        [
            'MT9P031',
            'MT9P031-LS620',  # what FX2Camera sets model_name to
        ],
    )
    def test_profile_found_by_substring(self, lookup_key):
        profile = lookup_profile(lookup_key)
        assert profile.driver == 'fx2', f'{lookup_key!r} should resolve to the FX2 profile'
        assert profile.sensor == 'Aptina MT9P031'
        assert profile.sensor_pitch_um == 2.2
        assert profile.pixel_formats == ['Mono8']
        assert profile.has_auto_gain is False
        assert profile.has_auto_exposure is False


# ---------------------------------------------------------------------------
# data/scopes.json shape for Classic models
# ---------------------------------------------------------------------------


class TestScopesJsonClassicModels:
    """LS620 and LS560 entries should exist with correct capability bits.

    The LS720 is the LS620's camera and LED with an XYZ stage on a
    TMCM-6110.
    """

    @pytest.fixture
    def scopes(self):
        path = REPO_ROOT / 'data' / 'scopes.json'
        with open(path, encoding='utf-8') as f:
            return json.load(f)['Models']

    def test_ls620_exists(self, scopes):
        assert 'LS620' in scopes

    def test_ls560_exists(self, scopes):
        assert 'LS560' in scopes

    def test_ls720_has_an_xyz_stage_on_the_6110(self, scopes):
        entry = scopes['LS720']
        assert (entry['Focus'], entry['XYStage'], entry['Turret']) == (True, True, False)
        assert (entry['LEDBoard'], entry['MotorBoard']) == ('FX2', 'TMCM-6110')
        for key in ('Optics', 'Layers', 'Filterset'):
            assert entry[key] == scopes['LS620'][key]

    def test_ls620_has_no_motors(self, scopes):
        entry = scopes['LS620']
        assert entry['Focus'] is False
        assert entry['XYStage'] is False
        assert entry['Turret'] is False

    def test_ls560_has_no_motors(self, scopes):
        entry = scopes['LS560']
        assert entry['Focus'] is False
        assert entry['XYStage'] is False
        assert entry['Turret'] is False

    def test_ls620_has_fluorescence_bf(self, scopes):
        """LS620 carries the transmitted layer plus BGR fluorescence and
        NO separate PC layer -- PC on this model is BF with a mechanically
        installed phase slider, not a distinct illumination channel (the
        transmitted layer is displayed 'BF-Phase' for exactly that reason).
        Observed on hardware 2026-04-16: clicking a PhaseContrast layer
        raised `LED channel must be one of (0, 1, 2, 3), got -1` because
        FX2LEDController's colour table then had no 'PC' entry.
        """
        rows = {r['key_name']: r for r in scopes['LS620']['Layers']}
        assert set(rows) == {'BF', LED0, LED1, LED2}
        assert rows['BF']['display_name'] == 'BF-Phase'
        assert rows['BF']['led_channel'] == 3
        assert 'PC' not in rows
        assert 'DF' not in rows

    def test_ls560_has_fluorescence_bf(self, scopes):
        """LS560 ships as the transmitted layer (displayed 'BF-Phase') plus
        LED 1 (488 nm) only -- unlike LS620's three LEDs -- and no separate PC layer,
        same phase-slider rationale as test_ls620_has_fluorescence_bf.
        """
        rows = {r['key_name']: r for r in scopes['LS560']['Layers']}
        assert set(rows) == {'BF', LED1}
        assert rows['BF']['display_name'] == 'BF-Phase'
        assert rows[LED1]['led_channel'] == 1
        assert 'PC' not in rows


# ---------------------------------------------------------------------------
# _FX2Connection singleton lifecycle
# ---------------------------------------------------------------------------


class TestFX2ConnectionSingleton:
    """The ``_FX2Connection.get()`` / ``release()`` pattern."""

    def setup_method(self):
        fx2driver._FX2Connection.release()

    def teardown_method(self):
        fx2driver._FX2Connection.release()

    def test_reset_clears_instance(self):
        fx2driver._FX2Connection._instance = MagicMock()
        fx2driver._FX2Connection.release()
        assert fx2driver._FX2Connection._instance is None

    def test_get_returns_cached_instance(self, monkeypatch):
        """Second call to get() must return the same object (not reconstruct)."""
        fake = MagicMock()
        monkeypatch.setattr(fx2driver._FX2Connection, 'get', classmethod(lambda cls: fake))
        first = fx2driver._FX2Connection.get()
        second = fx2driver._FX2Connection.get()
        assert first is second

    def test_a_failed_attempt_is_made_once_and_held_for_the_next_caller(self):
        """The camera and the LED board each ask for the one device: a
        failing FX2 is attempted once, and both meet the same failure,
        never a second firmware upload and a second 15 s wait."""
        attempts = []

        def fails(self, transport):
            attempts.append(transport)
            raise RuntimeError('the bootloader did not re-enumerate')

        # a stand-in by design: the connect, which needs an FX2 on the bus.
        with patch.object(fx2driver._FX2Connection, '__init__', fails):
            with pytest.raises(RuntimeError) as first:
                fx2driver._FX2Connection.get()
            with pytest.raises(RuntimeError) as second:
                fx2driver._FX2Connection.get()

        assert len(attempts) == 1
        assert second.value is first.value
        assert fx2driver.connection_failure() is first.value

    def test_an_absent_classic_is_looked_for_again_after_the_release(self):
        """An SDK or REST process whose first scope found no Classic: once
        that scope is closed, the next bring-up looks again, and finds one
        plugged in since."""
        attempts = []

        def absent_then_present(self, transport):
            attempts.append(transport)
            if len(attempts) == 1:
                raise fx2driver._FX2AbsentError('no Lumascope FX2 device found')
            self._transport = transport
            self._lock = threading.Lock()
            self._streaming = False

        # a stand-in by design: the connect, which needs an FX2 on the bus.
        with (
            patch.object(fx2driver._FX2Connection, '__init__', absent_then_present),
            patch.object(fx2driver, '_platform_transport', MagicMock),
        ):
            with pytest.raises(fx2driver._FX2AbsentError):
                fx2driver._FX2Connection.get()
            fx2driver.release_connection()
            found = fx2driver._FX2Connection.get()

        assert len(attempts) == 2
        assert fx2driver.connection_failure() is None
        assert fx2driver._FX2Connection.get() is found

    def test_the_release_stops_the_stream_and_closes_the_device(self):
        # a stand-in by design: an open connection, which needs an FX2.
        connection = MagicMock()
        fx2driver._FX2Connection._instance = connection

        fx2driver.release_connection()

        connection.stop_stream.assert_called_once_with()
        connection._teardown.assert_called_once_with()

    def test_a_release_whose_stop_the_camera_refused_still_closes_the_device(self, caplog):
        # a stand-in by design: an open connection, which needs an FX2.
        connection = MagicMock()
        connection.stop_stream.side_effect = CameraStreamStopFailedError(
            'The camera stream did not stop: VR_STOP_STREAMING: LIBUSB_ERROR_PIPE'
        )
        fx2driver._FX2Connection._instance = connection

        with caplog.at_level(logging.WARNING):
            fx2driver.release_connection()

        connection._teardown.assert_called_once_with()
        assert fx2driver._FX2Connection._instance is None
        assert any('VR_STOP_STREAMING' in r.getMessage() for r in records_of(caplog, fx2driver))

    def test_a_defect_in_the_release_stop_leaves_as_itself_after_the_close(self):
        """Our own defect in the stop is not swallowed as the device's, and
        the device is closed all the same, so no handle stays open."""
        # a stand-in by design: an open connection, which needs an FX2.
        connection = MagicMock()
        connection.stop_stream.side_effect = AttributeError('a defect in the stop')
        fx2driver._FX2Connection._instance = connection

        with pytest.raises(AttributeError, match='a defect in the stop'):
            fx2driver.release_connection()

        connection._teardown.assert_called_once_with()
        assert fx2driver._FX2Connection._instance is None


def test_a_real_scope_gives_back_the_classic_connection_with_its_lock():
    """The real scope's close releases the Classic's connection before it gives
    back the installation lock: every later real bring-up in the process comes
    after that lock, so it finds the Classic afresh."""
    from _lumascope.modules.lumascope_api import Lumascope

    order = []
    # The subject is what a real scope's close gives back, and in what order;
    # the simulated scope takes no instance lock, so it cannot hold one.
    # a stand-in by design: a real scope's bring-up needs the hardware.
    scope = Lumascope.__new__(Lumascope)
    scope._instance_lock = MagicMock()
    scope._instance_lock.close.side_effect = lambda: order.append('lock')
    with patch.object(fx2driver, 'release_connection', lambda: order.append('fx2')):
        scope._give_back_the_hardware()

    assert order == ['fx2', 'lock']


def test_a_real_scope_on_a_host_without_the_fx2_driver_closes_and_gives_back_its_lock(
    monkeypatch,
):
    """A host whose FX2 driver did not import (no pyusb or libusb1) made no
    Classic connection: the real scope's close releases nothing and gives back
    its lock, and raises nothing."""
    from _lumascope.modules.lumascope_api import Lumascope
    from _lumascope.modules.lumascope_api import _lumascope as scope_module

    # The import guard's answer on such a host, and the import it would refuse.
    monkeypatch.setattr(scope_module, '_fx2driver', None)
    monkeypatch.setitem(sys.modules, '_lumascope.drivers.fx2driver', None)
    # As the test above, the subject is what a real scope's close gives back.
    # a stand-in by design: a real scope's bring-up needs the hardware.
    scope = Lumascope.__new__(Lumascope)
    scope._instance_lock = MagicMock()

    scope._give_back_the_hardware()

    scope._instance_lock.close.assert_called_once_with()


def test_a_simulated_scope_close_leaves_the_process_connection_alone():
    """A simulated scope takes no instance lock and holds no part of the
    process's FX2 connection, so its close releases nothing."""
    from tests.scope_fakes import build_scope

    scope = build_scope(simulate=True)
    # a stand-in by design: an open connection, which needs an FX2.
    held = MagicMock()
    fx2driver._FX2Connection._instance = held
    try:
        scope.disconnect()
        assert fx2driver._FX2Connection._instance is held
        held.stop_stream.assert_not_called()
    finally:
        fx2driver._FX2Connection._instance = None


# ---------------------------------------------------------------------------
# The control-transfer failure contract, while the stream runs
# ---------------------------------------------------------------------------
#
# A vendor write sent while the stream runs goes through the stream's
# python-libusb1 handle, on every host. A failed write must reach the caller
# typed, and a successful one must return its count, which `_led_write`
# compares against the byte it sent.


def _conn_streaming(control_write):
    """A _FX2Connection whose stream runs on a stand-in libusb handle.

    Built with __new__ rather than the real constructor so the test needs no
    USB device; only the transport control_transfer_out routes through, plus
    the lock it takes. The device stays on the bus, so a failed write is the
    write's fault, not a removal.
    """
    transport = fx2driver._LibusbTransport()
    # a stand-in by design: the subject is the funnel above the library.
    transport._handle = SimpleNamespace(controlWrite=control_write)  # streaming: control goes here
    transport.find = lambda pid: object()  # the bus: the device is on it
    conn = object.__new__(fx2driver._FX2Connection)
    conn._lock = threading.Lock()
    conn._transport = transport
    return conn


def test_a_failed_out_transfer_while_streaming_reaches_the_caller_as_a_write_fault():
    """The contract every consumer in this chain is written against: a
    refused vendor write reaches the caller, typed, naming the request and
    carrying the transport's own words."""

    def refuse(*a, **kw):
        raise fx2driver.usb1.USBError('LIBUSB_ERROR_PIPE [-9]')

    conn = _conn_streaming(refuse)
    with pytest.raises(CameraWriteFailedError, match=r'VR_I2C_WRITE.*LIBUSB_ERROR_PIPE') as raised:
        conn.sensor_reg_write(0x42, 1)

    assert raised.value.reason == 'camera_write_failed'


def test_a_defect_under_a_vendor_write_leaves_as_itself():
    """Only what the USB library raises is a write the camera did not take;
    the driver's own defect under the write is not the camera's."""

    def defect(*a, **kw):
        raise TypeError('a defect in the transport')

    conn = _conn_streaming(defect)
    with pytest.raises(TypeError, match='a defect in the transport'):
        conn.sensor_reg_write(0x42, 1)


@pytest.mark.parametrize('library', ['pyusb', 'libusb1'])
def test_a_vendor_write_the_fx2_does_not_answer_is_no_answer_on_every_path(library):
    """Every vendor write funnels through one place, and a timeout from either
    library is the writer not answering: the camera's for a
    sensor write, the LED board's for an LED write."""
    from _lumascope.drivers.exceptions import BoardNoReplyError, CameraNoAnswerError

    error = _usb_timeouts()[library]

    def no_answer(*a, **kw):
        raise error

    conn = _conn_streaming(no_answer)
    with pytest.raises(CameraNoAnswerError) as camera:
        conn.sensor_reg_write(0x42, 1)
    with pytest.raises(BoardNoReplyError) as led:
        conn.i2c_write(fx2driver.I2C_LED, [0xFF])

    assert (camera.value.reason, led.value.reason) == ('camera_no_answer', 'board_no_reply')
    assert str(error) in str(camera.value)
    assert str(error) in str(led.value)


def test_a_successful_out_transfer_while_streaming_returns_a_count_not_none():
    """`control_transfer_out` is declared `-> int` and its docstring promises
    bytes written, the count the LED write checks."""
    conn = _conn_streaming(lambda *a, **kw: 1)
    result = conn.i2c_write(fx2driver.I2C_LED, [0x01])
    assert result == 1
    assert result is not None


def _led_writing(wrote):
    """An FX2 LED controller whose wire answers each byte with ``wrote``; the bytes it was sent."""
    sent = []

    def i2c_write(addr, data):
        sent.extend(data)
        return wrote

    led = object.__new__(fx2driver.FX2LEDController)
    # a stand-in by design: the simulated FX2 cannot yet write a short count
    # (a simulator gap); the subject is the controller above the wire.
    led._fx2 = SimpleNamespace(i2c_write=i2c_write)
    return led, sent


def test_an_led_byte_the_wire_writes_short_raises_and_sends_no_more():
    """A short write is an LED command that did not reach the board: it
    raises the board's port fault, so the API never records the channel lit,
    and the bytes after it are not sent."""
    led, sent = _led_writing(0)

    with pytest.raises(BoardPortFailedError, match=r'preamble byte 0xFF.*wrote 0 of 1') as raised:
        led.led_on(channel=0, mA=100)

    assert raised.value.reason == 'board_port_failed'
    assert sent == [0xFF]


def test_all_leds_off_sends_every_channel_its_off_after_one_fails():
    """One write that did not reach the board does not leave the channels
    after it as they were: every channel is sent its off command, and the
    first failure is raised after, the later ones carried on it."""
    sent = []

    def first_preamble_short(addr, data):
        sent.extend(data)
        return 0 if len(sent) == 1 else 1

    led = object.__new__(fx2driver.FX2LEDController)
    # a stand-in by design: the simulated FX2 cannot yet write a short count
    # (a simulator gap); the subject is the controller above the wire.
    led._fx2 = SimpleNamespace(i2c_write=first_preamble_short)

    with pytest.raises(BoardPortFailedError, match=r'preamble byte 0xFF \(channel 0\)'):
        led.leds_off()

    # Channel 0 stopped at its preamble; 1, 2 and 3 each took their three bytes.
    assert sent == [0xFF] + [b for ch in (1, 2, 3) for b in (0xFF, fx2driver._CH_TO_I2C[ch], 0)]


def test_an_led_command_the_wire_takes_whole_sends_its_three_bytes():
    """The converse: a full write of each byte raises nothing and sends the
    preamble, the channel's letter and the brightness."""
    led, sent = _led_writing(1)

    led.led_off(channel=0)

    assert sent == [0xFF, fx2driver._CH_TO_I2C[0], 0]


def test_an_led_channel_the_classic_lacks_is_refused_before_the_wire():
    """A channel outside the board's four is refused, naming it, and nothing
    is sent: before, its number went out as the channel byte, lighting
    whatever the peripheral made of it."""
    led, sent = _led_writing(1)

    with pytest.raises(_PartAbsentError, match='LED channel 7') as raised:
        led.led_on(channel=7, mA=100)

    assert raised.value.reason == 'part_absent'
    assert sent == []


# ---------------------------------------------------------------------------
# A setting write the camera does not answer
# ---------------------------------------------------------------------------
#
# A USB timeout on the transfer that carries a setting is the camera not
# answering, not the camera refusing and not the camera gone: the API sends
# the write once more on that answer alone, so it has to arrive as its own
# type, CameraNoAnswerError, whichever library the transfer ran through, and
# it must not mark the camera removed. The FX2 reads nothing back, so every
# transfer a writer makes decides whether its write happened.


def _usb_timeouts():
    """One timeout from each library an FX2 control transfer runs through."""
    return {
        'pyusb': fx2driver.usb.core.USBTimeoutError('[Errno 60] Operation timed out'),
        'libusb1': fx2driver.usb1.USBErrorTimeout('LIBUSB_ERROR_TIMEOUT [-7]'),
    }


@pytest.fixture
def simulated_fx2_camera():
    from _lumascope.drivers.simulated_fx2 import SimulatedFX2

    sim = SimulatedFX2()
    cam = fx2driver.FX2Camera(connection=sim.connect())
    yield sim, cam
    cam.disconnect()


def _every_transfer_times_out(monkeypatch, sim, error, reached):
    def no_answer(request, value, index, data, timeout):
        reached.append(request)
        raise error

    monkeypatch.setattr(sim.transport, 'control_out', no_answer)


def test_a_setting_write_the_fx2_does_not_answer_raises_no_answer(
    simulated_fx2_camera, monkeypatch
):
    from _lumascope.drivers.exceptions import CameraNoAnswerError

    sim, cam = simulated_fx2_camera
    # The eleven setting writers the API reaches, with a value each accepts.
    writers = {
        'gain': lambda: cam.gain(12.0),
        'exposure_t': lambda: cam.exposure_t(100.0),
        'auto_gain': lambda: cam.auto_gain(True),
        'auto_exposure_t': lambda: cam.auto_exposure_t(True),
        'set_frame_size': lambda: cam.set_frame_size(1000, 996),
        'set_binning_size': lambda: cam.set_binning_size(1),
        'set_pixel_format': lambda: cam.set_pixel_format('Mono8'),
        'set_conversion_gain_mode': lambda: cam.set_conversion_gain_mode('HCG'),
        'set_line_noise_reduction': lambda: cam.set_line_noise_reduction(True),
        'set_black_level': lambda: cam.set_black_level(0.0),
        'auto_gain_once': lambda: cam.auto_gain_once(True),
    }
    offenders = {}
    on_the_bus = set()
    for library, error in _usb_timeouts().items():
        for setting, write in writers.items():
            if not hasattr(cam, setting):
                continue  # not offered by the FX2; the API refuses it first
            reached = []
            with monkeypatch.context() as patched:
                _every_transfer_times_out(patched, sim, error, reached)
                try:
                    answer = write()
                    raised = None
                except Exception as e:
                    answer = raised = e
            name = f'{setting} ({library})'
            if not reached:
                if isinstance(raised, CameraNoAnswerError):
                    offenders[name] = 'no transfer was made, yet it answered no-answer'
                continue
            on_the_bus.add(setting)
            if not isinstance(raised, CameraNoAnswerError):
                offenders[name] = f'answered {answer!r}, not CameraNoAnswerError'
            elif raised.reason != 'camera_no_answer' or str(error) not in str(raised):
                offenders[name] = f'words or reason wrong: {raised.reason}: {raised}'
            if cam.is_device_removed() or sim.connection.removed:
                offenders[name] = 'the timeout marked the camera removed'
    assert not offenders, f'a setting write the FX2 did not answer: {offenders}'
    # The writers that reach the bus at all; the rest answer without it.
    assert on_the_bus == {'gain', 'exposure_t', 'set_frame_size'}


def test_a_gain_write_the_fx2_does_not_answer_leaves_the_gain_it_had(
    simulated_fx2_camera, monkeypatch
):
    from _lumascope.drivers.exceptions import CameraNoAnswerError

    sim, cam = simulated_fx2_camera
    before = cam.gain(6.0)
    _every_transfer_times_out(monkeypatch, sim, _usb_timeouts()['libusb1'], [])

    with pytest.raises(CameraNoAnswerError):
        cam.gain(30.0)

    assert cam.get_gain() == before


def test_a_frame_size_the_fx2_does_not_answer_stores_frames_as_they_arrive(
    simulated_fx2_camera, monkeypatch
):
    """Whether the window was applied is not known: the size reported is the
    one the camera last took, and no crop to the new one is promised."""
    from _lumascope.drivers.exceptions import CameraNoAnswerError

    sim, cam = simulated_fx2_camera
    cam.set_frame_size(1000, 996)
    _every_transfer_times_out(monkeypatch, sim, _usb_timeouts()['pyusb'], [])

    with pytest.raises(CameraNoAnswerError):
        cam.set_frame_size(500, 500)

    assert cam.get_frame_size() == {'width': 1000, 'height': 996}


class TestFx2DriverLibusbBackendProbe:
    """The FX2 gate resolves its libusb so a host without a usable one is
    classified as 'FX2 not applicable to this install' rather than crashing
    with NoBackendError mid-_connect. The library is the bundled copy (on
    macOS and Linux libusb-package's, on Windows x64 ``libusb_windows``'s) and
    never a host copy: each way the bundled load can fail --
    package absent, no library file, the backend bound to another file,
    python-libusb1 already holding another -- classifies unavailable, and
    the log says why.

    ``_fx2_gate`` is the decision the driver makes once at import; it is
    called here under a controlled fake usb / usb1 / libusb_package tree,
    since on this machine's real state it would be environment-dependent.
    """

    _BUNDLED = '/site-packages/libusb_package/libusb-1.0.dylib'

    @staticmethod
    def _backend_on(path):
        import types

        return types.SimpleNamespace(lib=types.SimpleNamespace(_name=path))

    @classmethod
    def _gate(
        cls,
        monkeypatch,
        *,
        backend,
        package=True,
        library_path=_BUNDLED,
        usb1_loads=True,
        usb1_opens=True,
        rc=b'',
    ):
        """The gate on a Mac over a fake binding tree, with what the bindings were handed."""
        import ctypes
        import types

        # A stand-in by design: the subject is the gate's classification of
        # the bindings' answers, which no installed library can be made to give.
        usb_mod = types.ModuleType('usb')
        usb_backend = types.ModuleType('usb.backend')
        usb_libusb1 = types.ModuleType('usb.backend.libusb1')
        found = []

        def get_backend(find_library=None):
            found.append(find_library('usb-1.0') if find_library else None)
            return backend

        usb_libusb1.get_backend = get_backend
        usb_backend.libusb1 = usb_libusb1
        usb_mod.backend = usb_backend
        usb1_mod = types.ModuleType('usb1')
        handed_to_usb1 = []

        def load_library(lib):
            handed_to_usb1.append(lib)
            return usb1_loads

        usb1_mod.loadLibrary = load_library
        # python-libusb1's Version, rc as bytes.
        usb1_mod.getVersion = lambda: SimpleNamespace(
            major=1, minor=0, micro=30, nano=12037, rc=rc, describe=b'https://libusb.info'
        )

        # The fake library path cannot be opened; python-libusb1's own
        # handle is recorded by the path it was opened on instead.
        def open_handle(path):
            if not usb1_opens:
                raise OSError(f'dlopen({path}) failed')
            return ('CDLL', path)

        monkeypatch.setattr(ctypes, 'CDLL', open_handle)
        for name, mod in (
            ('usb', usb_mod),
            ('usb.backend', usb_backend),
            ('usb.backend.libusb1', usb_libusb1),
        ):
            monkeypatch.setitem(sys.modules, name, mod)
        if package:
            package_mod = types.ModuleType('libusb_package')
            package_mod.get_library_path = lambda: library_path
            monkeypatch.setitem(sys.modules, 'libusb_package', package_mod)
        else:
            # None in sys.modules makes the import raise ImportError.
            monkeypatch.setitem(sys.modules, 'libusb_package', None)

        # The host decides which library; these cases are libusb-package's.
        with monkeypatch.context() as on_a_mac:
            on_a_mac.setattr(sys, 'platform', 'darwin')
            gate = fx2driver._fx2_gate(usb1_mod)
        return gate, found, handed_to_usb1

    @staticmethod
    def _stated(gate):
        """(level, message) for each line the banner states for the gate."""
        return [(logging.getLevelName(level), line) for level, line in fx2driver._gate_lines(gate)]

    @pytest.mark.parametrize(
        ('case', 'kwargs', 'reason', 'words'),
        [
            (
                'package absent',
                {'package': False},
                'libusb-package is not installed',
                fx2driver._LIBRARY_NOT_LOADED,
            ),
            (
                'no library file',
                {'library_path': None},
                'holds no library file',
                fx2driver._LIBRARY_NOT_LOADED,
            ),
            (
                'backend did not load',
                {'backend': None},
                'did not load',
                fx2driver._LIBRARY_NOT_LOADED,
            ),
            (
                'another libusb first',
                {'backend': 'OTHER'},
                'another libusb was loaded before the bundled one: /opt/homebrew/lib/libusb-1.0.dylib',
                fx2driver._ANOTHER_LIBRARY_FIRST,
            ),
            (
                'usb1 holds another',
                {'usb1_loads': False},
                'python-libusb1 had already loaded another libusb',
                fx2driver._ANOTHER_LIBRARY_FIRST,
            ),
            (
                'usb1 handle fails',
                {'usb1_opens': False},
                'did not load for python-libusb1',
                fx2driver._LIBRARY_NOT_LOADED,
            ),
        ],
    )
    def test_each_failed_bundled_load_classifies_unavailable_and_says_why(
        self, monkeypatch, case, kwargs, reason, words
    ):
        backend = kwargs.pop('backend', self._backend_on(self._BUNDLED))
        if backend == 'OTHER':
            backend = self._backend_on('/opt/homebrew/lib/libusb-1.0.dylib')
        gate, _found, _handed = self._gate(monkeypatch, backend=backend, **kwargs)
        assert gate.library_path is None, case
        assert gate.available is False, case
        assert reason in gate.library_refusal, (case, gate.library_refusal)
        assert gate.unavailable_reason == f'bundled libusb not in use: {gate.library_refusal}'
        # The person is told the kind, never the library's own reason.
        assert gate.refusal_words == words, (case, gate.refusal_words)
        records = self._stated(gate)
        assert any(
            lvl == 'INFO' and 'bundled libusb not in use' in msg and reason in msg
            for lvl, msg in records
        ), f'{case}: the refusal must be stated with its reason; got {records}'
        fallback = _decline_at_the_try(monkeypatch, gate)
        assert fallback is not None and [d.name for d in fallback.declined] == ['fx2'], (
            f'{case}: the FX2 must decline when tried'
        )

    def test_a_computer_libusb_package_has_no_library_for_is_told_it_cannot_run_a_classic(self):
        # Where pip installs no libusb-package, reinstalling cannot help.
        said = {
            (system, machine): fx2driver._no_wheel_for(system, machine)
            for system, machine in (
                ('linux', 'armv7l'),
                ('linux', 'aarch64'),
                ('linux', 'x86_64'),
                ('darwin', 'arm64'),
            )
        }
        assert [where for where, none in said.items() if none] == [('linux', 'armv7l')], said

    def test_windows_x64_runs_on_the_folders_dll_and_never_on_libusb_package(self, monkeypatch):
        # libusb-package's Windows DLL loses ISO transfers at every stop, so
        # an installed wheel must not be what Windows runs on.
        import types

        from _lumascope.drivers import libusb_windows

        package_mod = types.ModuleType('libusb_package')
        package_mod.get_library_path = lambda: 'C:/site-packages/libusb_package/libusb-1.0.dll'
        monkeypatch.setitem(sys.modules, 'libusb_package', package_mod)
        assert fx2driver._library_for('win32', 'AMD64') == (
            str(libusb_windows.library_path()),
            None,
            None,
        )
        assert libusb_windows.library_path().is_file(), 'the DLL is committed in the folder'

    def test_windows_on_arm_is_told_it_cannot_run_a_classic(self):
        path, reason, words = fx2driver._library_for('win32', 'ARM64')
        assert path is None
        assert reason == 'no libusb is built for Windows on ARM64'
        assert words == fx2driver._NO_CLASSIC_HERE

    def test_a_windows_install_without_the_dll_is_told_to_reinstall(self, monkeypatch, tmp_path):
        from _lumascope.drivers import libusb_windows

        gone = tmp_path / 'libusb-1.0.dll'
        monkeypatch.setattr(libusb_windows, 'library_path', lambda: gone)
        path, reason, words = fx2driver._library_for('win32', 'AMD64')
        assert path is None
        assert reason == f'the Windows libusb is not in this install: {gone}'
        assert words == fx2driver._LIBRARY_NOT_LOADED

    def test_the_banner_names_the_builds_tag_as_text(self, monkeypatch):
        # A support read tells our Windows build from a stock one by its tag.
        gate, _found, _handed = self._gate(
            monkeypatch, backend=self._backend_on(self._BUNDLED), rc=b'-etaluma.1'
        )
        assert (
            'INFO',
            f'[FX2 Driver] libusb 1.0.30.12037-etaluma.1 loaded from {self._BUNDLED}',
        ) in self._stated(gate)

    def test_the_bundled_library_binds_both_bindings_and_is_named(self, monkeypatch):
        """The backend is asked for the bundled file and nothing else, the
        gate opens, the drivers register, and the banner's line names the file."""
        backend = self._backend_on(self._BUNDLED)
        gate, found, handed = self._gate(monkeypatch, backend=backend)
        assert handed == [('CDLL', self._BUNDLED)] and handed[0] is not backend.lib, (
            f'python-libusb1 must get its own handle to the bundled file; got {handed}'
        )
        assert found == [self._BUNDLED], (
            f'pyusb must be handed the bundled path, never a search; got {found}'
        )
        assert gate.library_path == self._BUNDLED
        assert gate.available is True
        assert (
            'INFO',
            f'[FX2 Driver] libusb 1.0.30.12037 loaded from {self._BUNDLED}',
        ) in self._stated(gate)
        assert _decline_at_the_try(monkeypatch, gate) is None, (
            'the FX2 must run when the bundled libusb is in use'
        )


class TestANewCaptureKeepsTheLastFrame:
    """A new capture waits for the next stored frame without emptying the
    store: a reader -- the preview, a give-up line -- still has the last frame."""

    def test_a_reader_sees_the_last_frame_while_a_new_capture_waits(self):
        from tests.camera_fakes import bare_fx2_camera

        cam = bare_fx2_camera()
        stored = threading.Event()
        cam.register_frame_callback(lambda frame: stored.set())
        cam.open_and_start()
        assert stored.wait(5.0), 'the simulated FX2 stored no frame'

        result = []
        waiter = threading.Thread(target=lambda: result.append(cam.grab_new_capture(5.0)))
        waiter.start()
        empty_reads = 0
        while waiter.is_alive():
            if cam.grab() is None:
                empty_reads += 1
        waiter.join()

        assert result[0] is not None, 'no frame was stored after the call'
        assert empty_reads == 0, f'a reader found the store empty {empty_reads} times'

    @pytest.mark.slow
    def test_a_give_up_after_frames_arrived_names_the_last_one(self, caplog):
        from _lumascope.modules.exceptions import CaptureFailedError
        from _lumascope.modules.lumascope_api import imaging
        from _lumascope.modules.scope_session import ScopeSession
        from tests.settings_fixtures import complete_settings

        session = ScopeSession.create(complete_settings(microscope='LS620'), simulate=True)
        try:
            scope = session.scope
            scope.imaging.capture_still(timeout_s=1.0)  # a frame stored before the silence
            scope.simulation.silence('led')
            caplog.clear()
            with pytest.raises(CaptureFailedError):
                scope.imaging.capture_still(timeout_s=1.0)
        finally:
            session.shutdown()

        lines = [
            r.getMessage()
            for r in records_of(caplog, imaging)
            if r.levelno >= logging.WARNING and 'waited ' in r.getMessage()
        ]
        assert len(lines) == 1, f'one give-up line; got {lines}'
        assert 'last stored seq=' in lines[0], f'the line lost the last frame: {lines[0]}'
