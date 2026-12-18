"""Camera capability flags -- ``is_color_native``, ``buffer_bit_depth`` and the full-depth depth.

Phase 1c.1 of the color audit / mono-native restructure. The flags
surface through ``scope.capabilities`` so downstream allocators size
buffers to the actual driver-delivered shape rather than assuming
3-channel uint16 / Bayer-decoded color.

Tests are class-attribute checks (no driver instantiation) plus an
end-to-end check that ``ScopeCapabilities.from_drivers`` reads the
flags off the camera instance.
"""

from __future__ import annotations

import pytest

from _lumascope.drivers.camera import Camera
from _lumascope.drivers import camera_profiles
from _lumascope.drivers.fx2driver import FX2Camera
from _lumascope.drivers.idscamera import IDSCamera
from _lumascope.drivers.pyloncamera import PylonCamera
from _lumascope.drivers.simulated_camera import SimulatedCamera
from _lumascope.modules import image_mode
from tests.scope_fakes import capabilities_of, stub_camera


class TestBaseCameraDefaults:
    """The Camera ABC declares the default contract:

    - mono cameras (the LVP shipping fleet) report ``is_color_native=False``
    - 16-bit container default covers all Pylon Mono10 / Mono12 / Mono16
      sensors and the simulator (which packs into uint16).
    """

    def test_is_color_native_default_is_false(self):
        assert Camera.is_color_native is False

    def test_native_bit_depth_default_is_16(self):
        assert Camera.native_bit_depth == 16


class TestPylonDefaults:
    """Pylon drivers (LS850 / LS820 / LS720 / dart M / ace 2) report the
    16-bit container width even when the wire-level payload is Mono10 or
    Mono12. They are not color-native."""

    def test_pylon_inherits_mono_default(self):
        assert PylonCamera.is_color_native is False

    def test_pylon_inherits_16bit_container(self):
        assert PylonCamera.native_bit_depth == 16


class TestIDSOverride:
    """IDS U3-34L0XCP-M (IMX676) reports only Mono10 / Mono12 packed
    formats natively. The driver now delivers each frame at the sensor's
    native depth in a uint16 container (matching the Pylon family) rather
    than forcing Mono8, so native_bit_depth is the inherited 16-bit
    container width; the per-frame payload depth is the significant_bits
    property derived from the active wire format."""

    def test_ids_native_bit_depth_is_16(self):
        assert IDSCamera.native_bit_depth == 16

    def test_ids_is_not_color_native(self):
        assert IDSCamera.is_color_native is False


class TestFX2Override:
    """The FX2 (Lumascope Classic, MT9P031) delivers Mono8 only -- the
    driver accepts no other pixel format and builds uint8 buffers. The
    capability flag must report 8-bit, not the inherited 16-bit default."""

    def test_fx2_native_bit_depth_is_8(self):
        assert FX2Camera.native_bit_depth == 8

    def test_fx2_is_not_color_native(self):
        assert FX2Camera.is_color_native is False


class TestSimulatedDefaults:
    """Simulator defaults to the 16-bit container so tests exercising the
    Pylon-equivalent path see the same shape."""

    def test_sim_inherits_mono_default(self):
        assert SimulatedCamera.is_color_native is False

    def test_sim_inherits_16bit_container(self):
        assert SimulatedCamera.native_bit_depth == 16


class TestScopeCapabilitiesIntegration:
    """``ScopeCapabilities.from_drivers`` reads the two flags off the
    camera instance and surfaces them on the immutable capability snapshot,
    on a scope with no boards and no model."""

    def test_mono_camera_surfaces_defaults(self):
        caps = capabilities_of(stub_camera())
        assert caps.camera_is_color is False
        assert caps.buffer_bit_depth == 16
        assert caps.camera_full_depth_bits == 8

    def test_an_8bit_buffer_camera_surfaces_8(self):
        caps = capabilities_of(stub_camera(native_bit_depth=8))
        assert caps.buffer_bit_depth == 8

    def test_color_camera_surfaces_true(self):
        """Phase 2 activation path: a hypothetical color-native camera
        reports is_color_native=True. Phase 1 ships the flag plumbing
        so Phase 2 can flip the flag without touching capabilities."""
        caps = capabilities_of(stub_camera(is_color_native=True))
        assert caps.camera_is_color is True

    def test_no_camera_safe_defaults(self):
        """``camera=None`` (headless / disconnected) yields mono / 16-bit
        defaults rather than raising. Matches the empty-default
        contract on the rest of ScopeCapabilities."""
        caps = capabilities_of(None)
        assert caps.camera_is_color is False
        assert caps.buffer_bit_depth == 16
        assert caps.camera_full_depth_bits is None
        assert caps.camera_supports_black_level is False


@pytest.mark.parametrize(
    'driver_cls,expected_color,expected_depth',
    [
        (Camera, False, 16),
        (PylonCamera, False, 16),
        (IDSCamera, False, 16),
        (SimulatedCamera, False, 16),
    ],
)
def test_driver_class_attributes_match_contract(driver_cls, expected_color, expected_depth):
    """One-shot parametrized class-attribute check across all camera drivers."""
    assert driver_cls.is_color_native is expected_color
    assert driver_cls.native_bit_depth == expected_depth


class TestU3L34ProfileMatch:
    """The U3-34L IDS family reports as 'U3-34Lx<variant>-M' (XCP, XLS, ...);
    all variants are the same IMX676 sensor and must resolve to its profile, not
    the default fallback (which would break alignment / binning / pixel formats).
    """

    def test_xls_variant_resolves_to_imx676_profile(self):
        from _lumascope.drivers.camera_profiles import lookup_profile

        profile = lookup_profile('U3-34LxXLS-M')
        assert profile.driver == 'ids'
        # Deliverable granularity is even (2x2): the IDS driver crops to the
        # exact request, reading the real 48x4 AOI grid from the SDK nodemap.
        assert profile.alignment == {'width': 2, 'height': 2}
        assert profile.binning_sizes == [1, 2]
        assert profile.pixel_formats == ['Mono10g40IDS', 'Mono12g24IDS']
        assert profile.model_name == 'U3-34LxXLS-M'  # actual reported name retained

    def test_xcp_variant_still_resolves(self):
        from _lumascope.drivers.camera_profiles import lookup_profile

        assert lookup_profile('U3-34LxXCP-M').driver == 'ids'

    def test_unknown_model_still_falls_back_to_default(self):
        from _lumascope.drivers.camera_profiles import lookup_profile

        assert lookup_profile('SomeOtherCamera-9000').driver == 'unknown'


_DRIVERS = {
    'pylon': PylonCamera,
    'ids': IDSCamera,
    'simulated': SimulatedCamera,
    'fx2': FX2Camera,
    # The fallback profile of a body no entry names; the IDS driver swaps in
    # its own, so the one that keeps it is a Basler's.
    'unknown': PylonCamera,
}


def test_every_profiled_camera_keeps_8_or_12_bits_at_full_depth():
    """The depth a full-depth mode keeps (``camera_full_depth_bits``) is 8 or
    12 on every camera LVP ships a profile for: the format the full-depth
    selection takes, through its own driver's depth rule. A profile whose
    full-depth format would deliver another depth fails here, naming it."""
    offenders = []
    for key, profile in (*camera_profiles._PROFILES, ('Unknown', camera_profiles._DEFAULT)):
        driver_cls = _DRIVERS[profile.driver]
        chosen = image_mode.select_capture_pixel_format(
            image_mode.FULL_DEPTH_CAPTURE_BITS, profile.pixel_formats
        )
        # a stand-in by design: the class stands for its instance, since the
        # depth rule reads only class facts and a driver's constructor opens
        # its camera.
        bits = driver_cls.significant_bits_for_format(driver_cls, chosen)
        if bits not in (8, 12):
            offenders.append(f'{key}: {chosen} keeps {bits} bits')
    assert not offenders, '\n'.join(offenders)
