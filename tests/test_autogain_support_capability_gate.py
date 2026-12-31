"""Regression: the Auto Gain/Exp control is hidden on cameras without hardware auto-gain.

The "Auto Gain/Exp" checkbox drives the camera's HARDWARE auto-gain
(``imaging.set_auto_gain`` -> ``driver.auto_gain``), which ``CameraAPI``
refuses on a camera without it (IDS U3-34Lx, FX2 LS620); auto-gain and
auto-exposure come together on every shipped camera. So the control is
shown only where the scope answers ``capabilities.camera_supports_auto_gain``.

The effective enable is the API's answer (``imaging.applied_auto_gain_for``).
The persisted ``auto_gain`` is never mutated, so a capable camera's saved
preference survives a swap to an AG-less body and back.
"""

from _lumascope.drivers.camera import Camera
from _lumascope.drivers.camera_profiles import lookup_profile
from tests.scope_fakes import build_scope, capabilities_of


class TestCapabilityMapping:
    """The capability flags reflect the per-camera hardware reality (real path)."""

    def _caps_for(self, model_name):
        from types import SimpleNamespace

        camera = SimpleNamespace(
            model_name=model_name,
            device_serial=None,
            device_firmware=None,
            active=None,
            get_binning_size=lambda: 1,
            timestamp_tick_frequency_hz=None,
            profile=lookup_profile(model_name),
            get_max_frame_size=lambda: {'width': 1024, 'height': 768},
            # The base driver's depth rule, which a real driver inherits.
            significant_bits_for_format=lambda name: Camera.format_significant_bits(name, 16),
            # The base driver's SDK label (none), which a real driver inherits.
            get_sdk_info=lambda: Camera.get_sdk_info(None),
            # The base driver's maps of named settings (none), which a real driver inherits.
            node_maps=lambda: Camera.node_maps(None),
        )
        return capabilities_of(camera)

    def test_ids_reports_no_hardware_autogain(self):
        caps = self._caps_for('U3-34LxXCP-M')
        assert caps.camera_supports_auto_gain is False
        assert caps.camera_supports_auto_exposure is False

    def test_fx2_ls620_reports_no_hardware_autogain(self):
        caps = self._caps_for('MT9P031-LS620')  # the name FX2Camera sets
        assert caps.camera_supports_auto_gain is False
        assert caps.camera_supports_auto_exposure is False

    def test_pylon_reports_hardware_autogain(self):
        assert self._caps_for('daA3840-45um').camera_supports_auto_gain is True

    def test_simulated_scope_reports_hardware_autogain(self):
        # Real-path anchor for the mocked getter tests: the sim camera has AG.
        assert build_scope(simulate=True).capabilities.camera_supports_auto_gain is True
