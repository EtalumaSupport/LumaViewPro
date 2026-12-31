"""Regression: the per-camera UI surface resyncs from the camera, uniformly.

Every per-camera UI cap and gate must come from the attached camera -- not
a drifting subset. Two confirmed gaps this pins:

  - The gain-slider cap (ctx.max_gain) was refreshed on only one of two
    bring-up paths, so a swap from a higher-cap camera to a lower one
    (e.g. LS850 -> LS620) left the gain slider over-ranged -- the user
    could drag gain past the usable range and black out the image.
  - A bring-up path re-applied settings only for a hardcoded 'BF', so a
    non-BF open layer's controls (e.g. gain/exposure sliders disabled while
    the prior camera's auto-gain was on) were never refreshed.

The fix:
  - The gain and exposure sliders' spans are the session's answer
    (ScopeSession.channel_sliders, its gain maximum resolved by
    config_helpers.camera_max_gain_for_ui: the camera's cap, or None with
    none known, where the slider keeps its own), read through
    set_channel_slider_spans.
  - ImageSettings.sync_camera_capability_ranges groups the per-layer setters
    (the slider spans, the LED, camera and autogain
    gates) AND reconcile_channels_to_camera_caps, which re-renders each layer
    the attached camera cannot fully reach. The blackout fix lives on the
    APPLY -- the API caps what it writes to hardware -- so the stored value is
    never narrowed. load_settings runs that grouping once at start, before the
    values are shown, and _init_ui runs none of it, so the start sets each
    control in one place. A scope swap (the auto-reconnect item) re-runs it
    and re-applies the shown layer (the Session's shown channel), never a
    hardcoded channel -- its acceptance list lives with that item.

The names above are the Kivy window's, where the gaps were found; the pure cap
resolvers every window reads are exercised here.
"""

import ast
import inspect
from types import SimpleNamespace

from _lumascope.modules.config_helpers import (
    camera_max_gain_for_ui,
    channel_sliders,
)
from _lumascope.modules.lumascope_api.camera import CameraSettingLimits
from _lumascope.modules.channel_record import release_catalog
from tests.stock_channels import LED0, LED1, LED2


def _name_calls(method: ast.FunctionDef, name: str):
    return [
        n
        for n in ast.walk(method)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == name
    ]


class TestCapResolvers:
    """The single UI-facing gain cap resolver answers the camera's cap, or none."""

    def test_gain_returns_live_cap_when_present(self):
        imaging = SimpleNamespace(max_gain_db=24.0)
        assert camera_max_gain_for_ui(imaging) == 24.0

    def test_with_no_camera_there_is_no_gain_maximum(self):
        # No stand-in: the slider keeps its own (set_channel_slider_spans).
        assert camera_max_gain_for_ui(None) is None


def layer_max_exposure_ms(camera_max_ms: float, layer: str) -> float:
    """The exposure slider maximum the session publishes for ``layer`` under a
    camera capped at ``camera_max_ms``."""
    # Only the exposure maximum is read, so the camera's other limits are left undeclared.
    limits = CameraSettingLimits(None, None, None, None, camera_max_ms)
    return channel_sliders(layer, camera_limits=limits, illumination_cap_ma=None).exposure_ms.max


class TestManualExposurePolicy:
    """The transmitted layers' manual exposure ceilings, which nothing asserted.

    BF / PC / DF light is bright enough that the useful manual range sits far
    under the sensor's maximum, so their sliders stop below the camera cap.
    The numbers lived as literals in the GUI with no home below
    the GUI and no test, so a non-GUI caller was held to a different bound
    than the slider showed -- and nothing would have caught a change to either.
    """

    def test_bf_stops_at_its_own_ceiling(self):
        assert layer_max_exposure_ms(10_000.0, 'BF') == 50.0

    def test_the_other_transmitted_layers_stop_higher(self):
        for layer in ('PC', 'DF'):
            assert layer_max_exposure_ms(10_000.0, layer) == 200.0, layer

    def test_a_lower_camera_cap_wins(self):
        # The policy narrows the camera; it never widens past what the body can do.
        assert layer_max_exposure_ms(30.0, 'BF') == 30.0
        assert layer_max_exposure_ms(120.0, 'DF') == 120.0

    def test_fluorescence_stops_at_its_own_ceiling(self):
        for layer in (LED0, LED1, LED2):
            assert layer_max_exposure_ms(10_000.0, layer) == 1000.0, layer

    def test_luminescence_alone_gets_the_camera_cap(self):
        """The exemption, asserted on its own so it cannot be folded away.

        Integrating as long as the sensor allows is what the channel is for, so
        Lumi is the one layer with no manual ceiling. Every other class narrows.
        """
        assert layer_max_exposure_ms(10_000.0, 'Lumi') == 10_000.0

    def test_a_body_that_caps_low_narrows_every_class(self):
        """A camera whose own cap sits under the policy ceilings.

        A body may cap exposure under a layer's policy ceiling (the FX2
        boards once capped at 178 ms). Nothing may hand any layer a bound
        above what the attached body will honor.
        """
        for layer in release_catalog():
            assert layer_max_exposure_ms(178.0, layer) <= 178.0, layer
        assert layer_max_exposure_ms(178.0, 'BF') == 50.0
        assert layer_max_exposure_ms(178.0, 'PC') == 178.0
        assert layer_max_exposure_ms(178.0, LED2) == 178.0
        assert layer_max_exposure_ms(178.0, 'Lumi') == 178.0

    def test_the_manual_ceiling_is_not_the_auto_ceiling(self):
        # DEFAULT_AG_AE_MAX_EXPOSURE_MS bounds what the AUTO loop may drive to
        # and is overridable per install; reusing it here would let auto-exposure
        # tuning silently resize the manual slider. The resolver takes no settings
        # argument, so no install override can reach it.
        assert 'settings' not in inspect.signature(channel_sliders).parameters
        assert 'overrides' not in inspect.signature(channel_sliders).parameters
