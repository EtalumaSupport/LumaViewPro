# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""A script grabs a still and gets it back with its record, its wait bounded.

A capture that handed back an array alone left its record to be read
afterwards from ``last_capture_info``, a one-slot store the next capture
replaces, and its depth from a second slot. ``capture_still`` -- the
Session's door, and the scope's beneath it -- hands back one
``CapturedStill``: the pixels, the frame's own ``FrameRecord``, and the
depth that record gives, whatever is captured after it.
"""

from __future__ import annotations

import functools
import logging
import math
import threading

import numpy as np
import pytest

from _lumascope.modules.exceptions import ArgumentRefusedError, HardwareCommandRefusedError
from _lumascope.modules.lumascope_api.camera import AutoGainConvergence
from _lumascope.modules.lumascope_api.frame_record import CapturedStill
from _lumascope.modules.scope_session import ScopeSession
from tests.scope_fakes import home_sim_scope
from tests.settings_fixtures import complete_settings
from tests.stock_channels import LED0, LED1

# Distinct from the simulated camera's default (10 ms, 1 dB) and from each
# other, so a record of the wrong layer, or of no layer, cannot pass.
_BF = {'exposure_ms': 4.0, 'gain_db': 3.0, 'auto_gain': False}
_BLUE = {'exposure_ms': 30.0, 'gain_db': 10.0, 'auto_gain': False}


@pytest.fixture
def session():
    built = ScopeSession.create(complete_settings(BF=_BF, **{LED0: _BLUE}), simulate=True)
    home_sim_scope(built.scope)
    yield built
    try:
        built.shutdown()
    except Exception:
        logging.getLogger(__name__).debug('teardown noise is not the measurement', exc_info=True)


class TestTheStillIsHandedBackWithItsRecord:
    def test_a_still_of_a_channel_is_taken_at_that_layers_stored_settings(self, session):
        session.show_channel(LED0)

        still = session.capture_still(LED0)

        assert isinstance(still, CapturedStill)
        assert still.record.held_channel == LED0
        assert round(still.record.exposure_ms, 3) == _BLUE['exposure_ms']
        assert round(still.record.gain_db, 3) == _BLUE['gain_db']

    def test_a_still_with_no_channel_is_taken_with_the_camera_as_set(self, session):
        session.scope.camera.set_gain_db(7.0)

        still = session.capture_still()

        assert still.record.held_channel is None
        assert round(still.record.gain_db, 3) == 7.0

    def test_a_still_with_no_channel_is_taken_under_any_light(self, session):
        """No layer named, nothing is named for one: another LED lit is the
        caller's light, as the engineering plugin's measurements take it."""
        session.scope.illumination.led_on(LED0, 100.0)

        still = session.capture_still()

        assert list(still.record.illumination_by_address_ma.values()) == [100.0]

    def test_its_pixels_cannot_be_changed(self, session):
        still = session.capture_still('BF')

        with pytest.raises(ValueError):
            still.image[0, 0] = 0

    def test_its_depth_is_its_own_after_another_capture(self, session):
        """A sum's depth is the bits it can reach, and stays that after a
        single-frame capture replaces the scope's last-capture slots."""
        session.show_channel(LED0)
        summed = session.capture_still(LED0, force_to_8bit=False, frames_summed=4)
        session.scope.imaging.capture_still(force_to_8bit=False)

        bits = summed.record.frame_significant_bits
        assert summed.record.frames_summed == 4
        assert summed.significant_bits == (4 * ((1 << bits) - 1)).bit_length()
        assert summed.full_scale == 4 * ((1 << bits) - 1)
        assert int(summed.image.max()) <= summed.full_scale

    def test_a_still_is_at_the_cameras_own_depth_unless_8_bits_are_asked(self, session):
        """The default keeps what the camera captured; a still is cut to 8
        bits only when its caller asks, as a wire client's never is."""
        session.scope.camera.set_image_mode('12bit_scientific')
        # Lit, so the pixels have values above 8 bits to keep.
        session.scope.simulation.light_outside(40.0)

        still = session.capture_still('BF')

        assert still.image.dtype == np.uint16
        assert still.significant_bits == 12
        assert 255 < int(still.image.max()) < 2**12

    def test_an_8_bit_rendering_is_8_bits(self, session):
        still = session.capture_still('BF', force_to_8bit=True)

        assert still.image.dtype == np.uint8
        assert (still.significant_bits, still.full_scale) == (8, 255)

    def test_two_stills_compare_by_identity(self, session):
        still = session.capture_still('BF')

        assert still == still
        assert still != session.capture_still('BF')

    @pytest.mark.slow
    def test_a_locked_auto_gain_states_where_it_landed(self, session):
        session.set_channel_settings('BF', auto_gain=True)

        still = session.capture_still('BF')

        assert isinstance(still.record.auto_gain_convergence, AutoGainConvergence)

    def test_a_still_with_no_auto_gain_states_none(self, session):
        assert session.capture_still('BF').record.auto_gain_convergence is None

    def test_below_the_session_the_scope_has_one_capture(self, session):
        """A caller below the Session -- autofocus, the engineering plugin, a
        script on a ``Lumascope`` -- captures through
        ``ImagingAPI.capture_still`` and reads ``.image``; an array-only
        second door would hand back pixels whose record the next capture
        replaces, so the scope has none."""
        still = session.scope.imaging.capture_still(force_to_8bit=False)

        assert still.record.frames_summed == 1
        assert not hasattr(session.scope.imaging, 'capture_and_wait'), (
            'a second capture door hands back pixels without their record'
        )


class TestTheStillIsRefusedBeforeAnythingIsCaptured:
    def test_a_name_that_is_no_layer_is_refused(self, session):
        before = session.scope.camera.get_held_channel()

        with pytest.raises(ArgumentRefusedError) as refused:
            session.capture_still('Not a layer')

        assert refused.value.reason == 'channel_unknown'
        assert session.scope.camera.get_held_channel() == before

    def test_a_layer_not_shown_is_refused(self, session):
        """BF shown: a still of LED 0 would leave the camera on LED 0's
        settings while BF is shown."""
        with pytest.raises(HardwareCommandRefusedError) as refused:
            session.capture_still(LED0)

        assert refused.value.reason == 'channel_not_shown'
        assert session.scope.camera.get_held_channel() == 'BF'

    def test_another_led_lit_is_refused(self, session):
        session.scope.illumination.led_on(LED0, 100.0)

        with pytest.raises(HardwareCommandRefusedError) as refused:
            session.capture_still('BF')

        assert refused.value.reason == 'other_led_lit'

    def test_another_led_lit_during_the_grab_is_refused(self, session, monkeypatch):
        """Lit between two summed frames: the frame the still hands back was
        lit by it, and its record says so."""
        session.show_channel(LED0)
        lit = []

        def light_another(_progress):
            # On the camera's worker, which may not block on an LED command
            # itself; the light is waited for so it is lit before the next frame.
            if not lit:
                lighting = threading.Thread(
                    target=lambda: lit.append(session.scope.illumination.led_on(LED1, 100.0))
                )
                lighting.start()
                lighting.join()

        # Between two summed frames is the scope's sum callback, which the
        # Session's still leaves unset; the scope's capture is handed it here.
        imaging = session.scope.imaging
        monkeypatch.setattr(
            imaging,
            'capture_still',
            functools.partial(imaging.capture_still, sum_iteration_callback=light_another),
        )
        with pytest.raises(HardwareCommandRefusedError) as refused:
            session.capture_still(LED0, frames_summed=2)

        assert lit
        assert refused.value.reason == 'other_led_lit'

    def test_a_wait_no_number_bounds_is_refused(self, session):
        with pytest.raises(ArgumentRefusedError) as refused:
            session.capture_still('BF', timeout_s=math.nan)

        assert refused.value.reason == 'not_a_number'
