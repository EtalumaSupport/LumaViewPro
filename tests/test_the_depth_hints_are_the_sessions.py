# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The depth hints are one Session read over what is stored and held.

``ScopeSession.depth_advisories(channel)`` answers which of the three depth
hints a window shows: a channel's Sum or the camera's binning in an 8-bit
mode, whose extra range a save cuts back to 8 bits, and a JPG output in a
mode that keeps more than 8 bits. Each is read from the store and the
camera's held binning, so every window, LumaViewPro's or a customer's, shows the
same hints; none computes its own from what it displays.

Driven through the real setters on the simulated session.
"""

from __future__ import annotations

import pytest

from _lumascope.modules.exceptions import ArgumentRefusedError
from _lumascope.modules.image_mode import DepthAdvisories, ImageMode
from tests.stock_channels import LED0


def test_each_hint_follows_the_stored_mode_sum_formats_and_the_held_binning(sim_session):
    camera = sim_session.scope.camera
    sim_session.set_channel_settings(LED0, frames_summed=4)
    camera.set_binning(2)
    sim_session.set_setting('image_output_format.live', 'JPG')

    camera.set_image_mode(ImageMode.EIGHT_BIT)
    in_8_bit = sim_session.depth_advisories(LED0)

    camera.set_image_mode(ImageMode.SCIENTIFIC)
    in_12_bit = sim_session.depth_advisories(LED0)

    assert in_8_bit == DepthAdvisories(summing=True, binning=True, jpg=False)
    assert in_12_bit == DepthAdvisories(summing=False, binning=False, jpg=True)


def test_one_frame_and_no_binning_cut_nothing_in_an_8_bit_mode(sim_session):
    sim_session.set_channel_settings(LED0, frames_summed=1)
    sim_session.scope.camera.set_binning(1)
    sim_session.scope.camera.set_image_mode(ImageMode.EIGHT_BIT)

    hints = sim_session.depth_advisories(LED0)

    assert (hints.summing, hints.binning) == (False, False)


def test_a_name_that_is_no_channel_is_refused(sim_session):
    with pytest.raises(ArgumentRefusedError) as refused:
        sim_session.depth_advisories('NotAChannel')

    assert refused.value.reason == 'channel_unknown'
