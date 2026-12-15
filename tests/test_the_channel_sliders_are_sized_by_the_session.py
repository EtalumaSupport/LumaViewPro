# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""Each channel's sliders take the session's span, its per-click nudge with it.

``ScopeSession.channel_sliders`` answers each slider's min, max, step and
nudge; ``ImageSettings.set_channel_slider_spans`` copies them onto the
channel's sliders. The step is the grid a drag lands on (exposure: 0.01 ms on
a transmitted channel), the nudge what one wheel click moves (exposure: 1 ms),
so a slider that took the step alone moved a hundredth of a millisecond a
click.
"""

from types import SimpleNamespace

import _lumascope.modules.common_utils as common_utils
from ui.image_settings import ImageSettings

_SLIDERS = {
    'exp_slider': 'exposure_ms',
    'gain_slider': 'gain_db',
    'ill_slider': 'illumination_ma',
    'video_duration_slider': 'video_duration_s',
}


def test_each_channel_slider_takes_the_sessions_step_and_nudge(gui_ctx):
    # a stand-in by design: Kivy is stubbed in the test process; a slider here is its span
    def slider():
        return SimpleNamespace(min=0, max=0, step=0, nudge=0)

    controls = {
        channel: SimpleNamespace(ids={slider_id: slider() for slider_id in _SLIDERS})
        for channel in common_utils.get_channels()
    }
    panel = ImageSettings.__new__(ImageSettings)
    panel._drawers = {
        channel: SimpleNamespace(ids={'control': control}) for channel, control in controls.items()
    }

    panel.set_channel_slider_spans()

    shown = {
        (channel, slider_id): (control.ids[slider_id].step, control.ids[slider_id].nudge)
        for channel, control in controls.items()
        for slider_id in _SLIDERS
    }
    stated = {
        (channel, slider_id): (
            getattr(gui_ctx.session.channel_sliders(channel), field).step,
            getattr(gui_ctx.session.channel_sliders(channel), field).nudge,
        )
        for channel in controls
        for slider_id, field in _SLIDERS.items()
    }
    assert shown == stated
    assert any(step != nudge for step, nudge in stated.values()), (
        'the simulated scope must state a nudge apart from its step, or this pins nothing'
    )
