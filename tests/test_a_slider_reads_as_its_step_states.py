# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""A slider's value is read as its step states it.

Kivy snaps a drag onto the slider's step in binary floats, so a 0.1 s video
duration step lands on 2.5000000000000004. Each channel handler rounded the
value by hand to decimal places it copied from the kv's step, which went
stale once the step became the session's answer (``ScopeSession.channel_sliders``).
``ui_helpers.slider_value`` reads the value onto the slider's own step.
"""

from types import SimpleNamespace

import _lumascope.modules.app_context as _app_ctx
from ui.channel_control import ChannelControl
from ui.ui_helpers import slider_value
from tests.stock_channels import LED0


def _slider(value, step):
    # a stand-in by design: Kivy is stubbed in the test process; a slider here is its value and step
    return SimpleNamespace(value=value, step=step)


def test_the_value_is_read_to_the_steps_places():
    cases = [
        (0.1 * 25, 0.1, 2.5),
        (0.1 + 0.2, 0.01, 0.3),
        (41.99999999, 1.0, 42),
        (7.25, 0, 7.25),
    ]
    read = [slider_value(_slider(value, step)) for value, step, _ in cases]
    assert read == [expected for *_, expected in cases]
    assert type(read[2]) is int


def test_a_dragged_video_duration_is_written_as_the_step_states_it(monkeypatch):
    written = {}
    monkeypatch.setattr(
        _app_ctx,
        'ctx',
        SimpleNamespace(
            session=SimpleNamespace(set_channel_settings=lambda channel, **f: written.update(f))
        ),
    )
    # a stand-in by design: Kivy is stubbed in the test process; the subject is the handler's read
    panel = ChannelControl.__new__(ChannelControl)
    panel.channel = LED0
    panel.ids = {'video_duration_slider': _slider(0.1 * 25, 0.1)}

    panel.video_duration_slider()

    assert written == {'video_duration_s': 2.5}
