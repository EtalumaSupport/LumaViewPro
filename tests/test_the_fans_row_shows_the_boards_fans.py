# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The fans row in Advanced Settings: a control for each fan the unit has.

The row draws the on/off fan's picker and the PWM fan's slider only for the
fans ``scope.capabilities.fans`` states fitted, and nothing for a unit with
none or whose fans are not known; a pick or a release sets the fan through
``MotionAPI``, and the row then shows the board's own answer to
``read_fans``. Kivy is stubbed in the test process: the real handlers run on
a stand-in shaped like the panel, against a simulated 5.0 motor board.
"""

from __future__ import annotations

from collections import defaultdict
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

import _lumascope.modules.app_context as _app_ctx
import ui.advanced_settings as advanced_settings
from _lumascope.lib.fans import Fan, FanSpeed
from _lumascope.modules import gui_logger
from _lumascope.modules.scope_session import ScopeSession
from tests.gesture_fakes import worker_submit_reported
from tests.settings_fixtures import complete_settings
from ui.advanced_settings import AdvancedSettings


def test_a_control_is_drawn_for_each_fitted_fan_and_the_board_asked_only_when_one_is(
    monkeypatch,
):
    drawn = {}
    for fans in ((Fan.ON_OFF, Fan.PWM), (Fan.ON_OFF,), (), None):
        caps = SimpleNamespace(
            camera_supports_high_conversion_gain=True,
            camera_supports_line_noise_reduction=True,
            has_xy_stage=True,
            has_firmware_stim=False,
            fans=fans,
        )
        scope = SimpleNamespace(capabilities=caps)
        monkeypatch.setattr(
            _app_ctx,
            'ctx',
            SimpleNamespace(
                settings=complete_settings(), lumaview=SimpleNamespace(scope=scope), scope=scope
            ),
        )
        asked = []
        # a stand-in by design: the subject is show_settings' reading of the
        # capabilities; its widget tree is Kivy's, which the suite does not run.
        panel = SimpleNamespace(
            ids=defaultdict(MagicMock),
            _FPS_LIMITS=(),
            _show_camera_modes=lambda: None,
            _show_fps_limit=lambda _slider_id: None,
            _show_capture_shown=lambda: None,
            show_controls=lambda: None,
            load_scopes=lambda: None,
            _show_scope_model=lambda: None,
            _show_firmware_offer=lambda: None,
            _read_fans=lambda asked=asked: asked.append(True),
        )
        AdvancedSettings.show_settings(panel)
        drawn[fans] = (panel.fan_on_off_fitted, panel.fan_pwm_fitted, bool(asked))
    assert drawn == {
        (Fan.ON_OFF, Fan.PWM): (True, True, True),
        (Fan.ON_OFF,): (True, False, True),
        (): (False, False, False),
        None: (False, False, False),
    }


class _Panel:
    """The real fan handlers, with only the widget tree stubbed."""

    _FAN_SPEED_WORDS = AdvancedSettings._FAN_SPEED_WORDS
    _read_fans = AdvancedSettings._read_fans
    _show_fans = AdvancedSettings._show_fans
    pick_on_off_fan = AdvancedSettings.pick_on_off_fan
    pwm_fan_slider = AdvancedSettings.pwm_fan_slider

    def __init__(self):
        self.ids = {'pwm_fan_slider': SimpleNamespace(value=0)}
        self.fan_on_off_text = ''
        self.fan_pwm_text = ''
        self.fans_text = ''


@pytest.fixture
def session(tmp_path, monkeypatch):
    s = ScopeSession.create(
        complete_settings(
            microscope='LS850',
            live_folder=str(tmp_path),
            simulator_tier='firmware',
            simulator_firmware='5.0',
            motion={'fan': {'on_off': None, 'pwm_pct': None}},
        ),
        simulate=True,
        warn_pre_release=False,
    )
    monkeypatch.setattr(
        _app_ctx,
        'ctx',
        SimpleNamespace(scope=s.scope, session=s, motion_executor=s.motion_executor),
    )
    monkeypatch.setattr(advanced_settings, 'submit_reported', worker_submit_reported)
    yield s
    s.shutdown()
    s.scope.disconnect()


@pytest.mark.firmware_tier
def test_a_pick_and_a_release_set_each_fan_and_the_row_shows_the_boards_answer(
    session, monkeypatch
):
    recorded = []
    monkeypatch.setattr(gui_logger, 'slider', lambda name, value: recorded.append((name, value)))
    panel = _Panel()

    panel._read_fans()
    assert (panel.fan_on_off_text, panel.fan_pwm_text) == ('High', '100'), 'as the board starts'

    panel.pick_on_off_fan('Low')
    panel.ids['pwm_fan_slider'].value = 30
    panel.pwm_fan_slider()

    now = session.scope.motion.read_fans()
    assert (now.on_off_fan, now.pwm_fan_pct) == (FanSpeed.LOW, 30)
    assert session.setting('motion.fan') == {'on_off': 'low', 'pwm_pct': 30}
    assert (panel.fan_on_off_text, panel.fan_pwm_text) == ('Low', '30')
    assert panel.fans_text.startswith('The fans cool the electronics. Tachometer: ')
    assert recorded == [('PWM_FAN_PCT', 30)]
