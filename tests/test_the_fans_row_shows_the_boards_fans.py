# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The fans row in Advanced Settings: a control for each fan the unit has.

The row draws the on/off fan's picker and the PWM fan's slider only for the
fans ``scope.capabilities.fans`` states fitted, and nothing for a unit with
none or whose fans are not known; a pick or a release sets the fan through
``MotionAPI``; and while the modal is open the row reads the board's own
answer to ``read_fans`` once a second, a failed read ending the refresh.
Kivy is stubbed in the test process: the real handlers run on a stand-in
shaped like the panel, against a simulated 5.0 motor board.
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


def test_a_control_is_drawn_for_each_fitted_fan(monkeypatch):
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
        )
        AdvancedSettings.show_settings(panel)
        drawn[fans] = (panel.fan_on_off_fitted, panel.fan_pwm_fitted)
    assert drawn == {
        (Fan.ON_OFF, Fan.PWM): (True, True),
        (Fan.ON_OFF,): (True, False),
        (): (False, False),
        None: (False, False),
    }


class _Panel:
    """The real fan handlers, with only the widget tree stubbed."""

    _FAN_SPEED_WORDS = AdvancedSettings._FAN_SPEED_WORDS
    _FAN_READ_INTERVAL_S = AdvancedSettings._FAN_READ_INTERVAL_S
    _start_fan_refresh = AdvancedSettings._start_fan_refresh
    _stop_fan_refresh = AdvancedSettings._stop_fan_refresh
    _read_fans = AdvancedSettings._read_fans
    _fans_read = AdvancedSettings._fans_read
    _show_fans = AdvancedSettings._show_fans
    _tachometer_words = staticmethod(AdvancedSettings._tachometer_words)
    on_dismiss = AdvancedSettings.on_dismiss
    pick_on_off_fan = AdvancedSettings.pick_on_off_fan
    pwm_fan_slider = AdvancedSettings.pwm_fan_slider

    def __init__(self):
        self.ids = {'pwm_fan_slider': SimpleNamespace(value=0)}
        self.fan_on_off_text = ''
        self.fan_pwm_text = ''
        self.fans_text = ''
        self.shown = True
        self.fan_on_off_fitted = True
        self.fan_pwm_fitted = True
        self._fan_refresh = None
        self._fan_read_out = False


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


@pytest.fixture
def schedules(monkeypatch):
    """The refresh's schedule and its cancel, recorded: the Kivy clock is
    stubbed in the test process, so a tick is run by calling its callback."""
    made, canceled = [], []

    def schedule(callback, interval_s, label):
        made.append((callback, interval_s, label))
        return len(made)

    monkeypatch.setattr(advanced_settings, 'schedule_ui_interval', schedule)
    monkeypatch.setattr(advanced_settings.Clock, 'unschedule', canceled.append)
    return made, canceled


@pytest.mark.firmware_tier
def test_the_fans_are_read_once_a_second_only_while_the_modal_is_open(session, schedules):
    made, canceled = schedules
    panel = _Panel()

    panel._start_fan_refresh()
    panel._start_fan_refresh()
    assert [(interval, label) for _cb, interval, label in made] == [(1.0, 'FAN_READ')]
    assert (panel.fan_on_off_text, panel.fan_pwm_text) == ('High', '100'), 'read at once'

    session.scope.motion.set_pwm_fan_pct(40)
    tick = made[0][0]
    tick(1.0)
    assert panel.fan_pwm_text == '40', 'a tick reads the board again'

    panel.on_dismiss()
    assert canceled == [1]
    panel._start_fan_refresh()
    assert len(made) == 1, 'a redraw after the modal closed starts nothing'


@pytest.mark.firmware_tier
def test_a_unit_with_no_fan_starts_no_refresh(session, schedules):
    made, _canceled = schedules
    panel = _Panel()
    panel.fan_on_off_fitted = panel.fan_pwm_fitted = False

    panel._start_fan_refresh()

    assert made == []


@pytest.mark.firmware_tier
def test_a_tick_while_a_read_is_out_asks_the_board_nothing(session, schedules, monkeypatch):
    panel = _Panel()
    asked = []
    read_fans = session.scope.motion.read_fans
    monkeypatch.setattr(
        session.scope.motion, 'read_fans', lambda: asked.append(True) or read_fans()
    )
    panel._fan_read_out = True

    panel._read_fans(1.0)

    assert asked == []


@pytest.mark.firmware_tier
def test_a_failed_read_is_reported_unasked_ends_the_refresh_and_a_set_starts_it_again(
    session, schedules, monkeypatch
):
    from _lumascope.modules.scope_parts import Board

    made, canceled = schedules
    reported = []
    monkeypatch.setattr(
        '_lumascope.modules.notification_center.notifications.report_outcome',
        lambda exc, **kw: reported.append((type(exc).__name__, kw.get('solicited'))),
    )
    panel = _Panel()
    panel._start_fan_refresh()

    session.scope.simulation.unplug(Board.MOTOR)
    made[0][0](1.0)

    assert reported == [('BoardPortFailedError', False)]
    assert (panel.fan_on_off_text, panel.fan_pwm_text) == ('--', '--')
    assert canceled == [1]

    panel._start_fan_refresh()
    assert len(made) == 2, 'a set or a reopen starts the refresh again'


@pytest.mark.firmware_tier
def test_the_tachometer_shows_a_speed_only_when_one_fan_drives_its_line(session, monkeypatch):
    import dataclasses

    from _lumascope.modules.lumascope_api.motion import FanState

    panel = _Panel()
    counting = FanState(FanSpeed.HIGH, 30, 1350)
    caps = session.scope.capabilities
    assert caps.tachometer_shared is True
    shared = panel._tachometer_words(counting)
    silent = panel._tachometer_words(FanState(FanSpeed.OFF, 0, 0))

    # a stand-in by design: the one-fan unit's own capabilities, without a
    # second bring-up; the subject is the words, not the bring-up.
    one_fan = dataclasses.replace(caps, fans=(Fan.ON_OFF,))
    monkeypatch.setattr(_app_ctx.ctx, 'scope', SimpleNamespace(capabilities=one_fan))
    alone = panel._tachometer_words(counting)

    assert (shared.startswith('pulses arriving'), silent, alone) == (True, 'no pulses', '1350 rpm')
