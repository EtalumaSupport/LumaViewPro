# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""A protocol run displays each step in the layer panel but never writes it
into the user's live layer settings; the panel re-syncs from settings at run
end.

The defect: the run's step executor navigated to every step through the
GUI's ``go_to_step`` callback, which wrote the step's nine values into the
user's live layer settings on every step, and the per-layer widget setter
wrote two more (video and stim config). After a run the user's live
configuration was the protocol's last step per colour: a stored auto-gain
preference flipped off by an AG-off step, an illumination the user never
set, a focus the run chose. With the run's cleanup re-arming the camera
from its own snapshot, the panel and the camera then disagreed until the
first slider touch, and the panel won.

Contract under test:

- ``go_to_step`` writes the layer's settings ONLY for a person's navigation
  (``include_move=True``); the run's display of its step
  (``include_move=False``) moves the step pointer and leaves the settings
  alone.
- ``ChannelControl.set_step_state`` is a pure widget setter: it touches no
  settings.
- At run end the GUI's ``run_ended`` handler re-syncs every layer's widgets
  from its stored settings, once, through the one settings-to-widgets
  implementation (the startup loop, extracted), and puts the live colour
  back on the shown channel's; the engine names no such chore.
"""

from __future__ import annotations

import ast
import copy
import threading
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from tests.ast_seams import direct_call_names, find_def, parse_module
from _lumascope.modules.scope_session import ScopeSession
from tests.test_issue_733_step_nav_preview_led_button import (  # noqa: F401 -- stepnav_env is a fixture
    _run_manual_nav,
    stepnav_env,
)
from tests.stock_channels import LED1
from _lumascope.modules.common_utils import get_luminescence_channels

(LUMI,) = get_luminescence_channels()


GREEN_LAYER_SETTINGS = {
    'autofocus': False,
    'false_color': True,
    'illumination_ma': 0.0,
    'gain_db': 0.0,
    'auto_gain': False,
    'exposure_ms': 10.0,
    'frames_summed': 1,
    'acquire': True,
    'focus_z_um': 0.0,
    'video_duration_s': 5,
    'stim_enabled': False,
    'stim_illumination_ma': 50,
    'stim_frequency_hz': 1,
    'stim_pulse_width_ms': 10,
    'stim_pulse_count': 1,
}

_STIMULATION = (
    'stim_enabled',
    'stim_illumination_ma',
    'stim_frequency_hz',
    'stim_pulse_width_ms',
    'stim_pulse_count',
)


# A step whose every field differs from GREEN_LAYER_SETTINGS, so a write of
# any key is visible as a change.
def _make_step():
    return {
        'X': 10.0,
        'Y': 20.0,
        'Z': 7.5,
        'channel': LED1,
        'Auto_Focus': True,
        'False_Color': False,
        'Illumination': 350.0,
        'Gain': 12.5,
        'Auto_Gain': True,
        'Exposure': 40.0,
        'Sum': 4,
        'Acquire': 'video',
        'Objective': 'obj1',
        'Video Config': {'duration': 30},
    }


def _show_the_runs_step(step):
    """The run's display of its step: ``go_to_step`` with no move, which asks no shown protocol."""
    import ui.step_navigation as step_navigation

    protocol = SimpleNamespace(
        num_steps=1,
        step_row=MagicMock(return_value=step),
        step_list_revision=0,
    )
    step_navigation.go_to_step(
        protocol,
        step_index=0,
        include_move=False,
    )


class TestRunNavigationLeavesLayerSettingsAlone:
    def test_run_navigation_without_move_neither_writes_nor_displays(self, stepnav_env):
        """include_move=False skips the whole step block, the display update
        included. Recorded so a future caller cannot lose the display
        silently by flipping that flag."""
        env = stepnav_env
        before = copy.deepcopy(env.ctx.settings[LED1])

        _show_the_runs_step(_make_step())

        assert env.ctx.settings[LED1] == before
        assert env.channel_control.set_step_state.call_count == 0


class TestManualNavigationWritesNothingInTheGui:
    def test_the_write_and_the_apply_are_the_sessions_alone(self, stepnav_env, monkeypatch):
        """A person's navigation writes the step into its layer and puts the
        layer on the camera inside ``ScopeSession.start_go_to_step`` (every
        key, the config dicts as copies:
        tests/test_going_to_a_step_is_the_sessions_move.py); the GUI writes
        no setting after it and makes no second call to apply the layer."""
        env = stepnav_env
        order = []
        after_session = {}
        real_go = ScopeSession.start_go_to_step

        def _start_go_to_step(self, protocol, step_index, *, step_list_revision):
            op = real_go(self, protocol, step_index, step_list_revision=step_list_revision)
            order.append('session')
            after_session.update(self.settings_snapshot)
            return op

        monkeypatch.setattr(ScopeSession, 'start_go_to_step', _start_go_to_step)
        env.channel_control.apply_settings.side_effect = lambda **kwargs: order.append('apply')

        _run_manual_nav(env)

        assert env.session.settings_snapshot == after_session, 'the GUI wrote a setting itself'
        assert order == ['session']


# Every widget id set_step_state writes, with the attribute it writes.
_STEP_WIDGETS = {
    'autofocus': 'active',
    'false_color': 'active',
    'ill_text': 'text',
    'ill_slider': 'value',
    'gain_text': 'text',
    'gain_slider': 'value',
    'auto_gain': 'active',
    'exp_text': 'text',
    'exp_slider': 'value',
    'sum_text': 'text',
    'sum_slider': 'value',
    'video_duration_text': 'text',
    'video_duration_slider': 'value',
    'stim_enable_btn': 'active',
    'stim_disable_btn': 'active',
    'stim_ill_text': 'text',
    'stim_ill_slider': 'value',
    'stim_freq_text': 'text',
    'stim_freq_slider': 'value',
    'stim_pulse_width_text': 'text',
    'stim_pulse_width_slider': 'value',
    'stim_pulse_count_text': 'text',
    'stim_pulse_count_slider': 'value',
    'acquire_video': 'active',
    'acquire_image': 'active',
    'acquire_none': 'active',
}


class _Widget:
    def __init__(self):
        # A box nobody is typing in.
        self.focus = False
        self.text = None
        self.value = None
        self.active = None
        self.state = None
        self.visible = None
        self.opacity = None
        self.max = None
        # None bounds clip nothing, so a stand widget renders the stored
        # value unchanged and the assertions below read the store, not a
        # bound this fake invented.
        self.min = None


def _scope_with_auto_gain(has_auto_gain):
    """A scope whose camera does or does not have hardware auto-gain.

    The API's own ``applied_auto_gain_for`` answers, over a camera stand that
    reports only that capability, so the widget shows the real decision.
    """
    from tests.scope_fakes import answer_auto_gain_like_the_api

    camera = SimpleNamespace()
    answer_auto_gain_like_the_api(camera, has_auto_gain=has_auto_gain)
    return SimpleNamespace(camera=camera)


class _NoSettingsCtx:
    """A ctx whose settings cannot be read: a pure widget setter never asks."""

    settings_lock = threading.Lock()

    def __init__(self, has_auto_gain=True):
        self.scope = _scope_with_auto_gain(has_auto_gain)

    @property
    def settings(self):
        raise AssertionError('set_step_state must not touch ctx.settings')


class _LayerStand:
    """A ChannelControl stand-in: the widgets, the layer name, and no-op
    visibility; the methods under test are called unbound."""

    def __init__(self, layer, widget_ids):
        from ui.channel_control import ChannelControl

        self.ids = {name: _Widget() for name in widget_ids}
        self.channel = layer
        self.show_stim_controls = None
        self._initializing = False
        self._last_write = {}
        self.visibility_calls = 0
        self.effective_auto_gain = ChannelControl.effective_auto_gain.__get__(self)
        self._last_write_answered = ChannelControl._last_write_answered.__get__(self)
        self._show_value_on_widgets = ChannelControl._show_value_on_widgets.__get__(self)
        self.render_channel_values_from_settings = (
            ChannelControl.render_channel_values_from_settings.__get__(self)
        )

    def update_stim_controls_visibility(self):
        self.visibility_calls += 1


class TestSetStepStateIsAPureWidgetSetter:
    def test_set_step_state_is_a_pure_widget_setter(self, monkeypatch):
        from ui.channel_control import ChannelControl

        monkeypatch.setattr('_lumascope.modules.app_context.ctx', _NoSettingsCtx())
        stand = _LayerStand(LED1, _STEP_WIDGETS)
        step = _make_step()

        ChannelControl.set_step_state(stand, step)

        ids = stand.ids
        expected = {
            'autofocus': True,
            'false_color': False,
            'ill_text': '350.0',
            'ill_slider': 350.0,
            'gain_text': '12.5',
            'gain_slider': 12.5,
            'auto_gain': True,
            'exp_text': '40.0',
            'exp_slider': 40.0,
            'sum_text': '4',
            'sum_slider': 4,
            'video_duration_text': '30',
            'video_duration_slider': 30.0,
            # A step carries no stimulation: the stim widgets are untouched.
            'stim_enable_btn': None,
            'stim_disable_btn': None,
            'stim_ill_text': None,
            'stim_ill_slider': None,
            'stim_freq_text': None,
            'stim_freq_slider': None,
            'stim_pulse_width_text': None,
            'stim_pulse_width_slider': None,
            'stim_pulse_count_text': None,
            'stim_pulse_count_slider': None,
            'acquire_video': True,
            'acquire_image': False,
            'acquire_none': False,
        }
        actual = {name: getattr(ids[name], attr) for name, attr in _STEP_WIDGETS.items()}
        assert actual == expected
        assert stand.visibility_calls == 0
        assert stand._initializing is False

    def test_auto_gain_checkbox_is_gated_on_camera_support(self, monkeypatch):
        """A camera whose Auto Gain control is hidden never shows the box
        ticked: the kv greys the gain/exposure widgets off that box, and
        with the control hidden there would be no way to un-grey them."""
        from ui.channel_control import ChannelControl

        monkeypatch.setattr(
            '_lumascope.modules.app_context.ctx', _NoSettingsCtx(has_auto_gain=False)
        )
        stand = _LayerStand(LED1, _STEP_WIDGETS)

        ChannelControl.set_step_state(stand, {'Auto_Gain': True})

        assert stand.ids['auto_gain'].active is False


# Every widget the startup settings-to-widgets loop sets.
_SETTINGS_WIDGETS = (
    *_STEP_WIDGETS,
    'composite_threshold_slider',
    'stim_ill_box',
    'stim_pulse_count_box',
    'stim_freq_box',
    'stim_pulse_width_box',
)


class _CountingLock:
    def __init__(self):
        self.entries = 0

    def __enter__(self):
        self.entries += 1

    def __exit__(self, *exc):
        return False


def _read(block):
    """``block`` as ``ScopeSession.channel_settings`` reads it: None for a control it does not carry."""
    from _lumascope.modules.protocol import ChannelSettings

    return ChannelSettings(
        **{field: block.get(field) for field in ChannelSettings.__dataclass_fields__}
    )


def _layer_settings(**overrides):
    base = copy.deepcopy(GREEN_LAYER_SETTINGS)
    base['composite_brightness_threshold_pct'] = 60
    base.update(overrides)
    return base


class TestRunEndResyncsEveryLayerOnceFromSettings:
    def test_run_end_callback_syncs_every_layer_once(self, monkeypatch):
        import _lumascope.modules.common_utils as common_utils
        import ui.channel_control as channel_control
        from ui.ui_helpers import sync_channel_widgets_from_settings

        layers = {layer: MagicMock() for layer in common_utils.get_channels()}
        ctx = SimpleNamespace(
            image_settings=SimpleNamespace(channel_control_lookup=lambda channel: layers[channel]),
        )
        monkeypatch.setattr('_lumascope.modules.app_context.ctx', ctx)

        sync_channel_widgets_from_settings()

        for layer, control in layers.items():
            assert control.sync_widgets_from_settings.call_count == 1, layer
        # The per-widget re-sync helpers the one implementation replaced.
        for retired in ('init_autofocus', 'init_acquire', 'sync_camera_widgets_from_settings'):
            assert not hasattr(channel_control.ChannelControl, retired), retired

    @pytest.mark.parametrize('layer', ['BF', LED1, LUMI])
    def test_sync_widgets_from_settings_sets_every_widget(self, monkeypatch, layer):
        """Each layer in its shipped shape: BF with no stimulation, composite
        threshold or Sum, LED 1 with all three, Lumi with a threshold and a
        Sum and no stimulation or auto-gain. Each syncs without raising, every widget carries the
        settings value -- the CBT slider the stored threshold of every layer
        that stores one, so Lumi's drawer shows what its composite uses --
        the auto_gain box carries the effective auto-gain, and the settings
        were read once under the settings lock."""
        from ui.channel_control import ChannelControl

        stim = {
            'stim_enabled': True,
            'stim_illumination_ma': 120,
            'stim_frequency_hz': 3,
            'stim_pulse_width_ms': 15,
            'stim_pulse_count': 2,
        }
        settings = {
            'BF': _layer_settings(auto_gain=True, acquire='image'),
            LED1: _layer_settings(auto_gain=False, acquire=None, video_duration_s=12, **stim),
            LUMI: _layer_settings(acquire=None, frames_summed=4),
        }
        # Shipped settings store no composite threshold or Sum on a
        # transmitted layer, no auto-gain on Lumi and no stimulation on BF
        # or Lumi.
        del settings['BF']['composite_brightness_threshold_pct'], settings['BF']['frames_summed']
        del settings[LUMI]['auto_gain']
        for key in _STIMULATION:
            del settings['BF'][key], settings[LUMI][key]
        lock = _CountingLock()
        monkeypatch.setattr(
            '_lumascope.modules.app_context.ctx',
            SimpleNamespace(
                settings=settings,
                settings_lock=lock,
                scope=_scope_with_auto_gain(True),
                session=SimpleNamespace(channel_settings=lambda channel: _read(settings[channel])),
            ),
        )
        stand = _LayerStand(layer, _SETTINGS_WIDGETS)
        stand._initializing = True

        ChannelControl.sync_widgets_from_settings(stand)

        channel_config = settings[layer]
        ids = stand.ids
        assert lock.entries == 1
        assert stand._initializing is False
        assert ids['ill_slider'].value == channel_config['illumination_ma']
        assert ids['gain_slider'].value == channel_config['gain_db']
        assert ids['exp_slider'].value == channel_config['exposure_ms']
        assert ids['false_color'].active == channel_config['false_color']
        # A layer with no Sum shows one frame on its hidden slider.
        assert ids['sum_slider'].value == channel_config.get('frames_summed', 1)
        assert ids['video_duration_text'].text == str(channel_config['video_duration_s'])
        assert ids['video_duration_slider'].value == channel_config['video_duration_s']
        assert ids['autofocus'].active == channel_config['autofocus']
        assert ids['auto_gain'].active == (channel_config.get('auto_gain') is True)
        if layer == 'BF':
            assert ids['acquire_image'].active is True
            assert ids['composite_threshold_slider'].value is None, 'BF has no composite threshold'
            assert ids['stim_enable_btn'].active is None, 'no stimulation: stim widgets untouched'
            assert stand.visibility_calls == 0
        elif layer == LUMI:
            assert ids['acquire_none'].active is True
            assert ids['composite_threshold_slider'].value == 60
            assert ids['stim_enable_btn'].active is None, 'no stimulation: stim widgets untouched'
            assert stand.visibility_calls == 0
        else:
            assert ids['acquire_none'].active is True
            assert ids['composite_threshold_slider'].value == 60
            assert ids['stim_enable_btn'].active is True
            assert ids['stim_disable_btn'].active is False
            assert ids['stim_ill_text'].text == '120'
            assert ids['stim_ill_slider'].value == 120.0
            assert ids['stim_freq_slider'].value == 3.0
            assert ids['stim_pulse_width_slider'].value == 15.0
            assert ids['stim_pulse_count_slider'].value == 2
            for box in (
                'stim_ill_box',
                'stim_pulse_count_box',
                'stim_freq_box',
                'stim_pulse_width_box',
            ):
                assert ids[box].visible is False and ids[box].opacity == 0
            assert stand.visibility_calls == 1

    def test_the_run_end_handler_syncs_once(self):
        """The GUI's run_ended handler re-syncs the panel, once, outside every loop."""
        fn = find_def('ui/ui_helpers.py', 'restore_display_after_run')
        assert fn is not None
        parents = {}
        for node in ast.walk(fn):
            for child in ast.iter_child_nodes(node):
                parents[child] = node
        sites = [
            node
            for node in ast.walk(fn)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == 'sync_channel_widgets_from_settings'
        ]
        assert len(sites) == 1, 'restore_display_after_run must sync the layer widgets once'
        node = sites[0]
        while node in parents:
            node = parents[node]
            assert not isinstance(node, (ast.For, ast.While)), 'the sync must run once per run'

    def test_the_engine_names_no_layer_widget_sync(self):
        """The sync is display work: the run's cleanup names no GUI chore."""
        tree = parse_module('src/_lumascope/modules/protocol_cleanup.py')
        names = {
            node.attr if isinstance(node, ast.Attribute) else node.id
            for node in ast.walk(tree)
            if isinstance(node, (ast.Attribute, ast.Name))
        }
        assert not {'sync_layer_widgets', 'restore_layer_shader'} & names


def _constant_key_path(target: ast.AST) -> str:
    """'stim_illumination_ma' for ``settings[self.layer]['stim_illumination_ma']``:
    the constant subscript keys, outermost last, the non-constant layer index dropped."""
    keys = []
    node = target
    while isinstance(node, ast.Subscript):
        if isinstance(node.slice, ast.Constant):
            keys.append(node.slice.value)
        node = node.value
    return '.'.join(reversed(keys))


class TestStimIlluminationTextWritesTheSliderKey:
    def test_stim_illumination_text_writes_the_slider_key(self):
        """The text field and the slider are two writers of ONE setting.
        The text field wrote a key nothing reads (the load-time rename left
        only the unit-suffixed key), so a typed stim illumination was lost
        to the run, the slider and the run-end sync alike; and the invalid-
        input reset walked the same dead path into a KeyError."""
        text_fn = find_def('ui/channel_control.py', 'stim_ill_text', class_name='ChannelControl')
        assert text_fn is not None
        call = next(
            node
            for node in ast.walk(text_fn)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == '_validate_and_apply_text_input'
        )
        text_field = call.args[2].value

        slider_fn = find_def(
            'ui/channel_control.py', 'stim_ill_slider', class_name='ChannelControl'
        )
        assert slider_fn is not None
        # The slider writes its field through the stimulation write, stored
        # at the field's own name.
        slider_fields = {
            keyword.arg
            for node in ast.walk(slider_fn)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == 'set_channel_stimulation'
            for keyword in node.keywords
        }

        assert text_field == 'stim_illumination_ma'
        assert text_field in slider_fields, slider_fields


class TestARunsEndRestoresTheLayerShader_ShaderHygiene:
    """Cluster sibling of LED-state-hygiene-at-transition (#666 / #659 /
    #617): the OpenGL shader's false-color white_point also needs a
    run-end restore.

    Bug shape (sim repro 2026-05-23): protocol step on the LED 2 layer calls
    its ChannelControl.apply_settings(), which sets the shader's live
    colour to LED2's, writing
    `white_point = (white, 0.0, 0.0, 1.0)` to the canvas shader.
    Subsequent rendered frames are red-tinted via this multiplier.
    When the protocol stops, the run restores LEDs, AF, camera state,
    and stage position -- but NOT shader state. The last protocol
    step's tint persisted indefinitely on the live preview canvas
    regardless of which accordion the user opens.

    The shader is display state, so its restore is the GUI's: the panel's
    ``run_ended`` handler calls ``restore_display_after_run``, which
    re-applies the open accordion's shader (BF when none is open). The
    engine names no shader.
    """

    def _restore_with(self, monkeypatch, shown_channel):
        import ui.ui_helpers as ui_helpers
        from _lumascope.modules.scope_session import ShownChannel

        ctx = MagicMock()
        ctx.session.shown_channel = ShownChannel(shown_channel, lit=False)
        monkeypatch.setattr(ui_helpers._app_ctx, 'ctx', ctx)
        synced = MagicMock()
        monkeypatch.setattr(ui_helpers, 'sync_channel_widgets_from_settings', synced)
        ui_helpers.restore_display_after_run()
        return ctx, synced

    def test_the_shown_channels_shader_is_reapplied(self, monkeypatch):
        ctx, synced = self._restore_with(monkeypatch, LED1)
        ctx.image_settings.channel_control_lookup.assert_called_once_with(channel=LED1)
        ctx.image_settings.channel_control_lookup.return_value.update_shader.assert_called_once_with(
            dt=0
        )
        ctx.viewer.set_live_color.assert_not_called()
        synced.assert_called_once_with()

    def test_the_cleanup_names_no_shader(self):
        """The engine's cleanup is GUI-agnostic: the shader restore left it
        for the GUI's run_ended handler, and must not drift back."""
        import inspect

        import _lumascope.modules.protocol_cleanup as protocol_cleanup

        src = inspect.getsource(protocol_cleanup)
        assert 'shader' not in src.lower(), 'protocol_cleanup must not restore a GUI shader'

    def test_a_raising_restore_is_reported_once_as_itself(self, monkeypatch):
        """A run_ended handler that raises is reported by the event delivery,
        once, as its own exception -- never as a scope cleanup failure."""
        from _lumascope.modules.notification_center import notifications
        from _lumascope.modules.run_events import RunEnded, RunEvents, deliver

        reported = []
        monkeypatch.setattr(
            notifications, 'report_outcome', lambda ex, **kw: reported.append((ex, kw))
        )
        boom = RuntimeError('shader boom')

        def _raise(_ended):
            raise boom

        deliver(
            RunEvents(run_ended=_raise),
            'run_ended',
            RunEnded(outcome=MagicMock(), run_dir=None, protocol=MagicMock()),
        )
        assert reported == [(boom, {'solicited': False, 'category': 'run_ended'})], reported

    def test_protocol_settings_restores_the_display_on_run_ended(self):
        """The Scan and Protocol starter (ui/protocol_settings.py) hands the
        run a run_ended handler that calls restore_display_after_run,
        otherwise the bug recurs."""
        starter = find_def(
            'ui/protocol_settings.py', '_sequenced_capture_start', class_name='ProtocolSettings'
        )
        assert starter is not None, 'ProtocolSettings._sequenced_capture_start is gone'
        handed = {
            kw.value.id
            for node in ast.walk(starter)
            if isinstance(node, ast.Call) and getattr(node.func, 'id', None) == 'RunEvents'
            for kw in node.keywords
            if kw.arg == 'run_ended' and isinstance(kw.value, ast.Name)
        }
        assert len(handed) == 1, f'the starter hands the run one run_ended handler: {handed}'
        (name,) = handed
        handler = next(
            node
            for node in ast.walk(starter)
            if isinstance(node, ast.FunctionDef) and node.name == name
        )
        assert 'restore_display_after_run' in direct_call_names(handler), (
            'the run_ended handler must restore the display (layer widgets and shader)'
        )
