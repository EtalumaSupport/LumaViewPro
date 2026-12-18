"""Regression: mouse-wheel routing across the sidebar panels.

Sidebar scroll was routed by whichever widget the pointer was over intercepting
the touch in its own on_touch_down, and they conflicted:

- A TextInput or RangeSlider under the pointer swallowed the wheel, so the menu
  would not scroll (the range slider even jumped a handle to the cursor).
- A ModSlider adjusts on scroll only when the user clicked it to arm it.

Fix (single-owner routing):
- ModSlider arms on click, shows a highlight, disarms when the cursor leaves
  its bounds, and marks the touch (`modslider_scroll_consumed`) when it adjusts.
- ModSliderAwareScrollView (the owner) consumes the wheel ONLY when that marker
  is set; any other widget claiming the touch is ignored so the menu scrolls.
- RangeSlider ignores wheel touches entirely (it used to grab the wheel and
  jump a handle to the cursor position).

(The live-image ctrl/shift modifier fix lives in test_shader_scroll_modifiers.)

The routing invariants are structural (code-shape), so they are asserted by
reading the source rather than instantiating the GL widgets (which need a real
window). The wheel DIRECTION contract at the bottom of this file is not: both
handlers run unbound against a stand-in, so nothing there depends on how the
source happens to be formatted.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

_UI = Path(__file__).resolve().parents[1] / 'ui'


def _read(name: str) -> str:
    return (_UI / name).read_text()


def _method_body(src: str, name: str) -> str:
    # Grab from `def name(` to the next def/decorator/class at the same or
    # outer indentation (or EOF). Return-annotation-safe.
    m = re.search(
        rf'def {re.escape(name)}\b.*?(?=\n    def |\n    @|\nclass |\Z)',
        src,
        re.DOTALL,
    )
    assert m is not None, f'{name}() not found'
    return m.group(0)


# --------------------------------------------------------------------------
# ModSlider: arm/disarm/highlight + marks the touch on adjust.
# --------------------------------------------------------------------------


def test_modslider_has_armed_property_and_highlight():
    src = _read('mod_slider.py')
    assert re.search(r'armed\s*=\s*BooleanProperty\(', src), (
        'ModSlider must expose an `armed` BooleanProperty driving the highlight.'
    )
    # The armed state must drive a visible change (the highlight colour).
    assert '_refresh_armed_visual' in src and 'self.armed' in src, (
        'The armed state must drive a visible highlight so it is obvious which '
        'slider the wheel will move.'
    )


def test_modslider_disarms_when_cursor_leaves():
    src = _read('mod_slider.py')
    assert 'mouse_pos=self._disarm_if_cursor_left' in src, (
        'An armed ModSlider must bind Window.mouse_pos to disarm when the '
        'cursor leaves its bounds (so the wheel returns to the menu).'
    )
    body = _method_body(src, '_disarm_if_cursor_left')
    assert 'self._disarm' in body, '_disarm_if_cursor_left must disarm on leave.'


def test_modslider_scroll_gated_on_armed_and_marks_touch():
    body = _method_body(_read('mod_slider.py'), 'on_touch_down')
    assert re.search(r'not\s+self\.armed', body), (
        'ModSlider.on_touch_down must fall through (return False) when not '
        'armed so the menu scrolls; only an armed slider adjusts on scroll.'
    )
    assert 'modslider_scroll_consumed' in body, (
        'An armed ModSlider that adjusts must mark the touch '
        '(modslider_scroll_consumed) so the scroll-view owner knows a slider '
        'consumed the wheel.'
    )
    # The old sticky-focus predicate must be gone.
    assert '_is_focused' not in _read('mod_slider.py'), (
        'The sticky _is_focused model was replaced by the hover-scoped `armed` '
        'state; no reference should remain.'
    )


# --------------------------------------------------------------------------
# ModSliderAwareScrollView (owner): consume only on the slider marker.
# --------------------------------------------------------------------------


def test_scrollview_consumes_only_on_slider_marker():
    # The owner's on_touch_down is the SECOND in the file; extract from the
    # ModSliderAwareScrollView class specifically.
    src = _read('mod_slider.py')
    owner = src[src.index('class ModSliderAwareScrollView') :]
    owner_body = _method_body(owner, 'on_touch_down')
    # It must only return True (consume, blocking the menu scroll) when the
    # armed-slider marker is present.
    ret_true = re.search(r'if\s+touch\.ud\.get\([\'"]modslider_scroll_consumed[\'"]\)', owner_body)
    assert ret_true is not None, (
        'ModSliderAwareScrollView must consume the wheel only when '
        'modslider_scroll_consumed is set; otherwise it must fall through to '
        'content scroll so a text box / range slider cannot block the menu.'
    )
    assert 'super().on_touch_down(touch)' in owner_body, (
        'The owner must fall through to ScrollView content scroll when no armed '
        'slider consumed the wheel.'
    )


# --------------------------------------------------------------------------
# RangeSlider: never grab / move a handle on a wheel touch.
# --------------------------------------------------------------------------


class _HandleGrabbedError(Exception):
    """The range slider grabbed the touch: the handle would jump to the cursor."""


def test_a_wheel_tick_in_any_direction_never_grabs_a_range_slider_handle():
    """Every wheel token falls through, the sideways pair a Mac sends under Shift included.

    The handler runs unbound against a stand-in (a stand-in by design: the
    RangeSlider's Kivy base is stubbed); a grab raises, so a token that
    reaches the grab is named, not run on into the handle's arithmetic.
    """
    import types

    from ui.range_slider import RangeSlider

    def grab(widget):
        raise _HandleGrabbedError

    slider = types.SimpleNamespace(disabled=False, collide_point=lambda *a: True)
    grabbed = []
    for token in ('scrollup', 'scrolldown', 'scrollleft', 'scrollright'):
        touch = types.SimpleNamespace(
            profile=['button'], button=token, is_mouse_scrolling=True, pos=(0, 0), grab=grab
        )
        try:
            answer = RangeSlider.on_touch_down(slider, touch)
        except _HandleGrabbedError:
            grabbed.append(token)
            continue
        assert answer is False, f'{token}: the wheel must fall through to the menu'
    assert grabbed == [], f'a wheel tick grabbed a range slider handle: {grabbed}'


# --------------------------------------------------------------------------
# Wheel DIRECTION: every wheel-driven control must move the same way.
# --------------------------------------------------------------------------


class TestWheelDirectionIsConsistent:
    """Rolling the wheel up must raise every wheel-driven control.

    Kivy names its wheel tokens for the document rather than the finger:
    physical wheel-up arrives as `touch.button == 'scrolldown'`, the roll
    that drags a document's content toward its top. Kivy's own ScrollView
    reads them that way, refusing 'scrolldown' once scroll_y >= 1.

    Three sites read wheel direction -- the slider adjust in mod_slider,
    and scroll-to-focus plus scroll-to-zoom in shader. For months the
    slider disagreed with the other two, so one roll raised the objective
    over the live image and lowered it on the Z slider. Nothing tested the
    agreement, and two separate analyses took the token names at face
    value and concluded the shader pair were the inverted ones.

    All three are asserted by RUNNING the real handler against a stand-in,
    not by reading source text: a pin on the source passes or fails on
    formatting, and would keep passing if the branch were gutted.
    """

    TOKEN_PHYSICAL_UP = 'scrolldown'
    TOKEN_PHYSICAL_DOWN = 'scrollup'

    @staticmethod
    def _armed_slider(value=50.0, step=5, nudge=5):
        """A stand-in exposing only what on_touch_down touches.

        ModSlider itself cannot be instantiated here -- the stubbed Widget
        base has no register_event_type -- so the handler runs unbound
        against this.
        """
        import types

        return types.SimpleNamespace(
            armed=True,
            step=step,
            nudge=nudge,
            value=value,
            min=0.0,
            max=100.0,
            collide_point=lambda *a: True,
            dispatch=lambda *a: None,
        )

    @staticmethod
    def _wheel(token):
        import types

        return types.SimpleNamespace(
            profile=['button'],
            button=token,
            is_mouse_scrolling=True,
            pos=(0, 0),
            ud={},
            grab_current=None,
        )

    def _roll(self, monkeypatch, token, start=50.0, **span):
        from ui import wheel
        from ui.mod_slider import ModSlider

        # Window.modifiers is a MagicMock attribute under the stubs; give the
        # wheel reading's Window a real empty sequence, so no shift multiplier applies.
        monkeypatch.setattr(wheel.Window, 'modifiers', [], raising=False)
        slider = self._armed_slider(start, **span)
        ModSlider.on_touch_down(slider, self._wheel(token))
        return slider.value

    def test_a_wheel_click_moves_a_slider_its_nudge_not_its_step(self, monkeypatch):
        """Exposure's grid is 0.01 ms on a transmitted channel; one click moves its 1 ms nudge."""
        assert self._roll(monkeypatch, self.TOKEN_PHYSICAL_UP, step=0.01, nudge=1.0) == 51.0

    def test_wheel_up_increases_slider_value(self, monkeypatch):
        assert self._roll(monkeypatch, self.TOKEN_PHYSICAL_UP) == 55.0, (
            'Rolling the wheel up over an armed slider must raise its value. '
            'This is the whole of the reported complaint: it used to lower it.'
        )

    def test_wheel_down_decreases_slider_value(self, monkeypatch):
        assert self._roll(monkeypatch, self.TOKEN_PHYSICAL_DOWN) == 45.0, (
            'Rolling the wheel down over an armed slider must lower its value.'
        )

    def test_slider_clamps_at_its_bounds(self, monkeypatch):
        assert self._roll(monkeypatch, self.TOKEN_PHYSICAL_UP, start=98.0) == 100.0
        assert self._roll(monkeypatch, self.TOKEN_PHYSICAL_DOWN, start=2.0) == 0.0

    @staticmethod
    def _viewer_stub(scale=1.0):
        """A stand-in for ShaderViewer holding only the scroll state.

        _scroll_inertia_window of 0 forces speed_factor to 1.0, so the
        queued delta is exactly one step and the assertion is on the SIGN
        without depending on wall-clock timing.
        """
        import types

        return types.SimpleNamespace(
            scale=scale,
            _scroll_last_time=0.0,
            _scroll_inertia_window=0.0,
            _scroll_z_pending=0.0,
            _scroll_z_trigger=lambda *a: None,
        )

    def _scroll_live_image(self, monkeypatch, gui_ctx, token, ctrl_held, scale=1.0, shift=False):
        import types

        from ui import shader, wheel

        # Neither side panel is under the pointer, so the wheel reaches the
        # image; the session's objective supplies the step size the handler
        # scales, through the API's jog step, as the jog buttons' does.
        panel = types.SimpleNamespace(to_widget=lambda x, y: (x, y), collide_point=lambda *a: False)
        gui_ctx.image_settings = panel
        gui_ctx.motion_settings = panel
        modifiers = (['ctrl'] if ctrl_held else []) + (['shift'] if shift else [])
        monkeypatch.setattr(shader.Window, 'modifiers', modifiers, raising=False)
        # The wheel reading's own Window, which another test may have parted from shader's.
        monkeypatch.setattr(wheel.Window, 'modifiers', modifiers, raising=False)
        viewer = self._viewer_stub(scale)
        touch = types.SimpleNamespace(
            is_mouse_scrolling=True, pos=(0, 0), button=token, profile=['button'], ud={}
        )
        shader.ShaderViewer.on_touch_down(viewer, touch)
        return viewer

    def test_wheel_up_raises_the_objective(self, monkeypatch, gui_ctx):
        up = self._scroll_live_image(monkeypatch, gui_ctx, self.TOKEN_PHYSICAL_UP, ctrl_held=True)
        down = self._scroll_live_image(
            monkeypatch, gui_ctx, self.TOKEN_PHYSICAL_DOWN, ctrl_held=True
        )
        # The tick queues (signed speed factor, coarse); the move is the
        # factor times the API's jog step, so the sign IS the direction the
        # objective travels. It must match the Z slider.
        assert up._scroll_z_pending[0] > 0, 'ctrl + wheel up must queue a POSITIVE Z move.'
        assert down._scroll_z_pending[0] < 0, 'ctrl + wheel down must lower the objective.'

    @pytest.mark.parametrize('sim_session', [{'microscope': 'LS850T'}], indirect=True)
    def test_focus_on_an_unhomed_scope_is_refused_visibly(self, monkeypatch, gui_ctx, centre_posts):
        """A scope not yet homed -- its turret in no known slot, so the
        objective unknown too -- moves nothing, and the motion gate's refusal
        is shown as the jog buttons show theirs, not a debug line nobody sees
        and not the objective's, whose remedies the gate refuses."""
        import sys
        import types

        from _lumascope.modules.sequential_io_executor import IOTask
        from ui import shader

        # No running app: the controls are not locked, as on a scope nothing holds.
        monkeypatch.setattr(sys.modules['kivy.app'].App, 'get_running_app', lambda: None)
        motion = gui_ctx.scope.motion
        before = motion.target_positions
        viewer = self._scroll_live_image(
            monkeypatch, gui_ctx, self.TOKEN_PHYSICAL_UP, ctrl_held=True
        )
        # The vertical control the jog's redraw reads; the Kivy tree never runs here.
        gui_ctx.motion_settings.ids = {
            'verticalcontrol_id': types.SimpleNamespace(update_gui=lambda **_: None)
        }
        shader.ShaderViewer._flush_scroll_z(viewer, 0)
        assert gui_ctx.motion_executor.call(IOTask(action=lambda: None), 'settle', 30.0) is None
        assert motion.target_positions == before
        assert [n.title for n in centre_posts] == ['Scope Not Homed']

    def test_wheel_up_zooms_in(self, monkeypatch, gui_ctx):
        up = self._scroll_live_image(monkeypatch, gui_ctx, self.TOKEN_PHYSICAL_UP, ctrl_held=False)
        down = self._scroll_live_image(
            monkeypatch, gui_ctx, self.TOKEN_PHYSICAL_DOWN, ctrl_held=False, scale=50.0
        )
        assert up.scale > 1.0, (
            'Wheel up over the live image must zoom IN, matching the slider and the focus gesture.'
        )
        assert down.scale < 50.0, 'Wheel down over the live image must zoom out.'

    # A Mac turns the wheel's roll sideways while Shift is held. Measured on
    # an LS850 on macOS, 2026-12-09: Ctrl+Shift+wheel focused the way
    # Ctrl+wheel did, so the roll that arrives as 'scrolldown' unshifted
    # arrives as 'scrollright' under Shift.
    TOKEN_SHIFTED_UP = 'scrollright'
    TOKEN_SHIFTED_DOWN = 'scrollleft'

    def test_ctrl_shift_wheel_on_a_mac_focuses_coarse_the_way_ctrl_wheel_does(
        self, monkeypatch, gui_ctx
    ):
        up = self._scroll_live_image(
            monkeypatch, gui_ctx, self.TOKEN_SHIFTED_UP, ctrl_held=True, shift=True
        )
        down = self._scroll_live_image(
            monkeypatch, gui_ctx, self.TOKEN_SHIFTED_DOWN, ctrl_held=True, shift=True
        )
        assert up._scroll_z_pending == (1.0, True), 'Ctrl+Shift+wheel up: a coarse Z move up.'
        assert down._scroll_z_pending == (-1.0, True), (
            'Ctrl+Shift+wheel down: a coarse Z move down.'
        )

    def test_a_sideways_tick_without_shift_neither_focuses_nor_zooms(self, monkeypatch, gui_ctx):
        """A trackpad scroll that drifts sideways arrives as left or right; read without Shift it would move by the drift."""
        focus = self._scroll_live_image(monkeypatch, gui_ctx, self.TOKEN_SHIFTED_UP, ctrl_held=True)
        zoom = self._scroll_live_image(monkeypatch, gui_ctx, self.TOKEN_SHIFTED_UP, ctrl_held=False)
        assert focus._scroll_z_pending == 0.0, 'nothing queued'
        assert zoom.scale == 1.0, 'no zoom'

    @staticmethod
    def _kivy_base_records_touches(monkeypatch):
        """Kivy's own Slider and ScrollView base: records each touch handed to it, answers False.

        A stand-in by design: the kivy.uix bases are stubbed in the test
        process. Reaching it is the defect the Mac's sideways tick met: Kivy's
        Slider moves the value one step on it, armed or not, without
        on_release; Kivy's ScrollView scrolls the menu instead of reaching a
        nested slider.
        """
        import sys

        reached = []

        def on_touch_down(self, touch):
            reached.append(touch.button)
            return False

        for module, name in (('kivy.uix.slider', 'Slider'), ('kivy.uix.scrollview', 'ScrollView')):
            monkeypatch.setattr(
                getattr(sys.modules[module], name), 'on_touch_down', on_touch_down, raising=False
            )
        return reached

    @staticmethod
    def _slider(value, armed=True):
        """A ModSlider without its constructor, whose canvas and event registration the stubbed base lacks."""
        from ui.mod_slider import ModSlider

        slider = ModSlider.__new__(ModSlider)
        released = []
        slider.armed = armed
        slider.step = 5
        slider.nudge = 5
        slider.value = value
        slider.min = 0.0
        slider.max = 100.0
        slider.collide_point = lambda *a: True
        slider.dispatch = released.append
        slider._arm = lambda: None
        return slider, released

    def test_shift_wheel_on_a_mac_moves_an_armed_slider_five_nudges(self, monkeypatch):
        reached = self._kivy_base_records_touches(monkeypatch)
        from ui import wheel

        # The reading's own Window: another test may have replaced the module's.
        monkeypatch.setattr(wheel.Window, 'modifiers', ['shift'], raising=False)
        up, up_released = self._slider(50.0)
        down, _ = self._slider(50.0)
        from ui.mod_slider import ModSlider

        ModSlider.on_touch_down(up, self._wheel(self.TOKEN_SHIFTED_UP))
        ModSlider.on_touch_down(down, self._wheel(self.TOKEN_SHIFTED_DOWN))
        assert (up.value, down.value) == (75.0, 25.0), 'five nudges each way'
        assert up_released == ['on_release'], 'the value is sent on, as a plain tick sends it'
        assert reached == [], "Kivy's own slider must never see a wheel tick"

    def test_a_sideways_tick_without_shift_leaves_a_slider_alone(self, monkeypatch):
        from ui.mod_slider import ModSlider

        reached = self._kivy_base_records_touches(monkeypatch)
        slider, released = self._slider(50.0)
        answer = ModSlider.on_touch_down(slider, self._wheel(self.TOKEN_SHIFTED_UP))
        assert (answer, slider.value, released, reached) == (False, 50.0, [], [])

    def test_the_menu_hands_a_shift_wheel_tick_to_its_armed_slider(self, monkeypatch):
        """The menu's scroll view reaches a nested slider only by handing the tick down itself."""
        import types

        from ui.mod_slider import ModSliderAwareScrollView

        reached = self._kivy_base_records_touches(monkeypatch)
        from ui import wheel

        # The reading's own Window: another test may have replaced the module's.
        monkeypatch.setattr(wheel.Window, 'modifiers', ['shift'], raising=False)

        def armed_slider_takes_it(event, touch):
            touch.ud['modslider_scroll_consumed'] = True
            return True

        menu = ModSliderAwareScrollView.__new__(ModSliderAwareScrollView)
        menu.collide_point = lambda *a: True
        menu.to_local = lambda x, y: (x, y)
        menu.children = [types.SimpleNamespace(dispatch=armed_slider_takes_it)]
        touch = self._wheel(self.TOKEN_SHIFTED_UP)
        touch.push = touch.pop = lambda: None
        touch.apply_transform_2d = lambda transform: None
        assert ModSliderAwareScrollView.on_touch_down(menu, touch) is True
        assert reached == [], 'the tick went to the slider, not to the menu scroll'
