# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""A slider is not redrawn under the person's hand, and shows the stored setting once its write answers.

A press on a slider holds it from the press itself: a redraw asked before
the release (a Z move's position, a stored value coming back) is skipped,
and drawn after it. Kivy sets ``grab_current`` only while it delivers a
grabbed touch's move and up, so a hold keyed on it began at the first move:
a click was never held, and a Z move's position events pulled the handle
from under it.

The illumination, gain and exposure sliders write on every value change,
each write on its lane. The slider shows the store once its last write has
answered: a write refused while the slider was held is drawn back at the
release, and no store value older than a write still on its lane is drawn,
so a drag released mid-flight does not replay its earlier values and every
wheel tick counts.

The child process runs under real Kivy, since the suite's stubbed ``Widget``
cannot build a ``ModSlider`` or grab a touch; each touch is a real mouse
event through ``EventLoop.post_dispatch_input``.
"""

import ast
import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]

_SCRIPT = """
import os, sys, threading
from types import SimpleNamespace
sys.path[:0] = [os.path.join(sys.argv[1], 'src'), sys.argv[1]]

from kivy.base import EventLoop
from kivy.factory import Factory
from kivy.lang import Builder
from kivy.input.providers.mouse import MouseMotionEvent

EventLoop.ensure_window()
from kivy.core.window import Window

import _lumascope.modules.app_context as _app_ctx
from _lumascope.modules.exceptions import ControlSessionRefusedError
from tests.stock_channels import LED0
from ui.mod_slider import ModSlider
from ui.ui_helpers import show_on_slider
import ui.channel_control  # registers ChannelControl for the rules below

# a stand-in by design: the panel's rule in ui/lumaviewpro.kv binds the
# whole window (app.lock, build_file); these are its three value rows, wired
# as that rule wires them. The panel is built inside a parent's rule, as a
# channel drawer builds it: its own rule, and its ids, come after __init__.
Builder.load_string('''
<PanelHost@Widget>:
    ChannelControl:
        id: panel

<ChannelControl>:
    ModSlider:
        id: ill_slider
        size_hint: None, None
        size: 400, 40
        pos: 50, 50
        min: 0
        max: 100
        step: 1
        on_value: root.ill_slider()
    Label:
        id: ill_text
    ModSlider:
        id: gain_slider
        on_value: root.gain_slider()
    Label:
        id: gain_text
    ModSlider:
        id: exp_slider
        on_value: root.exp_slider()
    Label:
        id: exp_text
''')


class Lane:
    # a stand-in by design: the lane is the panel's collaborator, not the
    # subject; the test answers each write when the case needs it, as the
    # lane's worker would, its answer reaching this thread with no GUI
    # dispatcher set.
    def __init__(self):
        self.tasks = []

    def put(self, task):
        self.tasks.append(task)
        return task

    def answer(self):
        task = self.tasks.pop(0)
        task.action()
        task.on_complete(None, None)


class Session:
    # a stand-in by design: the session's own refusal and store are pinned
    # by its tests; here it stores or refuses, and a stored write redraws
    # the channel as the window's listener bridge does.
    def __init__(self, settings, refuse):
        self.settings, self.refuse, self.panel = settings, refuse, None

    def set_channel_settings(self, channel, **values):
        if self.refuse:
            raise ControlSessionRefusedError('control_session_held', control_session_name='a client')
        self.settings[channel].update(values)
        self.panel.render_channel_values_from_settings()


def panel(stored, refuse):
    for child in Window.children[:]:
        Window.remove_widget(child)
    settings = {LED0: {'illumination_ma': stored, 'gain_db': 0.0, 'exposure_ms': 10.0}}
    lane = Lane()
    session = Session(settings, refuse)
    _app_ctx.ctx = SimpleNamespace(
        settings=settings, settings_lock=threading.Lock(), session=session,
        io_executor=lane, camera_executor=lane,
    )
    host = Factory.PanelHost()
    p = host.ids['panel']
    p.channel = LED0
    session.panel = p
    p.ids['ill_slider'].value = stored
    # Ended by the settings sync at startup; from here a value change is the person's.
    p._initializing = False
    Window.add_widget(host)
    drawn = []
    p.ids['ill_slider'].bind(value=lambda _w, v: drawn.append(v))
    return p, lane, drawn


def touch(slider, frac, button='left', uid=[0]):
    uid[0] += 1
    x = slider.x + slider.padding + frac * (slider.width - 2 * slider.padding)
    return MouseMotionEvent('mouse', f'm{uid[0]}', [x / Window.width, slider.center_y / Window.height, button], is_touch=True)


def move(me, slider, frac):
    x = slider.x + slider.padding + frac * (slider.width - 2 * slider.padding)
    me.move([x / Window.width, slider.center_y / Window.height, 'left'])
    EventLoop.post_dispatch_input('update', me)


def release(me):
    me.update_time_end()
    EventLoop.post_dispatch_input('end', me)


results = {}

# A press on the track, a redraw during it, the release, a redraw after it.
slider = ModSlider(min=0, max=100, step=1, value=10, size_hint=(None, None), size=(400, 40), pos=(50, 50))
Window.add_widget(slider)
me = touch(slider, 0.5)
EventLoop.post_dispatch_input('begin', me)
pressed = slider.value
show_on_slider(slider, 10)
during = slider.value
release(me)
show_on_slider(slider, 10)
results['press'] = (pressed, during, slider.value)
Window.remove_widget(slider)
slider._disarm()

# A drag whose writes are refused, answered before the release.
p, lane, drawn = panel(10.0, refuse=True)
s = p.ids['ill_slider']
me = touch(s, 0.2)
EventLoop.post_dispatch_input('begin', me)
move(me, s, 0.5)
while lane.tasks:
    lane.answer()
held = s.value
release(me)
while lane.tasks:
    lane.answer()
results['refused'] = (held, s.value, p.ids['ill_text'].text)

# An accepted drag released with its writes still on the lane.
p, lane, drawn = panel(10.0, refuse=False)
s = p.ids['ill_slider']
me = touch(s, 0.2)
EventLoop.post_dispatch_input('begin', me)
for frac in (0.3, 0.4, 0.5, 0.6):
    move(me, s, frac)
release(me)
released = s.value
del drawn[:]
while lane.tasks:
    lane.answer()
results['in_flight'] = (released, drawn, s.value, p.ids['ill_text'].text)

# Three wheel ticks of 5 from 10, the first answered between the second and the third.
p, lane, drawn = panel(10.0, refuse=False)
s = p.ids['ill_slider']
me = touch(s, 0.1)  # the click that arms the wheel, at the stored 10: no write
EventLoop.post_dispatch_input('begin', me)
release(me)
s.step = 5
for tick in range(3):
    me = touch(s, 0.1, 'scrolldown')
    EventLoop.post_dispatch_input('begin', me)
    EventLoop.post_dispatch_input('end', me)
    if tick == 1:
        lane.answer()
while lane.tasks:
    lane.answer()
results['wheel'] = (s.value, _app_ctx.ctx.settings[LED0]['illumination_ma'])

# A typed value and a slider write of one setting, each answered while the other is on the lane.
p, lane, drawn = panel(10.0, refuse=False)
s, box = p.ids['ill_slider'], p.ids['ill_text']
boxes = []
box.bind(text=lambda _w, t: boxes.append(t))
s.value = 20  # the slider's write, on the lane
box.text = '70'
p.ill_text()  # the typed write, after it
del drawn[:], boxes[:]
while lane.tasks:
    lane.answer()
typed_last = (list(drawn), list(boxes), s.value)
box.text = '40'
p.ill_text()  # the typed write, on the lane
s.value = 30  # the slider's write, after it
del drawn[:], boxes[:]
while lane.tasks:
    lane.answer()
results['typed'] = (typed_last, (list(drawn), list(boxes), s.value))

print('RESULTS', repr(results))
"""


@pytest.fixture(scope='module')
def results(tmp_path_factory):
    # Kivy reads its config from and writes its logs into KIVY_HOME, so the
    # child gets one of its own rather than the shared ~/.kivy.
    result = subprocess.run(
        [sys.executable, '-c', _SCRIPT, str(REPO)],
        capture_output=True,
        text=True,
        env={
            **os.environ,
            'KIVY_HOME': str(tmp_path_factory.mktemp('kivy_home')),
            'KIVY_METRICS_DENSITY': '1',
            'KIVY_NO_ARGS': '1',
        },
        timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    [line] = [line for line in result.stdout.splitlines() if line.startswith('RESULTS ')]
    return ast.literal_eval(line.removeprefix('RESULTS '))


@pytest.mark.slow
@pytest.mark.needs_display
def test_a_redraw_during_a_press_is_skipped_and_drawn_after_the_release(results):
    pressed, during, after = results['press']
    assert pressed == 50
    assert during == pressed
    assert after == 10


@pytest.mark.slow
@pytest.mark.needs_display
def test_a_write_refused_during_a_press_shows_the_stored_setting_at_the_release(results):
    held, released, text = results['refused']
    assert held == 50
    assert (released, text) == (10.0, '10.0')


@pytest.mark.slow
@pytest.mark.needs_display
def test_a_drag_released_in_flight_draws_no_older_stored_value(results):
    released, drawn, rest, text = results['in_flight']
    assert released == 60
    assert drawn == []
    assert (rest, text) == (60, '60')


@pytest.mark.slow
@pytest.mark.needs_display
def test_every_wheel_tick_counts_while_an_earlier_one_is_on_the_lane(results):
    assert results['wheel'] == (25.0, 25.0)


@pytest.mark.slow
@pytest.mark.needs_display
def test_a_typed_value_and_a_slider_write_draw_only_the_later_of_the_two(results):
    typed_last, slider_last = results['typed']
    assert typed_last == ([70.0], ['70.0'], 70.0)
    assert slider_last == ([], [], 30)
