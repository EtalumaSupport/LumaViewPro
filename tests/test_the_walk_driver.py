"""The walk driver performs a walk's steps on real widgets, or stops.

A walk is the list of GUI steps a person performs by hand against the
simulator or a real scope; ``--walk`` lets the session perform the mechanical ones. These
tests run the driver in a child process on a hidden real Kivy window (the
suite's conftest mocks Kivy), over fragment trees built to hold each shape the
running app has: a rule instantiated twice with the same ids, a control in a
nested RelativeLayout and one scrolled out of a ScrollView, a control inside a
collapsed drawer, an open modal, a filtered numeric field, a spinner, a native
file picker.

The flag is read by ``_lumascope.modules.walk_file.take_walk_flag``, which
``lumaviewpro.py`` calls before Kivy is imported; its refusals are run against
that function, so no test here can start the app.
"""

import json
import re
import pathlib
import subprocess
import sys

import cv2
import pytest

REPO = pathlib.Path(__file__).resolve().parent.parent
# What Kivy's launcher says its driver needs.
_NEEDS = ('pytest', 'the development requirements: pip install -r requirements-dev.txt')

pytestmark = pytest.mark.skipif(
    sys.platform.startswith('linux') and not __import__('os').environ.get('DISPLAY'),
    reason='needs a display for a real Kivy window',
)

_HARNESS = r"""
import json, logging, os, pathlib, sys, time
os.environ['KIVY_NO_ARGS'] = '1'
os.environ['KIVY_NO_CONSOLELOG'] = '1'
sys.path.insert(0, sys.argv[1])
from kivy.config import Config
Config.set('graphics', 'window_state', 'hidden')
from kivy.base import EventLoop
from kivy.clock import Clock
from kivy.core.window import Window
from kivy.lang import Builder
from kivy.uix.button import Button
from kivy.uix.floatlayout import FloatLayout
from kivy.uix.popup import Popup
from ui import file_dialogs
from ui.walk import Walk
from ui.notification_popup import show_notification_popup
from _lumascope.modules.walk_file import parse_walk

EventLoop.ensure_window()
Window.size = (900, 700)

# The app's close gate, standing in: records each close request and keeps
# the window open, as the app's gate does while its close runs.
closes = []
Window.bind(on_request_close=lambda *a, **k: closes.append(1) or True)

# The app's stop, standing in: there is no App in this process.
import ui.walk as _driver_module
stops = []
_driver_module._stop_the_app = lambda: stops.append(1)

records = []
class _Collect(logging.Handler):
    def emit(self, record):
        records.append(record.getMessage())
logging.getLogger('LVP.gui_interactions').addHandler(_Collect())
logging.getLogger('LVP.gui_interactions').setLevel(logging.INFO)
walk_lines = []
walk_times = {}
class _CollectWalk(logging.Handler):
    def emit(self, record):
        walk_lines.append(record.getMessage())
        walk_times[record.getMessage()] = time.perf_counter()
logging.getLogger('LVP.walk').addHandler(_CollectWalk())
logging.getLogger('LVP.walk').setLevel(logging.INFO)

hits = []
frames = {}

from ui.ui_helpers import LoggedAccordionItem  # noqa: F401 -- registers the class the kv names
from kivy.factory import Factory

Builder.load_string('''
<Layer@BoxLayout>:
    Button:
        id: go
        text: 'go'
<Layers@BoxLayout>:
    size_hint: None, None
    size: 200, 40
    pos: 650, 600
    Layer:
        id: a
    Layer:
        id: b
<Drawers@Accordion>:
    orientation: 'vertical'
    size_hint: None, None
    size: 200, 300
    pos: 650, 250
    LoggedAccordionItem:
        id: one
        title: 'one'
        log_group: 'DRAWER'
        log_item: 'one'
        Label:
            text: 'first'
    LoggedAccordionItem:
        id: two
        title: 'two'
        log_group: 'DRAWER'
        log_item: 'two'
        Button:
            id: hidden
            text: 'hidden'
<Panel@FloatLayout>:
    Button:
        id: btn
        text: 'btn'
        size_hint: None, None
        size: 100, 40
        pos: 20, 640
    TextInput:
        id: field
        multiline: False
        input_filter: 'float'
        size_hint: None, None
        size: 150, 40
        pos: 140, 640
    ScrollView:
        size_hint: None, None
        size: 200, 100
        pos: 20, 500
        BoxLayout:
            orientation: 'vertical'
            size_hint_y: None
            height: 1000
            Widget:
            Button:
                id: deep
                text: 'deep'
                size_hint_y: None
                height: 40
    ScrollView:
        id: short
        size_hint: None, None
        size: 200, 100
        pos: 300, 520
        BoxLayout:
            orientation: 'vertical'
            size_hint_y: None
            height: 40
            Button:
                id: shallow
                text: 'shallow'
    RelativeLayout:
        size_hint: None, None
        size: 200, 100
        pos: 300, 400
        Button:
            id: relbtn
            text: 'rel'
            size_hint: None, None
            size: 100, 40
            pos: 50, 30
    Spinner:
        id: spin
        text: '1x1'
        values: ['1x1', '2x2', '3x3']
        size_hint: None, None
        size: 100, 40
        pos: 20, 300
    Button:
        id: popbtn
        text: 'pop'
        size_hint: None, None
        size: 100, 40
        pos: 140, 300
    Button:
        id: modalbtn
        text: 'modal'
        size_hint: None, None
        size: 100, 40
        pos: 260, 300
    Button:
        id: filebtn
        text: 'file'
        size_hint: None, None
        size: 100, 40
        pos: 380, 300
    Button:
        id: stackbtn
        text: 'stack'
        size_hint: None, None
        size: 100, 40
        pos: 500, 300
    Button:
        id: twobtn
        text: 'two'
        size_hint: None, None
        size: 100, 40
        pos: 260, 200
    Button:
        id: spinpopbtn
        text: 'spinpop'
        size_hint: None, None
        size: 100, 40
        pos: 620, 300
    Button:
        id: busybtn
        text: 'busy'
        size_hint: None, None
        size: 100, 40
        pos: 740, 300
    Button:
        id: edgebtn
        text: 'edge'
        size_hint: None, None
        size: 100, 40
        # Half past the window's right edge, whatever its pixel scale.
        pos: root.width - 50, 100
    Button:
        id: longbtn
        text: 'long'
        size_hint: None, None
        size: 100, 40
        pos: 740, 200
    Button:
        id: progbtn
        text: 'prog'
        size_hint: None, None
        size: 100, 40
        pos: 500, 200
    Button:
        id: handbtn
        text: 'hand'
        size_hint: None, None
        size: 100, 40
        pos: 20, 200
    Button:
        id: latebtn
        text: 'late'
        size_hint: None, None
        size: 100, 40
        pos: 140, 200
    # A control shown only while the mouse moves, as the camera toolbar is.
    Button:
        id: restbtn
        text: 'rest'
        opacity: 0
        size_hint: None, None
        size: 100, 40
        pos: 20, 100
    # A drawer's shape: what it draws at the top, its own background below.
    Widget:
        id: sheet
        size_hint: None, None
        size: 100, 160
        pos: 140, 20
        canvas:
            Color:
                rgb: 0.1, 0.1, 0.1
            Rectangle:
                pos: self.pos
                size: self.size
            Color:
                rgb: 0.8, 0.4, 0.1
            Rectangle:
                pos: self.x, self.top - 40
                size: self.width, 40
    Slider:
        id: slider
        min: 1
        max: 100
        step: 1
        value: 50
        size_hint: None, None
        size: 200, 40
        pos: 380, 20
    # A row the model hides, as the app hides a channel's Sum row on a camera
    # without summing: collapsed, see-through and disabled.
    BoxLayout:
        size_hint: None, None
        size: 200, 0
        pos: 600, 20
        opacity: 0
        disabled: True
        TextInput:
            id: shut_field
            multiline: False
        Button:
            id: shut_btn
            text: 'shut'
    # A row hidden as the JPG quality hint is: collapsed and see-through, left enabled.
    BoxLayout:
        size_hint: None, None
        size: 200, 0
        pos: 600, 100
        opacity: 0
        TextInput:
            id: gone_field
            multiline: False
        Button:
            id: gone_btn
            text: 'gone'
    # Controls greyed out in a row that shows.
    Button:
        id: offbtn
        text: 'off'
        disabled: True
        size_hint: None, None
        size: 100, 40
        pos: 600, 150
    TextInput:
        id: offfield
        multiline: False
        disabled: True
        size_hint: None, None
        size: 100, 40
        pos: 710, 150
''')

root = FloatLayout()
Window.add_widget(root)
panel = Factory.Panel()
layers = Factory.Layers()
drawers = Factory.Drawers()
for w in (panel, layers, drawers):
    root.add_widget(w)

def on(name):
    def handler(*_):
        hits.append(name)
        frames[name] = Clock.frames
    return handler

ids = panel.ids
ids.btn.bind(on_release=on('btn'))
ids.deep.bind(on_release=on('deep'))
ids.shallow.bind(on_release=on('shallow'))
ids.relbtn.bind(on_release=on('rel'))
layers.ids.a.ids.go.bind(on_release=on('a'))
layers.ids.b.ids.go.bind(on_release=on('b'))
drawers.ids.hidden.bind(on_release=on('hidden'))
ids.spin.bind(text=lambda s, t: hits.append('spin ' + t))
# Shown by a move of the mouse, hidden again by its own press, as the
# toolbar hides when the mouse rests: each later press or picture needs a move.
Window.bind(mouse_pos=lambda *_: setattr(ids.restbtn, 'opacity', 1))
def rest_pressed(*_):
    hits.append('rest')
    ids.restbtn.opacity = 0
ids.restbtn.bind(on_release=rest_pressed)

def field_focus(field, focused):
    if not focused:
        hits.append('commit ' + field.text)
        frames['commit'] = Clock.frames
ids.field.bind(focus=field_focus)
for name in ('shut_btn', 'gone_btn', 'offbtn'):
    ids[name].bind(on_release=on(name))
for name in ('shut_field', 'gone_field', 'offfield'):
    ids[name].bind(focus=field_focus)

# When a popup leaves the window, its fade run, on the steady clock: read in the
# window's own change of children, so in the same call that removes it.
def record_gone(p, key):
    shown = []
    def check(window, children):
        if p in children:
            shown.append(True)
        elif shown and key not in frames:
            frames[key] = time.perf_counter()
    Window.bind(children=check)

def open_popup(*_):
    ok = Button(text='OK')
    p = Popup(title='Notice', content=ok, size_hint=(0.3, 0.3), auto_dismiss=False)
    ok.bind(on_release=lambda *_: (hits.append('ok'), p.dismiss()))
    record_gone(p, 'notice_gone')
    p.open()
ids.popbtn.bind(on_release=open_popup)

def open_modal(*_):
    Popup(title='Busy', content=Button(text='nothing'), size_hint=(0.3, 0.3), auto_dismiss=False).open()
ids.modalbtn.bind(on_release=open_modal)

def open_stacked(*_):
    # A popup whose own button opens a second one over it, as a refusal opens
    # over the panel that asked.
    inner = Button(text='inner')
    inner.bind(on_release=open_popup)
    Popup(title='Outer', content=inner, size_hint=(0.6, 0.6), auto_dismiss=False).open()
ids.stackbtn.bind(on_release=open_stacked)

def open_two_notices(*_):
    # Two notices, each with its OK, opened together, as a launch with the
    # camera and the LED board missing opens one for each.
    for title in ('Camera', 'LED'):
        ok = Button(text='OK')
        p = Popup(title=title, content=ok, size_hint=(0.3, 0.3), auto_dismiss=False)
        ok.bind(on_release=lambda *_, p=p, title=title: (hits.append('ok ' + title), p.dismiss()))
        p.open()
ids.twobtn.bind(on_release=open_two_notices)

def open_spinner_popup(*_):
    # A spinner inside a popup, as Advanced Settings holds Tiling Overlap: its
    # option list opens on the window, outside the popup.
    from kivy.uix.spinner import Spinner
    spinner = Spinner(text='a', values=['a', 'b'], size_hint=(None, None), size=(100, 40))
    spinner.bind(text=lambda s, t: hits.append('popspin ' + t))
    Popup(title='Settings', content=spinner, size_hint=(0.4, 0.4), auto_dismiss=False).open()
ids.spinpopbtn.bind(on_release=open_spinner_popup)

# A gesture that waits on a lane, standing in for a turret pick or a build:
# a real lane, one sleeping task per press, its end recorded on the steady clock.
from _lumascope.modules.lumascope_api._lumascope import scope_lane_closed
from _lumascope.modules.sequential_io_executor import IOTask, SequentialIOExecutor
lane = SequentialIOExecutor(closed_answer=scope_lane_closed, name='IO')
lane.start()
def busy(seconds):
    time.sleep(seconds)
    frames['busy_end'] = time.perf_counter()
ids.busybtn.bind(on_release=lambda *_: lane.put(IOTask(action=busy, args=(1.5,))))
ids.longbtn.bind(on_release=lambda *_: lane.put(IOTask(action=busy, args=(5.0,))))
def in_flight():
    return [f'the IO lane ({lane.describe_running_task()})'] if lane.is_busy() else []

# The app's progress popup, as a build opens it: it closes itself when the
# work behind it ends, so a wait holds for it; its close recorded on the steady clock.
from ui.progress_popup import CustomPopup
def open_progress(*_):
    p = CustomPopup(title='Building', auto_dismiss=False)
    p.bind(on_dismiss=lambda *_: frames.__setitem__('progress_closed', time.perf_counter()))
    p.open()
    Clock.schedule_once(lambda dt: p.dismiss(), 1.0)
ids.progbtn.bind(on_release=open_progress)

# A notice that hands over to the next as it closes, as a run's "Saving
# Hyperstacks" closes when "Hyperstacks Saved" opens: both have an OK. The
# first's fade is made long, so the walk's answer lands inside it whatever
# the host's frame rate.
def notice(title):
    ok = Button(text='OK')
    p = Popup(title=title, content=ok, size_hint=(0.3, 0.3), auto_dismiss=False)
    ok.bind(on_release=lambda *_: (hits.append('ok ' + title), p.dismiss()))
    return p
def open_handover(*_):
    saving = notice('Saving')
    saving._anim_duration = 1.0
    record_gone(saving, 'saving_gone')
    saving.open()
    def hand_over(dt):
        saving.dismiss()
        notice('Saved').open()
    Clock.schedule_once(hand_over, 0.3)
ids.handbtn.bind(on_release=open_handover)

# A notice opened over another while the walk's answer to the first waits to
# be sent, as a startup's notices arrive together. A stand-in by design: the
# touch waits one poll after choosing its button, and no real widget can
# open a popup inside that poll, so the driver's wait opens it, once.
_settle = _driver_module._until_drawers_settle
def _second_opens_in_the_wait(target, path):
    global _second_due
    if _second_due and getattr(target, 'text', None) == 'OK':
        _second_due = False
        notice('Second').open()
    yield from _settle(target, path)
_driver_module._until_drawers_settle = _second_opens_in_the_wait
_second_due = False
def open_late(*_):
    global _second_due
    _second_due = True
    notice('First').open()
ids.latebtn.bind(on_release=open_late)

def native():
    raise AssertionError('the native picker ran during a scripted walk')
ids.filebtn.bind(on_release=lambda b: file_dialogs._run_native_dialog_async(
    b, native, lambda path: hits.append('file ' + path),
    on_cancel=lambda: hits.append('file cancelled')))

# A delivery the UI thread runs late, past the walk's settle after a step, as
# a loaded host runs it. A stand-in by design: the subject is the walk's wait
# for the delivery, and no real widget can hold the dialog's post to the UI
# thread back on demand.
class _DeliveredLate:
    @staticmethod
    def post_to_ui(func):
        Clock.schedule_once(lambda dt: func(), _DELIVERED_LATE_S)
_DELIVERED_LATE_S = 1.0

# The scope's simulator, standing in. A stand-in by design: the subject is
# the driver's call of a fault and its stop at a refusal; the faults
# themselves are tests/test_scope_simulation.py's, on the simulated scope.
from _lumascope.modules.exceptions import ArgumentRefusedError
class _Simulation:
    def unplug(self, board):
        if board == 'camera':
            raise ArgumentRefusedError(
                'fault_unknown', argument='board', value=board, offered=('motor', 'led')
            )
        hits.append('unplug ' + board)

# The clock's own ticks, on the steady clock: the longest gap between two is how
# long the UI thread ran nothing.
ticks = []
Clock.schedule_interval(lambda dt: ticks.append(time.perf_counter()), 0)

def run(steps, shot_dir, bring_up):
    (pathlib.Path(shot_dir) / 'logs').mkdir(exist_ok=True)
    hits.clear(); frames.clear(); records.clear(); walk_lines.clear(); walk_times.clear(); closes.clear(); stops.clear(); ticks.clear()
    # The app's bring-up, standing in: owes the named facts for the first
    # ``clears_after`` polls, then nothing. None is a bring-up already done.
    # At the poll its ``notices`` name, it raises that notice through the
    # app's own producer, and its ``question`` (a popup with an OK that is
    # no notice); ``notices_every_poll`` raises one at every poll.
    polls = []
    def bring_up_owes():
        polls.append(1)
        raised = (bring_up or {}).get('notices', {}).get(str(len(polls)))
        if (bring_up or {}).get('notices_every_poll'):
            raised = f'Notice {len(polls)}'
        if raised:
            show_notification_popup(raised, 'what bring-up found')
        if (bring_up or {}).get('stuck_notice') == len(polls):
            # A notice its OK does not close. A stand-in by design: every
            # notice the app raises closes on its OK; the subject is the
            # driver's bound on one that does not.
            stuck = Popup(title='Stuck', content=Button(text='OK'), size_hint=(0.3, 0.3),
                          auto_dismiss=False)
            stuck._lvp_notice = True
            stuck.open()
        if (bring_up or {}).get('question') == len(polls):
            question = Popup(title='Question', content=Button(text='OK'), size_hint=(0.3, 0.3),
                             auto_dismiss=False)
            question.content.bind(on_release=lambda *_: (hits.append('question'), question.dismiss()))
            question.open()
        if bring_up is None or len(polls) > bring_up['clears_after']:
            return []
        return list(bring_up['owes'])
    # No notice is raised after bring-up unless a test raises one, so the
    # driver's quiet before step 1 is the test's to set, none by default.
    _driver_module._STARTUP_NOTICES_QUIET_S = (bring_up or {}).get('quiet_s', 0)
    if bring_up is not None and 'timeout_s' in bring_up:
        import ui.walk as _driver
        _driver._BRING_UP_TIMEOUT_S = bring_up['timeout_s']
    if bring_up is not None and 'opens_drawer' in bring_up:
        # What the app's bring-up does to the layer drawers: sets one open
        # in the frame the walk starts, its expand animation still to run.
        drawers.ids[bring_up['opens_drawer']].collapse = False
    walk = Walk(parse_walk(json.dumps(steps), source='fragment'), source='fragment',
                   bring_up_owes=bring_up_owes, in_flight=in_flight, simulation=_Simulation(),
                   shot_dir=pathlib.Path(shot_dir), stop_dir=pathlib.Path(shot_dir) / 'logs')
    walk.start()
    for _ in range(4000):
        EventLoop.idle()
        if walk.finished:
            break
    # A lane task the walk did not wait for still ends, so the result holds
    # its end time either way and a test compares, never asks whether.
    deadline = time.monotonic() + 10
    while lane.is_busy() and time.monotonic() < deadline:
        time.sleep(0.05)
    for p in [w for w in Window.children if isinstance(w, Popup)]:
        p.dismiss()
    for _ in range(10):
        EventLoop.idle()
    return {'outcome': walk.outcome, 'hits': list(hits), 'frames': dict(frames),
            'records': list(records), 'walk_lines': list(walk_lines), 'walk_times': dict(walk_times),
            'reads': walk.reads, 'shots': walk.shots, 'window_size': list(Window.size),
            'two_collapsed': drawers.ids.two.collapse, 'closes': len(closes), 'stops': len(stops),
            'polls': len(polls),
            'longest_tick_gap': max((b - a for a, b in zip(ticks, ticks[1:])), default=0.0)}

steps = json.loads(sys.argv[2])
bring_up = json.loads(sys.argv[4]) if len(sys.argv) > 4 and sys.argv[4] != 'null' else None
if len(sys.argv) > 5 and json.loads(sys.argv[5]).get('dialog_delivered_late'):
    file_dialogs.ScopeSession = _DeliveredLate
print('RESULT ' + json.dumps(run(steps, sys.argv[3], bring_up)))
lane.shutdown(wait=False)
"""


def _run(tmp_path, steps, bring_up=None, *, dialog_delivered_late=False):
    script = tmp_path / 'harness.py'
    script.write_text(_HARNESS)
    argv = [sys.executable, str(script), str(REPO), json.dumps(steps), str(tmp_path)]
    if bring_up is not None or dialog_delivered_late:
        argv.append(json.dumps(bring_up))
    if dialog_delivered_late:
        argv.append(json.dumps({'dialog_delivered_late': True}))
    r = subprocess.run(
        argv,
        capture_output=True,
        text=True,
        timeout=120,
    )
    lines = [line for line in r.stdout.splitlines() if line.startswith('RESULT ')]
    assert lines, f'harness produced no result (exit {r.returncode}):\n{r.stdout}\n{r.stderr}'
    return json.loads(lines[-1][len('RESULT ') :])


@pytest.mark.slow
def test_every_action_reaches_its_widget_as_a_touch_would(tmp_path):
    result = _run(
        tmp_path,
        [
            {'do': 'press', 'path': 'Panel/btn'},
            {'do': 'type', 'path': 'Panel/field', 'text': '12.5abc'},
            {'do': 'press', 'path': 'Panel/deep'},
            {'do': 'press', 'path': 'Panel/relbtn'},
            {'do': 'press', 'path': 'Layers/a/go'},
            {'do': 'press', 'path': 'Layers/b/go'},
            {'do': 'press', 'path': 'Drawers/two'},
            {'do': 'answer', 'button': 'OK', 'optional': True, 'timeout_s': 0.5},
            {'do': 'press', 'path': 'Panel/popbtn'},
            {'do': 'answer', 'button': 'OK'},
            {'do': 'select', 'path': 'Panel/spin', 'value': '3x3'},
            {'do': 'choose', 'path': 'Panel/filebtn', 'file': '/tmp/walk.tsv'},
            {'do': 'read', 'path': 'Panel/field', 'props': ['text', 'disabled']},
            {'do': 'shot', 'name': 'after'},
        ],
    )
    assert result['outcome'] == 'done', result
    assert result['hits'] == [
        'btn',
        'commit 12.5',
        'deep',
        'rel',
        'a',
        'b',
        'ok',
        'spin 3x3',
        'file /tmp/walk.tsv',
    ], result
    assert any(r.strip() == 'SELECT DRAWER two' for r in result['records']), result['records']
    assert any(r.startswith('WALK SCRIPTED fragment') for r in result['records']), result['records']
    # An optional answer no popup asked for says so once, and claims no press.
    step_8 = [line for line in result['walk_lines'] if ' step 8 ' in line]
    assert step_8 == ['[WALK      ] step 8 answer OK: no popup asked; optional, nothing pressed'], (
        step_8
    )
    assert result['reads'] == [
        {'step': 13, 'path': 'Panel/field', 'props': {'text': '12.5', 'disabled': False}}
    ]
    assert result['shots'] == [str(tmp_path / 'after.png')], result
    assert (tmp_path / 'after.png').is_file()


@pytest.mark.slow
def test_a_control_shown_only_while_the_mouse_moves_is_pressed_and_pictured(tmp_path):
    """A person moves the mouse to a control before pressing it, so the walk does too.

    The camera toolbar shows only while the mouse moves; a press or picture
    of it with no move would find it hidden. The second press and the
    picture find the mouse already on it, and still move it; a picture of
    the whole window moves it too, so it shows the window as it is used.
    """
    result = _run(
        tmp_path,
        [
            {'do': 'press', 'path': 'Panel/restbtn'},
            {'do': 'press', 'path': 'Panel/restbtn'},
            {'do': 'shot', 'name': 'rest', 'path': 'Panel/restbtn'},
            {'do': 'press', 'path': 'Panel/restbtn'},
            {'do': 'shot', 'name': 'window'},
            {'do': 'read', 'path': 'Panel/restbtn', 'props': ['opacity']},
        ],
    )
    assert result['outcome'] == 'done', result
    assert result['hits'] == ['rest', 'rest', 'rest'], result
    assert result['reads'][0]['props'] == {'opacity': 1}, result


@pytest.mark.slow
def test_a_choose_ends_once_the_chosen_path_has_reached_the_window(tmp_path):
    # The dialog takes the scripted answer at the press, and its path reaches
    # the window only when the UI thread runs the delivery, here late: the
    # walk's last step ends after it, so the file is in the result.
    result = _run(
        tmp_path,
        [{'do': 'choose', 'path': 'Panel/filebtn', 'file': '/tmp/walk.tsv'}],
        dialog_delivered_late=True,
    )
    assert result['outcome'] == 'done', result
    assert result['hits'] == ['file /tmp/walk.tsv'], result


@pytest.mark.slow
def test_a_press_inside_a_view_it_is_already_in_scrolls_nothing(tmp_path):
    """A person clicks what they can see without scrolling, so a walk's press does too.

    Kivy's ``scroll_to`` moves content shorter than its view to the view's
    bottom even when the target is already in view, so a press that always
    scrolled showed a walk's shot a layout no person sees.
    """
    result = _run(
        tmp_path,
        [
            {'do': 'press', 'path': 'Panel/shallow'},
            {'do': 'read', 'path': 'Panel/short', 'props': ['scroll_y']},
        ],
    )
    assert result['outcome'] == 'done', result
    assert result['hits'] == ['shallow'], result
    assert result['reads'] == [{'step': 2, 'path': 'Panel/short', 'props': {'scroll_y': 1.0}}], (
        result
    )


@pytest.mark.slow
def test_a_read_of_a_property_named_like_the_record_keeps_both(tmp_path):
    """A slider's ``step`` is read as the slider's, and the walk's step number survives it.

    The walk's own keys and the control's properties share no namespace, so a
    property named ``step`` or ``path`` cannot overwrite the record's.
    """
    result = _run(
        tmp_path,
        [
            {'do': 'press', 'path': 'Panel/btn'},
            {'do': 'read', 'path': 'Panel/slider', 'props': ['step', 'min', 'max']},
        ],
    )

    assert result['outcome'] == 'done', result
    assert result['reads'] == [
        {'step': 2, 'path': 'Panel/slider', 'props': {'step': 1, 'min': 1, 'max': 100}}
    ], result


@pytest.mark.slow
def test_an_uncommitted_entry_commits_in_the_frame_of_the_next_press(tmp_path):
    result = _run(
        tmp_path,
        [
            {'do': 'type', 'path': 'Panel/field', 'text': '7', 'commit': False},
            {'do': 'press', 'path': 'Panel/btn'},
        ],
    )
    assert result['outcome'] == 'done', result
    assert result['hits'] == ['commit 7', 'btn'], result
    assert result['frames']['commit'] == result['frames']['btn'], result


@pytest.mark.slow
def test_a_name_with_two_live_widgets_stops_the_walk(tmp_path):
    result = _run(
        tmp_path, [{'do': 'press', 'path': 'Layer/go'}, {'do': 'press', 'path': 'Panel/btn'}]
    )
    assert result['outcome'].startswith('stopped at step 1'), result
    assert '2 live widgets' in result['outcome'], result
    assert result['hits'] == [], result


@pytest.mark.slow
def test_a_press_inside_a_collapsed_drawer_stops_and_opens_nothing(tmp_path):
    result = _run(tmp_path, [{'do': 'press', 'path': 'Drawers/hidden'}])
    assert result['outcome'].startswith('stopped at step 1'), result
    assert 'collapsed' in result['outcome'], result
    assert result['two_collapsed'] is True, result
    assert not any('SELECT' in r for r in result['records']), result['records']


@pytest.mark.slow
@pytest.mark.parametrize(
    ('step', 'says'),
    [
        ({'do': 'type', 'path': 'Panel/shut_field', 'text': '5'}, 'Panel/shut_field is not shown'),
        ({'do': 'type', 'path': 'Panel/gone_field', 'text': '5'}, 'Panel/gone_field is not shown'),
        ({'do': 'type', 'path': 'Panel/offfield', 'text': '5'}, 'Panel/offfield is disabled'),
        ({'do': 'press', 'path': 'Panel/shut_btn'}, 'Panel/shut_btn is not shown'),
        ({'do': 'press', 'path': 'Panel/gone_btn'}, 'Panel/gone_btn is not shown'),
        ({'do': 'press', 'path': 'Panel/offbtn'}, 'Panel/offbtn is disabled'),
    ],
)
def test_a_type_or_press_on_a_control_no_person_can_use_stops_and_does_nothing(
    tmp_path, step, says
):
    """A person cannot type into, or press, a control the screen hides or greys out.

    So the walk stops there, naming it, rather than log a step the app never
    took: a type into a disabled box logged done and stored nothing, a type
    into a hidden one stored text no person could have typed, and a press
    fired a hidden button.
    """
    # parametrize-justified: each stop ends its walk, so each case is its own run.
    result = _run(tmp_path, [step, {'do': 'press', 'path': 'Panel/btn'}])

    assert result['outcome'].startswith('stopped at step 1'), result
    assert says in result['outcome'], result
    assert result['hits'] == [], result


@pytest.mark.slow
def test_a_press_under_an_open_modal_stops(tmp_path):
    result = _run(
        tmp_path, [{'do': 'press', 'path': 'Panel/modalbtn'}, {'do': 'press', 'path': 'Panel/btn'}]
    )
    assert result['outcome'].startswith('stopped at step 2'), result
    assert 'popup' in result['outcome'], result
    assert 'btn' not in result['hits'], result


@pytest.mark.slow
def test_the_popup_on_top_is_the_one_answered(tmp_path):
    result = _run(
        tmp_path,
        [
            {'do': 'press', 'path': 'Panel/stackbtn'},
            {'do': 'press', 'path': 'Popup/Button[text=inner]'},
            {'do': 'answer', 'button': 'OK'},
        ],
    )
    assert result['outcome'] == 'done', result
    assert result['hits'] == ['ok'], result


@pytest.mark.slow
def test_two_popups_with_the_same_button_are_answered_top_first(tmp_path):
    """A person can touch only the popup on top, so an answer is that one's,
    and the next answer is the one under it."""
    result = _run(
        tmp_path,
        [
            {'do': 'press', 'path': 'Panel/twobtn'},
            {'do': 'answer', 'button': 'OK'},
            {'do': 'answer', 'button': 'OK'},
        ],
    )
    assert result['outcome'] == 'done', result
    assert result['hits'] == ['ok LED', 'ok Camera'], result


@pytest.mark.slow
def test_an_answer_the_popup_on_top_lacks_stops_naming_that_popup(tmp_path):
    result = _run(
        tmp_path,
        [
            {'do': 'press', 'path': 'Panel/stackbtn'},
            {'do': 'answer', 'button': 'OK', 'timeout_s': 0.5},
        ],
    )
    assert result['outcome'].startswith('stopped at step 2'), result
    assert "the popup on top ('Outer') has no 'OK' button" in result['outcome'], result


@pytest.mark.slow
def test_a_popup_closing_as_another_opens_is_not_answered(tmp_path):
    """A dismissed popup stays on the window while it fades; the answer is
    the one still open, as a person sees only it."""
    result = _run(
        tmp_path,
        [
            {'do': 'press', 'path': 'Panel/handbtn'},
            # Holds the UI thread past the handover, so the answer's first
            # look comes with the closed popup still fading.
            {'do': 'hold', 'seconds': 0.5},
            {'do': 'answer', 'button': 'OK'},
        ],
    )

    assert result['outcome'] == 'done', result
    assert result['hits'] == ['ok Saved'], result


@pytest.mark.slow
def test_a_popup_opened_while_an_answer_waits_is_the_one_answered(tmp_path):
    """The touch lands on whichever popup is on top when it is sent, as a
    person's would, so the answer is that one's, and the one under it waits
    for the next answer."""
    result = _run(
        tmp_path,
        [
            {'do': 'press', 'path': 'Panel/latebtn'},
            {'do': 'answer', 'button': 'OK'},
            {'do': 'answer', 'button': 'OK'},
        ],
    )

    assert result['outcome'] == 'done', result
    assert result['hits'] == ['ok Second', 'ok First'], result


@pytest.mark.slow
def test_a_spinner_inside_a_popup_takes_its_pick(tmp_path):
    """The option list is on the window, not in the popup; it is the popup's
    spinner's list, so a pick from it is inside the popup on top."""
    result = _run(
        tmp_path,
        [
            {'do': 'press', 'path': 'Panel/spinpopbtn'},
            {'do': 'select', 'path': 'Popup/Spinner[text=a]', 'value': 'b'},
        ],
    )
    assert result['outcome'] == 'done', result
    assert result['hits'] == ['popspin b'], result


@pytest.mark.slow
def test_a_missing_control_stops_the_walk_and_no_later_step_runs(tmp_path):
    result = _run(
        tmp_path, [{'do': 'press', 'path': 'Panel/nosuch'}, {'do': 'press', 'path': 'Panel/btn'}]
    )
    assert result['outcome'].startswith('stopped at step 1'), result
    assert 'nosuch' in result['outcome'], result
    assert result['hits'] == [], result


@pytest.mark.slow
def test_a_required_popup_that_never_comes_stops_the_walk(tmp_path):
    result = _run(tmp_path, [{'do': 'answer', 'button': 'OK', 'timeout_s': 0.5}])
    assert result['outcome'].startswith('stopped at step 1'), result


@pytest.mark.parametrize(
    'args, simulate, says',
    [
        (['--walk={inject}'], False, "step 2: 'inject' needs --simulate"),
        (['--walk={walk}', '--walk={walk}'], True, 'give --walk once'),
        (['--walk={bad}'], True, 'unknown action'),
    ],
)
def test_the_flag_is_refused_and_taken_out_of_argv(tmp_path, args, simulate, says):
    from _lumascope.modules.walk_file import WalkFileError, take_walk_flag

    walk = tmp_path / 'walk.json'
    walk.write_text(json.dumps([{'do': 'press', 'path': 'Panel/btn'}]))
    bad = tmp_path / 'bad.json'
    bad.write_text(json.dumps([{'do': 'dance'}]))
    inject = tmp_path / 'inject.json'
    inject.write_text(
        json.dumps(
            [
                {'do': 'press', 'path': 'Panel/btn'},
                {'do': 'inject', 'fault': 'unplug', 'args': {'board': 'led'}},
            ]
        )
    )
    argv = [
        'lumaviewpro.py',
        *[a.format(walk=walk, bad=bad, inject=inject) for a in args],
        '--other',
    ]
    with pytest.raises(WalkFileError, match=__import__('re').escape(says)):
        take_walk_flag(argv, simulate=simulate, needs=_NEEDS)
    assert argv == ['lumaviewpro.py', '--other']


def test_the_flag_gives_the_walk_and_leaves_argv_for_kivy(tmp_path):
    from _lumascope.modules.walk_file import take_walk_flag

    walk = tmp_path / 'walk.json'
    walk.write_text(json.dumps([{'do': 'quit'}]))
    argv = ['lumaviewpro.py', f'--walk={walk}']
    assert take_walk_flag(argv, simulate=True, needs=_NEEDS) == (walk.resolve(), [{'do': 'quit'}])
    assert argv == ['lumaviewpro.py']
    assert take_walk_flag(argv, simulate=True, needs=_NEEDS) is None


def test_a_walk_that_injects_nothing_is_taken_for_a_real_scope(tmp_path):
    from _lumascope.modules.walk_file import take_walk_flag

    walk = tmp_path / 'walk.json'
    walk.write_text(json.dumps([{'do': 'press', 'path': 'Panel/btn'}, {'do': 'quit'}]))
    argv = ['lumaviewpro.py', f'--walk={walk}']
    assert take_walk_flag(argv, simulate=False, needs=_NEEDS) == (
        walk.resolve(),
        [{'do': 'press', 'path': 'Panel/btn'}, {'do': 'quit'}],
    )
    assert argv == ['lumaviewpro.py']


def test_a_walk_without_the_development_requirements_is_refused_before_kivy(tmp_path):
    # The install scripts' venv holds requirements.txt only, and the driver's
    # touches import pytest through kivy.tests; the child runs as that venv
    # does, with pytest not importable, so the refusal is the flag's, not a
    # traceback from the driver's import after bring-up.
    walk = tmp_path / 'walk.json'
    walk.write_text(json.dumps([{'do': 'quit'}]))
    r = subprocess.run(
        [
            sys.executable,
            '-c',
            "import sys; sys.modules['pytest'] = None; "
            'from _lumascope.modules.walk_file import WalkFileError, take_walk_flag\n'
            'try:\n'
            f'    argv = ["lumaviewpro.py", "--walk={walk}"]\n'
            f'    take_walk_flag(argv, simulate=True, needs={_NEEDS})\n'
            'except WalkFileError as e:\n'
            '    print(e)',
        ],
        cwd=REPO,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert r.returncode == 0, r.stderr
    assert r.stdout.strip() == (
        '--walk needs the development requirements: pip install -r requirements-dev.txt'
    ), r.stdout


def test_reading_the_flag_imports_no_kivy():
    # lumaviewpro.py reads the flag before Kivy is imported, so a refusal
    # exits before a window opens.
    r = subprocess.run(
        [
            sys.executable,
            '-c',
            'import sys; import _lumascope.modules.walk_file; '
            "print(sorted(m for m in sys.modules if m.split('.')[0] == 'kivy'))",
        ],
        cwd=REPO,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert r.returncode == 0, r.stderr
    assert r.stdout.strip() == '[]', r.stdout


def test_the_walk_file_parser_names_each_defect():
    from _lumascope.modules.walk_file import WalkFileError, parse_walk

    for text, says in [
        ('{}', 'a list of steps'),
        ('[{"do": "press"}]', "step 1: 'press' needs path"),
        ('[{"do": "press", "path": "a", "colour": 1}]', "step 1: unknown key 'colour'"),
        ('[{"do": "choose", "path": "a"}]', "step 1: 'choose' needs file or cancel"),
        ('[{"do": "read", "path": "a", "props": "text"}]', 'props'),
        ('[{"do": "quit"}, {"do": "wait"}]', 'step 1: quit ends a walk'),
        (
            '[{"do": "wait"}, {"do": "keep_startup_notices"}]',
            'step 2: keep_startup_notices says what happens before step 1',
        ),
        ('[{"do": "hold"}]', "step 1: 'hold' needs seconds"),
        ('[{"do": "hold", "seconds": -1}]', 'seconds is a finite number of seconds'),
        ('[{"do": "hold", "seconds": Infinity}]', 'seconds is a finite number of seconds'),
        ('[{"do": "hold", "seconds": true}]', 'seconds is a finite number of seconds'),
        ('[{"do": "wait", "timeout_s": Infinity}]', 'timeout_s is a finite number of seconds'),
        ('[{"do": "press", "path": "a", "settle_s": true}]', 'settle_s is a finite number'),
        ('[{"do": "inject"}]', "step 1: 'inject' needs fault"),
        ('[{"do": "inject", "fault": "nosuch"}]', "unknown fault 'nosuch' (one of answer_model, "),
        # A read, and a member kept off the wire, are not faults a walk injects.
        ('[{"do": "inject", "fault": "injected"}]', "unknown fault 'injected'"),
        (
            '[{"do": "inject", "fault": "exposed_under", "args": {"frame": 1}}]',
            "unknown fault 'exposed_under'",
        ),
        ('[{"do": "inject", "fault": "unplug", "args": ["led"]}]', 'args is an object'),
        (
            '[{"do": "inject", "fault": "remove_camera", "args": {"extra": 1}}]',
            "unknown argument 'extra' for 'remove_camera'",
        ),
        ('[{"do": "inject", "fault": "unplug"}]', "'unplug' needs board"),
        # A shot replaces what is at its name, so a second of the same file
        # would silently take the first one's place.
        (
            '[{"do": "shot", "name": "a"}, {"do": "shot", "name": "figs/../a"}]',
            "step 2: shot 'figs/../a' writes the file step 1 writes",
        ),
        ('[{"do": "shot", "name": "a", "path": 3}]', 'path is text'),
    ]:
        with pytest.raises(WalkFileError, match=__import__('re').escape(says)):
            parse_walk(text, source='w.json')
    with pytest.raises(json.JSONDecodeError):
        parse_walk('not json', source='w.json')
    parse_walk(
        '[{"do": "hold", "seconds": 0.5}, {"do": "inject", "fault": "remove_camera"},'
        ' {"do": "inject", "fault": "unplug", "args": {"board": "led"}}]',
        source='w.json',
    )


@pytest.mark.slow
def test_a_hold_runs_nothing_on_the_ui_thread_for_its_seconds(tmp_path):
    # A held thread as a stall makes one: the clock's own ticks stop for the
    # whole hold, not just the walk's next step.
    result = _run(tmp_path, [{'do': 'hold', 'seconds': 0.5}])
    assert result['outcome'] == 'done', result
    assert result['longest_tick_gap'] >= 0.5, result
    assert any(line.endswith('hold: held the UI thread 0.5 s') for line in result['walk_lines']), (
        result['walk_lines']
    )


@pytest.mark.slow
def test_an_inject_calls_its_fault_and_a_refused_one_stops_the_walk(tmp_path):
    result = _run(tmp_path, [{'do': 'inject', 'fault': 'unplug', 'args': {'board': 'led'}}])
    assert (result['outcome'], result['hits']) == ('done', ['unplug led']), result
    stopped = _run(
        tmp_path,
        [
            {'do': 'inject', 'fault': 'unplug', 'args': {'board': 'camera'}},
            {'do': 'press', 'path': 'Panel/a'},
        ],
    )
    assert stopped['outcome'].startswith('stopped at step 1 (inject unplug): board '), stopped
    assert stopped['hits'] == [], stopped


@pytest.mark.slow
def test_a_walk_ending_in_quit_stops_the_app_when_it_stops_early(tmp_path):
    # Nobody is at the screen for such a walk; an LVP left open blocks every
    # other sim launch. The stop is recorded first, and a picture kept.
    result = _run(tmp_path, [{'do': 'press', 'path': 'Panel/nosuch'}, {'do': 'quit'}])
    assert result['outcome'].startswith('stopped at step 1'), result
    assert (result['stops'], result['closes']) == (1, 0), result
    # Beside the log that names it, not beside the walk, whose folder may be
    # the repo's manual.
    assert result['shots'] == [str(tmp_path / 'logs' / 'stopped_at_step_1.png')], result
    assert (tmp_path / 'logs' / 'stopped_at_step_1.png').is_file()


@pytest.mark.slow
def test_a_walk_not_ending_in_quit_leaves_the_app_open_when_it_stops(tmp_path):
    result = _run(tmp_path, [{'do': 'press', 'path': 'Panel/nosuch'}, {'do': 'wait'}])
    assert result['outcome'].startswith('stopped at step 1'), result
    assert (result['stops'], result['closes']) == (0, 0), result
    assert result['shots'] == [], result


@pytest.mark.slow
def test_a_walk_ending_in_quit_stops_the_app_as_a_platform_quit_does(tmp_path):
    # Not through the window's close gate: with work live it asks, and nobody
    # is there to answer.
    result = _run(tmp_path, [{'do': 'press', 'path': 'Panel/btn'}, {'do': 'quit'}])
    assert result['outcome'] == 'done', result
    assert (result['stops'], result['closes']) == (1, 0), result
    assert result['shots'] == [], result


@pytest.mark.slow
def test_close_presses_the_windows_x_and_later_steps_run(tmp_path):
    # The gate asks; later steps answer it. Done, the app closes itself.
    result = _run(tmp_path, [{'do': 'close'}, {'do': 'press', 'path': 'Panel/btn'}])
    assert result['outcome'] == 'done', result
    assert (result['closes'], result['stops']) == (1, 0), result
    assert result['hits'] == ['btn'], result


@pytest.mark.slow
def test_a_walk_that_presses_close_stops_the_app_when_it_stops(tmp_path):
    # Nobody is at the screen: a stop after the close does not leave the app
    # open behind the confirm nobody answered.
    result = _run(tmp_path, [{'do': 'close'}, {'do': 'press', 'path': 'Panel/nosuch'}])
    assert result['outcome'].startswith('stopped at step 2'), result
    assert (result['closes'], result['stops']) == (1, 1), result


@pytest.mark.slow
def test_step_1_waits_until_bring_up_owes_nothing(tmp_path):
    """The app's ready flag is a timer; the walk waits on bring-up's facts."""
    result = _run(
        tmp_path,
        [{'do': 'press', 'path': 'Panel/btn'}],
        bring_up={'owes': ['a displayed frame'], 'clears_after': 5},
    )
    assert result['outcome'] == 'done', result
    assert result['hits'] == ['btn'], result
    assert result['polls'] > 5, result


@pytest.mark.slow
def test_bring_ups_notices_are_pressed_ok_before_step_1(tmp_path):
    """A notice bring-up raises, before it finishes or in the quiet after,
    never stops step 1: the walk presses its OK and says so (about 14 walks
    in December stopped at the host reading's notice)."""
    caution = 'Caution: This PC May Slow LumaViewPro'
    result = _run(
        tmp_path,
        [{'do': 'press', 'path': 'Panel/btn'}],
        bring_up={
            'owes': ['a displayed frame'],
            'clears_after': 2,
            'notices': {'1': caution, '5': 'Set at the hardware limit'},
            'quiet_s': 1.0,
        },
    )
    assert result['outcome'] == 'done', result
    assert result['hits'] == ['btn'], result
    for title in (caution, 'Set at the hardware limit'):
        assert f'POPUP_RESPONSE OK | {title}' in result['records'], result['records']
        assert (
            f'[WALK      ] before step 1: pressed OK on the notice {title!r}'
            in result['walk_lines']
        ), result['walk_lines']
    assert result['records'][0].startswith('WALK SCRIPTED fragment'), result['records']


@pytest.mark.slow
def test_a_question_bring_up_raises_is_left_for_the_walks_steps(tmp_path):
    result = _run(
        tmp_path,
        [{'do': 'answer', 'button': 'OK'}, {'do': 'press', 'path': 'Panel/btn'}],
        bring_up={'owes': [], 'clears_after': 0, 'question': 1, 'quiet_s': 0.3},
    )
    assert result['outcome'] == 'done', result
    assert result['hits'] == ['question', 'btn'], result
    assert not [line for line in result['walk_lines'] if 'before step 1' in line], result


@pytest.mark.slow
def test_a_walk_that_keeps_startup_notices_answers_them_by_step(tmp_path):
    result = _run(
        tmp_path,
        [
            {'do': 'keep_startup_notices'},
            {'do': 'shot', 'name': 'the_notice'},
            {'do': 'answer', 'button': 'OK'},
            {'do': 'press', 'path': 'Panel/btn'},
        ],
        bring_up={'owes': [], 'clears_after': 0, 'notices': {'1': 'Caution'}, 'quiet_s': 0.3},
    )
    assert result['outcome'] == 'done', result
    assert result['hits'] == ['btn'], result
    assert not [line for line in result['walk_lines'] if 'before step 1' in line], result
    assert '[WALK      ] step 3 answer OK: done' in result['walk_lines'], result['walk_lines']
    assert 'POPUP_RESPONSE OK | Caution' in result['records'], result['records']


@pytest.mark.slow
def test_notices_that_never_stop_opening_stop_the_walk_before_step_1(tmp_path):
    result = _run(
        tmp_path,
        [{'do': 'press', 'path': 'Panel/btn'}],
        bring_up={
            'owes': [],
            'clears_after': 0,
            'notices_every_poll': True,
            'quiet_s': 0.5,
            'timeout_s': 1.0,
        },
    )
    assert result['outcome'] == 'stopped before step 1: notices kept opening for 1 s', result
    assert result['hits'] == [], result


@pytest.mark.slow
def test_a_notice_its_ok_does_not_close_stops_the_walk_before_step_1(tmp_path):
    result = _run(
        tmp_path,
        [{'do': 'press', 'path': 'Panel/btn'}],
        bring_up={'owes': [], 'clears_after': 0, 'stuck_notice': 1, 'timeout_s': 1.0},
    )
    assert result['outcome'] == (
        "stopped before step 1: the notice 'Stuck' was still open after 1 s"
    ), result
    assert result['hits'] == [], result


@pytest.mark.slow
def test_a_bring_up_that_never_finishes_stops_the_walk_before_step_1(tmp_path):
    result = _run(
        tmp_path,
        [{'do': 'press', 'path': 'Panel/btn'}],
        bring_up={
            'owes': ['the saved protocol load', 'a displayed frame'],
            'clears_after': 10**9,
            'timeout_s': 0.5,
        },
    )
    assert result['outcome'] == (
        'stopped before step 1: bring-up did not finish within 0.5 s; '
        'still owed: the saved protocol load, a displayed frame'
    ), result
    assert result['hits'] == [], result


@pytest.mark.slow
def test_a_wait_holds_while_a_lane_works_and_names_it_at_the_timeout(tmp_path):
    """A ``wait`` ends when nothing a gesture started is in flight, so the
    read after it sees the state after the work (primary, 2026-10-13: a
    turret pick's 6 s move on the IO lane, the wait back in 0.3 s and the
    reads showing the slot from before it); a ``wait`` that times out names
    the lane and its task. The lane is a real one; the task's end is wall
    time the harness records, and the read's time is its log record's."""
    result = _run(
        tmp_path,
        [
            {'do': 'press', 'path': 'Panel/busybtn'},
            {'do': 'wait'},
            {'do': 'read', 'path': 'Panel/field', 'props': ['text']},
        ],
    )
    assert result['outcome'] == 'done', result
    read_line = next(line for line in result['walk_lines'] if ' step 3 read ' in line)
    assert result['walk_times'][read_line] > result['frames']['busy_end'], (
        'the read ran before the lane task ended',
        result['walk_times'][read_line] - result['frames']['busy_end'],
    )
    stopped = _run(
        tmp_path, [{'do': 'press', 'path': 'Panel/longbtn'}, {'do': 'wait', 'timeout_s': 1}]
    )
    assert re.fullmatch(
        r'stopped at step 2 \(wait\): still in flight after 1 s: the IO lane \(busy \ds in flight\)',
        stopped['outcome'],
    ), stopped['outcome']


@pytest.mark.slow
def test_a_wait_stops_at_once_at_a_popup_that_waits_for_a_person(tmp_path):
    """A refusal or a question is answered by nobody but a person, so a
    ``wait`` behind one stops the walk in the next press's words, not at its
    timeout (Eric, 2026-10-08: "No Steps" held a walk until the app was
    closed, "Not Enough Channels" held one for its 180 s)."""
    result = _run(tmp_path, [{'do': 'press', 'path': 'Panel/modalbtn'}, {'do': 'wait'}])

    assert result['outcome'] == (
        "stopped at step 2 (wait): a popup is open ('Busy'); answer it first"
    ), result
    started = next(t for line, t in result['walk_times'].items() if ' step 1 ' in line)
    stopped = next(t for line, t in result['walk_times'].items() if 'stopped at step 2' in line)
    assert stopped - started < 5.0, 'the wait held behind the popup'


@pytest.mark.slow
def test_a_wait_after_a_press_that_closed_a_popup_runs_on(tmp_path):
    """The popup a press inside it dismissed fades before it leaves the
    window; it asks nothing, so the wait after it runs on, once it is gone."""
    result = _run(
        tmp_path,
        [
            {'do': 'press', 'path': 'Panel/popbtn'},
            {'do': 'press', 'path': 'Popup/Button[text=OK]', 'settle_s': 0},
            {'do': 'wait'},
        ],
    )

    assert result['outcome'] == 'done', result
    assert result['hits'] == ['ok'], result
    waited = next(t for line, t in result['walk_times'].items() if ' step 3 ' in line)
    assert waited >= result['frames']['notice_gone'], 'the wait ended while the popup faded'


@pytest.mark.slow
def test_a_shot_writes_exactly_its_name_replacing_what_is_there(tmp_path):
    """A re-run re-takes a manual's figure in place: the name is the file, never a counted copy."""
    figures = tmp_path / 'figs'
    figures.mkdir()
    (figures / 'after.png').write_bytes(b'the figure from an earlier run')
    result = _run(tmp_path, [{'do': 'shot', 'name': 'figs/after'}])

    assert result['outcome'] == 'done', result
    assert result['shots'] == [str(figures / 'after.png')], result
    assert [f.name for f in figures.iterdir()] == ['after.png']
    width, height = result['window_size']
    assert cv2.imread(str(figures / 'after.png')).shape == (height, width, 3)


@pytest.mark.slow
def test_a_shot_into_a_folder_that_is_not_there_stops_naming_it(tmp_path):
    result = _run(tmp_path, [{'do': 'shot', 'name': 'nosuch/after'}])

    assert result['outcome'].startswith('stopped at step 1'), result
    assert f'no folder {tmp_path / "nosuch"}' in result['outcome'], result
    assert result['shots'] == [], result


@pytest.mark.slow
def test_a_shot_of_a_control_is_the_screen_inside_its_bounds(tmp_path):
    """The crop is what the window showed there, not a redraw of the control alone."""
    result = _run(
        tmp_path,
        [
            {'do': 'read', 'path': 'Panel/btn', 'props': ['x', 'y', 'width', 'height']},
            {'do': 'shot', 'name': 'window'},
            {'do': 'shot', 'name': 'btn', 'path': 'Panel/btn'},
        ],
    )

    assert result['outcome'] == 'done', result
    bounds = result['reads'][0]['props']
    # The fragment's Panel fills the window, so the button's coordinates are the window's.
    left, bottom = round(bounds['x']), round(bounds['y'])
    right, top = left + round(bounds['width']), bottom + round(bounds['height'])
    height = result['window_size'][1]
    window = cv2.imread(str(tmp_path / 'window.png'))
    crop = cv2.imread(str(tmp_path / 'btn.png'))
    assert crop.shape == (top - bottom, right - left, 3)
    assert (crop == window[height - top : height - bottom, left:right]).all()


@pytest.mark.slow
def test_a_shot_of_a_control_ends_a_margin_below_its_last_drawn_row(tmp_path):
    """A drawer taller than what it draws is pictured to a margin below it, not to its bottom.

    Only rows come off the bottom; the width stays the control's, so drawers
    of one width print at one scale.
    """
    result = _run(
        tmp_path,
        [
            {'do': 'read', 'path': 'Panel/sheet', 'props': ['x', 'y', 'width', 'height']},
            {'do': 'shot', 'name': 'window'},
            {'do': 'shot', 'name': 'sheet', 'path': 'Panel/sheet'},
        ],
    )

    assert result['outcome'] == 'done', result
    bounds = result['reads'][0]['props']
    left, bottom = round(bounds['x']), round(bounds['y'])
    right, top = left + round(bounds['width']), bottom + round(bounds['height'])
    height = result['window_size'][1]
    window = cv2.imread(str(tmp_path / 'window.png'))
    crop = cv2.imread(str(tmp_path / 'sheet.png'))
    on_screen = window[height - top : height - bottom, left:right]
    rows = crop.shape[0]
    assert crop.shape[1] == right - left
    assert (crop == on_screen[:rows]).all()
    background = on_screen[-1, 0]
    drawn = [(row == background).all() for row in on_screen].index(True)
    # Some background stays under what is drawn, and less than the sheet has.
    assert drawn < rows < len(on_screen), (drawn, rows, len(on_screen))


@pytest.mark.slow
@pytest.mark.parametrize(
    ('path', 'says'),
    [
        ('Drawers/hidden', "inside the collapsed drawer 'two'"),
        ('Panel/edgebtn', 'not wholly inside the window'),
        ('Panel/deep', 'not wholly in view in its scroll view'),
    ],
)
def test_a_shot_of_a_control_the_screen_does_not_wholly_show_stops_and_writes_nothing(
    tmp_path, path, says
):
    # parametrize-justified: three refusals, each its own check in the step.
    result = _run(tmp_path, [{'do': 'shot', 'name': 'part', 'path': path}])

    assert result['outcome'].startswith('stopped at step 1'), result
    assert says in result['outcome'], result
    assert not (tmp_path / 'part.png').exists()


@pytest.mark.slow
def test_a_picture_waits_for_a_closing_popup_to_leave(tmp_path):
    """A popup fading out is neither its open nor its closed state, so a
    picture taken while one fades waits until it has left the window."""
    result = _run(
        tmp_path,
        [
            {'do': 'press', 'path': 'Panel/handbtn'},
            {'do': 'hold', 'seconds': 0.5},
            {'do': 'shot', 'name': 'handover'},
        ],
    )

    assert result['outcome'] == 'done', result
    pictured = next(t for line, t in result['walk_times'].items() if ' step 3 picture ' in line)
    # No time is recorded when the walk ended with the popup still fading.
    gone = result['frames'].get('saving_gone')
    assert gone is not None and pictured >= gone, 'the picture caught the fading popup'


@pytest.mark.slow
def test_a_wait_holds_for_a_progress_popup_until_it_closes_itself(tmp_path):
    result = _run(
        tmp_path,
        [
            {'do': 'press', 'path': 'Panel/progbtn'},
            {'do': 'wait'},
            {'do': 'read', 'path': 'Panel/field', 'props': ['text']},
        ],
    )

    assert result['outcome'] == 'done', result
    read_line = next(line for line in result['walk_lines'] if ' step 3 read ' in line)
    assert result['walk_times'][read_line] > result['frames']['progress_closed'], (
        'the read ran before the progress popup closed'
    )


@pytest.mark.slow
def test_a_press_waits_for_the_drawer_it_sits_in_to_settle(tmp_path):
    """Bring-up opens a drawer in the frame the walk starts; the first
    press went out while the drawer was still animating open and never
    reached its control (triage, 2026-10-05, LS850 sim)."""
    result = _run(
        tmp_path,
        [{'do': 'press', 'path': 'Drawers/hidden'}],
        bring_up={'owes': [], 'clears_after': 0, 'opens_drawer': 'two'},
    )
    assert result['outcome'] == 'done', result
    assert result['hits'] == ['hidden'], result
