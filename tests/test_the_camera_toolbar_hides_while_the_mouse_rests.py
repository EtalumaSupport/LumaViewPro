# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The camera toolbar shows while the mouse moves and hides once it rests.

The toolbar is drawn over the picture's bottom, where the scale bar and its
label are, so it covers them only while someone is reaching for it: any move
of the mouse over the window, or a touch, shows it; it hides a delay after
the last move, never while the mouse is on it, and never while a recording
or a composite runs, whose button is the way to stop it. A press where the
hidden row is shows it and presses nothing, since a see-through button still
takes a press; a lit STOP is shown on its own, and its press goes through.

``MainDisplay.toolbar_shown`` is the one store of whether it shows. The suite
mocks Kivy, so the window, the clock and the widgets are stand-ins by
design: the subject is the display's rule; the drawing is checked on the
simulator.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

import _lumascope.modules.app_context as _app_ctx
import ui.main_display as main_display
from ui.composite_capture import CompositeCapture

ROW = (300, 22, 445, 50)  # x, y, width, height
STOP = (700, 27, 40, 40)


class _Box:
    def __init__(self, rect, children=()):
        self.x, self.y, self.width, self.height = rect
        self.children = list(children)
        self.opacity = 1

    def collide_point(self, x, y):
        return self.x <= x <= self.x + self.width and self.y <= y <= self.y + self.height

    def to_widget(self, x, y):
        return x, y


class _Trigger:
    """The idle delay: fired by the test, never by wall time."""

    def __init__(self, callback):
        self.callback = callback
        self.pending = False

    def __call__(self):
        self.pending = True

    def cancel(self):
        self.pending = False

    def fire(self):
        assert self.pending, 'the idle delay was not running'
        self.pending = False
        self.callback(main_display.TOOLBAR_IDLE_S)


class _Window:
    def __init__(self):
        self.handlers = {}
        self.idle = None

    def create_trigger(self, callback, _delay):
        self.idle = _Trigger(callback)
        return self.idle

    def bind(self, **handlers):
        self.handlers.update(handlers)

    def move(self, x, y):
        self.handlers['mouse_pos'](self, (x, y))

    def leave(self):
        self.handlers['on_cursor_leave'](self)


@pytest.fixture
def window(monkeypatch):
    w = _Window()
    monkeypatch.setattr(main_display, 'Window', w)
    monkeypatch.setattr(main_display, 'Clock', SimpleNamespace(create_trigger=w.create_trigger))
    return w


@pytest.fixture
def recording(monkeypatch):
    controller = SimpleNamespace(is_recording=False)
    monkeypatch.setattr(
        _app_ctx, 'ctx', SimpleNamespace(session=SimpleNamespace(manual_recording=controller))
    )
    return controller


@pytest.fixture
def reached(monkeypatch):
    """The touches Kivy hands on to the display's children: a stand-in by design."""
    touches = []
    # The class the display inherits from: test files install their own Kivy
    # stand-ins, so it is read from the display, never from sys.modules.
    base = CompositeCapture.__bases__[0]
    monkeypatch.setattr(base, 'on_touch_down', lambda self, t: touches.append(t), raising=False)
    return touches


@pytest.fixture
def display(window, recording):
    d = main_display.MainDisplay(scope=None)
    stop = _Box(STOP)
    d.ids = {'toolbar_id': _Box(ROW, [stop, _Box((300, 27, 40, 40))]), 'stop_button_id': stop}
    d.something_to_stop = False
    d._composite_run = None
    return d


def _rested(display, window):
    """The mouse moved off the row, then rested for the delay."""
    window.move(100, 400)
    window.idle.fire()
    # Unlit, the kv hides STOP with the row.
    display.ids['stop_button_id'].opacity = 0


def test_a_move_shows_the_toolbar_and_rest_hides_it(display, window):
    _rested(display, window)
    assert display.toolbar_shown is False
    window.move(100, 401)
    assert display.toolbar_shown is True
    window.idle.fire()
    assert display.toolbar_shown is False


def test_it_stays_while_the_mouse_is_on_it_and_not_once_the_mouse_leaves_the_window(
    display, window
):
    window.move(320, 40)
    window.idle.fire()
    assert display.toolbar_shown is True
    window.leave()
    window.idle.fire()
    assert display.toolbar_shown is False


@pytest.mark.parametrize('work', ['recording', 'composite'])
def test_it_stays_while_a_recording_or_composite_runs(display, window, recording, work):
    if work == 'recording':
        recording.is_recording = True
    else:
        # The handle the composite button's start keeps: a stand-in by design,
        # whose liveness the engine answers in test_composite_starter.
        live = SimpleNamespace(is_live=True)
        display._composite_run = SimpleNamespace(progress=lambda: live)
    window.move(100, 400)
    window.idle.fire()
    assert display.toolbar_shown is True
    recording.is_recording = False
    display._composite_run = None
    window.idle.fire()
    assert display.toolbar_shown is False


@pytest.mark.parametrize('where', [(320, 40), (720, 45)], ids=['a button', 'an unlit STOP'])
def test_a_press_on_the_hidden_row_shows_it_and_presses_nothing(display, window, reached, where):
    _rested(display, window)
    press = SimpleNamespace(pos=where)
    assert display.on_touch_down(press) is True
    assert reached == []
    assert display.toolbar_shown is True
    display.ids['stop_button_id'].opacity = 1
    display.on_touch_down(press)
    assert reached == [press]


def test_a_lit_stop_is_pressed_while_the_rest_of_the_row_hides(display, window, reached):
    _rested(display, window)
    # Lit: the kv shows STOP while the rest of the row hides.
    display.ids['stop_button_id'].opacity = 1
    press = SimpleNamespace(pos=(720, 45))
    display.on_touch_down(press)
    assert reached == [press]


def test_a_press_off_the_hidden_row_goes_through_and_shows_it(display, window, reached):
    _rested(display, window)
    press = SimpleNamespace(pos=(100, 400))
    display.on_touch_down(press)
    assert reached == [press]
    assert display.toolbar_shown is True
