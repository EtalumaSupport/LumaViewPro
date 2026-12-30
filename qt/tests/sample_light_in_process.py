# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The light on the sample is what the person asked for, and the LED button says what it is.

Going to a protocol step, by the arrows or a pick in the table, lights the
step's channel while "LED on when stepping" is on and nothing while it is
off; so does Add, which goes to the step it made. The LED button is drawn from the LED at a run's end and at
another client's change. Freeze stops the picture and leaves the LED alone.

The real panels, session, lanes and simulated scope run, and the lit
channels are read from the scope's own LED readings. The module enters an
installation at import, so it runs in a pytest process of its own, started
by ``test_in_process_checks``.
"""

import qt.testing as testing  # before the API's first import, so its logs go to the installation

_INSTALLATION = testing.make_installation(prefix='lvp_qt_sample_light_')
testing.enter(_INSTALLATION)

import contextlib  # noqa: E402
import dataclasses  # noqa: E402
import threading  # noqa: E402
from concurrent.futures import Future  # noqa: E402

import pytest  # noqa: E402
from PySide6.QtCore import Qt  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402

from qt.tests.in_process import (  # noqa: E402
    drain_redraws,
    panel_context,
    pump_until,
    started_session,
)

# The two channels every protocol here has a step of: the one shown first, and another.
_SHOWN = 'BF'
_OTHER = 'Ex488'


@pytest.fixture(scope='module')
def started():
    with started_session(_INSTALLATION) as started:
        yield started


def _as_a_client(app, call):
    """Run ``call`` off the window's thread, as another client's request runs, while the loop runs; its answer."""
    answer: Future = Future()

    def body() -> None:
        try:
            answer.set_result(call())
        except BaseException as error:
            answer.set_exception(error)

    threading.Thread(target=body).start()
    pump_until(app, answer.done)
    return answer.result()


def _finish_requests(app, session) -> None:
    """Run the loop until every request sent so far, and any its redraw sent, has run and been drawn."""
    from _lumascope.modules.sequential_io_executor import IOTask

    # Twice: a redraw drawn after the first pass may have sent a request of its own.
    for _pass in range(2):
        for lane in (session.executor_bundle.worker_pool, session.io_executor):
            ran = threading.Event()
            lane.put(IOTask(action=ran.set))
            pump_until(app, ran.is_set)
        drain_redraws(app)


def _lit(session) -> set[str | None]:
    """The channel of every LED the scope has lit."""
    from _lumascope.modules.lumascope_api.illumination import LedState

    readings = session.scope.illumination.led_states
    return {reading.channel for reading in readings if reading.state is LedState.LIT}


@contextlib.contextmanager
def _led_changes(session):
    """Every LED change the scope tells while inside, as (channel, state): a light that came and went is here too."""
    changes: list[tuple] = []

    def heard(reading) -> None:
        changes.append((reading.channel, str(reading.state)))

    session.scope.illumination.add_led_listener(heard)
    try:
        yield changes
    finally:
        session.scope.illumination.remove_led_listener(heard)


@pytest.fixture
def scope_dark(started, tmp_path):
    """The started session homed, showing brightfield with every LED dark, both channels acquiring, a protocol just opened with a step of each."""
    from _lumascope.modules.acquire_mode import AcquireMode

    app, session = started

    def make_ready() -> None:
        motion = session.scope.motion
        if any(p.position_um is None for p in motion.axis_positions.values()):
            motion.home()
        session.scope.illumination.leds_off()
        session.show_channel(_SHOWN)
        for channel in session.channel_colors:
            acquires = AcquireMode.IMAGE if channel in (_SHOWN, _OTHER) else None
            session.set_channel_settings(channel, acquire=acquires)
        # Opened from a file, so no step of it is the one the last test went to.
        made = session.create_empty_protocol()
        session.add_step(made)
        session.open_protocol(session.save_protocol(made, tmp_path / 'two_channels.tsv'))

    _as_a_client(app, make_ready)
    assert [step.channel for step in session.shown_protocol.step_records] == [_SHOWN, _OTHER]
    assert _lit(session) == set()
    return app, session


@pytest.fixture
def editor(scope_dark):
    """The Protocol panel on the screen, over the ready session."""
    from qt.panels.protocol import ProtocolPanel

    app, session = scope_dark
    panel = ProtocolPanel(panel_context(session))
    panel.resize(500, 1200)
    panel.show()
    yield app, session, panel
    panel.close_panel()
    drain_redraws(app)
    panel.deleteLater()


@pytest.fixture
def drawer(scope_dark):
    """The Image Settings panel on the screen, over the ready session."""
    from qt.panels.illumination import IlluminationPanel

    app, session = scope_dark
    panel = IlluminationPanel(panel_context(session))
    panel.resize(460, 1100)
    panel.show()
    drain_redraws(app)
    assert not panel._led.isChecked()
    yield app, session, panel
    panel.close_panel()
    drain_redraws(app)
    panel.deleteLater()


def _walk_the_steps(app, session, panel) -> list[tuple]:
    """Pick the first step in the table, press Next, press Previous; what each left: how, the step, its channel, what is lit."""

    def pick_the_first_row() -> None:
        view = panel.steps_view
        row = view.visualRect(panel.steps_model.index(0, 0))
        QTest.mouseClick(view.viewport(), Qt.MouseButton.LeftButton, pos=row.center())

    ways = (
        ('pick', 0, pick_the_first_row),
        ('next', 1, panel.next_button.click),
        ('previous', 0, panel.prev_button.click),
    )
    channels = [step.channel for step in panel.protocol.step_records]
    left = []
    for how, step, press in ways:
        press()
        # The step reached: its go-to has run, and its channel is the shown one.
        pump_until(
            app,
            lambda step=step: (
                panel.curr_step == step and session.shown_channel.channel == channels[step]
            ),
        )
        _finish_requests(app, session)
        left.append((how, channels[step], _lit(session)))
    return left


@pytest.mark.parametrize('preview', [False, True], ids=['preview off', 'preview on'])
def test_going_to_a_step_lights_its_channel_only_with_led_on_when_stepping(editor, preview):
    """By a pick in the table, Next and Previous alike; off, no LED is lit even for a moment."""
    app, session, panel = editor
    session.set_setting('protocol_led_on', preview)

    with _led_changes(session) as changes:
        left = _walk_the_steps(app, session, panel)

    assert left == [
        ('pick', _SHOWN, {_SHOWN} if preview else set()),
        ('next', _OTHER, {_OTHER} if preview else set()),
        ('previous', _SHOWN, {_SHOWN} if preview else set()),
    ]
    if not preview:
        assert [change for change in changes if change[1] == 'lit'] == []


@pytest.mark.parametrize('preview', [False, True], ids=['preview off', 'preview on'])
def test_add_lights_only_the_channel_in_view_and_only_with_led_on_when_stepping(editor, preview):
    """Add makes a step per acquiring channel and goes to the one in view; the other channel's LED is never lit."""
    app, session, panel = editor
    session.set_setting('protocol_led_on', preview)

    with _led_changes(session) as changes:
        panel.add_button.click()
        # The go-to that ends an Add has run: the pointer is on the step in view.
        pump_until(app, lambda: panel.curr_step >= 0)
        _finish_requests(app, session)

    steps = [step.channel for step in panel.protocol.step_records]
    assert sorted(steps) == sorted([_SHOWN, _OTHER] * 2)
    assert steps[panel.curr_step] == _SHOWN
    assert _lit(session) == ({_SHOWN} if preview else set())
    assert {channel for channel, state in changes if state == 'lit'} == _lit(session)


def test_the_led_button_goes_out_with_the_led_a_scan_leaves_dark(drawer):
    """A scan ends with every LED dark, so the light the person had on before it is out, and so is its button."""
    app, session, panel = drawer
    panel._led.click()
    _finish_requests(app, session)
    assert (panel._led.isChecked(), _lit(session)) == (True, {_SHOWN})

    scan = _as_a_client(
        app, lambda: session.protocol_runner.start_single_scan(session.shown_protocol)
    )
    pump_until(app, scan.done)
    pump_until(app, panel.isEnabled)
    _finish_requests(app, session)

    assert _lit(session) == set()
    assert session.shown_channel.channel == _SHOWN
    assert not panel._led.isChecked(), 'the button is shown lit with the LED dark'


def test_the_led_button_is_lit_with_the_led_a_composite_puts_back(drawer):
    """A composite hands the light back as it found it, and the button, dark while the LED was, is lit again."""
    app, session, panel = drawer
    panel._led.click()
    _finish_requests(app, session)
    assert (panel._led.isChecked(), _lit(session)) == (True, {_SHOWN})

    drawn_dark = threading.Event()

    def hold_the_dark(reading) -> None:
        # On the LED's lane, which waits here: the panel draws the dark before the light comes back.
        if reading.channel == _SHOWN and reading.state != 'lit':
            drawn_dark.wait(10)

    def ended() -> bool:
        if not panel._led.isChecked():
            drawn_dark.set()
        return composite.done()

    session.scope.illumination.add_led_listener(hold_the_dark)
    try:
        composite = _as_a_client(app, session.protocol_runner.start_composite)
        pump_until(app, ended, seconds=60)
    finally:
        session.scope.illumination.remove_led_listener(hold_the_dark)
    assert drawn_dark.is_set(), 'the button stayed lit while the composite had the LED dark'
    pump_until(app, panel.isEnabled)
    _finish_requests(app, session)

    assert _lit(session) == {_SHOWN}
    assert session.shown_channel.channel == _SHOWN
    assert panel._led.isChecked(), 'the button is shown dark with the LED lit'


def test_the_led_button_follows_an_led_another_client_switches(drawer):
    app, session, panel = drawer
    illumination = session.scope.illumination
    seen = []
    for switch in (lambda: illumination.led_on(_SHOWN, 50.0), lambda: illumination.led_off(_SHOWN)):
        _as_a_client(app, switch)
        drain_redraws(app)
        seen.append((_lit(session), panel._led.isChecked()))

    assert seen == [({_SHOWN}, True), (set(), False)]


@pytest.mark.parametrize('lit', [True, False], ids=['lit', 'dark'])
def test_freeze_and_unfreeze_leave_the_led_as_it_was(scope_dark, lit):
    """The button and the real live view, never put on the screen: freezing needs no OpenGL, only drawing does."""
    from qt.live_view import LiveView
    from qt.panels.capture import CapturePanel

    app, session = scope_dark
    _as_a_client(app, lambda: session.light_shown_channel(lit))
    before = _lit(session)
    assert before == ({_SHOWN} if lit else set())
    view = LiveView(session)
    view.start()
    panel = CapturePanel(dataclasses.replace(panel_context(session), live_view=view))
    try:
        with _led_changes(session) as changes:
            for frozen in (True, False):
                panel._freeze.click()
                assert view.frozen is frozen
                _finish_requests(app, session)
                assert _lit(session) == before, f'the LED changed with the picture frozen={frozen}'
        assert changes == [], 'the LED was switched and put back'
    finally:
        panel.close_panel()
        view.stop()
        drain_redraws(app)
        panel.deleteLater()
        view.deleteLater()
