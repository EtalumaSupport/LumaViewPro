# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""A window's bring-up returns at once: ``ScopeSession.start_window_bring_up``.

It returns at once with an ``Operation`` that settles with the session, or
with what stopped it, which the outcome listener has already heard; what is
known at the call (no UI thread named, a save file named beside settings
left out) is raised there, heard first, with no thread started. Its ``stop()`` ends a bring-up in flight at its next step,
tearing down what it had made; a stop after the last step settles with the
session. So a window writes no bring-up thread of its own, and ``create`` on
the UI thread is refused
(``tests/test_a_waiting_form_on_the_ui_thread_starts_nothing.py``). A window
that leaves its settings out has the installation's own read and recovered
there, as LumaViewPro's windows recover them.

The second half runs LumaViewPro's own window on it: its bring-up methods
compiled out of ``lumaviewpro.py`` (which builds a widget tree at import, so
the suite never imports it), with the test's thread as the Kivy thread.
"""

from __future__ import annotations

import ast
import enum
import inspect
import json
import logging
import queue
import threading
import types
import typing
from concurrent.futures import CancelledError

import pytest

from _lumascope.modules import live_work, ui_queue
from _lumascope.modules.caller import Caller, calling, current_caller
from _lumascope.modules.exceptions import (
    ArgumentRefusedError,
    CatalogNameRefusedError,
    UiDispatcherNotSetError,
)
from _lumascope.modules.gui_request import run_unasked
from _lumascope.modules.lumascope_api.bring_up import STEPS
from _lumascope.modules.lumascope_api.simulation import SimulatedScope
from _lumascope.modules.operation import join_callback_thread
from _lumascope.modules.plugins import PluginsToLoad
from _lumascope.modules.scope_session import ScopeSession
from tests.ast_seams import find_def
from tests.installation_fixtures import an_installation_holding
from tests.settings_fixtures import complete_settings

BOUND_S = 30.0


class _Gate:
    """Holds bring-up where it is called until opened; its post wakes a pump waiting on it."""

    def __init__(self):
        self.reached = threading.Event()
        self.open = threading.Event()
        self.threads: list[threading.Thread] = []

    def __call__(self, _percent, _step):
        self.threads.append(threading.current_thread())
        self.reached.set()
        ui_queue.schedule_ui(lambda _dt: None)
        assert self.open.wait(BOUND_S), 'the gate was never opened'


def _bring_up_thread_ended(gate: _Gate) -> bool:
    (thread,) = set(gate.threads)
    thread.join(BOUND_S)
    return not thread.is_alive()


@pytest.fixture
def a_window_that_named_its_ui_thread():
    """A window that has named its UI thread, as ``start_window_bring_up`` asks; its callbacks run inline.

    No thread is named as the UI thread, so the test's own waits on the
    operation are not refused.
    """
    ScopeSession.set_ui_dispatcher(
        ui_queue.UiDispatcher(schedule=lambda func, delay: func(delay), thread=None)
    )
    yield
    ScopeSession.set_ui_dispatcher(None)


class TestAWindowThatNamedNoUiThread:
    def test_its_start_raises_the_refusal_heard_naming_set_ui_dispatcher_and_starts_nothing(
        self, tmp_path
    ):
        heard = []
        steps = []
        alive_before = {t for t in threading.enumerate() if t.name == 'bring-up'}

        with pytest.raises(UiDispatcherNotSetError) as raised:
            ScopeSession.start_window_bring_up(
                complete_settings(live_folder=str(tmp_path)),
                simulate=True,
                outcome_listener=heard.append,
                on_progress=lambda percent, step: steps.append(step),
            )

        refused = raised.value
        assert refused.reason == 'no_ui_dispatcher'
        assert 'ScopeSession.set_ui_dispatcher' in str(refused)
        assert [(n.reason, n.shown) for n in heard] == [('no_ui_dispatcher', True)]
        started = {t for t in threading.enumerate() if t.name == 'bring-up'} - alive_before
        assert started == set() and steps == []


@pytest.mark.usefixtures('a_window_that_named_its_ui_thread')
class TestTheStartForm:
    def test_it_takes_what_create_takes(self):
        # Every argument of create's reaches a window through the start form;
        # the settings and the mode it may leave to the installation.
        start = dict(inspect.signature(ScopeSession.start_window_bring_up).parameters)
        create = dict(inspect.signature(ScopeSession.create).parameters)
        left_out = {'settings': (dict | None, None), 'engineering_mode': (bool | None, None)}
        for name, (annotation, default) in left_out.items():
            assert (start[name].annotation, start[name].default) == (annotation, default), name
            start[name] = create[name]
        assert start == create, sorted(set(start.items()) ^ set(create.items()))

    def test_a_write_into_the_callers_dict_after_the_start_changes_no_setting(self, tmp_path):
        chosen = str(tmp_path / 'the caller chose this')
        settings = complete_settings(live_folder=chosen)

        brought_up = ScopeSession.start_window_bring_up(settings, simulate=True)
        settings['live_folder'] = str(tmp_path / 'written after the start')
        session = brought_up.result(BOUND_S)
        try:
            assert session.settings['live_folder'] == chosen
        finally:
            session.shutdown()

    def test_it_returns_before_bring_up_ends_and_settles_with_a_working_session(self, tmp_path):
        gate = _Gate()

        brought_up = ScopeSession.start_window_bring_up(
            complete_settings(live_folder=str(tmp_path)), simulate=True, on_progress=gate
        )
        assert gate.reached.wait(BOUND_S)
        under_way = brought_up.done()
        gate.open.set()
        session = brought_up.result(BOUND_S)
        try:
            assert under_way is False
            assert session.scope.motion.axis_limits('Z').max_um > 0
        finally:
            session.shutdown()

    def test_a_stop_at_a_step_ends_bring_up_unshown_with_nothing_written_or_left(
        self, tmp_path, caplog
    ):
        gate = _Gate()
        heard = []
        settings_file = tmp_path / 'current.json'

        with caplog.at_level(logging.INFO, logger='LVP.outcomes'):
            brought_up = ScopeSession.start_window_bring_up(
                complete_settings(live_folder=str(tmp_path)),
                simulate=True,
                outcome_listener=heard.append,
                settings_file=str(settings_file),
                on_progress=gate,
            )
            assert gate.reached.wait(BOUND_S)
            brought_up.stop()
            gate.open.set()
            raised = brought_up.exception(BOUND_S)

        assert isinstance(raised, CancelledError), raised
        assert [r for r in caplog.records if 'CancelledError' in r.getMessage()]
        assert [n for n in heard if n.shown] == []
        assert not settings_file.exists()
        assert _bring_up_thread_ended(gate)

    def test_a_stop_after_the_last_step_settles_with_the_session(self, tmp_path):
        brought_up = None
        stopped_at = []

        def _stop_at_the_last_step(_percent, step):
            if step == STEPS[-1]:
                stopped_at.append(step)
                brought_up.stop()

        brought_up = ScopeSession.start_window_bring_up(
            complete_settings(live_folder=str(tmp_path)),
            simulate=True,
            on_progress=_stop_at_the_last_step,
        )
        session = brought_up.result(BOUND_S)
        session.shutdown()

        assert stopped_at == [STEPS[-1]]

    def test_the_bring_up_thread_acts_for_the_caller_that_started_it(self, tmp_path):
        stamped = []

        with calling(Caller.GUI):
            brought_up = ScopeSession.start_window_bring_up(
                complete_settings(live_folder=str(tmp_path)),
                simulate=True,
                on_progress=lambda _percent, _step: stamped.append(current_caller()),
            )
        brought_up.result(BOUND_S).shutdown()

        assert stamped and set(stamped) == {Caller.GUI}, stamped


def _refused_model(tmp_path):
    return complete_settings(live_folder=str(tmp_path / 'captures'), microscope='LS999')


def _unreadable(installation):
    current = installation / 'data' / 'current.json'
    current.write_text('{ not json', encoding='utf-8')
    return current


@pytest.mark.usefixtures('a_window_that_named_its_ui_thread')
class TestAWindowThatLeftItsSettingsOut:
    """The installation's own settings, read on the bring-up thread and recovered as LumaViewPro's windows recover them."""

    def test_a_folder_that_is_no_installation_settles_the_start_with_its_refusal_heard(
        self, tmp_path
    ):
        heard = []

        brought_up = ScopeSession.start_window_bring_up(
            installation_path=str(tmp_path), simulate=True, outcome_listener=heard.append
        )

        refused = brought_up.exception(BOUND_S)
        assert isinstance(refused, ArgumentRefusedError)
        assert refused.reason == 'not_an_installation'
        assert [(n.reason, n.shown) for n in heard] == [('not_an_installation', True)]
        assert list(tmp_path.iterdir()) == []

    def test_a_save_file_named_beside_them_is_raised_heard_at_the_call(self, tmp_path):
        heard = []
        installation = an_installation_holding(tmp_path, complete_settings())
        alive_before = {t for t in threading.enumerate() if t.name == 'bring-up'}

        with pytest.raises(ArgumentRefusedError) as raised:
            ScopeSession.start_window_bring_up(
                installation_path=str(installation),
                simulate=True,
                settings_file=str(tmp_path / 'elsewhere.json'),
                outcome_listener=heard.append,
            )

        assert raised.value.reason == 'needs_settings'
        assert [n.reason for n in heard] == ['needs_settings']
        started = {t for t in threading.enumerate() if t.name == 'bring-up'} - alive_before
        assert started == set()

    def test_they_are_brought_up_with_their_mode_and_a_simulated_scope_saves_none_of_them(
        self, tmp_path
    ):
        chosen = str(tmp_path / 'the user chose this')
        installation = an_installation_holding(
            tmp_path, complete_settings(live_folder=chosen, mode='engineering')
        )
        stored = (installation / 'data' / 'current.json').read_bytes()

        session = ScopeSession.start_window_bring_up(
            installation_path=str(installation), simulate=True
        ).result(BOUND_S)
        try:
            assert session.settings['live_folder'] == chosen
            assert session.engineering_mode is True
            assert session.bring_up_record.settings_set_aside is None
            session.set_setting('protocol_led_on', not session.settings['protocol_led_on'])
        finally:
            session.shutdown()
        assert (installation / 'data' / 'current.json').read_bytes() == stored

    @pytest.mark.slow
    def test_a_file_that_cannot_be_read_is_set_aside_untouched_and_the_defaults_come_up(
        self, tmp_path
    ):
        installation = an_installation_holding(tmp_path, {})
        current = _unreadable(installation)

        session = ScopeSession.start_window_bring_up(
            installation_path=str(installation), simulate=True
        ).result(BOUND_S)
        try:
            set_aside = session.bring_up_record.settings_set_aside
            assert set_aside is not None and set_aside.path == current
        finally:
            session.shutdown()
        assert current.read_text(encoding='utf-8') == '{ not json'

    @pytest.mark.slow
    def test_a_stored_model_the_scope_cannot_be_built_as_is_heard_then_the_defaults_come_up(
        self, tmp_path
    ):
        heard = []
        installation = an_installation_holding(tmp_path, _refused_model(tmp_path))
        stored = (installation / 'data' / 'current.json').read_bytes()

        session = ScopeSession.start_window_bring_up(
            installation_path=str(installation), simulate=True, outcome_listener=heard.append
        ).result(BOUND_S)
        try:
            assert [n.reason for n in heard if n.reason == 'model_unknown'] == ['model_unknown']
            assert session.bring_up_record.settings_set_aside is not None
            assert session.settings['microscope'] != 'LS999'
        finally:
            session.shutdown()
        assert (installation / 'data' / 'current.json').read_bytes() == stored

    def test_defaults_the_scope_cannot_be_built_from_end_the_start_with_one_refusal(self, tmp_path):
        heard = []
        installation = an_installation_holding(tmp_path, {})
        _unreadable(installation)
        template = installation / 'data' / 'settings.json'
        shipped = json.loads(template.read_text(encoding='utf-8'))
        template.write_text(json.dumps(shipped | {'microscope': 'LS999'}), encoding='utf-8')

        brought_up = ScopeSession.start_window_bring_up(
            installation_path=str(installation), simulate=True, outcome_listener=heard.append
        )

        refused = brought_up.exception(BOUND_S)
        assert isinstance(refused, CatalogNameRefusedError) and refused.reason == 'model_unknown'
        assert [n.reason for n in heard if n.reason == 'model_unknown'] == ['model_unknown']

    def test_a_stop_while_the_stored_settings_are_refused_starts_no_bring_up_on_the_defaults(
        self, tmp_path
    ):
        installation = an_installation_holding(tmp_path, _refused_model(tmp_path))
        returned = threading.Event()
        steps = []
        holder = {}

        def _stop_on_the_refusal(notification):
            if notification.reason == 'model_unknown':
                assert returned.wait(BOUND_S)
                holder['brought_up'].stop()

        holder['brought_up'] = ScopeSession.start_window_bring_up(
            installation_path=str(installation),
            simulate=True,
            outcome_listener=_stop_on_the_refusal,
            on_progress=lambda _percent, step: steps.append(step),
        )
        returned.set()

        assert isinstance(holder['brought_up'].exception(BOUND_S), CancelledError)
        assert steps == []

    @pytest.mark.slow
    def test_a_stop_during_the_bring_up_on_the_defaults_ends_it(self, tmp_path):
        installation = an_installation_holding(tmp_path, _refused_model(tmp_path))
        stored = (installation / 'data' / 'current.json').read_bytes()
        heard = []
        # The refused model is raised before any step, so the first step is the defaults'.
        gate = _Gate()

        brought_up = ScopeSession.start_window_bring_up(
            installation_path=str(installation),
            simulate=True,
            outcome_listener=heard.append,
            on_progress=gate,
        )
        assert gate.reached.wait(BOUND_S)
        refused_first = [n.reason for n in heard]
        brought_up.stop()
        gate.open.set()

        assert isinstance(brought_up.exception(BOUND_S), CancelledError)
        assert 'model_unknown' in refused_first
        assert (installation / 'data' / 'current.json').read_bytes() == stored
        assert _bring_up_thread_ended(gate)


# ---------------------------------------------------------------------------
# LumaViewPro's window on the start form
# ---------------------------------------------------------------------------


class _KivyThread:
    """The Kivy thread as the test's own: what is posted to it runs when the test pumps it."""

    def __init__(self):
        self._asked: queue.Queue = queue.Queue()
        self.thread = threading.current_thread()

    def schedule(self, func, _delay):
        self._asked.put(func)

    def pump_until(self, *events: threading.Event) -> None:
        while not all(event.is_set() for event in events):
            self._asked.get(timeout=BOUND_S)(0)


@pytest.fixture
def kivy():
    kivy = _KivyThread()
    ScopeSession.set_ui_dispatcher(
        ui_queue.UiDispatcher(schedule=kivy.schedule, thread=kivy.thread)
    )
    yield kivy
    # The hand-over is posted from the callback thread, which may still have
    # it to post once the bring-up is done: posted after the queue is cleared,
    # it runs in the next test's window.
    join_callback_thread()
    # What a loop that has ended kept is never run: the process's exit
    # discards it, and here the next test would otherwise run it (a
    # hand-over that starts a fallback, a fit).
    with ui_queue._queue_lock:
        ui_queue._queue.clear()
    ScopeSession.set_ui_dispatcher(None)


class _Phase(enum.Enum):
    BRINGING_UP = 'bringing up'
    HANDED_TO_THE_CLOSE = 'handed to the close'
    FITTED = 'fitted'


class _TheRestOfTheWindow:
    """What the bring-up methods call on the window, each recording that it ran.

    A stand-in by design: the fit and the close's popup build Kivy widgets,
    and the subject is the bring-up's hand-over, not them.
    """

    _phase = _Phase.BRINGING_UP
    _closing_begun = False
    _bring_up = None
    _bring_up_close = (None, None, None)
    _drawing_gpu = None

    def __init__(self):
        self.fitted: list[ScopeSession] = []
        self.closed: list[ScopeSession] = []
        self.shown: list[threading.Thread] = []
        self.handed = threading.Event()
        self.rest = types.SimpleNamespace(end_session=self._end_session)

    def _end_session(self, session):
        self.closed.append(session)
        session.shutdown()

    def _fit(self, session):
        self.fitted.append(session)
        self.handed.set()

    def _run_the_close(self, session, _popup, _set_message, _set_discard_shown):
        self._end_session(session)
        self.handed.set()

    def _prepare_the_close(self):
        self._closing_begun = True

    def _show_bring_up_step(self, _percent, _step):
        self.shown.append(threading.current_thread())


_BRING_UP_METHODS = ('_start_bring_up', '_hand_over', 'with_the_session', 'on_stop')


def _window(
    tmp_path, monkeypatch, settings: dict, *, held: _Gate | None = None, at: str = 'a step'
):
    """LumaViewPro's real bring-up methods over ``_TheRestOfTheWindow``, on an installation of its own holding ``settings``.

    ``held`` holds bring-up until it is opened, ``at``: ``'a step'``, its
    first step's report; ``'the refusal'``, the popups hearing the stored
    model refused (before the first step, and before the operation settles).
    """
    import ui.notification_popup

    refused = threading.Event()

    # a stand-in by design: the popup bridge opens Kivy popups; what it is
    # handed is the window's, and the outcome tests pin it.
    def _bridge(notification):
        if notification.reason == 'model_unknown':
            refused.set()
            if held is not None and at == 'the refusal':
                held(0, None)

    monkeypatch.setattr(ui.notification_popup, 'notification_popup_bridge', _bridge)

    posted = ui_queue.schedule_ui_latest

    def _step_posted(key, func):
        if held is not None and at == 'a step':
            held(0, None)
        posted(key, func)

    # The window posts its step through ScopeSession.post_state_to_ui, which
    # reads the queue's state post at each call.
    monkeypatch.setattr(ui_queue, 'schedule_ui_latest', _step_posted)

    nodes = [
        find_def('lumaviewpro.py', name, class_name='LumaViewProApp') for name in _BRING_UP_METHODS
    ]
    assert all(nodes), f'a bring-up method of the window is gone: {_BRING_UP_METHODS}'
    window = ast.ClassDef(
        name='_Window',
        bases=[ast.Name(id='_TheRestOfTheWindow', ctx=ast.Load())],
        keywords=[],
        body=nodes,
        decorator_list=[],
        type_params=[],
    )
    module = ast.fix_missing_locations(ast.Module(body=[window], type_ignores=[]))
    namespace = {
        '_TheRestOfTheWindow': _TheRestOfTheWindow,
        '_Phase': _Phase,
        'ScopeSession': ScopeSession,
        'installation_path': str(an_installation_holding(tmp_path / 'installation', settings)),
        'simulate_mode': True,
        'simulated_scope': SimulatedScope(),
        'logger': logging.getLogger('LVP'),
        'live_work': live_work,
        'no_engineering': False,
        'PluginsToLoad': PluginsToLoad,
        'run_unasked': run_unasked,
        'typing': typing,
    }
    exec(compile(module, 'lumaviewpro.py', 'exec'), namespace)
    return namespace['_Window']()


def _unknown_model(tmp_path):
    # A stored model the catalogue does not list: the defaults stand in.
    return complete_settings(live_folder=str(tmp_path), microscope='LS999')


class TestTheWindowOnTheStartForm:
    @pytest.mark.slow
    def test_an_unknown_model_comes_up_on_the_defaults_and_a_close_begun_meanwhile_takes_it(
        self, kivy, tmp_path, monkeypatch
    ):
        window = _window(tmp_path, monkeypatch, _unknown_model(tmp_path))
        remedied = threading.Event()
        handed_to_the_remedy = []

        window._start_bring_up()
        # A remedy offered during bring-up, and a close begun then.
        window.with_the_session(lambda s: (handed_to_the_remedy.append(s), remedied.set()))
        window._closing_begun = True
        kivy.pump_until(window.handed, remedied)

        (closed,) = window.closed
        assert closed is window._bring_up.result()
        assert closed.selected_model != 'LS999'
        # On the defaults, so it keeps the user's file out of reach: it is
        # provisional, its own load's verdict.
        assert closed.bring_up_record.settings_set_aside is not None
        assert handed_to_the_remedy == [closed]
        assert window.fitted == []

    def test_a_quit_during_bring_up_stops_it_and_runs_nothing_posted(
        self, kivy, tmp_path, monkeypatch
    ):
        gate = _Gate()
        window = _window(
            tmp_path, monkeypatch, complete_settings(live_folder=str(tmp_path)), held=gate
        )
        _open_once_the_loop_has_ended(monkeypatch, gate)

        window._start_bring_up()
        assert gate.reached.wait(BOUND_S)
        window.on_stop()

        assert isinstance(window._bring_up.exception(), CancelledError)
        assert window.closed == [] and window.fitted == []
        # Neither the step's display nor the hand-over ran, on any thread.
        assert window.shown == []
        assert not window.handed.is_set()
        assert _bring_up_thread_ended(gate)

    def test_a_quit_once_fitted_swaps_no_dispatcher(self, kivy, tmp_path, monkeypatch):
        window = _window(tmp_path, monkeypatch, complete_settings(live_folder=str(tmp_path)))

        window._start_bring_up()
        kivy.pump_until(window.handed)
        window.on_stop()

        assert window.fitted == window.closed
        assert ui_queue.ui_thread() is kivy.thread

    def test_a_quit_while_the_stored_settings_are_refused_starts_no_bring_up_on_the_defaults(
        self, kivy, tmp_path, monkeypatch
    ):
        gate = _Gate()
        window = _window(
            tmp_path, monkeypatch, _unknown_model(tmp_path), held=gate, at='the refusal'
        )
        _open_once_the_loop_has_ended(monkeypatch, gate)

        window._start_bring_up()
        assert gate.reached.wait(BOUND_S)
        window.on_stop()

        assert isinstance(window._bring_up.exception(), CancelledError)
        assert window.closed == []
        assert _bring_up_thread_ended(gate)


def _open_once_the_loop_has_ended(monkeypatch, gate: _Gate) -> None:
    """Open ``gate`` once ``on_stop`` has swapped the dispatcher, as the loop has ended.

    A stand-in by design: the order is the test's, not the window's; the
    real swap runs first, whatever it swaps in.
    """
    swap = ScopeSession.set_ui_dispatcher

    def _swapped(dispatcher):
        swap(dispatcher)
        gate.open.set()

    monkeypatch.setattr(ScopeSession, 'set_ui_dispatcher', staticmethod(_swapped))
