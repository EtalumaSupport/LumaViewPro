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
there, as LumaViewPro's window recovers them.
"""

from __future__ import annotations

import inspect
import json
import logging
import threading
from concurrent.futures import CancelledError

import pytest

from _lumascope.modules import ui_queue
from _lumascope.modules.caller import Caller, calling, current_caller
from _lumascope.modules.exceptions import (
    ArgumentRefusedError,
    CatalogNameRefusedError,
    UiDispatcherNotSetError,
)
from _lumascope.modules.lumascope_api.bring_up import STEPS
from _lumascope.modules.scope_session import ScopeSession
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
