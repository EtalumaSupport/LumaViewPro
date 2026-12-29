# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""A plugin's panel and its runs, driven through the published members with no window.

The contract is ``PanelRegistry``'s (``session.plugins.panels``): a
description checked at ``register``; a run's values checked before its
function is called; one plugin run live at a time, its one store the
registry's live-run slot; the run live work from its start until its
``Operation`` settles; how it ended decided once, by its task; its question
and its stop. Every test runs on a simulated session, whose plugin-run
executor runs the run, and waits on the run's own events, never a sleep.
"""

from __future__ import annotations

import logging
import threading
import types
from typing import ClassVar
from unittest.mock import patch

import pytest


from _lumascope.modules import live_work
from _lumascope.modules.exceptions import (
    ArgumentRefusedError,
    PanelRunStoppedError,
    PluginFailedError,
    PluginRunRefusedError,
    Quiet,
    RefusalCause,
    SessionClosingError,
)
from _lumascope.modules.plugins import (
    PluginRegistrationError,
    PluginRegistry,
    PluginsToLoad,
    PluginSpec,
)
from _lumascope.modules.plugins.panel import (
    Check,
    Choice,
    Folded,
    NumberField,
    Panel,
    PanelRunEnd,
    PanelRunResult,
    RunButton,
    Tab,
    TextField,
)
from tests.scope_fakes import home_sim_scope

_WAIT_S = 30


def _spec(name: str) -> PluginSpec:
    return PluginSpec(name=name, version='1.0.0', requires_lvp_version='>=4.0.0', description=name)


class _EntryPoint:
    def __init__(self, module):
        self.name = module.spec.name
        self._module = module

    def load(self):
        return self._module


def _load(session, *panels: tuple[str, Panel], unregister: bool = True):
    """Load plugins that register the given panels through the session's own discovery; its panels namespace."""
    eps = []
    for name, panel in panels:
        module = types.ModuleType(f'panel_plugin_{name}')
        module.spec = _spec(name)
        module.register = lambda ctx, spec=module.spec, panel=panel: ctx.plugins.panels.register(
            spec, panel
        )
        if unregister:
            module.unregister = lambda ctx: None
        eps.append(_EntryPoint(module))
    with patch('importlib.metadata.entry_points', return_value=eps):
        session._load_plugins(PluginsToLoad.ALL_BUT_ENGINEERING)
    return session.plugins.panels


class _Held:
    """A run function that says it started, waits to be let go, then does what the test set."""

    def __init__(self, *, then=None):
        self.started = threading.Event()
        self.release = threading.Event()
        self.inputs = []
        self.then = then or (lambda inputs: PanelRunResult(message='done'))

    def __call__(self, inputs):
        self.inputs.append(inputs)
        self.started.set()
        self.release.wait(_WAIT_S)
        return self.then(inputs)


def _one_run_panel(run, *controls) -> Panel:
    return Panel('Hello', (Tab('Main', (*controls, RunButton('go', 'Go', run))),))


# ---------------------------------------------------------------------------
# The description
# ---------------------------------------------------------------------------


def test_a_malformed_description_is_refused_at_register_saying_why():
    registry = PluginRegistry(None)
    run = RunButton('go', 'Go', lambda inputs: PanelRunResult('x'))
    cases = {
        'panel_empty': Panel('P', ()),
        'not_a_tab': Panel('P', ('A',)),
        'not_a_control': Panel('P', (Tab('A', ('n',)),)),
        'key_taken': Panel('P', (Tab('A', (NumberField('n', 'N'), TextField('n', 'Other'))),)),
        'key_taken, under a Folded': Panel(
            'P', (Tab('A', (NumberField('n', 'N'), Folded('More', (Check('n', 'C'),)))),)
        ),
        'key_taken, a run name': Panel('P', (Tab('A', (NumberField('go', 'N'), run)),)),
        'tab_empty': Panel('P', (Tab('A', ()),)),
        'key_empty': Panel('P', (Tab('A', (NumberField('', 'N'),)),)),
        'key_empty, a run name': Panel(
            'P', (Tab('A', (RunButton('', 'Go', lambda inputs: PanelRunResult('x')),)),)
        ),
        'folded_empty': Panel('P', (Tab('A', (Folded('F', ()),)),)),
        'option_repeated': Panel('P', (Tab('A', (Choice('c', 'C', ('a', 'b', 'a'), 'a'),)),)),
        'default_not_offered': Panel('P', (Tab('A', (Choice('c', 'C', ('a', 'b'), 'z'),)),)),
        'folded_in_folded': Panel('P', (Tab('A', (Folded('F', (Folded('G', (run,)),)),)),)),
    }
    wrong = []
    for case, panel in cases.items():
        try:
            registry.panels.register(_spec(case), panel)
        except PluginRegistrationError as refused:
            if refused.reason != case.split(',')[0]:
                wrong.append((case, refused.reason))
        else:
            wrong.append((case, 'registered'))
    assert not wrong
    assert registry.panels.panels == ()


def test_a_second_panel_for_one_plugin_is_refused_name_taken():
    registry = PluginRegistry(None)
    panel = _one_run_panel(lambda inputs: PanelRunResult('x'))
    registry.panels.register(_spec('one'), panel)

    with pytest.raises(PluginRegistrationError) as refused:
        registry.panels.register(_spec('one'), panel)

    assert refused.value.reason == 'name_taken'


def test_a_registry_built_without_a_session_checks_panels_and_refuses_a_start():
    registry = PluginRegistry(None)
    registry.panels.register(_spec('alone'), _one_run_panel(lambda inputs: PanelRunResult('x')))

    with pytest.raises(PluginRunRefusedError) as refused:
        registry.panels.start_run('alone', 'go', {})

    assert refused.value.reason == 'runs_not_hosted'


# ---------------------------------------------------------------------------
# A run's values
# ---------------------------------------------------------------------------


def test_a_value_its_control_cannot_take_is_refused_naming_its_box_and_the_run_is_never_called(
    sim_session, center_posts
):
    run = _Held()
    panels = _load(
        sim_session,
        (
            'values',
            _one_run_panel(
                run,
                NumberField('count', 'Count', integer=True),
                NumberField('gain', 'Gain'),
                Choice('kind', 'Kind', ('a', 'b'), 'a'),
                Check('quick', 'Quick'),
                TextField('note', 'Note'),
            ),
        ),
    )
    cases = [
        ({'count': 'abc'}, 'not_a_number', 'Count'),
        ({'count': '2.5'}, 'not_a_number', 'Count'),
        ({'gain': 'nan'}, 'not_a_number', 'Gain'),
        ({'gain': 'inf'}, 'not_a_number', 'Gain'),
        ({'kind': 'z'}, 'not_offered', 'Kind'),
        ({'quick': 'yes'}, 'not_offered', 'Quick'),
        ({'note': 3}, 'wrong_kind', 'Note'),
        ({'elsewhere': '1'}, 'not_offered', 'a key of values'),
    ]
    wrong = []
    for index, (values, reason, box) in enumerate(cases):
        label = f'VALUES_{index}'
        request = sim_session.start_request(
            lambda values=values: panels.start_run('values', 'go', values), label=label
        )
        raised = request.exception(timeout=_WAIT_S)
        if not (
            isinstance(raised, ArgumentRefusedError)
            and (raised.reason, raised.argument) == (reason, box)
        ):
            wrong.append((values, raised))
        if not center_posts.wait_for(lambda post, label=label: post.category == f'UI:{label}', 5):
            wrong.append((values, 'not reported under its label'))
    assert not wrong
    assert run.inputs == []
    assert panels.panel_state('values').run_name is None


def test_a_run_is_handed_its_own_tabs_values_those_under_a_folded_included_and_no_other_tabs(
    sim_session,
):
    run = _Held()
    panel = Panel(
        'Two tabs',
        (
            Tab(
                'Main',
                (
                    NumberField('count', 'Count', integer=True),
                    Choice('kind', 'Kind', ('a', 'b'), 'a'),
                    Folded('Advanced', (Check('quick', 'Quick'), NumberField('gain', 'Gain'))),
                    TextField('note', 'Note'),
                    RunButton('go', 'Go', run),
                ),
            ),
            Tab('Other', (NumberField('elsewhere', 'Elsewhere'),)),
        ),
    )
    panels = _load(sim_session, ('tabs', panel))

    started = panels.start_run('tabs', 'go', {'count': ' +3', 'quick': True, 'note': '  hi '})
    assert run.started.wait(_WAIT_S)
    run.release.set()
    started.result(timeout=_WAIT_S)

    assert run.inputs[0].values == {
        'count': 3,
        'kind': 'a',
        'quick': True,
        'gain': None,
        'note': 'hi',
    }


# ---------------------------------------------------------------------------
# One run at a time, and live work
# ---------------------------------------------------------------------------


def test_a_second_start_while_a_run_is_live_is_refused_in_its_own_panel_and_in_another(sim_session):
    asking = threading.Event()

    def ask(inputs):
        asking.set()
        inputs.ask('Ready?')
        return PanelRunResult('asked')

    panels = _load(sim_session, ('first', _one_run_panel(ask)), ('second', _one_run_panel(_Held())))
    live = panels.start_run('first', 'go', {})
    assert asking.wait(_WAIT_S)

    refused = []
    for plugin in ('first', 'second'):
        with pytest.raises(PluginRunRefusedError) as raised:
            panels.start_run(plugin, 'go', {})
        refused.append(
            (raised.value.reason, raised.value.live_plugin_name, raised.value.live_run_label)
        )

    assert refused == [('plugin_run_live', 'first', 'Go')] * 2
    panels.stop_run('first')
    with pytest.raises(PanelRunStoppedError):
        live.result(timeout=_WAIT_S)


def test_a_refused_start_names_the_run_asked_for_and_the_one_that_is_live(sim_session):
    run = _Held()
    panels = _load(
        sim_session,
        (
            'two',
            Panel(
                'Two',
                (Tab('Main', (RunButton('go', 'Go', run), RunButton('other', 'Measure', run))),),
            ),
        ),
    )
    live = panels.start_run('two', 'go', {})
    assert run.started.wait(_WAIT_S)

    with pytest.raises(PluginRunRefusedError) as refused:
        panels.start_run('two', 'other', {})
    run.release.set()
    live.result(timeout=_WAIT_S)

    assert (refused.value.run_label, refused.value.live_run_label) == ('Measure', 'Go')
    assert str(refused.value).startswith('"Measure" of the "two" plugin was not started: "Go"')


def test_a_run_is_live_work_from_its_start_and_gone_once_its_result_returns(sim_session):
    run = _Held(then=lambda inputs: (_ for _ in ()).throw(RuntimeError('broke')))
    panels = _load(sim_session, ('busy', _one_run_panel(run)))

    started = panels.start_run('busy', 'go', {})
    assert run.started.wait(_WAIT_S)
    named = [(w.kind, w.name) for w in sim_session.live_work.work]
    lane = sim_session.in_flight_named()
    run.release.set()
    with pytest.raises(PluginFailedError):
        started.result(timeout=_WAIT_S)

    assert named == [(live_work.WorkKind.PLUGIN_RUN, 'Running Hello: Go')]
    assert [
        line.startswith('the PLUGIN_RUN lane (busy: Go') for line in lane if 'busy' in line
    ] == [True]
    assert sim_session.live_work.work == ()
    assert panels.panel_state('busy').last_end == PanelRunEnd.FAILED


def test_a_runs_task_declares_no_slow_task_budget(sim_session):
    run = _Held()
    panels = _load(sim_session, ('long', _one_run_panel(run)))

    started = panels.start_run('long', 'go', {})
    assert run.started.wait(_WAIT_S)
    threshold = (
        sim_session.executor_bundle.plugin_run_executor.running_task.resolve_slow_task_threshold()
    )
    run.release.set()
    started.result(timeout=_WAIT_S)

    assert threshold == float('inf')


def test_a_start_after_the_close_began_is_refused_naming_the_run_and_leaves_nothing_live(
    sim_session,
):
    sim_session._load_plugins(PluginsToLoad.ALL_BUT_ENGINEERING)
    # Registered with no plugin loaded, so the close unloads nothing and the
    # closing refusal is the one that answers.
    run = _Held()
    sim_session.plugins.panels.register(_spec('late'), _one_run_panel(run))
    sim_session.shutdown()

    with pytest.raises(SessionClosingError) as refused:
        sim_session.plugins.panels.start_run('late', 'go', {})

    assert (refused.value.reason, refused.value.work) == ('session_closing', 'late: Go')
    assert sim_session.plugins.panels.panel_state('late').run_name is None
    assert run.inputs == []


def test_a_start_for_an_unloaded_plugin_is_refused_and_leaves_nothing_live(sim_session):
    run = _Held()
    panels = _load(sim_session, ('gone', _one_run_panel(run)))
    sim_session.unload_plugins()

    with pytest.raises(PluginRunRefusedError) as refused:
        panels.start_run('gone', 'go', {})

    assert refused.value.reason == 'plugin_unloaded'
    assert panels.panel_state('gone').run_name is None
    assert run.inputs == []


# ---------------------------------------------------------------------------
# How a run ends
# ---------------------------------------------------------------------------


def test_a_runs_lvp_outcome_is_reported_once_as_itself_under_the_requests_label(
    sim_session, center_posts
):
    refusal = ArgumentRefusedError('not_a_number', argument='Pair', value='x')

    def refuse(inputs):
        raise refusal

    panels = _load(sim_session, ('typed', _one_run_panel(refuse)))

    request = sim_session.start_request(lambda: panels.start_run('typed', 'go', {}), label='TYPED')
    run = request.result(timeout=_WAIT_S)

    assert run.exception(timeout=_WAIT_S) is refusal
    assert center_posts.wait_for(lambda post: post.category == 'UI:TYPED', 5)
    assert [(p.reason, p.shown) for p in center_posts if p.category == 'UI:TYPED'] == [
        ('not_a_number', True)
    ]
    assert panels.panel_state('typed').last_end == PanelRunEnd.FAILED


def test_an_untyped_raise_is_the_plugins_failure_reported_once_and_kept_under_panels(
    sim_session, center_posts
):
    def broken(inputs):
        raise KeyError('missing')

    panels = _load(sim_session, ('broken', _one_run_panel(broken)))

    request = sim_session.start_request(
        lambda: panels.start_run('broken', 'go', {}), label='BROKEN'
    )
    failed = request.result(timeout=_WAIT_S).exception(timeout=_WAIT_S)

    assert isinstance(failed, PluginFailedError)
    assert (failed.plugin_name, failed.hook) == ('broken', 'panel_run')
    assert center_posts.wait_for(lambda post: post.category == 'UI:BROKEN', 5)
    assert [p.title for p in center_posts if '"broken"' in p.detail] == ['Plugin Error']
    health = {ns.namespace: ns for ns in sim_session.plugins.health().namespaces}
    assert [(f.hook, f.exc_type) for f in health['panels'].runtime_failures] == [
        ('panel_run', 'KeyError')
    ]


class _LogLine(logging.Handler):
    """The outcome log's lines holding ``words``, with an event set at the first."""

    def __init__(self, words: str):
        super().__init__(logging.DEBUG)
        self.words = words
        self.records = []
        self._seen = threading.Event()
        logging.getLogger('LVP').addHandler(self)

    def emit(self, record):
        if self.words in record.getMessage():
            self.records.append(record)
            self._seen.set()

    def wait(self, timeout: float) -> bool:
        seen = self._seen.wait(timeout)
        logging.getLogger('LVP').removeHandler(self)
        return seen


class _ItsOwnStop(Quiet, BaseException):
    """A plugin's own stop, raised through its exit: a quiet BaseException, as a plugin may write one."""

    causes: ClassVar[dict[str, RefusalCause]] = {'its_own_stop': RefusalCause.STATE}


def test_a_run_ended_by_its_own_quiet_stop_after_stop_reads_stopped_and_shows_nothing(
    sim_session, center_posts
):
    def own_stop(inputs):
        raise _ItsOwnStop('stopped through its exit')

    run = _Held(then=own_stop)
    panels = _load(sim_session, ('quiet', _one_run_panel(run)))
    stopped_line = _LogLine('"quiet" run "Go" was stopped')
    request = sim_session.start_request(lambda: panels.start_run('quiet', 'go', {}), label='QUIET')
    started = request.result(timeout=_WAIT_S)
    assert run.started.wait(_WAIT_S)

    started.stop()
    run.release.set()

    assert isinstance(started.exception(timeout=_WAIT_S), PanelRunStoppedError)
    assert panels.panel_state('quiet').last_end == PanelRunEnd.STOPPED
    assert stopped_line.wait(_WAIT_S), 'the stop was never logged'
    assert [r.levelno for r in stopped_line.records] == [logging.INFO]
    assert [p for p in center_posts if p.category == 'UI:QUIET'] == []
    # The callback thread still runs a later operation's callbacks.
    later = threading.Event()
    sim_session.start_request(lambda: None, label='LATER').add_done_callback(
        lambda _op: later.set()
    )
    assert later.wait(_WAIT_S)


def test_a_quiet_outcome_raised_with_no_stop_asked_never_reads_stopped(sim_session):
    class DeclinedError(Quiet, Exception):
        causes: ClassVar[dict[str, RefusalCause]] = {'declined': RefusalCause.REQUEST}

    def declines(inputs):
        raise DeclinedError('declined')

    panels = _load(sim_session, ('declines', _one_run_panel(declines)))

    raised = panels.start_run('declines', 'go', {}).exception(timeout=_WAIT_S)

    assert isinstance(raised, DeclinedError)
    assert panels.panel_state('declines').last_end == PanelRunEnd.FAILED


def test_a_done_run_keeps_its_result_in_its_panels_state(sim_session):
    panels = _load(
        sim_session, ('done', _one_run_panel(lambda inputs: PanelRunResult('3 runs', ('/tmp/a',))))
    )

    answered = panels.start_run('done', 'go', {}).result(timeout=_WAIT_S)

    state = panels.panel_state('done')
    assert (state.last_end, state.last_result, state.run_name) == (PanelRunEnd.DONE, answered, None)


def test_a_runs_end_writes_nothing_to_the_scope_and_the_persons_light_stays_lit(sim_session):
    def fails(inputs):
        raise RuntimeError('broke')

    sim_session.scope.illumination.led_on('BF', 50)
    lit_before = sim_session.scope.illumination.led_states
    panels = _load(
        sim_session,
        ('lit_done', _one_run_panel(lambda inputs: PanelRunResult('ok'))),
        ('lit_failed', _one_run_panel(fails)),
    )
    panels.start_run('lit_done', 'go', {}).exception(timeout=_WAIT_S)
    panels.start_run('lit_failed', 'go', {}).exception(timeout=_WAIT_S)
    with pytest.raises(ArgumentRefusedError):
        panels.start_run('lit_done', 'go', {'elsewhere': 1})

    assert sim_session.scope.illumination.led_states == lit_before


# ---------------------------------------------------------------------------
# The question
# ---------------------------------------------------------------------------


def _states(panels):
    """Every state the panels tell, and a wait on one the test names."""
    told = []
    changed = threading.Condition()

    def heard(state):
        with changed:
            told.append(state)
            changed.notify_all()

    def wait_for(condition):
        with changed:
            assert changed.wait_for(lambda: any(condition(s) for s in told), _WAIT_S)
        return next(s for s in reversed(told) if condition(s))

    panels.add_panel_state_listener(heard)
    return told, wait_for, heard


def test_a_question_is_answered_by_its_id_and_a_stale_answer_is_ignored(sim_session):
    answers = []

    def asks_twice(inputs):
        answers.append(inputs.ask('First?'))
        answers.append(inputs.ask('Second?'))
        return PanelRunResult('asked')

    panels = _load(sim_session, ('asks', _one_run_panel(asks_twice)))
    _told, wait_for, heard = _states(panels)

    started = panels.start_run('asks', 'go', {})
    first = wait_for(lambda s: s.question is not None and s.question.message == 'First?').question
    panels.answer('asks', first.question_id, True)
    second = wait_for(lambda s: s.question is not None and s.question.message == 'Second?').question
    panels.answer('asks', first.question_id, True)  # late: names the answered question
    panels.answer('asks', second.question_id, False)
    started.result(timeout=_WAIT_S)
    panels.remove_panel_state_listener(heard)

    assert answers == [True, False]
    assert second.question_id != first.question_id


def test_a_stop_takes_an_open_question_down_and_the_run_ends_stopped(sim_session):
    panels = _load(
        sim_session,
        ('stopq', _one_run_panel(lambda inputs: PanelRunResult(str(inputs.ask('Go?'))))),
    )
    _told, wait_for, heard = _states(panels)

    started = panels.start_run('stopq', 'go', {})
    wait_for(lambda s: s.question is not None)
    panels.stop_run('stopq')

    assert isinstance(started.exception(timeout=_WAIT_S), PanelRunStoppedError)
    assert panels.panel_state('stopq').question is None
    panels.remove_panel_state_listener(heard)


def test_a_question_asked_after_the_stop_raises_and_is_never_put_in_the_state(sim_session):
    asked = []

    def asks_late(inputs):
        try:
            inputs.ask('Too late?')
        except PanelRunStoppedError:
            asked.append('raised')
            raise
        return PanelRunResult('answered')

    run = _Held(then=asks_late)
    panels = _load(sim_session, ('latq', _one_run_panel(run)))
    told, _wait_for, heard = _states(panels)

    started = panels.start_run('latq', 'go', {})
    assert run.started.wait(_WAIT_S)
    panels.stop_run('latq')
    run.release.set()

    assert isinstance(started.exception(timeout=_WAIT_S), PanelRunStoppedError)
    panels.remove_panel_state_listener(heard)
    assert asked == ['raised']
    assert [s for s in told if s.question is not None] == []


# ---------------------------------------------------------------------------
# The stop
# ---------------------------------------------------------------------------


def test_on_stop_is_told_a_stop_then_the_close_and_a_late_callback_is_called_at_once(sim_session):
    heard = []
    run = _Held(then=lambda inputs: inputs.on_stop(lambda closing: heard.append(('late', closing))))

    def first(inputs):
        inputs.on_stop(lambda closing: heard.append(('early', closing)))
        return run(inputs)

    panels = _load(sim_session, ('stops', _one_run_panel(first)))

    started = panels.start_run('stops', 'go', {})
    assert run.started.wait(_WAIT_S)
    panels.stop_run('stops')
    sim_session.unload_plugins()  # the close's stop, after Stop
    run.release.set()
    started.exception(timeout=_WAIT_S)

    assert heard == [('early', False), ('early', True), ('late', True)]


def test_a_run_reads_stopping_from_its_stop_before_its_callbacks_run_to_its_end(sim_session):
    told_by_then = []
    run = _Held()

    def stops_slowly(inputs):
        inputs.on_stop(lambda closing: told_by_then.append(told[-1].is_stopping))
        return run(inputs)

    panels = _load(sim_session, ('stopping', _one_run_panel(stops_slowly)))
    told, _wait_for, heard = _states(panels)

    started = panels.start_run('stopping', 'go', {})
    assert run.started.wait(_WAIT_S)
    assert panels.panel_state('stopping').is_stopping is False
    panels.stop_run('stopping')
    assert told_by_then == [True]
    assert panels.panel_state('stopping').is_stopping is True

    run.release.set()
    assert isinstance(started.exception(timeout=_WAIT_S), PanelRunStoppedError)
    panels.remove_panel_state_listener(heard)
    assert panels.panel_state('stopping').is_stopping is False


def test_a_bad_progress_figure_is_dropped_told_once_and_never_ends_the_run(
    sim_session, center_posts
):
    seen = []

    def run(inputs):
        for figure in (40, float('nan'), 150, -5):
            inputs.progress(figure, f'at {figure}')
            state = sim_session.plugins.panels.panel_state('badfigure')
            seen.append((state.progress_pct, state.status))
        return PanelRunResult('ended')

    panels = _load(sim_session, ('badfigure', _one_run_panel(run)))

    answered = panels.start_run('badfigure', 'go', {}).result(timeout=_WAIT_S)

    assert answered.message == 'ended'
    assert seen == [(40, 'at 40'), (40, 'at nan'), (40, 'at 150'), (40, 'at -5')]
    health = {ns.namespace: ns for ns in sim_session.plugins.health().namespaces}
    assert [f.hook for f in health['panels'].runtime_failures] == ['progress']
    (told,) = [p.detail for p in center_posts if '"badfigure"' in p.detail]
    assert 'the run went on' in told
    assert 'did not complete' not in told


def test_a_raising_on_stop_is_told_as_a_stop_that_went_on(sim_session, center_posts):
    def raises(closing):
        raise RuntimeError('stop broke')

    run = _Held()

    def first(inputs):
        inputs.on_stop(raises)
        return run(inputs)

    panels = _load(sim_session, ('stopwords', _one_run_panel(first)))
    started = panels.start_run('stopwords', 'go', {})
    assert run.started.wait(_WAIT_S)
    panels.stop_run('stopwords')
    run.release.set()

    assert isinstance(started.exception(timeout=_WAIT_S), PanelRunStoppedError)
    (told,) = [p.detail for p in center_posts if '"stopwords"' in p.detail]
    assert 'the stop went on' in told
    assert 'did not complete' not in told


def test_a_raising_on_stop_is_the_plugins_failure_under_panels_and_the_stop_goes_on(
    sim_session, center_posts
):
    def raises(closing):
        raise RuntimeError('stop broke')

    stopped = threading.Event()

    def run(inputs):
        inputs.on_stop(raises)
        inputs.on_stop(lambda closing: stopped.set())
        stopped.wait(_WAIT_S)
        return PanelRunResult('ended')

    panels = _load(sim_session, ('badstop', _one_run_panel(run)))
    _told, wait_for, heard = _states(panels)

    started = panels.start_run('badstop', 'go', {})
    wait_for(lambda s: s.run_name == 'go')
    panels.stop_run('badstop')

    assert isinstance(started.exception(timeout=_WAIT_S), PanelRunStoppedError)
    panels.remove_panel_state_listener(heard)
    health = {ns.namespace: ns for ns in sim_session.plugins.health().namespaces}
    assert [f.hook for f in health['panels'].runtime_failures] == ['on_stop']
    assert [p.title for p in center_posts if '"badstop"' in p.detail] == ['Plugin Error']


def test_a_press_of_stop_stops_the_live_run_as_its_panels_stop_does(sim_session):
    heard = []
    run = _Held(then=lambda inputs: PanelRunResult('ended'))

    def first(inputs):
        inputs.on_stop(heard.append)
        return run(inputs)

    panels = _load(sim_session, ('pressed', _one_run_panel(first)))
    started = panels.start_run('pressed', 'go', {})
    assert run.started.wait(_WAIT_S)

    sim_session.scope.motion.stop_motion()
    run.release.set()

    assert isinstance(started.exception(timeout=_WAIT_S), PanelRunStoppedError)
    assert heard == [False]
    assert panels.panel_state('pressed').last_end is PanelRunEnd.STOPPED


def test_a_press_of_stop_takes_the_setup_question_down_and_the_run_ends_stopped(sim_session):
    panels = _load(
        sim_session,
        ('pressq', _one_run_panel(lambda inputs: PanelRunResult(str(inputs.ask('Go?'))))),
    )
    _told, wait_for, heard = _states(panels)

    started = panels.start_run('pressq', 'go', {})
    wait_for(lambda s: s.question is not None)
    sim_session.scope.motion.stop_motion()

    assert isinstance(started.exception(timeout=_WAIT_S), PanelRunStoppedError)
    assert panels.panel_state('pressq').question is None
    panels.remove_panel_state_listener(heard)


def test_a_run_that_stops_its_own_move_is_not_stopped_and_moves_again(sim_session):
    home_sim_scope(sim_session.scope)
    motion = sim_session.scope.motion

    def stops_its_move(inputs):
        with sim_session.diagnostic_claim():
            motion.start_move_xy(x_um=60000.0).stop()
            motion.move_xy(x_um=20000.0)
        return PanelRunResult('moved again')

    panels = _load(sim_session, ('stops', _one_run_panel(stops_its_move)))
    started = panels.start_run('stops', 'go', {})

    assert started.result(timeout=_WAIT_S).message == 'moved again'
    assert motion.get_current_position('X') == pytest.approx(20000.0, abs=1.0)
    assert panels.panel_state('stops').last_end is PanelRunEnd.DONE


def test_stop_is_lit_while_a_plugin_run_is_live_its_question_up_and_no_claim_held(sim_session):
    home_sim_scope(sim_session.scope)
    panels = _load(
        sim_session, ('lit', _one_run_panel(lambda inputs: PanelRunResult(str(inputs.ask('Go?')))))
    )
    _told, wait_for, heard = _states(panels)
    assert sim_session.something_to_stop is False

    started = panels.start_run('lit', 'go', {})
    question = wait_for(lambda s: s.question is not None).question
    assert sim_session.controls_lock.run_named is None  # no claim held
    assert sim_session.something_to_stop is True

    panels.answer('lit', question.question_id, True)
    started.result(timeout=_WAIT_S)
    panels.remove_panel_state_listener(heard)
    assert sim_session.something_to_stop is False


def test_stop_run_stops_a_run_another_client_started(sim_session):
    run = _Held(then=lambda inputs: PanelRunResult('ended'))
    panels = _load(sim_session, ('other', _one_run_panel(run)))
    started = sim_session.start_request(
        lambda: panels.start_run('other', 'go', {}), label='OTHER'
    ).result(timeout=_WAIT_S)
    assert run.started.wait(_WAIT_S)

    panels.stop_run('other')
    run.release.set()

    assert isinstance(started.exception(timeout=_WAIT_S), PanelRunStoppedError)
    assert run.inputs[0].is_stopping


def test_unload_stops_a_live_run_for_the_close_for_a_plugin_with_no_unregister(sim_session):
    closing = []

    def waits(inputs):
        told = threading.Event()
        inputs.on_stop(lambda close: (closing.append(close), told.set()))
        told.wait(_WAIT_S)
        return PanelRunResult('closed')

    panels = _load(sim_session, ('nounreg', _one_run_panel(waits)), unregister=False)
    _told, wait_for, heard = _states(panels)
    started = panels.start_run('nounreg', 'go', {})
    wait_for(lambda s: s.run_name == 'go')

    sim_session.unload_plugins()

    assert isinstance(started.exception(timeout=_WAIT_S), PanelRunStoppedError)
    panels.remove_panel_state_listener(heard)
    assert closing == [True]


def test_a_run_that_fails_after_the_close_began_is_reported_and_shown_nothing(
    sim_session, center_posts
):
    def fails_at_the_close(inputs):
        told = threading.Event()
        inputs.on_stop(lambda close: told.set())
        told.wait(_WAIT_S)
        raise RuntimeError('broke while closing')

    panels = _load(sim_session, ('closefail', _one_run_panel(fails_at_the_close)))
    _told, wait_for, _heard = _states(panels)
    request = sim_session.start_request(
        lambda: panels.start_run('closefail', 'go', {}), label='CLOSEFAIL'
    )
    started = request.result(timeout=_WAIT_S)
    wait_for(lambda s: s.run_name == 'go')

    sim_session.shutdown()

    assert isinstance(started.exception(timeout=_WAIT_S), PluginFailedError)
    assert center_posts.wait_for(lambda post: post.category == 'UI:CLOSEFAIL', 5)
    assert [p.shown for p in center_posts if p.category == 'UI:CLOSEFAIL'] == [False]
