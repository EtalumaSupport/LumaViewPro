# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""Every session that runs its startup motion starts its metrics after the motion's end.

The session starts them, so every host has them -- the GUI, the REST
server, a script and a customer's own window -- with no call of its own:
the host's environment line (``[ENV METRICS]``) first, once a process,
then the periodic ticks in the metrics log. Started on the diagnostics
lane, so the motion's end, which holds the scope and the window's
controls, never waits on the environment line's Defender read. Once a
session: a later startup motion starts nothing. A read of the host that
Windows refuses still starts them. A session whose close has begun starts
none, so a start still queued when the close stops them starts nothing.

Also here: the ctx.metrics_logger absence sweep. The retired
AppContext mirror has no runtime guard (AppContext is a plain
dataclass; nothing reds if future code recreates the field), so the
sweep is the creep-back guard -- and it must include lumaviewpro.py
explicitly, because the package walker only sees src/_lumascope/modules/ and ui/
while the only realistic creep-back site is exactly lumaviewpro.py.
"""

import ast
import concurrent.futures
import logging
import threading
from types import SimpleNamespace

import pytest

import tests.ast_seams as ast_seams
from _lumascope.modules import host_resources, scope_session
from _lumascope.modules.scope_session import ScopeSession
from _lumascope.modules.sequential_io_executor import IOTask
from tests.conftest import a_roomy_host
from tests.settings_fixtures import complete_settings


@pytest.fixture
def metrics_lines(caplog):
    """The metrics log's lines, as the session writes them."""
    caplog.set_level(logging.INFO, logger='LVP.metrics')
    return lambda: [r.getMessage() for r in caplog.records if r.name == 'LVP.metrics']


@pytest.fixture
def created(tmp_path):
    """Sessions ``create`` brings up on the simulator; each shut down after the test."""
    sessions = []

    def bring_up():
        session = ScopeSession.create(complete_settings(live_folder=str(tmp_path)), simulate=True)
        sessions.append(session)
        return session

    yield bring_up
    for session in sessions:
        session.shutdown()


WAIT_S = 60.0


def _started(session) -> None:
    """Return once the metrics start the startup motion's end queued has run."""
    session.executor_bundle.diagnostics_executor.call(
        IOTask(action=lambda: None), 'drain', timeout_s=WAIT_S
    )


def _environment(lines):
    return [line for line in lines if line.startswith('[ENV METRICS]')]


def _ticks(lines):
    return [line for line in lines if line.startswith('[GC METRICS]')]


def test_a_session_that_runs_its_startup_motion_logs_its_environment_then_its_ticks(
    created, metrics_lines
):
    session = created()
    assert metrics_lines() == [], 'nothing before the startup motion'

    session.startup_motion()
    _started(session)

    lines = metrics_lines()
    assert _environment(lines) == lines[:1], lines
    assert len(_ticks(lines)) == 1, f'the start logs one tick at once: {lines}'


def test_a_second_startup_motion_raises_nothing_and_starts_nothing(created, metrics_lines):
    session = created()
    session.startup_motion()
    _started(session)
    started = len(_ticks(metrics_lines()))

    session.startup_motion()
    _started(session)

    assert len(_ticks(metrics_lines())) == started == 1


def test_a_session_whose_host_read_windows_refuses_still_starts_its_metrics(
    created, metrics_lines, monkeypatch
):
    # A stand-in by design: the refusal is Windows' (DXGI listing no GPUs),
    # which neither the simulator nor this PC produces.
    def refused(save_folder, *, read_gpus):
        if save_folder is None:
            return a_roomy_host(save_folder, read_gpus=read_gpus)
        raise OSError('CreateDXGIFactory1 failed: 0x887a0004')

    monkeypatch.setattr(host_resources, 'read_host', refused)
    session = created()

    session.startup_motion()
    _started(session)

    assert session.host_reading is None, 'precondition: the read was refused'
    assert len(_ticks(metrics_lines())) == 1


def test_a_display_a_host_attaches_is_logged_in_the_metrics_ticks(created, metrics_lines):
    # A stand-in by design: the display is the GUI's widget, which the test
    # process cannot build; the subject is the tick it feeds.
    display = SimpleNamespace(
        display_fps=lambda: 24.0,
        frame_interval_percentiles_ms=lambda: {},
        frames_since=lambda mark: None,
    )
    session = created()
    session.attach_metrics_display(display)

    session.startup_motion()
    _started(session)

    assert any('display_fps=24.0' in line for line in metrics_lines()), metrics_lines()


def test_a_session_that_never_runs_its_startup_motion_starts_none(created, metrics_lines):
    created().shutdown()

    assert metrics_lines() == []


def test_a_process_logs_its_environment_once_whatever_its_sessions(created, metrics_lines):
    for _ in range(2):
        session = created()
        session.startup_motion()
        _started(session)
        session.shutdown()

    lines = metrics_lines()
    assert len(_environment(lines)) == 1, lines
    assert len(_ticks(lines)) == 2, f'each session starts its own ticks: {lines}'


def test_the_startup_motion_ends_while_the_environment_line_is_still_being_read(
    created, metrics_lines, monkeypatch
):
    """The motion's end never waits on the Defender read; the line and the ticks follow once it is read."""
    read = threading.Event()
    the_line = scope_session.log_environment_once

    # A stand-in by design: the slow read is PowerShell's Get-MpComputerStatus,
    # which runs only on Windows; held here until the test lets it go.
    def held_line():
        assert read.wait(WAIT_S), 'the test never let the read go'
        the_line()

    monkeypatch.setattr(scope_session, 'log_environment_once', held_line)
    session = created()

    motion = session.start_startup_motion()
    try:
        done, _ = concurrent.futures.wait([motion], timeout=WAIT_S)
        assert done, 'the startup motion waited on the environment read'
        assert metrics_lines() == [], 'nothing logged while the read is held'
    finally:
        read.set()
    _started(session)

    lines = metrics_lines()
    assert _environment(lines) == lines[:1], lines
    assert len(_ticks(lines)) == 1, lines


def test_a_start_that_runs_once_the_close_has_begun_starts_no_ticks(created, metrics_lines):
    """The start a lane runs after the close's stop finds the close begun, and starts nothing.

    The start is called on the closed session as the lane would run one
    still queued at the close: which of the two runs first is the
    scheduler's, so the order is set here rather than raced.
    """
    session = created()
    session.shutdown()

    session._start_metrics()

    assert _ticks(metrics_lines()) == []


def test_the_close_stops_the_metrics_only_once_it_has_waited_for_the_startup_motion():
    """The close stops them after its wait for that motion, before the teardown.

    Scanned: the close's order is the contract, and nothing a caller
    observes outlives the teardown's own stop of the scheduler.
    """
    tree = ast_seams.parse_module('src/_lumascope/modules/scope_session.py')
    finish = next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef) and node.name == '_finish_live_work'
    )
    statements = [ast.unparse(s) for s in finish.body]
    wait = next(i for i, s in enumerate(statements) if s.startswith('while True:'))
    stops = [i for i, s in enumerate(statements) if 'self._stop_metrics()' in s]

    assert stops and all(i > wait for i in stops), statements


def test_each_lvp_host_asks_for_its_plugins_at_its_bring_up():
    """The motion's end reads the cadence once, so a plugin that turns engineering mode on has done it first.

    Bring-up ends before any startup motion, and a window that loaded them
    after it would hold its UI thread. Scanned: a plugin that turns the mode
    on is the engineering plugin, which no test environment installs.
    """
    hosts = {
        'lumaviewpro.py': 'ScopeSession.start_window_bring_up',
        'qt/host.py': 'ScopeSession.start_window_bring_up',
        'src/_lumascope/rest/headless.py': 'ScopeSession.create',
    }
    wrong = {}
    for path, bring_up in hosts.items():
        calls = [
            (ast.unparse(node.func), {keyword.arg for keyword in node.keywords})
            for node in ast.walk(ast_seams.parse_module(path))
            if isinstance(node, ast.Call)
        ]
        asks = ['plugins' in passed for callee, passed in calls if callee == bring_up]
        late = [callee for callee, _passed in calls if callee.endswith('.load_plugins')]
        if asks != [True] or late:
            wrong[path] = (asks, late)

    assert wrong == {}, wrong


class TestCtxMirrorStaysRetired:
    def test_no_production_read_of_ctx_metrics_logger(self):
        """ctx.metrics_logger was a Rule-2 mirror of scope.metrics_logger
        that went stale at every reconnect; it is retired and must not
        creep back. lumaviewpro.py is scanned explicitly -- the package
        walker cannot see top-level files, and the retired readers
        lived exactly there."""
        offenders = []

        def scan(rel_path, tree):
            for node in ast.walk(tree):
                if not (isinstance(node, ast.Attribute) and node.attr == 'metrics_logger'):
                    continue
                value = node.value
                is_ctx = isinstance(value, ast.Name) and value.id == 'ctx'
                is_ctx_attr = isinstance(value, ast.Attribute) and value.attr == 'ctx'
                if is_ctx or is_ctx_attr:
                    offenders.append(f'{rel_path}:{node.lineno}')

        for rel_path, tree in ast_seams.iter_package_modules(('src/_lumascope/modules', 'ui')):
            scan(rel_path, tree)
        scan('lumaviewpro.py', ast_seams.parse_module('lumaviewpro.py'))

        assert not offenders, (
            'ctx.metrics_logger is a retired mirror of scope.metrics_logger '
            '(it went stale at reconnect); read the scope via the session '
            f'instead. Reads found: {offenders}'
        )
