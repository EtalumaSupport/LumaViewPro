# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""A scan a run's listener heard start is heard end, however the scan ended.

Every ``scan_started`` is followed by one ``scan_ended`` of the same scan,
before the run's ``run_ended``: for a scan a Stop or a fault cut as for one
that finished, so a client that waits for a scan's end is never left waiting
on a run that is over.

Driven end to end on the simulated scope, one scan of two steps for each way
a scan is cut.
"""

import contextlib
import threading

import pytest

from _lumascope.modules import common_utils
from _lumascope.modules.protocol_step_runner import ProtocolStepRunner
from _lumascope.modules.run_events import RunEvents
from _lumascope.modules.scope_parts import Board
from _lumascope.modules.scope_session import ScopeSession
from tests.disk_fakes import the_start_finds_room
from tests.scope_fakes import home_sim_scope
from tests.settings_fixtures import complete_settings
from tests.test_a_run_needs_every_axis_position import COMPLETION_TIMEOUT, _settings
from tests.test_a_stop_press_ends_the_live_run import _HOLD_WAIT_S, _steps
from tests.test_run_refusal_contract import _build_real_protocol


def _nothing(*_args):
    """No act at this point of the run."""


def _hold_the_first_move(session, _patched):
    return session.scope.simulation.start_hold_axis('X')


def _hold_the_first_move_until_it_stalls(session, patched):
    patched.setattr(session.scope.motion, '_MOVE_STALL_WINDOW_S', 0.5)
    session.scope.simulation.start_hold_axis('X')


def _fill_the_disk_after_the_start(_session, patched):
    patched.setattr(
        common_utils, 'check_disk_space_ok', the_start_finds_room(lambda path, mb: (False, 1.0))
    )


def _break_the_second_step(_session, patched):
    # a stand-in by design: a defect of LumaViewPro's own, which no
    # simulated part can produce.
    real = ProtocolStepRunner.scan_iterate

    def _raises_at_the_second_step(self, dt=None):
        if self._p._curr_step == 1:
            raise TypeError('a defect in a step')
        return real(self, dt)

    patched.setattr(ProtocolStepRunner, 'scan_iterate', _raises_at_the_second_step)


def _stop_once_held(_session, run, held):
    held.result(_HOLD_WAIT_S)
    run.stop()


def _unplug_the_motor_board(session):
    session.scope.simulation.unplug(Board.MOTOR)


def _open_the_lid(session):
    session.scope.simulation.interlock(lid_open=True)


# How the scan is cut, the scope's model, what is done before the run, once
# it has started, and as its second step starts, and the run's ending.
_ENDINGS = (
    (
        'stopped during the first move',
        'LS850',
        _hold_the_first_move,
        _stop_once_held,
        _nothing,
        'stopped',
    ),
    (
        'the stage stalls during the first move',
        'LS850',
        _hold_the_first_move_until_it_stalls,
        _nothing,
        _nothing,
        'position_lost',
    ),
    (
        'the disk is full as the scan starts',
        'LS850',
        _fill_the_disk_after_the_start,
        _nothing,
        _nothing,
        'disk_space_critical',
    ),
    (
        'the motor board is lost at step 2',
        'LS850',
        _nothing,
        _nothing,
        _unplug_the_motor_board,
        'hardware_disconnected',
    ),
    ('the lid is opened at step 2', 'LS720', _nothing, _nothing, _open_the_lid, 'interlock'),
    (
        'a defect in step 2',
        'LS850',
        _break_the_second_step,
        _nothing,
        _nothing,
        'run_loop_crashed',
    ),
)


@contextlib.contextmanager
def _homed_session(folder, model):
    session = ScopeSession.create(
        complete_settings(**_settings(folder, microscope=model)), simulate=True
    )
    try:
        # The LS720's stage controller has no fast timing to home on.
        if model == 'LS720':
            session.scope.motion.home()
        else:
            home_sim_scope(session.scope)
        yield session
    finally:
        session.shutdown()


def _what_a_cut_scan_tells(session, patched, folder, before, once_started, at_step_2):
    """The scan and run events one cut scan sent, in order, and the run's outcome."""
    heard = []
    run_ended = threading.Event()

    def _step_started(step):
        if step.step_index == 1:
            at_step_2(session)

    def _run_ended(_ended):
        heard.append('run_ended')
        run_ended.set()

    armed = before(session, patched)
    run = session.protocol_runner.start_single_scan(
        protocol=_build_real_protocol(_steps(40.0, 80.0)),
        parent_dir=str(folder),
        events=RunEvents(
            scan_started=lambda started: heard.append(('scan_started', started.scan_index)),
            scan_ended=lambda ended: heard.append(('scan_ended', ended.scan_index)),
            step_started=_step_started,
            run_ended=_run_ended,
        ),
    )
    once_started(session, run, armed)
    outcome = run.result(timeout=COMPLETION_TIMEOUT)
    assert run_ended.wait(COMPLETION_TIMEOUT), 'the run was never told ended'
    return heard, outcome


@pytest.mark.slow
def test_every_way_a_scan_is_cut_tells_its_end_before_the_runs(tmp_path, monkeypatch):
    wrong = {}
    for number, (cut, model, before, once_started, at_step_2, reason) in enumerate(_ENDINGS):
        folder = tmp_path / str(number)
        folder.mkdir()
        with _homed_session(folder, model) as session, monkeypatch.context() as patched:
            heard, outcome = _what_a_cut_scan_tells(
                session, patched, folder, before, once_started, at_step_2
            )
        assert outcome.reason == reason, f'{cut}: the run ended another way: {outcome}'
        if heard != [('scan_started', 0), ('scan_ended', 0), 'run_ended']:
            wrong[cut] = heard
    assert not wrong, f'a scan heard starting was not heard ending once, before its run: {wrong}'
