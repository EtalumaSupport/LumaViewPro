# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""A motion command for hardware the scope does not have is refused, and names what is missing.

A Z-only scope asked to move X, a scope with no turret asked to turn one, a
manual scope asked for any motion: each answered as if the command had
worked. Moves returned a started move that drove nothing, the stop, the
precision mode and the acceleration limit returned silently, a turret
command on a scope with no turret parked Z and recorded a slot, and a
position read of an absent axis answered 0.0. The one refusal there was
said "check the USB cable" to a scope that never had a cable to check.

Every motion command now asks one presence question: with no motor
controller connected, a model that has one is ``not_connected`` and a
manual model has no motors; with one, an axis the scope lacks is
``axis_absent``. The refusal carries the missing part, and its words come
from it. A read of a position with no hardware behind it answers None.
The scope's own writes ask first, and the step moves of a run and of Go
To Step drive only the axes the scope has, through one conversion.
"""

from __future__ import annotations

import datetime
import threading

import pytest
from fastapi.testclient import TestClient

from _lumascope.modules.exceptions import (
    ArgumentRefusedError,
    HardwareCommandRefusedError,
    MissingPart,
    ProtocolRunRefusedError,
)
from _lumascope.modules.activity_claim import acting
from _lumascope.modules.run_events import RunEvents
from _lumascope.modules.scope_parts import Part
from _lumascope.modules.axes import AxisState, StageAxis
from _lumascope.modules.lumascope_api.simulation import SimulatedScope
from _lumascope.modules.scope_session import ScopeSession
from _lumascope.rest.app import build_app
from tests.scope_fakes import TEST_TURRET_OBJECTIVES, home_sim_scope
from tests.settings_fixtures import complete_settings
from tests.stock_channels import LED0, LED1
from tests.test_a_run_needs_every_axis_position import _settings
from tests.test_run_refusal_contract import _build_real_protocol, _make_single_step_protocol

MANUAL = ('LS620', 'LS560')
Z_ONLY = ('LS820', 'Lumi')
EVERY_MODEL = (*MANUAL, *Z_ONLY, 'LS850', 'LS850T')
_RUN_WAIT_S = 120.0


def _session(
    tmp_path,
    model: str,
    *,
    homed: bool = True,
    acquiring: tuple = (),
    simulated_scope: SimulatedScope | None = None,
    **extra,
) -> ScopeSession:
    settings = _settings(tmp_path, microscope=model, **extra)
    if model.startswith('LS850T'):
        settings['turret_objectives'] = dict(TEST_TURRET_OBJECTIVES)
    settings = complete_settings(**settings)
    for layer in acquiring:
        settings[layer]['acquire'] = 'image'
    session = ScopeSession.create(settings, simulate=True, simulated_scope=simulated_scope)
    if homed and session.scope.motor_connected:
        home_sim_scope(session.scope)
    return session


@pytest.fixture
def make_session(tmp_path):
    sessions = []

    def _make(model, **kwargs):
        session = _session(tmp_path, model, **kwargs)
        sessions.append(session)
        return session

    yield _make
    for session in sessions:
        session.shutdown()


def _spy_wire(monkeypatch, scope) -> list:
    """Every command sent to the motor board, in order."""
    sent = []
    driver = scope._motion_driver
    if not hasattr(driver, 'exchange_command'):
        return sent
    real = driver.exchange_command

    def exchange(command, *args, **kwargs):
        sent.append(command)
        return real(command, *args, **kwargs)

    monkeypatch.setattr(driver, 'exchange_command', exchange)
    return sent


def _refused(call) -> HardwareCommandRefusedError:
    with pytest.raises(HardwareCommandRefusedError) as exc:
        call()
    return exc.value


# --- The refusal names what is missing ----------------------------------------


# Every motion command, which a manual scope refuses naming its motors; a STOP
# press is taken there (below).
_MANUAL_REFUSES = {
    'move_z': lambda m: m.move_z(1000.0),
    'move_xy_by': lambda m: m.move_xy_by(dx_um=10.0),
    'start_move_xy': lambda m: m.start_move_xy(y_um=1000.0),
    'move_turret': lambda m: m.move_turret(2),
    'home_all': lambda m: m.home('ALL'),
    'home_z': lambda m: m.home('Z'),
    'home_t': lambda m: m.home('T'),
    'precision': lambda m: m.set_precision_mode(True),
    'acceleration': lambda m: m.set_acceleration_limit_pct(limit_pct=50),
    'limits': lambda m: m.axis_limits('Z'),
    'reach': lambda m: m.plate_reach('X'),
}

# The commands a Z-only scope refuses, each with the part it names.
_Z_ONLY_REFUSES = {
    'move_x': (lambda m: m.move_xy(x_um=1000.0), MissingPart(Part.AXIS, axis=StageAxis.X)),
    'move_y': (lambda m: m.start_move_xy_by(dy_um=10.0), MissingPart(Part.AXIS, axis=StageAxis.Y)),
    'move_turret': (lambda m: m.move_turret(2), MissingPart(Part.TURRET)),
    'home_t': (lambda m: m.home('T'), MissingPart(Part.TURRET)),
    'limits_x': (lambda m: m.axis_limits('X'), MissingPart(Part.AXIS, axis=StageAxis.X)),
    'reach_y': (lambda m: m.plate_reach('Y'), MissingPart(Part.AXIS, axis=StageAxis.Y)),
}


def _refused_otherwise(commands: dict, motion) -> dict:
    """Each of ``commands`` (name -> (command, expected refusal words)) that
    ``motion`` does not refuse with those words, with what it did instead."""
    wrong = {}
    for name, (command, expected) in commands.items():
        try:
            answer = command(motion)
        except HardwareCommandRefusedError as refusal:
            words = (refusal.reason, refusal.missing, str(refusal))
            if words[: len(expected)] != expected:
                wrong[name] = words
        else:
            wrong[name] = f'answered {answer!r}'
    return wrong


@pytest.mark.slow
@pytest.mark.parametrize('model', MANUAL)
def test_a_manual_scope_has_no_motors(make_session, model):
    scope = make_session(model).scope
    expected = ('axis_absent', MissingPart(Part.MOTORS), 'This microscope has no motors.')

    commands = {name: (command, expected) for name, command in _MANUAL_REFUSES.items()}
    assert _refused_otherwise(commands, scope.motion) == {}


@pytest.mark.slow
def test_a_stop_press_on_a_manual_scope_ends_the_run_and_is_taken(make_session, tmp_path):
    """A manual scope has no board to send a STOP to: a press, from Python or
    over REST, ends the run as it does on any scope and raises nothing."""
    session = make_session('LS620')
    first_scan_ended = threading.Event()
    protocol = _protocol()
    protocol.modify_time_params(
        period=datetime.timedelta(seconds=60), duration=datetime.timedelta(seconds=180)
    )
    run = session.protocol_runner.start_protocol(
        protocol,
        parent_dir=str(tmp_path),
        events=RunEvents(scan_ended=lambda *_args: first_scan_ended.set()),
    )
    assert first_scan_ended.wait(_RUN_WAIT_S), 'the first scan never ended'

    session.scope.motion.stop_motion()

    assert _wait(run) == ('aborted', 'stage_stopped')
    with TestClient(build_app(session)) as client:
        answer = client.post('/api/v1/scope/motion/stop_motion')
    assert answer.status_code == 200, answer.json()


@pytest.mark.slow
def test_a_halt_on_a_manual_scope_is_refused_naming_its_motors(make_session):
    """``halt`` is no one's press: the holder's own stop is refused where there
    are no motors, as every motion command is."""
    scope = make_session('LS620').scope
    held = scope._activity_claim.try_claim('diagnostic')
    try:
        with acting(held):
            refusal = _refused(scope.motion.halt)
    finally:
        held.release()

    assert (refusal.reason, refusal.missing) == ('axis_absent', MissingPart(Part.MOTORS))


@pytest.mark.parametrize('model', Z_ONLY)
def test_a_z_only_scope_names_the_axis_it_lacks(make_session, monkeypatch, model):
    scope = make_session(model).scope
    z_before = scope.motion.get_current_position('Z')
    sent = _spy_wire(monkeypatch, scope)

    commands = {
        name: (command, ('axis_absent', part)) for name, (command, part) in _Z_ONLY_REFUSES.items()
    }
    assert _refused_otherwise(commands, scope.motion) == {}
    assert sent == []
    # A turret command parks no Z, and the scope still answers that it has no turret.
    assert scope.motion.get_current_position('Z') == z_before
    assert scope.motion.turret_status is None


def test_a_scope_with_no_turret_names_the_turret(make_session, monkeypatch):
    scope = make_session('LS850').scope
    sent = _spy_wire(monkeypatch, scope)

    refusal = _refused(lambda: scope.motion.move_turret(3))

    assert str(refusal) == 'This microscope has no turret.'
    assert sent == []
    assert scope.motion.turret_status is None


@pytest.mark.slow
def test_the_travel_of_an_axis_the_tmcm_stage_lacks_is_refused_over_the_wire(make_session):
    """The TMCM-6110 stage has no turret: its travel was a 500 fault from the driver, and is
    now the request's refusal, as every other command for the turret is."""
    session = make_session('LS720', homed=False)
    with pytest.raises(HardwareCommandRefusedError) as python:
        session.scope.motion.axis_limits('T')
    assert (python.value.reason, python.value.missing) == ('axis_absent', MissingPart(Part.TURRET))

    with TestClient(build_app(session)) as client:
        answer = client.get('/api/v1/scope/motion/axis_limits', params={'axis': 'T'})

    assert answer.status_code == 422
    assert (answer.json()['reason'], answer.json()['detail']) == ('axis_absent', str(python.value))


def test_a_wire_client_is_told_which_part_is_missing(make_session):
    """The problem body names the missing part as data, the axis beside it, as Python's refusal does:
    a client branches on the part, not on the sentence."""
    session = make_session('LS820')

    with TestClient(build_app(session)) as client:
        answer = client.post('/api/v1/scope/motion/start_move_xy', json={'x_um': 1000.0})

    assert answer.status_code == 422
    assert answer.json()['missing'] == {
        'part': 'axis',
        'axis': 'X',
        'channel': None,
        'address': None,
    }


def test_a_part_is_built_with_exactly_the_qualifier_it_takes():
    """A stage axis's motor names its axis, a channel's LED its channel, an LED address its address,
    and every other part none: a missing part that does not say which, or says which of a part
    there is one of, is not built."""
    assert MissingPart(Part.AXIS, axis=StageAxis.Z).sentence == 'This microscope has no Z motor.'
    for wrong in (
        lambda: MissingPart(Part.AXIS),
        lambda: MissingPart(Part.CHANNEL_LED),
        lambda: MissingPart(Part.LED_ADDRESS, channel='BF'),
        lambda: MissingPart(Part.TURRET, axis=StageAxis.X),
    ):
        with pytest.raises(TypeError):
            wrong()


# parametrize-justified: each model brings up its own scope and motion boards
@pytest.mark.parametrize('model', EVERY_MODEL)
def test_a_name_that_is_no_axis_is_refused_before_the_hardware_is_asked(make_session, model):
    """A name that is no axis is the request's fault on every model, a manual one included."""
    scope = make_session(model).scope
    with pytest.raises(ArgumentRefusedError) as refused:
        scope.motion.axis_limits('Q')
    assert refused.value.reason == 'not_offered'


# --- A controller out of reach --------------------------------------------------


def test_a_pulled_cable_refuses_the_move_and_shutdown_closes_clean(make_session, monkeypatch):
    session = make_session('LS850')
    scope = session.scope
    sent = _spy_wire(monkeypatch, scope)
    monkeypatch.setattr(scope._motion_driver, 'is_connected', lambda: False)

    refusal = _refused(lambda: scope.motion.move_xy(x_um=1000.0))
    # The read of the plate reach is refused alike.
    reach_refusal = _refused(lambda: scope.motion.plate_reach('X'))

    assert (refusal.reason, refusal.missing) == ('not_connected', MissingPart(Part.MOTOR))
    assert (reach_refusal.reason, reach_refusal.missing) == (refusal.reason, refusal.missing)
    assert 'Please check the USB cable' in str(refusal)
    assert sent == []
    session.shutdown()


def test_go_to_step_on_a_scope_whose_board_did_not_come_up_is_refused(make_session, monkeypatch):
    from _lumascope.drivers.null_motorboard import NullMotionBoard

    session = make_session('LS850')
    monkeypatch.setattr(session.scope, '_motion_driver', NullMotionBoard())
    protocol = _build_real_protocol([_make_single_step_protocol().step_row(step_index=0)])

    refusal = _refused(
        lambda: session.start_go_to_step(
            protocol, 0, step_list_revision=protocol.step_list_revision
        )
    )

    assert (refusal.reason, refusal.missing) == ('not_connected', MissingPart(Part.MOTOR))


# parametrize-justified: each model brings up its own scope and motion boards
@pytest.mark.parametrize('model', EVERY_MODEL)
def test_stop_after_disconnect_says_the_scope_is_disconnected(make_session, model):
    session = make_session(model)
    session.shutdown()
    # A second disconnect is clean on every model: teardown asks first.
    session.scope.disconnect()

    refusal = _refused(session.scope.motion.stop_motion)

    assert refusal.reason == 'scope_disconnected'


# --- Reads ------------------------------------------------------------------------


@pytest.mark.parametrize(
    ('model', 'absent'), [('LS820', ('X', 'Y', 'T')), ('LS850', ('T',)), ('LS620', 'XYZT')]
)
def test_a_position_read_of_an_absent_axis_answers_none(make_session, model, absent):
    scope = make_session(model).scope
    for axis in absent:
        if axis == 'T':
            assert scope.motion.turret_status is None
            continue
        assert scope.motion.get_current_position(axis) is None
        assert scope.motion.target_positions.get(axis) is None
        assert scope.motion.read_actual_position(axis) is None
    # The turret has a slot, not a position: the stage axes only.
    stage_axes = set(scope.capabilities.axes) - set(absent) - {'T'}
    assert set(scope.motion.get_current_positions()) == stage_axes
    assert set(scope.motion.target_positions) == stage_axes


def test_after_disconnect_every_read_answers_none(make_session):
    session = make_session('LS850T')
    session.shutdown()
    motion = session.scope.motion
    for axis in 'XYZ':
        assert motion.get_current_position(axis) is None
        assert motion.target_positions.get(axis) is None
    assert motion.get_current_positions() == {}
    assert motion.target_positions == {}


def test_a_present_axis_that_lost_its_reference_keeps_its_number(make_session):
    scope = make_session('LS820').scope
    scope.motion.move_z(3000.0)
    scope.motion._set_axis_state('Z', AxisState.UNKNOWN)

    assert scope.motion.get_current_position('Z') == pytest.approx(3000.0, abs=1.0)


# --- The flows that drive only what the scope has --------------------------------


def _wait(run):
    """The run's outcome, once its files are done, so the next run is admitted."""
    outcome = run.result(timeout=_RUN_WAIT_S)
    run.files.result(timeout=_RUN_WAIT_S)
    return outcome.status, outcome.reason


def _protocol(n_scans: int | None = None, rows=None):
    step = {**_make_single_step_protocol().step_row(step_index=0), 'Z': 3000.0}
    rows = rows or [step]
    if n_scans is None:
        return _build_real_protocol(rows)
    # A period of 1.2 s, and a duration that fits n_scans of them.
    return _build_real_protocol(rows, period_min=0.02, duration_hrs=0.02 * n_scans / 60)


@pytest.mark.slow
@pytest.mark.parametrize('model', ('LS620', 'LS820'))
def test_a_time_lapse_returns_to_its_first_step_on_the_axes_it_has(
    make_session, monkeypatch, tmp_path, model
):
    import _lumascope.modules.protocol_step_runner as step_runner

    # The return between scans fails as a transient scan failure: the run
    # completes regardless, so the return's own outcome is what is read.
    returns = []
    real = step_runner.ProtocolStepRunner.default_move

    def default_move(self, *args, **kwargs):
        try:
            real(self, *args, **kwargs)
        except Exception as ex:
            returns.append(ex)
            raise
        returns.append(None)

    monkeypatch.setattr(step_runner.ProtocolStepRunner, 'default_move', default_move)
    session = make_session(model)
    runner = session.protocol_runner

    run = runner.start_protocol(
        protocol=_protocol(n_scans=3),
        parent_dir=str(tmp_path),
    )

    assert _wait(run) == ('completed', 'completed')
    assert returns and all(r is None for r in returns), returns


@pytest.mark.slow
@pytest.mark.parametrize('model', MANUAL)
def test_a_single_scan_and_a_composite_on_a_manual_scope_complete(make_session, tmp_path, model):
    session = make_session(model, acquiring=('BF', LED0, LED1))
    runner = session.protocol_runner

    run = runner.start_single_scan(
        protocol=_protocol(),
        parent_dir=str(tmp_path),
    )
    assert _wait(run) == ('completed', 'completed')
    assert runner.run_composite(parent_dir=str(tmp_path)).status == 'completed'


def test_a_z_stack_on_a_z_only_scope_returns_z_to_its_start(make_session, tmp_path, caplog):
    session = make_session(
        'LS820',
        zstack={'step_size_um': 50, 'range_um': 200, 'position': 'center'},
    )
    scope = session.scope
    scope.motion.move_z(3000.0)
    runner = session.protocol_runner

    assert _wait(runner.start_zstack(channel='BF', parent_dir=str(tmp_path))) == (
        'completed',
        'completed',
    )
    scope.motion.wait_until_finished_moving(timeout_s=30)

    assert scope.motion.get_current_position('Z') == pytest.approx(3000.0, abs=1.0)
    assert [r.getMessage() for r in caplog.records if r.levelname in ('ERROR', 'CRITICAL')] == []


def test_go_to_step_on_a_z_only_scope_moves_z(make_session):
    session = make_session('LS820')
    protocol = _protocol()

    session.go_to_step(protocol, 0, step_list_revision=protocol.step_list_revision)

    assert session.scope.motion.get_current_position('Z') == pytest.approx(3000.0, abs=1.0)


@pytest.mark.slow
@pytest.mark.parametrize('model', MANUAL)
def test_go_to_step_on_a_manual_scope_moves_nothing_and_loads_the_layer(make_session, model):
    protocol = _protocol()
    session = make_session(
        model, BF={'exposure_ms': protocol.step_row(step_index=0)['Exposure'] + 1.0}
    )

    going = session.start_go_to_step(protocol, 0, step_list_revision=protocol.step_list_revision)
    assert going.done() and going.result() is None
    assert session.channel_settings('BF').exposure_ms == protocol.step_row(step_index=0)['Exposure']


# --- The run asks presence before it asks about the home --------------------------


def test_an_unhomed_z_only_scope_with_an_xy_protocol_is_told_it_has_no_xy(make_session, tmp_path):
    session = make_session('LS820', homed=False)
    runner = session.protocol_runner
    a = {**_make_single_step_protocol().step_row(step_index=0), 'Label': 'a', 'X': 10.0, 'Y': 10.0}
    b = {**a, 'Label': 'b', 'X': 30.0, 'Y': 30.0}

    with pytest.raises(ProtocolRunRefusedError) as exc:
        runner.start_single_scan(
            protocol=_build_real_protocol([a, b]),
            parent_dir=str(tmp_path),
        )

    assert exc.value.reason == 'positions_unreachable'
