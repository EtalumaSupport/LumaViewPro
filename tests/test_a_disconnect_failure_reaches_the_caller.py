# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""A part that does not shut down cleanly reaches whoever shut the scope down.

Before, `disconnect` caught each part's failure, logged it, posted its own
popup and returned a bool no caller read. The GUI mutes notifications before
it shuts down, so the popup was never seen, and `shutdown` returned nothing,
so an SDK or REST caller was never told. Now `disconnect` runs every step,
then raises one `ScopeDisconnectFailedError` naming each step that failed on its
board, as data (`failures`); the paths already failing for another reason
report it and keep their own fault.
"""

from unittest.mock import MagicMock

import pytest

from _lumascope.drivers.exceptions import BoardNoReplyError
from _lumascope.drivers.null_ledboard import NullLEDBoard
from _lumascope.drivers.null_motorboard import NullMotionBoard
from _lumascope.modules.exceptions import (
    DisconnectFailure,
    DisconnectStep,
    MotorStopFailedError,
    ScopeDisconnectFailedError,
)
from _lumascope.modules.live_work import SessionLifecycle
from _lumascope.modules.lumascope_api import Lumascope
from _lumascope.modules.notification_center import outcome_of
from _lumascope.modules.scope_parts import Board
from _lumascope.modules.scope_session import ScopeSession
from tests.scope_fakes import build_scope
from tests.settings_fixtures import complete_settings


@pytest.fixture
def sim_scope():
    """A simulated scope, not streaming; its own disconnect is repeatable."""
    scope = build_scope(simulate=True)
    yield scope
    scope.disconnect()


def test_the_fault_names_the_board_and_step_in_its_own_words_and_is_chained(sim_scope):
    driver_error = RuntimeError('port gone')
    sim_scope._led_driver.disconnect = MagicMock(side_effect=driver_error)

    with pytest.raises(ScopeDisconnectFailedError) as excinfo:
        sim_scope.disconnect()

    fault = excinfo.value
    assert fault.__cause__ is driver_error
    assert fault.reason == 'disconnect_failed'
    # The driver's error carries no reason; a client reads the failure, never the error.
    assert fault.failures == (DisconnectFailure(Board.LED, DisconnectStep.DISCONNECT, None),)
    assert 'LED controller did not shut down cleanly' in str(fault)
    assert outcome_of(fault).shown_words == str(fault), 'the person reads its own words'


def test_two_boards_failing_are_one_fault_naming_both_in_teardown_order(sim_scope):
    led_error, camera_error = RuntimeError('led'), RuntimeError('camera')
    sim_scope._led_driver.disconnect = MagicMock(side_effect=led_error)
    sim_scope._camera_driver.disconnect = MagicMock(side_effect=camera_error)

    with pytest.raises(ScopeDisconnectFailedError) as excinfo:
        sim_scope.disconnect()

    assert [(f.board, f.step) for f in excinfo.value.failures] == [
        (Board.LED, DisconnectStep.DISCONNECT),
        (Board.CAMERA, DisconnectStep.DISCONNECT),
    ]
    assert excinfo.value.__cause__ is led_error


def test_an_led_off_that_failed_is_the_led_controllers_failure_ahead_of_the_rest(sim_scope):
    """The sample may be left lit, so it is reported as the motor stop is."""
    board_error = BoardNoReplyError('no response from LED board')
    sim_scope._led_driver.leds_off = MagicMock(side_effect=board_error)

    with pytest.raises(ScopeDisconnectFailedError) as excinfo:
        sim_scope.disconnect()

    fault = excinfo.value
    assert fault.failures[0] == DisconnectFailure(
        Board.LED, DisconnectStep.LEDS_OFF, 'board_no_reply'
    )
    assert fault.__cause__ is board_error
    assert 'may still be lit' in str(fault)


def test_one_board_failing_two_steps_is_two_failures_in_teardown_order(sim_scope):
    """The LED controller's off and its disconnect are separate facts: the sample
    may be lit, and the port may be held."""
    sim_scope._led_driver.leds_off = MagicMock(side_effect=BoardNoReplyError('no reply'))
    sim_scope._led_driver.disconnect = MagicMock(side_effect=RuntimeError('port gone'))

    with pytest.raises(ScopeDisconnectFailedError) as excinfo:
        sim_scope.disconnect()

    assert [(f.board, f.step) for f in excinfo.value.failures] == [
        (Board.LED, DisconnectStep.LEDS_OFF),
        (Board.LED, DisconnectStep.DISCONNECT),
    ]


def test_a_failure_is_refused_a_step_its_board_does_not_take():
    """Only the LED controller has an off and only the motor controller a STOP."""
    for board, step in [
        (Board.CAMERA, DisconnectStep.LEDS_OFF),
        (Board.LED, DisconnectStep.MOTOR_STOP),
        (Board.MOTOR, DisconnectStep.LEDS_OFF),
    ]:
        with pytest.raises(TypeError, match=f'no {step} step'):
            DisconnectFailure(board, step)


def test_disconnect_led_failure_raises_after_resetting_the_slot(sim_scope, monkeypatch):
    monkeypatch.setattr(
        sim_scope._led_driver,
        'disconnect',
        MagicMock(side_effect=RuntimeError('boom')),
        raising=False,
    )
    with pytest.raises(ScopeDisconnectFailedError) as excinfo:
        sim_scope.disconnect()
    assert [(f.board, f.step) for f in excinfo.value.failures] == [
        (Board.LED, DisconnectStep.DISCONNECT)
    ]
    assert isinstance(sim_scope._led_driver, NullLEDBoard), (
        'disconnect must reset the LED slot to NullLEDBoard even on failure'
    )


def test_disconnect_motion_failure_raises_after_resetting_the_slot(sim_scope, monkeypatch):
    monkeypatch.setattr(
        sim_scope._motion_driver,
        'disconnect',
        MagicMock(side_effect=RuntimeError('boom')),
        raising=False,
    )
    with pytest.raises(ScopeDisconnectFailedError) as excinfo:
        sim_scope.disconnect()
    assert [(f.board, f.step) for f in excinfo.value.failures] == [
        (Board.MOTOR, DisconnectStep.DISCONNECT)
    ]
    assert isinstance(sim_scope._motion_driver, NullMotionBoard), (
        'disconnect must reset the motion slot to NullMotionBoard even on failure'
    )


def test_disconnect_camera_failure_raises(sim_scope):
    """A camera whose disconnect raises still has its slot cleared, and the
    failure is raised naming the camera's disconnect in words true of a camera
    on any cable, USB or GigE."""
    sim_scope._camera_driver.disconnect = MagicMock(side_effect=RuntimeError('boom'))
    with pytest.raises(ScopeDisconnectFailedError) as excinfo:
        sim_scope.disconnect()
    assert [(f.board, f.step) for f in excinfo.value.failures] == [
        (Board.CAMERA, DisconnectStep.DISCONNECT)
    ]
    assert 'The camera did not shut down cleanly; it may stay held until' in str(excinfo.value)
    assert 'USB' not in str(excinfo.value)
    assert sim_scope._camera_driver is None, (
        'disconnect must reset self.camera even when teardown raises'
    )


def test_a_camera_that_answers_false_is_not_a_failed_part(sim_scope):
    # False also means "already gone": a camera unplugged earlier must not
    # read as a teardown failure when the app closes.
    sim_scope._camera_driver.disconnect = MagicMock(return_value=False)

    sim_scope.disconnect()

    assert sim_scope._camera_driver is None


@pytest.mark.parametrize(
    'stop_error', [MotorStopFailedError(), RuntimeError('bus gone')], ids=['stop', 'other']
)
def test_a_failed_stop_does_not_skip_the_board_teardown(sim_scope, monkeypatch, stop_error):
    from _lumascope.drivers.null_ledboard import NullLEDBoard
    from _lumascope.drivers.null_motorboard import NullMotionBoard

    monkeypatch.setattr(sim_scope.motion, '_stop', MagicMock(side_effect=stop_error))

    with pytest.raises(ScopeDisconnectFailedError) as excinfo:
        sim_scope.disconnect()

    assert [(f.board, f.step) for f in excinfo.value.failures] == [
        (Board.MOTOR, DisconnectStep.MOTOR_STOP)
    ]
    assert excinfo.value.__cause__ is stop_error
    assert isinstance(sim_scope._led_driver, NullLEDBoard)
    assert isinstance(sim_scope._motion_driver, NullMotionBoard)
    assert sim_scope._camera_driver is None


def test_session_shutdown_raises_it_and_a_second_call_completes(tmp_path):
    session = ScopeSession.create(complete_settings(live_folder=str(tmp_path)), simulate=True)
    scope = session.scope
    scope._motion_driver.disconnect = MagicMock(side_effect=RuntimeError('port gone'))

    with pytest.raises(ScopeDisconnectFailedError) as excinfo:
        session.shutdown()

    assert [(f.board, f.step) for f in excinfo.value.failures] == [
        (Board.MOTOR, DisconnectStep.DISCONNECT)
    ]
    assert session.live_work.lifecycle == SessionLifecycle.OPEN
    session.shutdown()
    assert session.live_work.lifecycle == SessionLifecycle.CLOSED


def _disconnect_then_fail(monkeypatch):
    real = Lumascope.disconnect

    def disconnect(self):
        real(self)
        raise ScopeDisconnectFailedError({(Board.CAMERA, DisconnectStep.DISCONNECT): None})

    monkeypatch.setattr(Lumascope, 'disconnect', disconnect)


def _record_reports(monkeypatch):
    from _lumascope.modules.notification_center import notifications

    reported = []
    monkeypatch.setattr(
        notifications, 'report_outcome', lambda exception, **kw: reported.append(exception)
    )
    return reported


def test_a_failed_construction_keeps_its_fault_and_reports_the_disconnect(monkeypatch):
    _disconnect_then_fail(monkeypatch)
    reported = _record_reports(monkeypatch)
    construction_error = RuntimeError('construction')
    monkeypatch.setattr(ScopeSession, '__init__', MagicMock(side_effect=construction_error))

    with pytest.raises(RuntimeError) as excinfo:
        ScopeSession.create(complete_settings(), simulate=True)

    assert excinfo.value is construction_error
    # The factory reports its own fault first, then the part that did not shut down.
    assert reported[0] is construction_error
    assert [type(e) for e in reported[1:]] == [ScopeDisconnectFailedError]


def test_a_failed_bring_up_keeps_its_fault_and_reports_the_disconnect(monkeypatch, tmp_path):
    _disconnect_then_fail(monkeypatch)
    reported = _record_reports(monkeypatch)
    configure_error = RuntimeError('configure')
    monkeypatch.setattr(ScopeSession, '_configure_scope', MagicMock(side_effect=configure_error))

    with pytest.raises(RuntimeError) as excinfo:
        ScopeSession.create(complete_settings(live_folder=str(tmp_path)), simulate=True)

    assert excinfo.value is configure_error
    # The factory reports its own fault first, then the part that did not shut down.
    assert reported[0] is configure_error
    assert [type(e) for e in reported[1:]] == [ScopeDisconnectFailedError]


# parametrize-justified: each model is its own motor driver over its own simulated board
@pytest.mark.parametrize('model', ['LS720', 'LS850T'])
def test_a_stop_that_finds_the_controller_gone_is_nothing_to_stop(model, caplog):
    """A cable pulled while the stage is idle is found by the shutdown STOP's own write.

    Nothing writes to an idle motor controller, so the STOP is the exchange
    that finds it gone; a controller gone is nothing to stop, as when the
    presence question before the STOP finds it gone. The shutdown raises
    nothing for it and says so once, as a warning.
    """
    scope = build_scope(simulate=True, sim_model=model)
    scope.simulation.unplug(Board.MOTOR)
    assert scope.motor_connected

    scope.disconnect()

    gone = [r for r in caplog.records if 'already gone at shutdown' in r.getMessage()]
    assert [r.levelname for r in gone] == ['WARNING']
    assert not [r for r in caplog.records if 'did not complete' in r.getMessage()]


def test_each_failed_steps_traceback_is_logged_once(sim_scope, caplog):
    """The step the raise is chained from rides the chain to its reporter; every other step is logged where it was caught."""
    from _lumascope.modules.notification_center import notifications

    # a stand-in by design: the simulator has no fault that fails a board's
    # off or its own disconnect with a marked error.
    sim_scope._led_driver.leds_off = MagicMock(side_effect=RuntimeError('LED_OFF_MARKER'))
    sim_scope._motion_driver.disconnect = MagicMock(side_effect=RuntimeError('MOTOR_PORT_MARKER'))

    with pytest.raises(ScopeDisconnectFailedError) as excinfo:
        sim_scope.disconnect()
    notifications.report_outcome(excinfo.value, solicited=False, category='Hardware')

    assert caplog.text.count('RuntimeError: LED_OFF_MARKER') == 1
    assert caplog.text.count('RuntimeError: MOTOR_PORT_MARKER') == 1


def test_the_exit_hook_logs_the_disconnect_it_swallows(sim_scope, caplog):
    """No reporter runs at exit, so the hook's own line carries the raise and its chain."""
    # a stand-in by design: as above.
    sim_scope._motion_driver.disconnect = MagicMock(side_effect=RuntimeError('EXIT_MARKER'))

    sim_scope._emergency_shutdown()

    [hooked] = [r for r in caplog.records if 'the disconnect did not complete' in r.getMessage()]
    assert isinstance(hooked.exc_info[1], ScopeDisconnectFailedError)
    assert caplog.text.count('RuntimeError: EXIT_MARKER') == 1
