# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""A route's description says what it refuses and fails with, from its member's ``Raises:`` section and the doors it enters.

Each class an entry names, with the reasons it quotes, is described under
the status each reason answers: a refusal's cause decides 422 or 409 per
reason, a fault is 500. An entry that quotes no reason is described with
every reason its class can carry. A member that enters a lane asking the
scope's activity claim, or a guarded write, adds that door's own entries
(``@api(admitted_by=...)``), so a route that a held control session
refuses says so. Each status carries the classes and reasons as
``x-outcomes``; the ``4XX`` and ``5XX`` ranges stay for what no section
declares.
"""

from __future__ import annotations

import gc
from typing import ClassVar

import pytest
from fastapi.testclient import TestClient

from _lumascope.lib.lumascope_error import Fault
from _lumascope.modules.exceptions import (
    HardwareCommandRefusedError,
    MoveFaultError,
    ProtocolRunRefusedError,
)
from _lumascope.modules.scope_session import ScopeSession
from _lumascope.modules.sequenced_capture_runner import RUN_REFUSAL_REASONS
from _lumascope.rest import problems
from _lumascope.rest.app import build_app
from tests.settings_fixtures import complete_settings

# The module's route description (`described`) is built once a run, on one
# worker, not again on each worker that draws one of these tests (`--dist
# loadgroup`, in the pytest addopts).
pytestmark = pytest.mark.xdist_group('test_a_route_describes_what_it_refuses')


@pytest.fixture(scope='module')
def described(tmp_path_factory):
    live = tmp_path_factory.mktemp('live')
    session = ScopeSession.create(complete_settings(live_folder=str(live)), simulate=True)
    try:
        with TestClient(build_app(session)) as client:
            yield client.get('/api/v1/openapi.json').json()
    finally:
        session.shutdown()


def _refusals(described: dict, path: str, method: str = 'post') -> dict[str, dict[str, list[str]]]:
    responses = described['paths'][path][method]['responses']
    return {status: r['x-outcomes'] for status, r in responses.items() if 'x-outcomes' in r}


def _status(cls: type, reason: str) -> str:
    return str(problems._CAUSE_STATUS[cls.causes[reason]])


@pytest.mark.slow
def test_each_reason_an_entry_quotes_is_described_under_the_status_it_answers(described):
    refusals = _refusals(described, '/api/v1/scope/motion/start_move_xy_by')

    for reason in ('not_connected', 'axis_absent', 'position_unread', 'lid_open_before_motion'):
        status = _status(HardwareCommandRefusedError, reason)
        assert reason in refusals[status]['HardwareCommandRefusedError'], (reason, status)
    assert {_status(HardwareCommandRefusedError, r) for r in ('axis_absent', 'not_connected')} == {
        '422',
        '503',
    }
    # A start form's route answers its job, so the move's own faults, which end
    # its operation, are described under the status the job's error carries.
    assert set(refusals['500']['MoveFaultError']) == set(MoveFaultError.causes)


@pytest.mark.slow
def test_a_well_move_names_the_stop_it_could_not_send(described):
    """A move to a well drives X and Y as one request, as ``start_move_xy`` does, so a Y
    that fails after X was driven stops X, and a STOP the board does not take is raised."""
    refusals = _refusals(described, '/api/v1/scope/motion/start_move_to_well')

    assert 'MotorStopFailedError' in refusals['500']


@pytest.mark.slow
def test_a_step_move_names_every_fault_of_the_turret_move_it_waits_on(described):
    """Going to a step turns the turret to the step's slot and waits for it, so any way that
    move fails reaches the call, not only a command the board did not take."""
    refusals = _refusals(described, '/api/v1/start_go_to_step')

    assert set(refusals['500']['MoveFaultError']) == set(MoveFaultError.causes)


@pytest.mark.slow
def test_a_bench_read_has_no_route(described):
    """The limit switches are read on the bench, not by a client: a home holds the read for minutes."""
    assert not [p for p in described['paths'] if 'read_limit_switches' in p]


def test_an_entry_that_quotes_no_reason_is_described_with_every_reason_of_its_class():
    """No published entry quotes none (the contract guard), so the rule is read on a section written here."""
    doc = 'Raises:\n    ProtocolRunRefusedError: The run was refused.\n'

    described = problems.declared(doc, problems.outcome_classes(), on_the_wire=True)

    said = {
        reason: str(status)
        for status, response in described.items()
        for reason in response['x-outcomes'].get('ProtocolRunRefusedError', [])
    }
    assert said == {r: _status(ProtocolRunRefusedError, r) for r in ProtocolRunRefusedError.causes}


@pytest.mark.slow
def test_a_run_start_is_described_with_what_a_run_can_be_refused_for(described):
    """Not every reason of the class: a third of them belong to building or editing a protocol."""
    refusals = _refusals(described, '/api/v1/protocol_runner/start_single_scan')

    said = {r for classes in refusals.values() for r in classes.get('ProtocolRunRefusedError', [])}
    assert said == set(RUN_REFUSAL_REASONS)


@pytest.mark.slow
def test_a_read_that_enters_a_lane_names_the_lanes_refusals_and_no_other(described):
    """``read_camera_temperatures_degc`` reads through the CAMERA lane, admitted whatever holds
    the scope; its route names the lane's answers and no holder's refusal."""
    refusals = _refusals(
        described, '/api/v1/scope/diagnostics/read_camera_temperatures_degc', method='get'
    )

    assert refusals['503']['HardwareCommandRefusedError'] == ['scope_disconnected']
    assert refusals['500']['LaneCallStillRunningError'] == ['call_overran', 'lane_closed']
    assert 'ControlSessionRefusedError' not in refusals.get('409', {})
    said = {r for classes in refusals.values() for rs in classes.values() for r in rs}
    assert not said & {'scope_held', 'activity_ended'}, said


@pytest.mark.slow
def test_a_guarded_write_names_the_held_and_the_closed_session_beside_its_own_refusals(described):
    refusals = _refusals(described, '/api/v1/delete_step')

    assert refusals == {
        '409': {'ControlSessionRefusedError': ['control_session_held']},
        '422': {'StepNotFoundError': ['no_such_step']},
        '503': {'SessionClosingError': ['session_closing']},
    }


@pytest.mark.slow
def test_the_remedy_door_is_the_one_route_to_a_remedy_and_names_the_held_session(described):
    """Each remedy is a guarded write reached only through ``apply_remedy``, so its
    route says a held control session refuses it, and no remedy has a route of its own."""
    refusals = _refusals(described, '/api/v1/apply_remedy')

    assert refusals['409']['ControlSessionRefusedError'] == ['control_session_held']
    remedy_routes = {'/api/v1/recover_file_writer', '/api/v1/repair_camera_driver'}
    assert remedy_routes.isdisjoint(described['paths'])


@pytest.mark.slow
def test_a_stage_position_is_read_over_the_wire_through_axis_positions_alone(described):
    """``axis_positions`` is the position read a client has; the board's own read,
    ``read_actual_position``, is the bench's and has no route."""
    assert '/api/v1/scope/motion/axis_positions' in described['paths']
    assert '/api/v1/scope/motion/read_actual_position' not in described['paths']


@pytest.mark.slow
def test_a_protocol_is_sized_over_the_wire_through_the_session_alone(described):
    """``protocol_size_advisory`` sizes a protocol with the session's run settings;
    the protocol's own two estimates take those settings as arguments and have no route."""
    assert '/api/v1/protocol_size_advisory' in described['paths']
    protocol_routes = {
        '/api/v1/handles/Protocol/{handle_id}/estimate_write_mb',
        '/api/v1/handles/Protocol/{handle_id}/size_advisory',
    }
    assert protocol_routes.isdisjoint(described['paths'])


@pytest.mark.slow
def test_a_build_names_the_held_session_and_no_lane_door(described):
    """A build writes a caller's files, so a session another client holds refuses it at
    its entry; the post-processing lane asks no claim, so no lane's refusal is named."""
    refusals = _refusals(described, '/api/v1/post_processing/start_build')

    named = {cls: reasons for classes in refusals.values() for cls, reasons in classes.items()}
    assert named['ControlSessionRefusedError'] == ['control_session_held'], named
    assert 'HardwareCommandRefusedError' not in named, named


@pytest.mark.slow
def test_the_ranges_stay_for_what_no_section_declares(described):
    responses = described['paths']['/api/v1/scope/motion/start_move_xy_by']['post']['responses']

    assert {'4XX', '5XX'} <= set(responses)


def test_a_server_refusal_is_described_under_the_status_the_server_answers():
    """The server's own refusal answers its reason's status, not its cause's: ``not_found`` is 404, not 422."""
    doc = (
        "Forget a handle.\n\nRaises:\n    ServerRefusedError: ``'not_found'``; ``'overloaded'``.\n"
    )

    described = problems.declared(doc, problems.outcome_classes(), on_the_wire=True)

    assert {status: d['x-outcomes'] for status, d in described.items()} == {
        404: {'ServerRefusedError': ['not_found']},
        503: {'ServerRefusedError': ['overloaded']},
    }


@pytest.mark.slow
def test_no_route_describes_a_blocking_call_refusal(described):
    """A REST call runs its member on a thread of its own, where no blocking call is refused, so no route answers one.

    The members keep it in their ``Raises:``: a Python caller on the UI
    thread or a worker meets it.
    """
    named_by = sorted(
        f'{method.upper()} {path}'
        for path, methods in described['paths'].items()
        for method, operation in methods.items()
        for response in operation.get('responses', {}).values()
        if 'BlockingCallRefusedError' in response.get('x-outcomes', {})
    )

    assert named_by == []
    doc = "Wait.\n\nRaises:\n    BlockingCallRefusedError: ``'wait_on_ui_thread'``.\n"
    in_process = problems.declared(doc, problems.outcome_classes(), on_the_wire=False)
    assert in_process[422]['x-outcomes'] == {'BlockingCallRefusedError': ['wait_on_ui_thread']}


@pytest.mark.slow
def test_no_route_describes_an_argument_that_is_not_a_number(described):
    """The server refuses a number that is not finite before any member
    (``invalid_request``), so no route answers ``not_a_number``.

    The members keep it in their ``Raises:``: a Python caller passing NaN
    meets it. The other reasons of the entry stay on the route.
    """
    named_by = sorted(
        f'{method.upper()} {path}'
        for path, methods in described['paths'].items()
        for method, operation in methods.items()
        for response in operation.get('responses', {}).values()
        if 'not_a_number' in response.get('x-outcomes', {}).get('ArgumentRefusedError', [])
    )

    assert named_by == []
    doc = "Move.\n\nRaises:\n    ArgumentRefusedError: ``'not_a_number'``; ``'out_of_range'``.\n"
    on_the_wire = problems.declared(doc, problems.outcome_classes(), on_the_wire=True)
    in_process = problems.declared(doc, problems.outcome_classes(), on_the_wire=False)
    assert on_the_wire[422]['x-outcomes'] == {'ArgumentRefusedError': ['out_of_range']}
    assert in_process[422]['x-outcomes'] == {
        'ArgumentRefusedError': ['not_a_number', 'out_of_range']
    }


def test_two_outcome_classes_of_one_name_fail_the_build():
    """A ``Raises:`` entry names its class by name, so a second class of that name is refused."""

    def twin(reason: str) -> type:
        class TwinError(Fault, Exception):
            causes: ClassVar[dict[str, None]] = {reason: None}

        return TwinError

    pair = (twin('zz_twin_one'), twin('zz_twin_two'))
    try:
        with pytest.raises(TypeError, match='TwinError'):
            problems.outcome_classes()
    finally:
        # Held by weak reference in __subclasses__: gone once dropped.
        del pair
        gc.collect()
    assert 'TwinError' not in problems.outcome_classes()
