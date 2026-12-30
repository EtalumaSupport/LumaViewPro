# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""Going to a protocol step is one Session member, driven on the protocol's plate.

The GUI's step navigation composed the move itself: it looked the turret
slot up, then moved X and Y through the motion API's plate frame, which
converts against the plate the SESSION has selected. A protocol written for
one plate, navigated after the operator picked another, was driven to the
wrong place; a run of the same protocol went to the right one, because the
run engine converted against the protocol's plate with its own copy of the
conversion. A script had neither.

``ScopeSession.go_to_step`` goes to a step as a click does, through
``ProtocolsAPI.step_targets``, the one conversion the run engine now calls
too: every refusal asked before anything moves, then one task on the motion
lane that asks about every axis once and starts the moves, then one on the
LED board's lane that stores the step and lights its preview.
"""

from __future__ import annotations

import ast
import copy
import datetime
import logging
import threading
from typing import ClassVar

import pandas as pd
import pytest

from _lumascope.modules.exceptions import (
    AxisStateUnknownError,
    CameraSettingFailedError,
    HardwareCommandRefusedError,
    PositionOutOfRangeError,
    ProtocolRunRefusedError,
)
from _lumascope.modules.image_mode import ImageMode
from _lumascope.modules.lumascope_api.illumination import LedState
from _lumascope.modules.protocol import Protocol, StepListChangedError, StepNotFoundError
from _lumascope.modules.scope_session import ScopeSession, ShownChannel
from tests.ast_seams import parse_module, production_modules, walk_defs
from tests.scope_fakes import TEST_TURRET_OBJECTIVES, channel_reading, home_sim_scope
from tests.settings_fixtures import complete_settings
from tests.still_drives import a_clients_still_being_taken, a_still_being_taken
from tests.test_adding_a_step_is_an_api_capability import session  # noqa: F401 -- pytest fixture
from tests.case_walk import failing_cases
from tests.stock_channels import LED0
from tests.protocol_fixtures import protocol_of

_PLATE = '96 well microplate'
_OTHER_PLATE = 'Four-Slide Holder'
_MOVE_WAIT_S = 30.0


def _step(x: float, y: float, z: float, objective: str) -> dict:
    return {
        'Name': 'step',
        'X': x,
        'Y': y,
        'Z': z,
        'Auto_Focus': False,
        'channel': 'BF',
        'False_Color': False,
        'Illumination': 50.0,
        'Gain': 1.0,
        'Auto_Gain': False,
        'Exposure': 10.0,
        'Sum': 1,
        'Objective': objective,
        'Well': 'A1',
        'Tile': '',
        'Z-Slice': 0,
        'Custom Step': True,
        'Tile Group ID': 0,
        'Z-Stack Group ID': 0,
        'Acquire': 'image',
        'Video Config': {'duration': 1.0},
        'Step Index': 0,
        'Auto_Named': False,
        'Label': '',
        'Channel Group ID': 0,
        'Turret Slot': -1,
        'Z-Stack Offset': 0.0,
    }


def _protocol(labware: str, *steps: dict) -> Protocol:
    return protocol_of(
        config={
            'version': Protocol.CURRENT_VERSION,
            'steps': pd.DataFrame(list(steps)),
            'period': datetime.timedelta(minutes=1.0),
            'duration': datetime.timedelta(hours=1.0),
            'labware_id': labware,
            'file_name_prefix': '',
            'tiling': '1x1',
        },
    )


def _objective_of(built: ScopeSession) -> str:
    return built.scope.runtime_state.get_current_objective_id()


def _settled_position(built: ScopeSession) -> dict:
    built.scope.motion.wait_until_finished_moving(timeout_s=_MOVE_WAIT_S)
    return {axis: built.scope.motion.get_current_position(axis) for axis in ('X', 'Y', 'Z')}


def _spy_moves(monkeypatch, built: ScopeSession) -> list:
    """Every move the Session commands, recorded before the motion API sees it."""
    moves = []
    motion = built.scope.motion
    real_xy, real_z, real_turret = motion.start_move_xy, motion.start_move_z, motion.move_turret

    def xy(x_um=None, y_um=None, *args, **kwargs):
        moves.extend((axis, um) for axis, um in (('X', x_um), ('Y', y_um)) if um is not None)
        return real_xy(x_um, y_um, *args, **kwargs)

    def z(z_um, *args, **kwargs):
        moves.append(('Z', z_um))
        return real_z(z_um, *args, **kwargs)

    def turret(position, *args, **kwargs):
        moves.append(('T', position))
        return real_turret(position, *args, **kwargs)

    monkeypatch.setattr(motion, 'start_move_xy', xy)
    monkeypatch.setattr(motion, 'start_move_z', z)
    monkeypatch.setattr(motion, 'move_turret', turret)
    return moves


def _session_for(microscope: str, *, homed: bool) -> ScopeSession:
    built = ScopeSession.create(complete_settings(microscope=microscope), simulate=True)
    if homed:
        home_sim_scope(built.scope)
    return built


def _close(built: ScopeSession) -> None:
    try:
        built.shutdown()
    except Exception:
        logging.getLogger(__name__).debug('teardown noise is not the measurement', exc_info=True)


@pytest.fixture
def unhomed_session():
    built = _session_for('LS850', homed=False)
    yield built
    _close(built)


@pytest.fixture
def no_motor_session():
    built = _session_for('LS560', homed=False)
    assert not built.scope.motor_connected
    yield built
    _close(built)


@pytest.fixture
def stimulating_session():
    """Homed, with LED0's channel acquiring nothing, stimulating, and focused at 7000 um."""
    built = ScopeSession.create(
        complete_settings(**{LED0: {'acquire': None, 'stim_enabled': True, 'focus_z_um': 7000.0}}),
        simulate=True,
    )
    home_sim_scope(built.scope)
    yield built
    _close(built)


@pytest.fixture
def turret_session():
    settings = complete_settings(microscope='LS850T')
    settings['turret_objectives'] = dict(TEST_TURRET_OBJECTIVES)
    built = ScopeSession.create(settings, simulate=True)
    home_sim_scope(built.scope)
    assert built.scope.capabilities.has_turret
    yield built
    _close(built)


class TestTheMove:
    def test_the_step_is_driven_on_the_protocols_plate_not_the_selected_one(self, session):
        protocol = _protocol(_PLATE, _step(60.0, 40.0, 5000.0, _objective_of(session)))
        assert session.select_labware(_OTHER_PLATE) == _OTHER_PLATE

        session.go_to_step(protocol, 0, step_list_revision=protocol.step_list_revision)

        arrived = _settled_position(session)
        stage = session.scope.runtime_state.plate_to_stage(60.0, 40.0, labware_id=_PLATE)
        on_protocol_plate = (stage.x_um, stage.y_um)
        assert (arrived['X'], arrived['Y']) == pytest.approx(on_protocol_plate, abs=1.0)
        assert arrived['Z'] == pytest.approx(5000.0, abs=1.0)
        # The two plates differ, so a move on the selected one would have
        # landed elsewhere: the assertion above is not vacuous.
        on_selected_plate = session.scope.runtime_state.plate_to_stage(60.0, 40.0)
        assert abs(on_selected_plate.x_um - on_protocol_plate[0]) > 100.0

    def test_the_spy_sees_x_and_y_as_one_request_then_z(self, session, monkeypatch):
        """The refusal tests below assert the spy saw nothing; this is what it sees of a step."""
        moves = _spy_moves(monkeypatch, session)
        protocol = _protocol(_PLATE, _step(60.0, 40.0, 5000.0, _objective_of(session)))

        session.go_to_step(protocol, 0, step_list_revision=protocol.step_list_revision)

        assert [axis for axis, _ in moves] == ['X', 'Y', 'Z']

    def test_a_step_whose_y_is_past_travel_moves_neither_x_nor_y(self, session):
        """X and Y are one request: Y refused leaves X where it was, not at the step's X.

        A step written on a larger stage loads with a Y this stage cannot reach.
        """
        motion = session.scope.motion
        motion.move_xy(60_000.0, 40_000.0)
        protocol = _protocol(_PLATE, _step(30.0, -20.0, 5000.0, _objective_of(session)))

        with pytest.raises(PositionOutOfRangeError) as refused:
            session.go_to_step(protocol, 0, step_list_revision=protocol.step_list_revision)

        assert (refused.value.reason, refused.value.axis) == ('position_out_of_range', 'Y')
        motion.wait_until_finished_moving(timeout_s=_MOVE_WAIT_S)
        assert (motion.target_positions['X'], motion.target_positions['Y']) == (
            60_000.0,
            40_000.0,
        )

    def test_the_turret_turns_to_the_slot_carrying_the_steps_objective(self, turret_session):
        slots = {obj: slot for slot, obj in TEST_TURRET_OBJECTIVES.items() if obj}
        objective = '20x Oly'
        protocol = _protocol('6 well microplate', _step(30.0, 20.0, 4000.0, objective))

        turret_session.go_to_step(protocol, 0, step_list_revision=protocol.step_list_revision)

        _settled_position(turret_session)
        assert turret_session.scope.motion.turret_status.slot == slots[objective]
        targets = turret_session.scope.protocols.step_targets(protocol, 0)
        assert targets.turret_slot == slots[objective]

    @pytest.mark.slow
    def test_a_scope_with_no_motor_goes_to_the_step_without_moving(
        self, no_motor_session, monkeypatch
    ):
        moves = _spy_moves(monkeypatch, no_motor_session)
        protocol = _protocol(
            'Center Plate', _step(10.0, 10.0, 0.0, _objective_of(no_motor_session))
        )

        no_motor_session.go_to_step(protocol, 0, step_list_revision=protocol.step_list_revision)

        assert moves == []


class TestTheRefusals:
    def test_a_step_the_protocol_lacks_is_refused_before_anything_moves(self, session, monkeypatch):
        moves = _spy_moves(monkeypatch, session)
        protocol = _protocol(_PLATE, _step(60.0, 40.0, 5000.0, _objective_of(session)))

        with pytest.raises(StepNotFoundError):
            session.go_to_step(protocol, 1, step_list_revision=protocol.step_list_revision)
        with pytest.raises(StepNotFoundError):
            session.go_to_step(protocol, -1, step_list_revision=protocol.step_list_revision)

        assert moves == []

    def test_an_axis_that_does_not_know_its_position_refuses_the_whole_step(
        self, unhomed_session, monkeypatch
    ):
        moves = _spy_moves(monkeypatch, unhomed_session)
        protocol = _protocol(_PLATE, _step(60.0, 40.0, 5000.0, _objective_of(unhomed_session)))

        with pytest.raises(AxisStateUnknownError):
            unhomed_session.go_to_step(protocol, 0, step_list_revision=protocol.step_list_revision)

        assert moves == []

    def test_a_step_on_another_channel_is_refused_while_a_still_is_being_taken(
        self, session, monkeypatch
    ):
        session.show_channel(LED0)
        moves = _spy_moves(monkeypatch, session)
        protocol = _protocol(_PLATE, _step(60.0, 40.0, 5000.0, _objective_of(session)))

        with (
            a_still_being_taken(session),
            pytest.raises(HardwareCommandRefusedError) as refused,
        ):
            session.go_to_step(protocol, 0, step_list_revision=protocol.step_list_revision)

        assert (refused.value.reason, refused.value.member) == ('capture_in_flight', 'go_to_step')
        assert moves == []
        assert session.shown_channel.channel == LED0

    def test_a_step_on_another_channel_is_refused_while_a_client_takes_a_still_of_the_shown_one(
        self, session, monkeypatch
    ):
        session.show_channel(LED0)
        moves = _spy_moves(monkeypatch, session)
        protocol = _protocol(_PLATE, _step(60.0, 40.0, 5000.0, _objective_of(session)))

        with (
            a_clients_still_being_taken(session, LED0),
            pytest.raises(HardwareCommandRefusedError) as refused,
        ):
            session.go_to_step(protocol, 0, step_list_revision=protocol.step_list_revision)

        assert (refused.value.reason, refused.value.member) == ('capture_in_flight', 'go_to_step')
        assert moves == []
        assert session.shown_channel.channel == LED0

    def test_a_preview_that_would_light_the_stills_dark_led_is_refused_before_anything_moves(
        self, session, monkeypatch
    ):
        session.set_setting('protocol_led_on', True)
        session.show_channel('BF')
        moves = _spy_moves(monkeypatch, session)
        protocol = _protocol(_PLATE, _step(60.0, 40.0, 5000.0, _objective_of(session)))

        with (
            a_still_being_taken(session),
            pytest.raises(HardwareCommandRefusedError) as refused,
        ):
            session.go_to_step(protocol, 0, step_list_revision=protocol.step_list_revision)

        assert refused.value.reason == 'capture_in_flight'
        assert moves == []
        assert not session.shown_channel.lit

    # parametrize-justified: the two forms are two members, each its own surface.
    @pytest.mark.parametrize('member', ['go_to_step', 'start_go_to_step'])
    def test_a_camera_range_unread_is_refused_before_anything_moves(
        self, session, monkeypatch, member
    ):
        """With the camera's gain and exposure range unread, either form is
        refused ``'camera_read_failed'``, in the words the camera's own writes
        give it and naming the step's gain and exposure, before the stage is
        sent anywhere, and the step's values are not stored."""
        camera = session.scope.camera
        camera.set_image_mode(ImageMode.EIGHT_BIT)
        session.scope.simulation.refuse_camera_read('minimum_exposure', 'failed', count=1)
        camera.set_image_mode(ImageMode.SCIENTIFIC)
        moves = _spy_moves(monkeypatch, session)
        step = _step(60.0, 40.0, 5000.0, _objective_of(session))
        step['Gain'] = 9.0
        protocol = _protocol(_PLATE, step)
        before = copy.deepcopy(session.settings['BF'])

        with pytest.raises(CameraSettingFailedError) as refused:
            getattr(session, member)(protocol, 0, step_list_revision=protocol.step_list_revision)

        assert refused.value.reason == 'camera_read_failed'
        assert refused.value.setting == 'gain_db,exposure_ms'
        assert 'gain and exposure range could not be read' in str(refused.value)
        assert moves == []
        assert session.settings['BF'] == before

    def test_glass_the_turret_does_not_carry_is_refused_before_anything_moves(
        self, turret_session, monkeypatch
    ):
        moves = _spy_moves(monkeypatch, turret_session)
        assert '40x Meiji' in turret_session.scope.objectives
        assert '40x Meiji' not in TEST_TURRET_OBJECTIVES.values()
        protocol = _protocol('6 well microplate', _step(30.0, 20.0, 4000.0, '40x Meiji'))

        with pytest.raises(ProtocolRunRefusedError) as refused:
            turret_session.go_to_step(protocol, 0, step_list_revision=protocol.step_list_revision)

        assert refused.value.reason == 'turret_objectives_unassigned'
        assert moves == []

    def test_a_slot_cleared_after_the_protocol_loaded_refuses_going_to_its_step(
        self, turret_session
    ):
        """A step whose objective lost its slot after its protocol loaded is
        refused at the door, in-process and over the wire alike."""
        from fastapi.testclient import TestClient

        from _lumascope.rest.app import build_app

        objective = '20x Oly'
        slot = next(s for s, o in TEST_TURRET_OBJECTIVES.items() if o == objective)
        protocol = _protocol('6 well microplate', _step(30.0, 20.0, 4000.0, objective))
        live = turret_session.setting('live_folder')
        turret_session.save_protocol(protocol, f'{live}/one_step.tsv')
        with TestClient(build_app(turret_session)) as client:
            handle = client.post(
                '/api/v1/load_protocol', json={'file_path': 'one_step.tsv'}
            ).json()['handle']
            revision = client.get(f'/api/v1/handles/Protocol/{handle}/step_list_revision').json()
            asked = {'protocol': handle, 'step_index': 0, 'step_list_revision': revision}

            turret_session.clear_turret_objective(int(slot))

            with pytest.raises(ProtocolRunRefusedError) as refused:
                turret_session.go_to_step(
                    protocol, 0, step_list_revision=protocol.step_list_revision
                )
            answer = client.post('/api/v1/start_go_to_step', json=asked)
        assert refused.value.reason == 'turret_objectives_unassigned'
        assert (answer.status_code, answer.json()['reason']) == (409, refused.value.reason)


class TestOneTargetComputation:
    """The run engine and the Session both take a step's targets from the protocols API's one conversion.

    The run converts through ``step_targets``; the Session, which holds the
    step it read, through ``targets_of_step``, the conversion ``step_targets``
    is a read in front of.

    A conversion kept in either would be the second implementation this
    file retired, free to drift from the other again.
    """

    _CALLERS: ClassVar[dict[str, str]] = {
        'src/_lumascope/modules/protocol_step_runner.py': 'step_targets',
        'src/_lumascope/modules/scope_session.py': 'targets_of_step',
    }
    _OWN = frozenset({'plate_to_stage'})

    @staticmethod
    def _called_attrs(tree) -> set[str]:
        return {
            node.func.attr
            for node in ast.walk(tree)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
        }

    def test_a_step_mover_takes_its_targets_from_the_protocols_api(self):
        def check(caller):
            conversion = self._CALLERS[caller]
            called = self._called_attrs(parse_module(caller))
            assert conversion in called, f'{caller} does not call {conversion}'

        failed = failing_cases(self._CALLERS, check)
        assert not failed, failed

    def test_the_session_converts_no_plate_coordinate_itself(self):
        called = self._called_attrs(parse_module('src/_lumascope/modules/scope_session.py'))
        assert 'plate_to_stage' not in called

    def test_only_the_one_conversion_converts_a_step_position(self):
        # stage_targets decides which axes a step move drives; a step mover
        # converting through plate_to_stage itself would drive X and Y on a
        # scope without them, as default_move did. The plate-frame moves
        # (to a place, and to the nearest point) convert through their one
        # conversion, the one axis they were asked to drive.
        callers = [
            f'{rel}::{qualname}'
            for rel, tree in production_modules()
            for qualname, fn in walk_defs(tree.body)
            for node in ast.walk(fn)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == 'plate_to_stage'
            and (
                (
                    isinstance(node.func.value, ast.Attribute)
                    and node.func.value.attr in ('protocols', 'runtime_state')
                )
                or (isinstance(node.func.value, ast.Name) and node.func.value.id == 'self')
            )
        ]
        assert set(callers) == {
            'src/_lumascope/modules/lumascope_api/protocols.py::ProtocolsAPI.stage_targets',
            'src/_lumascope/modules/lumascope_api/motion.py::MotionAPI._plate_to_stage_um',
        }, callers

    def test_the_gui_navigation_moves_no_axis_itself(self):
        for path in ('ui/step_navigation.py', 'qt/panels/protocol.py'):
            called = self._called_attrs(parse_module(path))
            assert not called & {'start_move_xy', 'start_move_z', 'move_turret', *self._OWN}, (
                f'{path} composes a step move itself: ' + ', '.join(sorted(called))
            )


class TestTheStepIntoItsLayer:
    def test_the_layer_takes_the_steps_values_and_acquires_as_the_step_does(
        self, stimulating_session
    ):
        session = stimulating_session
        step = _step(60.0, 40.0, 5000.0, _objective_of(session))
        step.update(
            {
                'channel': LED0,
                'Gain': 7.0,
                'Exposure': 33.0,
                'Illumination': 120.0,
                'Acquire': 'video',
            }
        )
        protocol = _protocol(_PLATE, step)

        session.go_to_step(protocol, 0, step_list_revision=protocol.step_list_revision)

        layer = session.settings[LED0]
        assert layer['gain_db'] == 7.0
        assert layer['exposure_ms'] == 33.0
        assert layer['illumination_ma'] == 120.0
        # The saved focus is where New starts; visiting a step leaves it.
        assert layer['focus_z_um'] == 7000.0
        assert layer['acquire'] == 'video'
        assert layer['video_duration_s'] == step['Video Config']['duration']
        # A layer set to acquire stops stimulating: the one channel write's rule.
        assert layer['stim_enabled'] is False

    @pytest.mark.slow
    def test_a_scope_with_no_motor_still_loads_the_step_into_its_layer(self, no_motor_session):
        step = _step(10.0, 10.0, 0.0, _objective_of(no_motor_session))
        step['Gain'] = 9.0
        protocol = _protocol('Center Plate', step)

        no_motor_session.go_to_step(protocol, 0, step_list_revision=protocol.step_list_revision)

        assert no_motor_session.settings['BF']['gain_db'] == 9.0

    def test_a_refused_navigation_writes_nothing(self, unhomed_session):
        step = _step(60.0, 40.0, 5000.0, _objective_of(unhomed_session))
        step['Gain'] = 9.0
        protocol = _protocol(_PLATE, step)
        before = copy.deepcopy(unhomed_session.settings['BF'])

        with pytest.raises(AxisStateUnknownError):
            unhomed_session.go_to_step(protocol, 0, step_list_revision=protocol.step_list_revision)

        assert unhomed_session.settings['BF'] == before

    @pytest.mark.slow
    def test_going_to_a_step_leaves_the_stimulation_settings_alone(self, no_motor_session):
        # A protocol carries no stimulation, so going to a step has none to
        # write: each layer keeps the stimulation its own controls hold.
        protocol = _protocol(
            'Center Plate', _step(10.0, 10.0, 0.0, _objective_of(no_motor_session))
        )
        stimulating = [
            layer
            for layer, values in no_motor_session.settings_snapshot.items()
            if isinstance(values, dict) and 'stim_enabled' in values
        ]
        for layer in stimulating:
            no_motor_session.set_channel_stimulation(layer, stim_pulse_count=7)

        def stimulation(layer):
            held = no_motor_session.settings[layer]
            return {key: copy.deepcopy(held[key]) for key in held if key.startswith('stim_')}

        before = {layer: stimulation(layer) for layer in stimulating}
        assert before, 'no layer carries a stimulation to protect'

        no_motor_session.go_to_step(protocol, 0, step_list_revision=protocol.step_list_revision)

        assert {layer: stimulation(layer) for layer in before} == before


class TestTheLedPreview:
    @staticmethod
    def _lit(built: ScopeSession) -> set[str | None]:
        """The channel of every lit LED address (None for one the identity does not name)."""
        return {
            reading.channel
            for reading in built.scope.illumination.led_states
            if reading.state is LedState.LIT
        }

    def test_going_to_a_step_lights_its_channel_when_the_preview_is_on(self, session):
        session.set_setting('protocol_led_on', True)
        protocol = _protocol(_PLATE, _step(60.0, 40.0, 5000.0, _objective_of(session)))

        session.go_to_step(protocol, 0, step_list_revision=protocol.step_list_revision)

        assert self._lit(session) == {'BF'}

    def test_going_to_a_step_darkens_everything_when_the_preview_is_off(self, session):
        session.set_setting('protocol_led_on', False)
        session.scope.illumination.led_on(LED0, 50.0)
        protocol = _protocol(_PLATE, _step(60.0, 40.0, 5000.0, _objective_of(session)))

        session.go_to_step(protocol, 0, step_list_revision=protocol.step_list_revision)

        assert self._lit(session) == set()

    def test_re_selecting_the_same_step_leaves_a_user_lit_channel_lit(self, session):
        session.set_setting('protocol_led_on', True)
        protocol = _protocol(_PLATE, _step(60.0, 40.0, 5000.0, _objective_of(session)))
        session.go_to_step(protocol, 0, step_list_revision=protocol.step_list_revision)
        session.scope.illumination.led_on(LED0, 50.0)
        session.scope.illumination.led_off('BF')

        session.go_to_step(protocol, 0, step_list_revision=protocol.step_list_revision)

        assert self._lit(session) == {LED0}, 'a re-click re-drove the preview'

    def test_a_re_selected_step_after_a_raw_leds_off_is_shown_dark(self, session):
        """A re-click moves the shown channel back to the step's layer lit as the
        LEDs read: dark after a raw ``leds_off``, though the session lit it."""
        session.set_setting('protocol_led_on', True)
        protocol = _protocol(_PLATE, _step(60.0, 40.0, 5000.0, _objective_of(session)))
        session.go_to_step(protocol, 0, step_list_revision=protocol.step_list_revision)
        session.show_channel(LED0)
        session.scope.illumination.leds_off()

        session.go_to_step(protocol, 0, step_list_revision=protocol.step_list_revision)

        assert self._lit(session) == set()

    def test_a_different_step_previews_again(self, session):
        session.set_setting('protocol_led_on', True)
        objective = _objective_of(session)
        protocol = _protocol(
            _PLATE, _step(60.0, 40.0, 5000.0, objective), _step(61.0, 40.0, 5000.0, objective)
        )
        session.go_to_step(protocol, 0, step_list_revision=protocol.step_list_revision)
        session.scope.illumination.led_off('BF')

        session.go_to_step(protocol, 1, step_list_revision=protocol.step_list_revision)

        assert self._lit(session) == {'BF'}

    @pytest.mark.parametrize(
        ('preview', 'lit_by_hand', 'expected'),
        [(False, True, set()), (True, False, {'BF'})],
        ids=['preview off', 'preview on'],
    )
    def test_the_step_in_a_deleted_steps_place_is_a_first_visit(
        self, session, preview, lit_by_hand, expected
    ):
        """The index is the same and the step is not: its light is the preview's, not the one left on."""
        session.set_setting('protocol_led_on', preview)
        objective = _objective_of(session)
        protocol = _protocol(
            _PLATE, _step(60.0, 40.0, 5000.0, objective), _step(61.0, 40.0, 5000.0, objective)
        )
        session.go_to_step(protocol, 0, step_list_revision=protocol.step_list_revision)
        if lit_by_hand:
            session.scope.illumination.led_on('BF', 50.0)
        else:
            session.scope.illumination.led_off('BF')
        session.delete_step(protocol, 0)

        session.go_to_step(protocol, 0, step_list_revision=protocol.step_list_revision)

        assert self._lit(session) == expected

    def test_a_still_leaves_the_last_step_remembered(self, session, tmp_path):
        """A still takes nothing from the scope: the step's LED, put out by hand, stays out."""
        session.set_live_folder(str(tmp_path))
        session.set_setting('protocol_led_on', True)
        protocol = _protocol(_PLATE, _step(60.0, 40.0, 5000.0, _objective_of(session)))
        session.go_to_step(protocol, 0, step_list_revision=protocol.step_list_revision)
        session.scope.illumination.leds_off()
        told = threading.Event()
        session.add_status_listener(told.set)
        told.clear()
        session.manual_capture.start_save_still(bullseye=False, crosshairs=False).result(
            timeout=_MOVE_WAIT_S
        )
        assert told.wait(_MOVE_WAIT_S), "the still's end was never told"

        session.go_to_step(protocol, 0, step_list_revision=protocol.step_list_revision)

        assert self._lit(session) == set()

    def test_a_run_transition_forgets_the_last_step(self, session):
        session.set_setting('protocol_led_on', True)
        protocol = _protocol(_PLATE, _step(60.0, 40.0, 5000.0, _objective_of(session)))
        session.go_to_step(protocol, 0, step_list_revision=protocol.step_list_revision)
        session.scope.illumination.led_off('BF')
        session._activity_claim.announce()

        session.go_to_step(protocol, 0, step_list_revision=protocol.step_list_revision)

        assert self._lit(session) == {'BF'}


class TestTheLedsWhileTheTurretTurns:
    """The turret turns on the motion lane, and the LEDs are free meanwhile.

    The step's moves run on the motion lane and its channel and preview on
    the LED board's, so a light switched while the turret turns lands at once.
    Each test holds the turret mid-turn (``simulation.start_hold_axis``) and acts
    there, then clears the hold well inside the motion monitor's 2 s stall
    window.
    """

    @staticmethod
    def _a_step_in_another_slot(built: ScopeSession) -> Protocol:
        """A one-step BF protocol whose objective sits in slot 2, with the turret put in slot 1."""
        built.scope.motion.move_turret(1)
        return _protocol('6 well microplate', _step(30.0, 20.0, 4000.0, TEST_TURRET_OBJECTIVES[2]))

    @staticmethod
    def _go_held(built: ScopeSession, protocol: Protocol, step_index: int):
        """``go_to_step`` on its own thread, held mid-turn; returns its end and its outcome."""
        ended = threading.Event()
        outcome = []

        def go() -> None:
            try:
                built.go_to_step(
                    protocol, step_index, step_list_revision=protocol.step_list_revision
                )
                outcome.append('returned')
            except BaseException as ex:
                outcome.append(ex)
            finally:
                ended.set()

        held = built.scope.simulation.start_hold_axis('T')
        threading.Thread(target=go, daemon=True).start()
        held.result(_MOVE_WAIT_S)
        return ended, outcome

    @staticmethod
    def _release(built: ScopeSession, ended: threading.Event) -> None:
        built.scope.simulation.clear()
        assert ended.wait(_MOVE_WAIT_S)

    @staticmethod
    def _shown_events(built: ScopeSession) -> list:
        heard = []
        built.add_shown_channel_listener(lambda shown: heard.append((shown.channel, shown.lit)))
        return heard

    def test_a_first_visits_preview_replaces_a_light_switched_while_the_turret_turns(
        self, turret_session
    ):
        """D8: the switch lands at once, and the preview, after the turn, replaces it.

        The shown-channel stream ends saying what ``shown_channel`` says: the
        preview's darkening is told, though the step's channel was dark when
        the go-to-step was asked.
        """
        built = turret_session
        built.set_setting('protocol_led_on', False)
        built.scope.illumination.leds_off()
        protocol = self._a_step_in_another_slot(built)
        heard = self._shown_events(built)
        ended, outcome = self._go_held(built, protocol, 0)
        try:
            built.light_shown_channel(True)
            assert not ended.is_set(), 'the light waited for the turret'
        finally:
            self._release(built, ended)

        assert outcome == ['returned']
        assert TestTheLedPreview._lit(built) == set()
        assert built.shown_channel == ShownChannel('BF', False)
        assert heard[-1] == ('BF', False)

    def test_a_repeat_visit_keeps_the_light_the_person_switched_while_the_turret_turned(
        self, turret_session
    ):
        """D12: a repeat leaves the LEDs as the person left them, read after the turn.

        Shown on another channel since the first visit, the repeat moves the
        shown channel back to the step's, lit as the shown channel is when the
        light is decided: dark, since the person put it out mid-turn.
        """
        built = turret_session
        built.set_setting('protocol_led_on', True)
        protocol = self._a_step_in_another_slot(built)
        built.go_to_step(protocol, 0, step_list_revision=protocol.step_list_revision)
        built.show_channel(LED0)
        built.scope.motion.move_turret(1)
        heard = self._shown_events(built)
        ended, outcome = self._go_held(built, protocol, 0)
        try:
            built.light_shown_channel(False)
            assert not ended.is_set(), 'the light waited for the turret'
        finally:
            self._release(built, ended)

        assert outcome == ['returned']
        assert TestTheLedPreview._lit(built) == set()
        assert built.shown_channel == ShownChannel('BF', False)
        assert heard[-1] == ('BF', False)

    def test_a_second_go_to_step_waits_for_the_first_to_end(self, turret_session):
        """D10: one go-to-step at a time, across its two lanes.

        The second asks for a step on glass the turret does not carry, refused
        before anything of its own moves; while the first holds the turret
        mid-turn, that refusal has not come, and it comes once the first has
        ended. Interleaved, the stage would end at one step and the channel,
        the preview and the record at the other.
        """
        built = turret_session
        protocol = self._a_step_in_another_slot(built)
        # Glass the catalog has and the turret does not carry: one the
        # catalog lacks is refused as no glass at all, not as this.
        assert '40x Meiji' in built.scope.objectives
        assert '40x Meiji' not in TEST_TURRET_OBJECTIVES.values()
        refused_step = _protocol('6 well microplate', _step(30.0, 20.0, 4000.0, '40x Meiji'))
        ended, outcome = self._go_held(built, protocol, 0)
        second = []
        second_ended = threading.Event()

        def go_second() -> None:
            try:
                built.go_to_step(
                    refused_step, 0, step_list_revision=refused_step.step_list_revision
                )
            except BaseException as ex:
                second.append(ex)
            finally:
                second_ended.set()

        threading.Thread(target=go_second, daemon=True).start()
        try:
            # The one witness of a wait is its not having ended: bounded, and
            # well inside the hold.
            assert not second_ended.wait(0.5), 'the second go-to-step ran beside the first'
        finally:
            self._release(built, ended)
        assert second_ended.wait(_MOVE_WAIT_S)

        assert outcome == ['returned']
        assert [type(ex) for ex in second] == [ProtocolRunRefusedError]
        assert second[0].reason == 'turret_objectives_unassigned'


# The settings key each step column lands in.
STEP_TO_SETTINGS = {
    'Auto_Focus': 'autofocus',
    'False_Color': 'false_color',
    'Illumination': 'illumination_ma',
    'Gain': 'gain_db',
    'Auto_Gain': 'auto_gain',
    'Exposure': 'exposure_ms',
    'Sum': 'frames_summed',
    'Acquire': 'acquire',
}


class TestEveryStepValueReachesTheLayer:
    @pytest.mark.slow
    def test_every_column_lands_and_the_dicts_are_copies(self, no_motor_session):
        step = _step(10.0, 10.0, 0.0, _objective_of(no_motor_session))
        step.update(
            {
                'Auto_Focus': True,
                'False_Color': True,
                'Illumination': 123.0,
                'Gain': 6.0,
                'Auto_Gain': True,
                'Exposure': 40.0,
                'Sum': 4,
                'Acquire': 'video',
                'Z': 1234.0,
                'Video Config': {'duration': 30},
            }
        )
        protocol = _protocol('Center Plate', step)

        no_motor_session.go_to_step(protocol, 0, step_list_revision=protocol.step_list_revision)

        layer = no_motor_session.settings['BF']
        for column, key in STEP_TO_SETTINGS.items():
            if key in ('false_color', 'frames_summed'):
                # BF offers no False Color and no Sum: the step's cell is left out.
                assert key not in layer
                continue
            assert layer[key] == step[column], f"{key} did not take the step's {column}"
        # The Video Config cell's length, under the protocol file's word.
        assert layer['video_duration_s'] == 30

    @pytest.mark.slow
    def test_a_scope_with_no_motor_previews_the_step(self, no_motor_session):
        no_motor_session.set_setting('protocol_led_on', True)
        protocol = _protocol(
            'Center Plate', _step(10.0, 10.0, 0.0, _objective_of(no_motor_session))
        )

        no_motor_session.go_to_step(protocol, 0, step_list_revision=protocol.step_list_revision)

        assert channel_reading(no_motor_session.scope.illumination, 'BF').state is (LedState.LIT)


class TestTheSlotLookupCannotDisagreeWithTheRule:
    def test_a_slot_cleared_between_the_rule_and_the_lookup_is_refused_not_moved_to(
        self, turret_session, monkeypatch
    ):
        """The rule and the lookup read the same store, one after the other,
        so they disagree only when a slot is cleared in between.

        The answer is the rule's refusal. What this replaced logged, raised a
        dialog, and then moved X, Y and Z without the objective -- a capture
        through whatever glass happened to be in the path, named for the glass
        the step asked for.
        """
        moves = _spy_moves(monkeypatch, turret_session)
        # a stand-in by design: the clear lands between two reads one call makes
        runtime_state = turret_session.scope.runtime_state
        before_the_clear = runtime_state.turret_config()
        reads = []

        def turret_config():
            reads.append(None)
            return before_the_clear if len(reads) == 1 else dict.fromkeys(before_the_clear)

        monkeypatch.setattr(runtime_state, 'turret_config', turret_config)
        protocol = _protocol('6 well microplate', _step(30.0, 20.0, 4000.0, '20x Oly'))

        with pytest.raises(ProtocolRunRefusedError) as refused:
            turret_session.go_to_step(protocol, 0, step_list_revision=protocol.step_list_revision)

        assert refused.value.reason == 'turret_objectives_unassigned'
        assert moves == []


class TestAPressTheStepListOutran:
    """A go-to names its step by index against the list the caller read.

    An edit runs on the UI thread and the go-to on a worker, with no lock
    between them: the go-to reads its step once, at entry, against the
    revision the caller read, and every later use is of that one read.
    """

    def test_a_press_on_a_list_changed_since_it_was_read_is_refused_and_moves_nothing(
        self, session, monkeypatch
    ):
        objective = _objective_of(session)
        protocol = _protocol(
            _PLATE, _step(10.0, 10.0, 0.0, objective), _step(30.0, 20.0, 0.0, objective)
        )
        pressed_at = protocol.step_list_revision
        protocol.delete_step(0)
        moves = _spy_moves(monkeypatch, session)

        with pytest.raises(StepListChangedError) as refused:
            session.go_to_step(protocol, 0, step_list_revision=pressed_at)

        assert refused.value.reason == 'step_list_changed'
        assert moves == []

    def test_an_edit_after_the_step_is_read_leaves_the_moves_and_the_channel_the_pressed_steps(
        self, session, monkeypatch
    ):
        objective = _objective_of(session)
        protocol = _protocol(
            _PLATE,
            {**_step(10.0, 10.0, 0.0, objective), 'channel': LED0},
            _step(30.0, 20.0, 0.0, objective),
            {**_step(50.0, 40.0, 0.0, objective), 'channel': LED0},
        )
        pressed = session.scope.protocols.step_targets(protocol, 1)
        moves = _spy_moves(monkeypatch, session)
        # The edit lands once the go-to has read its step and before it
        # moves: the step read is observed, and the one-go-to hold, taken
        # after it, is held here until the edit is made.
        read = threading.Event()
        real_step_row = protocol.step_row

        def step_row(step_index):
            row = real_step_row(step_index=step_index)
            read.set()
            return row

        monkeypatch.setattr(protocol, 'step_row', step_row)
        raised = []

        def press():
            try:
                session.go_to_step(protocol, 1, step_list_revision=protocol.step_list_revision)
            except BaseException as error:
                raised.append(error)

        with session._going_to_a_step:
            going = threading.Thread(target=press)
            going.start()
            assert read.wait(_MOVE_WAIT_S)
            protocol.delete_step(0)  # index 1 is now the step at X=50, LED0's
        going.join(_MOVE_WAIT_S)

        assert not going.is_alive()
        assert raised == []
        assert moves == [('X', pressed.x_um), ('Y', pressed.y_um), ('Z', pressed.z_um)]
        assert session.shown_channel.channel == 'BF'
