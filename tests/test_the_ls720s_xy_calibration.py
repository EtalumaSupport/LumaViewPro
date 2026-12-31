# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The LS720's XY calibration through the API (``MotionAPI``'s four members).

Where a plate sits against the stage's index pulses is a fact of each
LS720. A person centers wells A1 and AF48 of the 1536 well microplate;
``calibrate_xy`` moves the unit's index positions by the average of what the
two say, and every position, limit and well move follows. Two wells that
do not fit the plate, or a well left where the scope drove to it, keep
nothing. The centered positions are the ones a person found on SN7083
(2026-12-30), through the shipped index positions and stage offset.
"""

import dataclasses
import time

import pytest

from _lumascope.modules.caller import Caller
from _lumascope.modules.coord_transformations import StagePosition
from _lumascope.modules.exceptions import (
    ArgumentRefusedError,
    AxisMovingError,
    AxisStateUnknownError,
    ControlSessionRefusedError,
    HardwareCommandRefusedError,
    XyCalibrationRefusedError,
)
from _lumascope.modules.scope_parts import Part
from _lumascope.modules.scope_session import ScopeSession
from _lumascope.modules.tech_support_report import TechSupportReport
from tests.protocol_drives import run_identity
from tests.settings_fixtures import complete_settings

PLATE = '1536 well microplate'
A1_CENTERED = StagePosition(x_um=111070.0, y_um=74918.7)
AF48_CENTERED = StagePosition(x_um=5064.0, y_um=5520.2)
# The shipped index positions less the average of the two shifts.
SN7083_INDEX = StagePosition(x_um=118003.0, y_um=-529.0)
SHIPPED_INDEX = StagePosition(x_um=117690.0, y_um=950.0)
# What the average leaves at each corner: half the difference of the shifts.
LEFT_UM = {'X': 128.0, 'Y': 175.8}
USTEP_UM = 1 / 6.4


def _session(tmp_path, microscope='LS720'):
    session = ScopeSession.create(
        complete_settings(
            live_folder=str(tmp_path),
            microscope=microscope,
            stage_offset={'x': 5500.0, 'y': 4000.0},
        ),
        simulate=True,
    )
    session.select_labware(PLATE)
    return session


@pytest.fixture
def unhomed(tmp_path):
    session = _session(tmp_path)
    yield session
    session.shutdown()
    session.scope.disconnect()


@pytest.fixture
def session(unhomed):
    unhomed.scope.motion.home()
    return unhomed


@pytest.fixture
def motion(session):
    return session.scope.motion


def _calibrate(motion, a1=A1_CENTERED, af48=AF48_CENTERED, index_position=None):
    if index_position is None:
        index_position = motion.xy_calibration_wells().index_position
    return motion.calibrate_xy(a1, af48, index_position=index_position)


def _index(motion):
    return motion.xy_calibration_wells().index_position


def _counts(session):
    """Where the simulated board itself stands, in its own microsteps."""
    board = session.scope._motion_driver._backend.board
    return {axis: board.position(axis) for axis in ('X', 'Y')}


def _go(motion, at):
    motion.move_xy(x_um=at.x_um, y_um=at.y_um)


def _shifted(at, x_um=0.0, y_um=0.0):
    return StagePosition(x_um=at.x_um + x_um, y_um=at.y_um + y_um)


def test_the_wells_are_the_plates_corners_and_af48_follows_a1s_shift(motion):
    wells = motion.xy_calibration_wells()
    approach = motion.xy_calibration_wells(a1_centered=A1_CENTERED)

    assert dataclasses.astuple(wells.a1) == pytest.approx((111255.0, 73615.0))
    assert dataclasses.astuple(wells.af48) == pytest.approx((5505.0, 3865.0))
    assert wells.index_position == approach.index_position == SHIPPED_INDEX
    assert approach.a1 == wells.a1
    assert dataclasses.astuple(approach.af48) == pytest.approx((5320.0, 5168.7))


def test_both_corners_land_the_averages_remainder_from_where_they_were_centered(session, motion):
    _go(motion, A1_CENTERED)
    a1_counts = _counts(session)
    _go(motion, AF48_CENTERED)
    af48_counts = _counts(session)

    assert _calibrate(motion) == SN7083_INDEX

    off = {}
    for well, centered in (('A1', a1_counts), ('AF48', af48_counts)):
        motion.move_to_well(well)
        there = _counts(session)
        # Y's counts run against the API's position, X's with it.
        off[well] = {
            'X': (there['X'] - centered['X']) * USTEP_UM,
            'Y': (centered['Y'] - there['Y']) * USTEP_UM,
        }
    for axis, left in LEFT_UM.items():
        assert abs(off['A1'][axis]) == pytest.approx(left, abs=1.0), (axis, off)
        assert off['AF48'][axis] == pytest.approx(-off['A1'][axis], abs=2.0), (axis, off)


def test_positions_targets_and_limits_are_in_the_new_frame_at_once(session, motion):
    _go(motion, AF48_CENTERED)
    before = _counts(session)
    old_limits = {axis: motion.axis_limits(axis) for axis in ('X', 'Y')}
    heard = []
    motion.add_position_listener(lambda event: heard.append((event.axis, event.axis_position)))
    heard.clear()

    _calibrate(motion)

    moved_by = {'X': 313.0, 'Y': -1479.0}
    now = {'X': 5064.0 + 313.0, 'Y': 5520.2 - 1479.0}
    assert _counts(session) == before, 'calibrating moved the stage'
    for axis, um in now.items():
        assert motion.target_positions[axis] == pytest.approx(um, abs=2 * USTEP_UM), axis
        assert motion.axis_positions[axis].position_um == pytest.approx(um, abs=2 * USTEP_UM)
        assert session.scope._motion_driver.current_pos(axis) == pytest.approx(um, abs=2 * USTEP_UM)
        limits = motion.axis_limits(axis)
        assert limits.min_um == pytest.approx(old_limits[axis].min_um + moved_by[axis])
        assert limits.max_um == pytest.approx(old_limits[axis].max_um + moved_by[axis])
    assert {axis for axis, _ in heard} == {'X', 'Y'}, 'a display is told'


def test_a_move_to_the_well_last_gone_to_is_driven_after_a_calibration_and_after_a_clear(
    session, motion
):
    """A move to the target an axis holds is not driven, and the target held
    was in the old frame: unforgotten, the move would report success 1.5 mm
    from the well."""
    motion.move_to_well('AF48')
    shipped = _counts(session)
    _calibrate(motion)
    motion.move_to_well('AF48')
    calibrated = _counts(session)
    motion.clear_xy_calibration()
    motion.move_to_well('AF48')

    assert abs(calibrated['Y'] - shipped['Y']) * USTEP_UM == pytest.approx(1479.0, abs=1.0)
    assert _counts(session) == shipped


def test_a_clear_gives_back_the_shipped_index_positions(motion):
    limits = {axis: motion.axis_limits(axis) for axis in ('X', 'Y')}
    _calibrate(motion)
    motion.clear_xy_calibration()

    assert _index(motion) == SHIPPED_INDEX
    assert {axis: motion.axis_limits(axis) for axis in ('X', 'Y')} == limits


def test_a_second_calibration_replaces_the_first(motion):
    """The same wells, read under the first calibration's index positions,
    say the same unit: the second adds nothing to the first."""
    first = _calibrate(motion)
    x_um, y_um = first.x_um - SHIPPED_INDEX.x_um, first.y_um - SHIPPED_INDEX.y_um
    second = _calibrate(
        motion, _shifted(A1_CENTERED, x_um, y_um), _shifted(AF48_CENTERED, x_um, y_um)
    )

    assert dataclasses.astuple(second) == pytest.approx(dataclasses.astuple(first), abs=1.0)


def test_a_home_keeps_the_calibration(motion):
    _calibrate(motion)
    motion.home()

    assert _index(motion) == SN7083_INDEX
    assert motion.axis_positions['X'].position_um == pytest.approx(SN7083_INDEX.x_um, abs=USTEP_UM)


def test_wells_that_are_not_the_two_corners_keep_nothing(motion):
    pitch = 2250.0
    cases = {
        # A1 centered on the well beside it, and on the one below it.
        'A2 for A1': ('corners_do_not_fit', _shifted(A1_CENTERED, x_um=-pitch), AF48_CENTERED),
        'B1 for A1': ('corners_do_not_fit', _shifted(A1_CENTERED, y_um=-pitch), AF48_CENTERED),
        'AE48 for AF48': ('corners_do_not_fit', A1_CENTERED, _shifted(AF48_CENTERED, y_um=pitch)),
        'AF48 as driven to': (
            'af48_not_centered',
            A1_CENTERED,
            motion.xy_calibration_wells(a1_centered=A1_CENTERED).af48,
        ),
        # Alone it is a zero shift, which would halve AF48's.
        'A1 as driven to': (
            'a1_not_centered',
            motion.xy_calibration_wells().a1,
            _shifted(motion.xy_calibration_wells().af48, y_um=800.0),
        ),
    }
    wrong = _shifted(A1_CENTERED, y_um=-pitch)
    cases['B1 for A1, AF48 as driven to'] = (
        'af48_not_centered',
        wrong,
        motion.xy_calibration_wells(a1_centered=wrong).af48,
    )
    refused = {}
    for name, (_reason, a1, af48) in cases.items():
        with pytest.raises(XyCalibrationRefusedError) as raised:
            _calibrate(motion, a1, af48)
        refused[name] = raised.value.reason

    assert refused == {name: case[0] for name, case in cases.items()}
    assert _index(motion) == SHIPPED_INDEX


def test_the_drive_goes_to_a1_then_to_af48_moved_by_a1s_shift(session, motion):
    motion.start_move_to_calibration_well().result(timeout=30)
    at_a1 = dict(motion.target_positions)
    motion.start_move_to_calibration_well(a1_centered=A1_CENTERED).result(timeout=30)
    at_af48 = dict(motion.target_positions)

    wells = motion.xy_calibration_wells(a1_centered=A1_CENTERED)
    assert (at_a1['X'], at_a1['Y']) == pytest.approx(dataclasses.astuple(wells.a1))
    assert (at_af48['X'], at_af48['Y']) == pytest.approx(dataclasses.astuple(wells.af48))
    assert at_af48['Z'] == at_a1['Z']


def test_an_a1_nobody_centered_is_refused_before_the_stage_leaves_it(session, motion):
    motion.start_move_to_calibration_well().result(timeout=30)
    at = motion.target_positions
    as_driven = StagePosition(x_um=at['X'], y_um=at['Y'])
    stood = _counts(session)

    reasons = []
    for member in (motion.xy_calibration_wells, motion.start_move_to_calibration_well):
        with pytest.raises(XyCalibrationRefusedError) as refused:
            member(a1_centered=as_driven)
        reasons.append(refused.value.reason)

    assert reasons == ['a1_not_centered'] * 2
    assert _counts(session) == stood


def test_places_read_before_the_index_positions_changed_are_refused(motion):
    _calibrate(motion)
    with pytest.raises(XyCalibrationRefusedError) as refused:
        _calibrate(motion, index_position=SHIPPED_INDEX)

    assert refused.value.reason == 'index_position_changed'
    assert _index(motion) == SN7083_INDEX


def test_a_place_that_is_no_number_is_refused(motion):
    with pytest.raises(ArgumentRefusedError) as refused:
        _calibrate(motion, a1=StagePosition(x_um=float('nan'), y_um=0.0))
    assert (refused.value.reason, _index(motion)) == ('not_a_number', SHIPPED_INDEX)


def test_an_axis_moving_refuses_both_writes(session, motion):
    index = _index(motion)
    # At the bench's speed the length of X takes seconds, so it is under way.
    board = session.scope._motion_driver._backend.board
    board._clock = _at_wall_speed(board._clock)
    move = motion.start_move_xy(x_um=6000.0)
    try:
        for write in (
            lambda: _calibrate(motion, index_position=index),
            motion.clear_xy_calibration,
        ):
            with pytest.raises(AxisMovingError) as refused:
                write()
            assert refused.value.axes == ['X']
    finally:
        move.stop()
    assert _index(motion) == SHIPPED_INDEX


def _at_wall_speed(clock):
    board_s, wall_s = clock(), time.monotonic()
    return lambda: board_s + time.monotonic() - wall_s


def test_a_scope_that_was_not_homed_refuses_both_writes(unhomed):
    motion = unhomed.scope.motion
    for write in (lambda: _calibrate(motion), motion.clear_xy_calibration):
        with pytest.raises(AxisStateUnknownError):
            write()


def test_a_place_read_while_the_position_is_unknown_says_to_home(unhomed):
    """``target_positions`` answers None for X and Y then, and a caller
    passes on what it read: told "not a number", nobody learns to home."""
    motion = unhomed.scope.motion
    at = motion.target_positions
    nowhere = StagePosition(x_um=at['X'], y_um=at['Y'])
    assert dataclasses.astuple(nowhere) == (None, None)

    for ask in (
        lambda: motion.xy_calibration_wells(a1_centered=nowhere),
        lambda: motion.start_move_to_calibration_well(a1_centered=nowhere),
        motion.start_move_to_calibration_well,
        lambda: _calibrate(motion, nowhere, nowhere),
    ):
        with pytest.raises(AxisStateUnknownError) as refused:
            ask()
        assert {'X', 'Y'} <= set(refused.value.axes_without_position)


@pytest.mark.parametrize('kind', ['recording', 'protocol'])
def test_a_recording_and_a_run_refuse_both_writes(session, motion, kind):
    index = _index(motion)
    run = run_identity(Caller.GUI) if kind == 'protocol' else None
    held = session._activity_claim.try_claim(kind, run=run)
    try:
        for write in (
            lambda: _calibrate(motion, index_position=index),
            motion.clear_xy_calibration,
        ):
            with pytest.raises(HardwareCommandRefusedError) as refused:
                write()
            assert (refused.value.reason, refused.value.holder) == ('scope_held', kind)
    finally:
        held.release()
    assert _index(motion) == SHIPPED_INDEX


def test_a_held_control_session_refuses_another_clients_calibration(session, motion):
    session.take_control('plate reader')
    with pytest.raises(ControlSessionRefusedError):
        _calibrate(motion)
    assert _index(motion) == SHIPPED_INDEX


def test_only_the_ls720_is_calibrated_by_its_owner(session, tmp_path):
    assert session.scope.capabilities.has_xy_calibration is True
    other = _session(tmp_path, microscope='LS850')
    try:
        motion = other.scope.motion
        assert other.scope.capabilities.has_xy_calibration is False
        for member in (
            motion.xy_calibration_wells,
            motion.start_move_to_calibration_well,
            lambda: motion.calibrate_xy(A1_CENTERED, AF48_CENTERED, index_position=SHIPPED_INDEX),
            motion.clear_xy_calibration,
        ):
            with pytest.raises(HardwareCommandRefusedError) as refused:
                member()
            assert refused.value.reason == 'not_on_this_scope'
            assert refused.value.missing.part == Part.XY_CALIBRATION
    finally:
        other.shutdown()
        other.scope.disconnect()


def test_the_selected_plate_is_neither_read_nor_changed(session, motion):
    wells = motion.xy_calibration_wells()
    session.select_labware('96 well microplate')

    assert motion.xy_calibration_wells() == wells
    assert session.scope.runtime_state.get_labware().id == '96 well microplate'


def test_the_support_report_states_the_index_positions_and_whether_they_are_shipped(
    session, motion, tmp_path
):
    said = {}
    for state in ('shipped', 'calibrated'):
        if state == 'calibrated':
            _calibrate(motion)
        out = tmp_path / state
        out.mkdir()
        TechSupportReport(session=session)._step_firmware_info(out)
        info = (out / 'firmware_info' / 'motor_info.txt').read_text()
        said[state] = info.split('\nXY Index Position:\n')[1]

    assert said == {
        'shipped': '  In use: X 117690 um, Y 950 um\n  Not calibrated: as shipped\n',
        'calibrated': (
            '  In use: X 118003 um, Y -529 um\n  Calibrated; shipped X 117690 um, Y 950 um\n'
        ),
    }
