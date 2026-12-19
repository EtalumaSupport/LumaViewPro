# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""A new process learns from the hardware which axes are already homed.

Nothing about "we homed this stage" survives a process boundary: a fresh
MotionAPI has no memory, and a record the driver kept could answer only
for homes THIS process performed. Seeding every axis UNKNOWN therefore told the
pre-drive gate that a powered, already-homed scope had no valid reference
frame, and the gate refused to move it. The GUI never noticed because it homes
at startup. Every headless caller -- bench characterization scripts, REST, the
SDK -- hit it on every run, and their only escapes were to re-home (destroying
the focused position they attached to measure) or to bypass the gate.

The firmware is the one store that can answer: it clears its per-axis homed
flags when it boots and sets one only when that axis completes a home. These
tests pin both directions of that, because the safety half matters as much as
the fix -- a board that really has not been homed must still be refused.
"""

from __future__ import annotations

import pytest

from _lumascope.drivers.el0940_motorboard import El0940MotorBoard
from _lumascope.drivers.exceptions import BoardNoReplyError
from _lumascope.drivers.motorboard import MotorBoard, _parse_fullinfo
from _lumascope.modules.axes import AxisState
from _lumascope.modules.scope_session import ScopeSession
from tests.motorconfig_fixtures import SHIPPED_MOTOR_DEFAULTS
from tests.settings_fixtures import complete_settings


# A real EL-0940 response: one line, uneven padding, all four axes.
_FULLINFO_HOMED = (
    'EL-0940 Firmware:     2026-01-15 Model: LS850T   Serial: 12075'
    ' X homed: True   X present: True'
    ' Y homed: True   Y present: True'
    ' Z homed: True   Z present: True'
    ' T homed: True   T present: True'
)
_FULLINFO_FRESH_BOOT = _FULLINFO_HOMED.replace('homed: True', 'homed: False')


class TestFullinfoParser:
    """One parse of the response yields every field consumers used to rescan for."""

    def test_parses_identity_presence_and_homed_together(self):
        record = _parse_fullinfo(_FULLINFO_HOMED)
        assert record['model'] == 'LS850T'
        assert record['serial_number'] == '12075'
        assert record['present_axes'] == ['X', 'Y', 'Z', 'T']
        assert record['homed_axes'] == ['X', 'Y', 'Z', 'T']

    def test_a_freshly_booted_board_reports_present_but_not_homed(self):
        record = _parse_fullinfo(_FULLINFO_FRESH_BOOT)
        assert record['present_axes'] == ['X', 'Y', 'Z', 'T'], (
            'presence and homed-ness are independent facts: a board that has '
            'not homed still has its axes'
        )
        assert record['homed_axes'] == []

    def test_homed_is_read_per_axis_not_all_or_nothing(self):
        # A Z-only home (the partial-home path) must not claim X and Y.
        resp = _FULLINFO_FRESH_BOOT.replace('Z homed: False', 'Z homed: True')
        assert _parse_fullinfo(resp)['homed_axes'] == ['Z']

    def test_unparseable_response_claims_no_homed_axis(self):
        # Legacy firmware answers UNKNOWN_CMD. Claiming a homed axis off a
        # response we could not read would drive against an invented frame,
        # so the record states none.
        for resp in ('', 'UNKNOWN_CMD', 'garbage without the fields'):
            record = _parse_fullinfo(resp)
            assert record['model'] is None, resp
            assert 'homed_axes' not in record, resp
            assert record['present_axes'] == [], resp


class TestAxisStateSeeding:
    """_init_axes trusts the hardware's answer, in both directions."""

    @staticmethod
    def _seed(present, homed):
        """The state store of a simulated scope rebuilt from ``present`` and
        ``homed``, every position read succeeding (``_init_axes`` reads each
        axis before it calls one known)."""
        from tests.scope_fakes import build_scope

        motion = build_scope(simulate=True).motion
        motion._init_axes(present, homed)
        return motion._axis_state

    def test_homed_hardware_seeds_idle_so_the_gate_permits_motion(self):
        state = self._seed(['X', 'Y', 'Z'], ['X', 'Y', 'Z'])
        assert state == dict.fromkeys(['X', 'Y', 'Z'], AxisState.IDLE), (
            'a fresh process attaching to an already-homed scope must not call its position unknown'
        )

    def test_unhomed_hardware_still_seeds_unknown(self):
        state = self._seed(['X', 'Y', 'Z'], [])
        assert state == dict.fromkeys(['X', 'Y', 'Z'], AxisState.UNKNOWN), (
            'the gate must still refuse a scope that has never been homed'
        )

    def test_partially_homed_hardware_seeds_each_axis_on_its_own_answer(self):
        state = self._seed(['X', 'Y', 'Z'], ['Z'])
        assert state == {
            'X': AxisState.UNKNOWN,
            'Y': AxisState.UNKNOWN,
            'Z': AxisState.IDLE,
        }

    def test_seeding_requires_the_hardware_answer(self):
        # Defaulting this argument would let a new construction site fall back
        # to blind UNKNOWN seeding, and nothing would fail until a headless
        # run was refused in the field.
        from _lumascope.modules.lumascope_api.motion import MotionAPI

        motion = MotionAPI.__new__(MotionAPI)
        with pytest.raises(TypeError):
            motion._init_axes(['Z'])


class TestDriversAnswerTheQuestion:
    """Every motion driver can be asked, so no construction path is blind."""

    def test_null_board_reports_nothing_homed(self):
        from _lumascope.drivers.null_motorboard import NullMotionBoard

        assert NullMotionBoard().detect_homed_axes() == []

    def test_simulated_board_reports_homed_only_after_a_home(self):
        from _lumascope.drivers.simulated_motorboard import SimulatedMotorBoard

        board = SimulatedMotorBoard(motorconfig_defaults=SHIPPED_MOTOR_DEFAULTS)
        assert board.detect_homed_axes() == [], (
            'a simulated board that has not homed must look like a fresh boot'
        )
        board.home()
        assert set(board.detect_homed_axes()) == set(board.detect_present_axes()), (
            'after a home the simulator must report its axes homed, or no test '
            'can exercise the attach-to-homed-hardware path'
        )


@pytest.mark.firmware_tier
@pytest.mark.parametrize(
    ('firmware', 'driver'), [('field', MotorBoard), ('5.0', El0940MotorBoard)], ids=['field', '5.0']
)
def test_a_bring_up_whose_homed_read_is_unanswered_is_refused_naming_it(
    tmp_path, monkeypatch, firmware, driver
):
    """The homed read is the board's, asked at bring-up: a board that does not
    answer it ends the session's create with its own fault, on every driver,
    never a scope whose homed state nobody read."""

    # A stand-in by design: the simulator has no way to drop a reply before
    # the session that would arm it exists (a simulator gap).
    def unanswered(self):
        raise BoardNoReplyError('FULLINFO: no reply from the board')

    monkeypatch.setattr(driver, 'detect_homed_axes', unanswered)
    with pytest.raises(BoardNoReplyError, match=r'^FULLINFO: no reply'):
        ScopeSession.create(
            complete_settings(
                microscope='LS850T',
                simulator_tier='firmware',
                simulator_firmware=firmware,
                live_folder=str(tmp_path),
            ),
            simulate=True,
        )
