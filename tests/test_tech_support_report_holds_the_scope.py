# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The support report's hardware steps hold the scope, or skip and say so.

The report's LED selftest, LED leakage check and homing test drive the
hardware. Nothing arbitrated them: the report button stays live
during runs, and a report pressed during a recording homed the stage under
it. The steps now run under the session's diagnostic claim. When another
activity holds the scope the claim is refused: every step that sends a
board command records that it was skipped and why, the firmware-info step
writes what the drivers cached at connect, and the camera step still runs.
"""

import pytest

from _lumascope.modules.caller import Caller, calling
from _lumascope.modules.tech_support_report import TechSupportReport
from tests.scope_fakes import session_on_a_simulated_scope

WRITING_STEPS = ('_step_firmware_tests', '_step_led_checks', '_step_homing_test')
BOARD_QUERY_STEPS = ('_step_configbackup', '_step_motor_driver_registers', '_step_serial_latency')
ALWAYS_STEPS = ('_step_firmware_info', '_step_camera_diagnostics')
READING_STEPS = BOARD_QUERY_STEPS + ALWAYS_STEPS
SKIPPED_FILES = (
    'firmware_tests/led_selftest.txt',
    'hardware_checks/led_leakage.txt',
    'motion_tests/homing_test.txt',
    'firmware_configs/config_backup.txt',
    'hardware_checks/motor_driver_registers.txt',
    'hardware_checks/serial_latency.txt',
)


def test_a_report_is_made_only_on_a_session():
    # The claim the hardware steps hold is the session's, so a report with
    # no session, or on a bare scope, would drive the hardware unheld.
    with pytest.raises(TypeError):
        TechSupportReport()
    with pytest.raises(TypeError):
        TechSupportReport(scope=object())


@pytest.fixture
def report_and_calls(monkeypatch):
    """A report over a session whose nine scope steps are spies.

    Each spy records the scope's holder at the moment it ran, which is the
    fact under test: the hardware itself is not.
    """
    session = session_on_a_simulated_scope()
    report = TechSupportReport(session=session)
    calls = []
    for name in WRITING_STEPS + READING_STEPS:

        def _spy(tmp, *_args, _name=name):
            calls.append((_name, session._activity_claim.owner))
            return 'SN0000' if _name == '_step_firmware_info' else None

        monkeypatch.setattr(report, name, _spy)
    return session, report, calls


def test_the_writing_steps_run_while_the_report_holds_the_scope(report_and_calls, tmp_path):
    session, report, calls = report_and_calls

    sn = report._run_scope_steps(tmp_path, lambda pct, msg: None, include_bw=False)

    assert sn == 'SN0000'
    held_during = dict(calls)
    for name in WRITING_STEPS:
        assert held_during[name] == 'diagnostic', f'{name} ran without the scope held'
    assert session._activity_claim.owner is None, 'the report left the scope held'


def test_during_a_recording_the_board_steps_are_skipped_and_say_so(report_and_calls, tmp_path):
    session, report, calls = report_and_calls
    recording = session._activity_claim.try_claim('recording')
    try:
        report._run_scope_steps(tmp_path, lambda pct, msg: None, include_bw=False)
    finally:
        recording.release()

    ran = {name for name, _ in calls}
    board_steps = set(WRITING_STEPS) | set(BOARD_QUERY_STEPS)
    assert ran.isdisjoint(board_steps), (
        f'board-command steps ran during a recording: {sorted(ran & board_steps)}'
    )
    assert set(ALWAYS_STEPS) <= ran, (
        'the firmware-info (cached) and camera steps must still run when the scope is in use'
    )
    for rel in SKIPPED_FILES:
        text = (tmp_path / rel).read_text()
        assert 'SKIPPED' in text and 'recording' in text, (rel, text)


def test_under_a_held_control_session_the_board_steps_are_skipped_and_say_so(
    report_and_calls, tmp_path
):
    """A control session held by someone else refuses the report's claim as
    another activity does: the board steps are skipped and say why, and the
    report goes on to save."""
    session, report, calls = report_and_calls
    with calling(Caller.REST):
        controller = session._activity_claim.take_control('plate reader', finishing=lambda: None)
    try:
        report._run_scope_steps(tmp_path, lambda pct, msg: None, include_bw=False)
    finally:
        session._activity_claim.end_control(controller.id)

    ran = {name for name, _ in calls}
    board_steps = set(WRITING_STEPS) | set(BOARD_QUERY_STEPS)
    assert ran.isdisjoint(board_steps), (
        f'board-command steps ran under a held session: {sorted(ran & board_steps)}'
    )
    assert set(ALWAYS_STEPS) <= ran
    for rel in SKIPPED_FILES:
        text = (tmp_path / rel).read_text()
        assert 'SKIPPED' in text and 'plate reader' in text, (rel, text)


def test_the_session_supplies_the_scope(tmp_path):
    session = session_on_a_simulated_scope()
    report = TechSupportReport(session=session)
    assert report.scope is session.scope


def test_under_another_hold_the_bandwidth_test_is_skipped_and_the_report_saved(
    tmp_path, monkeypatch
):
    """The bandwidth test reaches the camera through its lane, which refuses
    a bystander while another activity holds the scope; run outside the
    report's own claim it was refused at its first frame and the whole report
    was lost. It runs under that claim with the other hardware steps, and is
    skipped and says so when the claim is refused."""
    import threading
    import zipfile

    from _lumascope.modules import tech_support_report
    from _lumascope.modules.scope_session import ScopeSession
    from tests.settings_fixtures import complete_settings

    # The host's USB inventory lists this machine's real serial ports, which
    # no test may touch; it is the one host read stood in for.
    monkeypatch.setattr(tech_support_report, '_collect_usb_devices', lambda: [])
    session = ScopeSession.create(
        complete_settings(live_folder=str(tmp_path / 'live')), simulate=True
    )
    held, done = threading.Event(), threading.Event()

    def _holder():
        with session.diagnostic_claim():
            held.set()
            done.wait(60.0)

    holder = threading.Thread(target=_holder)
    holder.start()
    try:
        assert held.wait(10.0)
        # The report itself: the bandwidth test is no published member's
        # argument, so the session's report never asks for it.
        saved = tech_support_report.TechSupportReport(session=session).generate(
            include_bandwidth_test=True, output_dir=tmp_path / 'reports'
        )
    finally:
        done.set()
        holder.join(10.0)
        session.shutdown()

    with zipfile.ZipFile(saved) as report:
        summary = next(n for n in report.namelist() if n.endswith('bandwidth_test/summary.txt'))
        text = report.read(summary).decode()
    assert 'SKIPPED' in text and 'diagnostic' in text, text


def test_the_session_says_the_report_moves_the_stage_exactly_when_it_homes(
    report_and_calls, tmp_path
):
    """``support_report_moves_the_stage`` is the report's own rule, read before it starts.

    A window tells a person to clear the stage from this read. Under each
    hold that makes the report skip its hardware steps (a recording, a
    diagnostic, someone else's control session) it says the stage stays,
    and the report then does not home; with nothing holding the scope it
    says the stage moves, and the report homes.
    """
    import contextlib

    session, report, calls = report_and_calls

    @contextlib.contextmanager
    def _claimed(kind):
        held = session._activity_claim.try_claim(kind)
        try:
            yield
        finally:
            held.release()

    @contextlib.contextmanager
    def _controlled():
        with calling(Caller.REST):
            controller = session._activity_claim.take_control(
                'plate reader', finishing=lambda: None
            )
        try:
            yield
        finally:
            session._activity_claim.end_control(controller.id)

    holds = {
        'nothing': contextlib.nullcontext,
        'a recording': lambda: _claimed('recording'),
        'a diagnostic': session.diagnostic_claim,
        'a control session': _controlled,
    }
    disagreements = {}
    for name, hold in holds.items():
        calls.clear()
        with hold():
            said = session.support_report_moves_the_stage
            folder = tmp_path / name.replace(' ', '_')
            folder.mkdir()
            report._run_scope_steps(folder, lambda pct, msg: None, include_bw=False)
        homed = '_step_homing_test' in {step for step, _ in calls}
        if said != homed or said != (name == 'nothing'):
            disagreements[name] = {'said': said, 'homed': homed}
    assert disagreements == {}


@pytest.mark.parametrize('sim_session', [{'microscope': 'LS620'}], indirect=True)
def test_a_scope_with_no_motor_board_is_told_its_stage_stays(sim_session):
    """An LS620 has no stage to home: the report's homing writes that it does not apply."""
    assert sim_session.scope.capabilities.axes == ()
    assert sim_session.support_report_moves_the_stage is False


def test_a_scope_whose_motor_board_is_lost_is_told_its_stage_stays(sim_session):
    """A board lost since bring-up leaves the axes declared, and the report homes nothing on it."""
    from _lumascope.modules.exceptions import HardwareCommandRefusedError
    from tests.scope_fakes import home_sim_scope

    scope = sim_session.scope
    home_sim_scope(scope)
    assert sim_session.support_report_moves_the_stage is True
    scope.simulation.unplug('motor')
    # The pulled cable is found by the next exchange with the board: a move
    # by a distance reads where Z is first.
    with pytest.raises(HardwareCommandRefusedError):
        scope.motion.move_z_by(10.0)
    assert scope.capabilities.axes
    assert sim_session.support_report_moves_the_stage is False
