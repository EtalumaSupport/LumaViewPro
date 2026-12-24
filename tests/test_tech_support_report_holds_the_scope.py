# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The support report holds the scope for its tests, or is refused.

The report's LED selftest, LED leakage check and homing test drive the
hardware, and its disk test writes 256 MB to the drive a run saves to. All
of them run under the session's diagnostic claim, so nothing can start
beside them; while anything else holds the scope the report is refused, at
the API, and writes nothing. ``make_logs_zip`` is made at any time.
"""

import contextlib
import threading
import zipfile

import pytest

from _lumascope.modules import tech_support_report
from _lumascope.modules.caller import Caller, calling
from _lumascope.modules.exceptions import (
    ControlSessionRefusedError,
    DiagnosticRefusedError,
    SessionClosingError,
)
from _lumascope.modules.tech_support_report import TechSupportReport
from tests.scope_fakes import home_sim_scope, session_on_a_simulated_scope

HARDWARE_STEPS = (
    '_step_firmware_info',
    '_step_configbackup',
    '_step_firmware_tests',
    '_step_led_checks',
    '_step_motor_driver_registers',
    '_step_serial_latency',
    '_step_homing_test',
    '_step_camera_diagnostics',
)


@pytest.fixture
def without_the_hosts_reads(monkeypatch):
    # a stand-in by design: the host's USB inventory lists this machine's real
    # serial ports, which no test may touch, and its system information takes
    # seconds; neither is the subject.
    monkeypatch.setattr(tech_support_report, '_collect_usb_devices', lambda: [])
    monkeypatch.setattr(TechSupportReport, '_step_system_info', lambda self, tmp: None)


def test_a_report_is_made_only_on_a_session():
    # The claim the hardware steps hold is the session's, so a report with
    # no session, or on a bare scope, would drive the hardware unheld.
    with pytest.raises(TypeError):
        TechSupportReport()
    with pytest.raises(TypeError):
        TechSupportReport(scope=object())


@contextlib.contextmanager
def _claimed(session, kind):
    held = session._activity_claim.try_claim(kind)
    try:
        yield
    finally:
        held.release()


@contextlib.contextmanager
def _controlled(session):
    with calling(Caller.REST):
        controller = session._activity_claim.take_control('plate reader', finishing=lambda: None)
    try:
        yield
    finally:
        session._activity_claim.end_control(controller.id)


def test_a_report_is_refused_and_writes_nothing_while_anything_holds_the_scope(tmp_path):
    session = session_on_a_simulated_scope()
    holds = {
        'recording': (_claimed(session, 'recording'), DiagnosticRefusedError, 'recording'),
        'home': (_claimed(session, 'home'), DiagnosticRefusedError, 'home'),
        'diagnostic': (_claimed(session, 'diagnostic'), DiagnosticRefusedError, 'diagnostic'),
        'control': (_controlled(session), ControlSessionRefusedError, 'plate reader'),
    }
    said = {}
    for name, (hold, refusal, _named) in holds.items():
        out = tmp_path / name
        with hold, pytest.raises(refusal) as refused:
            session.make_support_report(output_dir=out)
        said[name] = (refused.value.reason, str(refused.value), out.exists())

    assert {name: reason for name, (reason, _, _) in said.items()} == {
        'recording': 'scope_held',
        'home': 'scope_held',
        'diagnostic': 'scope_held',
        'control': 'control_session_held',
    }
    unnamed = {
        name: said[name][1] for name, (*_, named) in holds.items() if named not in said[name][1]
    }
    assert unnamed == {}, 'the refusal names what holds the scope'
    assert [name for name, (*_, made) in said.items() if made] == []


def test_a_report_asked_for_as_the_session_closes_is_refused_as_closing(tmp_path):
    session = session_on_a_simulated_scope()
    session._activity_claim.begin_closing()
    try:
        with pytest.raises(SessionClosingError):
            session.make_support_report(output_dir=tmp_path / 'out')
    finally:
        session._activity_claim.end_closing(closed=False)
    assert not (tmp_path / 'out').exists()


def test_the_report_holds_the_scope_through_its_hardware_steps_and_its_disk_test(
    sim_session, tmp_path, monkeypatch, without_the_hosts_reads
):
    """The scope is held for what drives it and for the disk test, and free for the copies after."""
    held_during = {}
    for name in (*HARDWARE_STEPS, '_step_disk_speed', '_step_usb_devices', '_step_logs'):

        def _spy(self, *args, _name=name):
            held_during[_name] = sim_session._activity_claim.owner
            for section in ('hardware_checks', 'camera_info'):
                (args[0] / section).mkdir(exist_ok=True)

        monkeypatch.setattr(TechSupportReport, name, _spy)

    sim_session.make_support_report(output_dir=tmp_path / 'out')

    assert held_during == {
        **dict.fromkeys((*HARDWARE_STEPS, '_step_disk_speed'), 'diagnostic'),
        '_step_usb_devices': None,
        '_step_logs': None,
    }
    assert sim_session._activity_claim.owner is None, 'the report left the scope held'


def test_a_recording_asked_for_during_the_disk_test_is_refused(
    sim_session, tmp_path, monkeypatch, without_the_hosts_reads
):
    from _lumascope.modules.exceptions import RecordingRefusedError

    refused = []

    def _record(self, tmp):
        def _start():
            try:
                sim_session.manual_recording.start()
            except RecordingRefusedError as e:
                refused.append((e.reason, e.holder))

        # Another thread's press: the report's own thread acts under its claim.
        other = threading.Thread(target=_start)
        other.start()
        other.join(30.0)

    monkeypatch.setattr(TechSupportReport, '_step_disk_speed', _record)
    sim_session.make_support_report(output_dir=tmp_path / 'out')
    assert refused == [('scope_held', 'diagnostic')]


def test_a_logs_zip_is_saved_while_a_recording_holds_the_scope(sim_session, tmp_path):
    with _claimed(sim_session, 'recording'):
        saved = sim_session.make_logs_zip(output_dir=tmp_path / 'out')
    with zipfile.ZipFile(saved.path) as bundle:
        assert any(name.startswith('logs/') for name in bundle.namelist())


def test_a_camera_that_refuses_its_settings_at_the_end_is_written_in_a_saved_report(
    sim_session, tmp_path, monkeypatch, without_the_hosts_reads
):
    """The shown channel's settings go back as the scope is let go; a camera
    that refuses them is what a report is made to show, so it costs a file's
    line, never the report."""
    scope = sim_session.scope

    def _then_refuse(self, tmp):
        scope.camera.set_exposure_ms(33.0)
        scope.simulation.refuse_camera_write('exposure', 'raise', count=5)

    monkeypatch.setattr(TechSupportReport, '_step_disk_speed', _then_refuse)
    saved = sim_session.make_support_report(output_dir=tmp_path / 'out')

    with zipfile.ZipFile(saved.path) as bundle:
        said = bundle.read('hardware_checks/channel_settings_not_put_back.txt').decode()
    assert 'The camera rejected the exposure change' in said, said
    assert sim_session._activity_claim.owner is None


def test_the_session_supplies_the_scope(tmp_path):
    session = session_on_a_simulated_scope()
    report = TechSupportReport(session=session)
    assert report.scope is session.scope


def test_what_holds_the_scope_does_not_change_whether_a_report_moves_the_stage(sim_session):
    """``support_report_moves_the_stage`` is what a person clears the stage by.

    A recording that has stopped and is still writing holds the scope with
    the windows' controls free: a report asked for then starts once it is
    done, and homes. Answering that the stage stays, because something holds
    the scope now, left the warning out ahead of that home.
    """
    home_sim_scope(sim_session.scope)
    said = {}
    for kind in ('recording', 'diagnostic'):
        with _claimed(sim_session, kind):
            said[kind] = sim_session.support_report_moves_the_stage
    with _controlled(sim_session):
        said['control'] = sim_session.support_report_moves_the_stage
    assert said == dict.fromkeys(('recording', 'diagnostic', 'control'), True)


@pytest.mark.slow
@pytest.mark.parametrize('sim_session', [{'microscope': 'LS620'}], indirect=True)
def test_a_scope_with_no_motor_board_is_told_its_stage_stays(sim_session):
    """An LS620 has no stage to home: the report's homing writes that it does not apply."""
    assert sim_session.scope.capabilities.axes == ()
    assert sim_session.support_report_moves_the_stage is False


def test_a_scope_whose_motor_board_is_lost_is_told_its_stage_stays(sim_session):
    """A board lost since bring-up leaves the axes declared, and the report homes nothing on it."""
    from _lumascope.modules.exceptions import HardwareCommandRefusedError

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
