# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The support report passes nothing it could not measure.

The report's LED leakage check parsed a raw LEDREADS dump and marked a
channel PASS when its line could not be parsed; its serial-latency step
timed the channel's own "Board not connected" as a round trip; its LED
selftest, I2C scan and readings asked every LED board for text commands an
FX2 scope's LED peripheral cannot carry.

Now a check that was not possible says so, a channel that was not read is
NOT MEASURED, only a board's reply is timed, and the LED board's command set
(none, legacy INFO, v2) decides what is asked.
"""

import pytest

from _lumascope.drivers import fx2driver
from _lumascope.drivers.exceptions import (
    BoardNoReplyError,
    BoardReportedError,
    LedFirmwareWedgedError,
)
from _lumascope.drivers.protocols import LedSenseNow
from _lumascope.drivers.simulated_fx2 import SimulatedFX2
from _lumascope.modules.lumascope_api.diagnostics import LedCommandSet
from _lumascope.modules.scope_session import ScopeSession
from _lumascope.modules import tech_support_report
from _lumascope.modules.exceptions import (
    HardwareCommandRefusedError,
    MissingPart,
    MoveFaultError,
    SessionClosingError,
)
from _lumascope.modules.scope_parts import Part
from _lumascope.modules.tech_support_report import FirmwareDiagnostics, TechSupportReport
from tests.settings_fixtures import complete_settings

NOT_ON_THIS_BOARD = 'Not supported on this LED board'


@pytest.fixture
def session(tmp_path):
    s = ScopeSession.create(
        complete_settings(live_folder=str(tmp_path / 'live'), microscope='LS850'), simulate=True
    )
    yield s
    s.shutdown()


@pytest.fixture
def fx2_led():
    """An FX2 LED controller on a simulated FX2."""
    return fx2driver.FX2LEDController(connection=SimulatedFX2().connect())


def test_a_v2_board_carries_every_led_command(session):
    assert session.scope.diagnostics.led_info.command_set == LedCommandSet.V2


def test_a_pre_v2_board_keeps_its_info_and_says_what_it_cannot_do(session, monkeypatch):
    monkeypatch.setattr(session.scope._led_driver, 'firmware_version', '1.4')
    assert session.scope.diagnostics.led_info.command_set == LedCommandSet.LEGACY

    diag = FirmwareDiagnostics(scope=session.scope)
    info = diag.get_led_info()
    assert not str(info).startswith(('not read', 'Not supported')), info
    for answer in (diag.run_led_selftest(), diag.get_i2c_scan(), diag.get_led_readings()):
        assert 'needs v2' in answer, answer
    leakage = diag.check_led_leakage()
    assert leakage['passed'] is False and 'needs v2' in leakage['not_applicable']


def test_an_fx2_led_board_is_not_asked_for_text_commands(session, monkeypatch, fx2_led, tmp_path):
    monkeypatch.setattr(session.scope, '_led_driver', fx2_led)
    try:
        assert session.scope.diagnostics.led_info.command_set is None
        diag = FirmwareDiagnostics(scope=session.scope)
        for answer in (
            diag.get_led_info(),
            diag.run_led_selftest(),
            diag.get_i2c_scan(),
            diag.get_led_readings(),
        ):
            assert answer.startswith(NOT_ON_THIS_BOARD), answer
        leakage = diag.check_led_leakage()
        assert leakage['passed'] is False
        assert leakage['not_applicable'].startswith(NOT_ON_THIS_BOARD)

        report = TechSupportReport(session)
        report._step_serial_latency(tmp_path)
        latency = (tmp_path / 'hardware_checks' / 'serial_latency.txt').read_text()
        led_block = latency.split('--- LED Controller')[1].split('--- Motor Controller')[0]
        assert NOT_ON_THIS_BOARD in led_block and 'Mean' not in led_block, latency
    finally:
        monkeypatch.undo()


def test_an_fx2_led_boards_config_is_not_read_over_a_repl_it_does_not_have(
    session, monkeypatch, fx2_led, tmp_path
):
    monkeypatch.setattr(session.scope, '_led_driver', fx2_led)
    try:
        TechSupportReport(session)._step_configbackup(tmp_path)
        configs = tmp_path / 'firmware_configs'
        assert not (configs / 'led_config_UNAVAILABLE.txt').exists()
        assert (configs / 'led_config.txt').read_text().startswith(NOT_ON_THIS_BOARD)
    finally:
        monkeypatch.undo()


def test_a_serial_boards_config_files_are_said_not_collected_not_blamed_on_the_board(
    session, tmp_path
):
    # No read is attempted, so the report names no cause: the board was not
    # disconnected, its REPL was not refused, and no power cycle will help.
    TechSupportReport(session)._step_configbackup(tmp_path)

    configs = tmp_path / 'firmware_configs'
    assert sorted(p.name for p in configs.iterdir()) == ['led_config.txt', 'motor_config.txt']
    for name in ('led_config.txt', 'motor_config.txt'):
        text = (configs / name).read_text()
        assert 'This release of LumaViewPro does not collect' in text, (name, text)


def test_every_channel_read_and_dark_is_a_pass(session, tmp_path):
    TechSupportReport(session)._step_led_checks(tmp_path)
    text = (tmp_path / 'hardware_checks' / 'led_leakage.txt').read_text()
    assert 'Overall: PASS' in text, text


def test_a_channel_that_was_not_read_is_not_a_pass(session, monkeypatch, tmp_path):
    driver = session.scope._led_driver
    real = driver.read_led_current
    monkeypatch.setattr(driver, 'read_led_current', lambda ch: None if ch == 2 else real(ch))

    leakage = FirmwareDiagnostics(scope=session.scope).check_led_leakage()

    assert leakage['passed'] is False
    assert leakage['channels']['CH2'] == {'i_sens_mA': None, 'status': 'NOT MEASURED'}
    TechSupportReport(session)._step_led_checks(tmp_path)
    text = (tmp_path / 'hardware_checks' / 'led_leakage.txt').read_text()
    assert 'CH2: not measured' in text and 'Overall: INCOMPLETE' in text, text


def test_a_channel_the_board_did_not_report_is_the_check_s_error_in_its_words(session, monkeypatch):
    driver = session.scope._led_driver
    real = driver.read_led_current

    def read(ch):
        # a stand-in by design: the fast simulated LED board has no link to
        # drop a reply on (drop_replies refuses it 'not_injectable_on_board')
        if ch == 2:
            raise BoardNoReplyError('LEDREAD2: no reply from the board')
        return real(ch)

    monkeypatch.setattr(driver, 'read_led_current', read)

    leakage = FirmwareDiagnostics(scope=session.scope).check_led_leakage()

    assert leakage == {
        'error': 'The LED board did not report its currents: LEDREAD2: no reply from the board',
        'passed': False,
    }


def test_a_leaking_channel_warns(session, monkeypatch):
    monkeypatch.setattr(
        session.scope._led_driver,
        'read_led_current',
        lambda ch: LedSenseNow(5.0 if ch == 1 else 0.0, cathode_v=None),
    )
    leakage = FirmwareDiagnostics(scope=session.scope).check_led_leakage()
    assert leakage['passed'] is False
    assert leakage['channels']['CH1']['status'] == 'WARN'


def test_a_board_that_does_not_answer_is_not_timed(session):
    # A read that timed out took the timeout, not a round trip.
    session.scope.simulation.drop_replies('motor', count=None, command='INFO')
    latency = FirmwareDiagnostics(scope=session.scope).measure_serial_latency(
        'motor', 'INFO', iterations=3
    )
    assert latency == {'error': 'All 3 calls failed', 'errors': 3}


@pytest.mark.slow
def test_a_lost_motor_board_is_written_in_the_refusals_words_and_the_report_goes_on(tmp_path):
    # Each motor read is refused once the loss is found; the report writes
    # the refusal where the reading would have gone, never a stand-in. The
    # firmware tier: its board is lost as a cable pull loses it.
    lost = ScopeSession.create(
        complete_settings(
            live_folder=str(tmp_path / 'live'), simulator_tier='firmware', microscope='LS850T'
        ),
        simulate=True,
    )
    try:
        lost.scope.motion.home()
        lost.scope.simulation.unplug('motor')
        with pytest.raises(MoveFaultError):
            lost.scope.motion.move_z(0.0)
        report = TechSupportReport(lost)
        report._step_firmware_info(tmp_path)
    finally:
        lost.shutdown()

    words = MissingPart(Part.MOTOR).sentence
    for rel in ('firmware_info/motor_info.txt', 'firmware_info/motor_status.txt'):
        text = (tmp_path / rel).read_text()
        assert f'not read: {words}' in text, (rel, text)
        assert 'Board not connected' not in text and ': None' not in text, (rel, text)
    # The positions are one read of every axis: one refusal stands for the section.
    status = (tmp_path / 'firmware_info' / 'motor_status.txt').read_text()
    assert status.startswith(f'Motor Positions:\n  not read: {words}\n'), status


def test_a_board_that_does_not_enter_engineering_mode_is_not_measured(session, monkeypatch):
    def no_prompt(timeout_s=5):
        raise BoardReportedError('enter_engineering_mode(): no Y/N prompt seen')

    monkeypatch.setattr(session.scope.diagnostics, 'enter_led_engineering_mode', no_prompt)
    diag = FirmwareDiagnostics(scope=session.scope)
    leakage = diag.check_led_leakage()
    assert leakage['passed'] is False and 'engineering mode' in leakage['error']
    assert 'no Y/N prompt seen' in leakage['error'], "the board's own words are the step's"
    selftest = diag.run_led_selftest()
    assert 'SELFTEST was not run' in selftest and 'no Y/N prompt seen' in selftest


def test_with_no_led_board_the_api_refuses_a_current_read_and_names_no_command_set(
    session, monkeypatch
):
    monkeypatch.setattr(type(session.scope), 'led_connected', property(lambda self: False))
    monkeypatch.setattr(session.scope._led_driver, 'is_connected', lambda: False)
    with pytest.raises(HardwareCommandRefusedError) as refused:
        session.scope.diagnostics.measure_led_currents_ma()
    assert (refused.value.reason, refused.value.missing) == ('not_connected', MissingPart(Part.LED))
    assert session.scope.diagnostics.led_info.command_set is None


def _raising(error):
    def call(*_args, **_kwargs):
        raise error

    return call


def test_an_exit_that_fails_after_a_good_read_keeps_the_read(session, monkeypatch, caplog):
    monkeypatch.setattr(
        session.scope.diagnostics,
        'exit_led_engineering_mode',
        _raising(
            LedFirmwareWedgedError('Q failed and the soft reset did not bring the firmware back')
        ),
    )
    diag = FirmwareDiagnostics(scope=session.scope)

    with caplog.at_level('ERROR', logger=tech_support_report.logger.name):
        leakage = diag.check_led_leakage()

    assert 'channels' in leakage and 'error' not in leakage, leakage
    assert 'LED engineering mode exit failed' in caplog.text
    assert 'soft reset did not bring the firmware back' in caplog.text


@pytest.mark.parametrize(
    'refusal',
    [
        HardwareCommandRefusedError('scope_held', 'enter_led_engineering_mode'),
        SessionClosingError('diagnostic'),
    ],
    ids=['held', 'closing'],
)
def test_a_refusal_that_is_not_the_boards_is_the_reports_defect(session, monkeypatch, refusal):
    # A run, a claim or a closing session holding the scope is not the
    # board's state: it re-raises rather than reading as a board fault.
    monkeypatch.setattr(session.scope.diagnostics, 'enter_led_engineering_mode', _raising(refusal))
    monkeypatch.setattr(session.scope.diagnostics, 'exit_led_engineering_mode', lambda: None)
    diag = FirmwareDiagnostics(scope=session.scope)

    with pytest.raises(type(refusal)):
        diag.check_led_leakage()


def test_with_every_led_call_raising_the_steps_still_write(session, monkeypatch, tmp_path):
    fault = BoardNoReplyError('the board did not answer')
    for member in ('enter_led_engineering_mode', 'exit_led_engineering_mode'):
        monkeypatch.setattr(session.scope.diagnostics, member, _raising(fault))
    report = TechSupportReport(session)

    report._step_firmware_tests(tmp_path)
    report._step_led_checks(tmp_path)

    for rel in (
        'firmware_tests/led_selftest.txt',
        'hardware_checks/led_leakage.txt',
    ):
        assert 'the board did not answer' in (tmp_path / rel).read_text(), rel


def test_the_bandwidth_summary_states_only_what_the_test_measured(session, monkeypatch, tmp_path):
    # It printed a configured frame rate that no camera and no API path ever
    # filled, so every summary said "Configured FPS: ?".
    # A stand-in by design: the subject is the summary, and the report's
    # 5,000 frames take minutes on the simulator; three come from the same
    # API test.
    monkeypatch.setattr(
        tech_support_report.CameraBandwidthTest,
        'run',
        lambda self, progress_callback=None: session.scope.diagnostics.run_camera_bandwidth_test(
            num_frames=3
        ),
    )
    report = TechSupportReport(session)
    report._step_bandwidth(tmp_path, lambda *_: None)
    summary = (tmp_path / 'bandwidth_test' / 'summary.txt').read_text()
    assert '?' not in summary, summary
    assert 'Configured FPS' not in summary, summary


def test_a_camera_lost_during_the_bandwidth_test_is_written_and_the_step_returns(
    session, monkeypatch, tmp_path
):
    # The case the test exists to diagnose: the camera leaving under load.
    # Its refusal escaped the step, and the report saved nothing at all.
    # A stand-in by design, as above: three frames of the same API test,
    # the camera leaving the bus as the test starts.
    def _lost_under_load(self, progress_callback=None):
        session.scope.simulation.remove_camera()
        return session.scope.diagnostics.run_camera_bandwidth_test(num_frames=3)

    monkeypatch.setattr(tech_support_report.CameraBandwidthTest, 'run', _lost_under_load)
    report = TechSupportReport(session)
    report._step_bandwidth(tmp_path, lambda *_: None)

    summary = (tmp_path / 'bandwidth_test' / 'summary.txt').read_text()
    assert MissingPart(Part.CAMERA).sentence in summary, summary
