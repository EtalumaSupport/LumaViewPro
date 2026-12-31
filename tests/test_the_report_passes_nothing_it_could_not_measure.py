# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The support report passes nothing it could not measure.

The report's LED leakage check marked a channel PASS when its reading could
not be parsed; its serial-latency step timed the channel's own "Board not
connected" as a round trip; its LED sections asked an FX2 scope's LED
peripheral for text commands it cannot carry.

Now a check that was not possible says so, only a board's reply is timed,
and each LED section is what the API answered of the board.
"""

import pytest

from _lumascope.drivers import fx2driver
from _lumascope.drivers.exceptions import (
    BoardNoReplyError,
)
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


def _led_sections_say_they_are_not_offered(session, folder):
    """The sections that measure or test through the board, on one that does neither."""
    diag = FirmwareDiagnostics(scope=session.scope)
    assert diag.run_led_selftest() == MissingPart(Part.LED_SELFTEST).sentence
    assert diag.get_i2c_scan() == MissingPart(Part.LED_I2C_SCAN).sentence
    assert diag.get_led_readings() == tech_support_report.NO_LED_CURRENT
    TechSupportReport(session)._step_led_checks(folder)
    leakage = (folder / 'hardware_checks' / 'led_leakage.txt').read_text()
    assert leakage.endswith(f'\n{tech_support_report.NO_LED_CURRENT}.\n'), leakage
    assert 'PASS' not in leakage and 'Error' not in leakage, leakage


def test_a_field_board_keeps_its_info_and_says_what_it_cannot_do(session, tmp_path):
    assert session.scope.diagnostics.led_info.command_set == LedCommandSet.LEGACY
    info = FirmwareDiagnostics(scope=session.scope).get_led_info()
    assert not str(info).startswith(('not read', 'Not supported')), info
    _led_sections_say_they_are_not_offered(session, tmp_path)


def test_with_no_led_board_each_led_section_says_so(session, monkeypatch, tmp_path):
    monkeypatch.setattr(session.scope._led_driver, 'is_connected', lambda: False)
    diag = FirmwareDiagnostics(scope=session.scope)
    said = {
        diag.get_led_info(),
        diag.run_led_selftest(),
        diag.get_i2c_scan(),
        diag.get_led_readings(),
    }
    assert said == {tech_support_report.NO_LED_BOARD}
    TechSupportReport(session)._step_led_checks(tmp_path)
    leakage = (tmp_path / 'hardware_checks' / 'led_leakage.txt').read_text()
    assert leakage.endswith(f'\nError: {tech_support_report.NO_LED_BOARD}\n'), leakage


def test_an_fx2_led_board_is_not_asked_for_text_commands(session, monkeypatch, fx2_led, tmp_path):
    monkeypatch.setattr(session.scope, '_led_driver', fx2_led)
    try:
        assert session.scope.diagnostics.led_info.command_set is None
        info = FirmwareDiagnostics(scope=session.scope).get_led_info()
        assert info.startswith(NOT_ON_THIS_BOARD), info
        _led_sections_say_they_are_not_offered(session, tmp_path)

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


def test_what_is_kept_of_a_serial_boards_config_is_said_and_no_connection_is_blamed(
    session, tmp_path
):
    # The suite's process declines its log files, which is where a motor
    # board's config is kept, so the report sends its reader to no log.
    TechSupportReport(session)._step_configbackup(tmp_path)

    configs = tmp_path / 'firmware_configs'
    assert sorted(p.name for p in configs.iterdir()) == ['led_config.txt', 'motor_config.txt']
    led = (configs / 'led_config.txt').read_text()
    motor = (configs / 'motor_config.txt').read_text()
    assert "does not collect an LED board's files" in led, led
    assert motor.startswith('Motor board connected.\n'), motor
    assert 'started no log files' in motor and 'bringup.log' not in motor, motor
    assert 'xymotorconfig.ini and ztmotorconfig.ini' in motor, motor
    for text in (led, motor):
        blamed = [w for w in ('not connected', 'cable', 'power cycle') if w in text.lower()]
        assert not blamed, (blamed, text)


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


@pytest.mark.parametrize(
    'refusal',
    [
        HardwareCommandRefusedError('scope_held', 'measure_led_currents_ma'),
        SessionClosingError('diagnostic'),
    ],
    ids=['held', 'closing'],
)
def test_a_refusal_that_is_not_the_boards_is_the_reports_defect(session, monkeypatch, refusal):
    # A run, a claim or a closing session holding the scope is not the
    # board's state: it re-raises rather than reading as a board fault.
    monkeypatch.setattr(session.scope.diagnostics, 'measure_led_currents_ma', _raising(refusal))
    with pytest.raises(type(refusal)):
        FirmwareDiagnostics(scope=session.scope).get_led_readings()


def test_a_selftest_that_raises_is_still_written(session, monkeypatch, tmp_path):
    fault = BoardNoReplyError('the board did not answer')
    monkeypatch.setattr(session.scope.diagnostics, 'run_led_selftest', _raising(fault))
    TechSupportReport(session)._step_firmware_tests(tmp_path)
    text = (tmp_path / 'firmware_tests' / 'led_selftest.txt').read_text()
    assert 'the board did not answer' in text, text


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
