"""A camera temperature read that fails raises; an empty answer means no sensor.

The read answered ``{}`` for a camera with no temperature sensor, for an
inactive camera, and for a read that failed, at three layers, so no caller
could tell a camera that has no sensor from one whose read broke. A test that
records the temperature beside a measurement then wrote "no sensor" for a
failure. Now ``capabilities.camera_reports_temperature``, probed from the
camera's temperature node at connect, says whether a sensor exists; ``{}`` is
the answer only where it does not; a failed or impossible read raises
``HardwareError``, without tearing the camera down. Each caller reports the
failure as a temperature failure: the diagnostic snapshot records it in its
field, the support report writes it, the periodic log logs it at its tick.
"""

import threading
from unittest.mock import MagicMock, patch

import pytest
from ids_peak import ids_peak
from pypylon import genicam

from _lumascope.drivers.exceptions import CameraReadFailedError, HardwareError
from tests.camera_fakes import bare_ids_camera, bare_pylon_camera
from tests.pypylon_stub import PlaceholderParameter
from tests.test_ids_diagnostics import _Nodemap, _temp_nodemap, _TempNode, _TempSelector


def _boom(*_args, **_kwargs):
    raise genicam.RuntimeException('transient node read failure')


# --- Pylon ------------------------------------------------------------------


def test_a_pylon_read_that_fails_raises_and_keeps_the_camera():
    cam = bare_pylon_camera()
    cam.active.GetNodeMap.side_effect = _boom

    with pytest.raises(HardwareError, match='temperature'):
        cam.get_all_temperatures()
    cam._mark_disconnected.assert_not_called()


def test_a_pylon_camera_with_no_temperature_node_has_no_sensor():
    cam = bare_pylon_camera()
    cam.active.GetNodeMap.return_value.GetNode.side_effect = PlaceholderParameter

    assert cam.supports_temperature() is False
    assert cam.get_all_temperatures() == {}


def test_a_pylon_camera_whose_listed_sensors_are_all_unreadable_raises():
    """The camera reports a sensor, so an empty answer would read as "none"."""
    cam = bare_pylon_camera()
    nodemap = cam.active.GetNodeMap.return_value
    nodemap.GetNode.return_value.GetEntries.return_value = [MagicMock()]

    with (
        patch('_lumascope.drivers.pyloncamera.genicam.IsReadable', return_value=False),
        pytest.raises(HardwareError, match='temperature'),
    ):
        cam.get_all_temperatures()


def test_an_inactive_pylon_camera_raises():
    cam = bare_pylon_camera()
    cam.active = None

    with pytest.raises(HardwareError):
        cam.get_all_temperatures()


# --- IDS --------------------------------------------------------------------


class _FailingTemp(_TempNode):
    def Value(self):
        if self._selector.current == 'FpgaCore':
            raise ids_peak.IOException('simulated node read failure')
        return super().Value()


def test_an_ids_sensor_whose_read_fails_raises_and_is_not_dropped():
    cam = bare_ids_camera()
    temps = {'Sensor': 42.5, 'FpgaCore': 55.0}
    selector = _TempSelector(temps, current='Sensor')
    cam.remote_nodemap = _Nodemap(
        special={
            'DeviceTemperatureSelector': selector,
            'DeviceTemperature': _FailingTemp(selector, temps),
        }
    )

    with pytest.raises(HardwareError, match='temperature'):
        cam.get_all_temperatures()
    assert selector.current == 'Sensor'


def test_an_ids_camera_with_no_temperature_node_has_no_sensor():
    cam = bare_ids_camera()
    cam.remote_nodemap = _Nodemap(missing=('DeviceTemperature',))

    assert cam.supports_temperature() is False
    assert cam.get_all_temperatures() == {}


def test_an_ids_camera_with_a_temperature_node_has_a_sensor():
    cam = bare_ids_camera()
    cam.remote_nodemap = _temp_nodemap()

    assert cam.supports_temperature() is True


def test_an_inactive_ids_camera_raises():
    cam = bare_ids_camera()
    cam.active = False

    with pytest.raises(HardwareError):
        cam.get_all_temperatures()


def test_the_ids_snapshot_raises_a_failed_temperature_read():
    cam = bare_ids_camera()
    cam.remote_nodemap = _Nodemap()
    cam._read_stream_stats = lambda: {}

    def _fail():
        raise CameraReadFailedError('temperature read failed')

    cam.get_all_temperatures = _fail
    with pytest.raises(HardwareError, match='temperature read failed'):
        cam.read_diagnostic_snapshot(duration_s=0)


# --- The API and its callers ------------------------------------------------


def test_the_classic_camera_has_no_sensor():
    from tests.scope_fakes import build_scope

    scope = build_scope(simulate=True, sim_model='LS620')
    assert scope.capabilities.camera_reports_temperature is False
    assert scope.diagnostics.read_camera_temperatures_degc() == {}


def test_the_simulated_camera_reports_temperature(sim_scope):
    assert sim_scope.capabilities.camera_reports_temperature is True
    assert sim_scope.diagnostics.read_camera_temperatures_degc()


def test_a_failed_read_reaches_the_api_caller(sim_scope):
    with (
        patch.object(
            sim_scope._camera_driver,
            'get_all_temperatures',
            side_effect=CameraReadFailedError('temperature read failed'),
        ),
        pytest.raises(HardwareError, match='temperature read failed'),
    ):
        sim_scope.diagnostics.read_camera_temperatures_degc()


def test_no_active_camera_answers_none_at_the_api(sim_scope):
    """None is not {}: no camera to ask is not a camera without a sensor."""
    sim_scope._camera_driver.active = False

    assert sim_scope.diagnostics.read_camera_temperatures_degc() is None


def test_a_failed_read_on_a_tick_reaches_the_scheduler(sim_scope):
    """The session's scheduler reports a raising tick and keeps the schedule."""
    with (
        patch.object(
            sim_scope._camera_driver,
            'get_all_temperatures',
            side_effect=CameraReadFailedError('temperature read failed'),
        ),
        pytest.raises(HardwareError, match='temperature read failed'),
    ):
        sim_scope.imaging._log_camera_temps()


def test_the_startup_sample_is_taken_and_reported_on_the_sessions_timer(sim_session, centre_posts):
    """The startup motion's end, which starts the metrics, never waits on the camera's lane for the first sample.

    The read waits for what the camera lane is running; taken on the
    session's timer, the sample cannot hold the motion's end, which the
    window waits for, and its failure is the scheduler's to report, as a
    tick's.
    """
    from _lumascope.modules.notification_center import Severity, notifications

    # The thread that asks the API read is the one that waits on the lane; the
    # driver's own read always runs on the lane's thread, so it cannot tell.
    diagnostics = sim_session.scope.diagnostics
    the_read = diagnostics.read_camera_temperatures_degc
    asked_on = []

    def watched_read():
        asked_on.append(threading.current_thread())
        return the_read()

    reported = threading.Event()

    def heard(notification):
        if notification.title == CameraReadFailedError.title:
            reported.set()

    notifications.add_listener(heard, min_severity=Severity.DEBUG)
    try:
        with (
            patch.object(
                sim_session.scope._camera_driver,
                'get_all_temperatures',
                side_effect=CameraReadFailedError('temperature read failed'),
            ),
            patch.object(diagnostics, 'read_camera_temperatures_degc', watched_read),
        ):
            sim_session.startup_motion()
            assert reported.wait(timeout=10.0), 'the failed first sample was never reported'
    finally:
        notifications.remove_listener(heard)

    assert asked_on and asked_on[0].name.startswith('LVP-SessionTimer'), asked_on
    # The driver's words are the log's; the person reads which fault it was.
    (post,) = [n for n in centre_posts if n.title == CameraReadFailedError.title]
    assert post.category == 'Scheduler'


def test_the_support_report_writes_a_temperature_failure_as_one(sim_session, tmp_path):
    """The camera block still writes, and says the temperatures were not read."""
    from _lumascope.modules.tech_support_report import TechSupportReport

    report = TechSupportReport(sim_session)
    with patch.object(
        sim_session.scope._camera_driver,
        'get_all_temperatures',
        side_effect=CameraReadFailedError('temperature read failed'),
    ):
        report._step_camera_diagnostics(tmp_path)

    written = (tmp_path / 'camera_info' / 'camera_info.txt').read_text()
    assert 'not read: temperature read failed' in written
    assert 'Gain Db: ' in written
    assert not (tmp_path / 'camera_info' / 'no_camera.txt').exists()
