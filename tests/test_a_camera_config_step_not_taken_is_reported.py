# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""A connect-time camera configuration step the camera did not take is named, and the rest run.

``init_camera_config`` used to stop at its first failed step, so every later
setting, which nothing re-applies, stayed at the camera's own default, with
only an ERROR in the log. Each step now runs whatever an earlier one did;
the ones not taken are named on the driver (``config_not_applied``) and
bring-up reports them once (``CameraConfigNotAppliedNotice``; Eric
2026-10-16, *"Run all, report once"*). The image orientation is not such a
step: a camera whose orientation cannot be known does not come up
(``tests/test_a_camera_whose_orientation_cannot_be_known_does_not_come_up.py``).

The drivers run over the suite's SDK stand-ins; the setters each step fans
out to are stubbed (``init_configurable_pylon_camera``), so the step under
test is the only one that fails.
"""

from unittest.mock import MagicMock

from ids_peak import ids_peak
import pytest

from _lumascope.drivers.exceptions import CameraNoAnswerError, CameraWriteFailedError
from _lumascope.drivers.simulated_camera import SimulatedCamera
from tests.camera_fakes import bare_ids_camera, init_configurable_pylon_camera
from tests.test_bring_up_is_a_record import _bring_up


def test_a_pylon_step_not_taken_is_named_and_the_rest_run():
    cam = init_configurable_pylon_camera()
    cam.set_pixel_format = MagicMock(side_effect=CameraWriteFailedError('Mono8 refused'))
    cam.gain = MagicMock(side_effect=CameraWriteFailedError('Gain not writable'))

    cam.init_camera_config()

    assert cam.config_not_applied == ('the Mono8 pixel format', 'gain 0 dB')
    cam.exposure_t.assert_called_once_with(exposure_ms=10)
    cam.set_frame_size.assert_called_once_with(w=1900, h=1900)
    cam._mark_disconnected.assert_not_called()


def test_a_pylon_stream_setting_not_taken_is_named_and_the_rest_run():
    """The buffer cap, the chunk node-map pool and the USB transfer size are
    steps too: a camera that refuses one used to come up with only a WARNING
    in the log, so a USB camera left at its platform's transfer size, which
    is unstable on the Mac, ran with nobody told."""
    from pypylon import genicam

    from tests.pypylon_stub import NodeMap

    cam = init_configurable_pylon_camera()
    refused = genicam.IInteger(genicam.AccessException('Node is not writable'))
    cam.active.GetStreamGrabberNodeMap.return_value = NodeMap({'MaxTransferSize': refused})

    cam.init_camera_config()

    assert cam.config_not_applied == ('the USB transfer size',)
    cam.exposure_t.assert_called_once_with(exposure_ms=10)
    cam.set_frame_size.assert_called_once_with(w=1900, h=1900)


def test_a_pylon_step_that_loses_comms_is_named_and_the_rest_run():
    """One lost exchange is that step's failure, not the camera's removal.

    The camera is marked removed only on a definite signal (the SDK's removal
    callback, DEVICE_NOT_FOUND, the failed-grab cascade); bring-up used to stop
    every later step on this exception and mark the camera removed.
    """
    cam = init_configurable_pylon_camera()
    del cam._mark_disconnected  # the real latch
    cam._device_removed = False
    cam._use_camera_emulation = False  # a real camera runs the auto-gain step
    # The setters raise the SDK's failure as the driver's own (their Raises).
    cam.auto_gain = MagicMock(side_effect=CameraNoAnswerError('comms lost'))
    cam.init_auto_gain_focus = MagicMock(side_effect=CameraNoAnswerError('comms lost'))

    cam.init_camera_config()

    assert cam.config_not_applied == ('auto-gain off', 'the auto-gain and focus defaults')
    cam.exposure_t.assert_called_once_with(exposure_ms=10)
    cam.set_frame_size.assert_called_once_with(w=1900, h=1900)
    assert not cam.is_device_removed()


def test_an_ids_step_not_taken_is_named_and_the_rest_run():
    cam = bare_ids_camera()
    cam.profile = MagicMock(pixel_formats=['Mono8'])
    cam.remote_nodemap.FindNode.return_value.Execute.side_effect = ids_peak.Exception(
        'UserSetLoad busy'
    )
    for name in (
        'set_pixel_format',
        'exposure_t',
        'set_frame_size',
        '_configure_free_run',
        '_log_free_run_state',
    ):
        setattr(cam, name, MagicMock())
    cam.get_supported_pixel_formats = MagicMock(return_value=('Mono8',))

    cam.init_camera_config()

    assert cam.config_not_applied == ('the Default user set',)
    cam.set_pixel_format.assert_called_once()
    cam.set_frame_size.assert_called_once_with(1900, 1900)
    cam._configure_free_run.assert_called_once_with()


def test_a_pylon_step_whose_sdk_lookup_fails_is_named_and_the_rest_run():
    """A step that looks a node up through the SDK directly (``_node``), not
    through the driver's readers and writers, fails in the SDK's own class:
    that is still the camera's failure, so the step is named and the camera
    comes up, never failed whole by an optional step's lookup."""
    from pypylon import genicam

    cam = init_configurable_pylon_camera()
    real_node = cam._node

    def stop_mode_lookup_fails(name, node_map='device'):
        if name == 'BslAcquisitionStopMode':
            raise genicam.RuntimeException('nodemap access failed')
        return real_node(name, node_map)

    # a stand-in by design: a node-map lookup that fails, which the suite's
    # pylon stand-in cannot produce from a node map
    cam._node = stop_mode_lookup_fails

    cam.init_camera_config()

    assert cam.config_not_applied == ('the stop mode',)
    cam.exposure_t.assert_called_once_with(exposure_ms=10)
    cam.set_frame_size.assert_called_once_with(w=1900, h=1900)


def test_a_defect_in_a_step_leaves_as_itself():
    """Only the camera's failure names a step not applied: a defect of ours
    is no camera refusal, and is not told as one."""
    import pytest

    cam = init_configurable_pylon_camera()
    # a stand-in by design: a defect, which no input produces
    cam.gain = MagicMock(side_effect=TypeError('a defect in the gain step'))

    with pytest.raises(TypeError, match='a defect in the gain step'):
        cam.init_camera_config()


@pytest.mark.slow
def test_an_fx2_step_not_taken_is_named_and_the_scope_comes_up(monkeypatch, centre_posts):
    """A start-up gain write the FX2 camera did not take used to raise out of
    connect(), so the LS620 came up with no camera; now the exposure step
    still runs, the gain alone is named, and bring-up tells it once."""
    from _lumascope.drivers.fx2driver import FX2Camera
    from _lumascope.modules.scope_session import ScopeSession
    from tests.settings_fixtures import complete_settings

    # A stand-in by design: the simulated FX2 cannot refuse a register write
    # (a simulator gap), so the first gain write, the start-up step's, fails.
    real_gain = FX2Camera.gain
    refusals = [CameraWriteFailedError('The gain register write failed')]

    def refused_once(self, g):
        if refusals:
            raise refusals.pop()
        return real_gain(self, g)

    monkeypatch.setattr(FX2Camera, 'gain', refused_once)
    settings = complete_settings()
    settings['microscope'] = 'LS620'
    s = ScopeSession.create(settings, simulate=True)
    try:
        cam = s.scope._camera_driver
        assert isinstance(cam, FX2Camera)
        assert s.scope.camera_connected
        assert cam.config_not_applied == ('gain 0 dB',)
        notices = [n for n in centre_posts if n.reason == 'camera_config_not_applied']
        assert len(notices) == 1, centre_posts
        assert 'gain 0 dB' in notices[0].detail
    finally:
        s.shutdown()


def test_bring_up_reports_the_steps_not_taken_once(monkeypatch, tmp_path, centre_posts):
    # A stand-in by design: the simulated camera's connect-time configuration
    # cannot be made to fail (a simulator gap), so its account is set.
    monkeypatch.setattr(SimulatedCamera, 'config_not_applied', ('gain 0 dB',))

    s = _bring_up(monkeypatch, tmp_path, microscope='LS850T')
    try:
        notices = [n for n in centre_posts if n.reason == 'camera_config_not_applied']
        assert len(notices) == 1, centre_posts
        assert notices[0].title == 'Camera Configuration Incomplete'
        assert 'gain 0 dB' in notices[0].detail
    finally:
        s.shutdown()
        s.scope.disconnect()


def test_a_config_guard_that_cannot_read_the_grab_state_runs_no_step_and_raises_the_read():
    """The guard's own grab-state read is no step: it fails the configuration
    whole, before any step runs, and reaches connect()'s handler (Pylon's and
    IDS's report a found camera whose configuration failed) instead of being
    swallowed with every step skipped and nothing named."""
    from _lumascope.drivers.exceptions import CameraReadFailedError

    def unreadable():
        raise CameraReadFailedError('The camera did not answer its grab state: timeout')

    pylon = init_configurable_pylon_camera()
    ids = bare_ids_camera()
    ids.profile = MagicMock(pixel_formats=['Mono8'])
    for name in ('set_pixel_format', 'exposure_t', 'set_frame_size', '_configure_free_run'):
        setattr(ids, name, MagicMock())
    for cam in (pylon, ids):
        cam.is_grabbing = unreadable
        try:
            cam.init_camera_config()
        except CameraReadFailedError:
            pass
        else:
            raise AssertionError(f'{type(cam).__name__}: configured past an unread grab state')
        cam.exposure_t.assert_not_called()
        cam.set_frame_size.assert_not_called()
        assert cam.config_not_applied == ()


def test_an_ids_connect_whose_configuration_cannot_read_the_grab_state_fails_naming_the_read(
    monkeypatch,
):
    """Through ``connect``: the guard's read reaches connect's own handler, a
    camera found whose configuration could not read its grab state, raised
    to the registry as that camera's with the step and the read in its
    words, no step run, and the opened camera released. Pylon's connect reads the grab state raw before
    its configuration and fails there (its own handler); its configuration
    guard is the case above."""
    import pytest
    from ids_peak import ids_peak

    from _lumascope.drivers import idscamera
    from _lumascope.drivers.exceptions import CameraReadFailedError, CameraSetupFailedError

    cam = bare_ids_camera()
    cam.active = None
    opened = MagicMock()
    stream = opened.DataStreams.return_value[0].OpenDataStream.return_value
    stream.IsGrabbing.side_effect = ids_peak.TimeoutException('GC_ERR_TIMEOUT')
    cam._find_device = MagicMock()
    cam._open_device_with_retry = lambda descriptor, refresh: (opened, descriptor)
    # Stand-ins by design: the subject is connect's handler around the
    # configuration; the device, its profile and its handler are not.
    monkeypatch.setattr(idscamera, 'ImageHandler', MagicMock())
    for name in (
        '_register_device_callbacks',
        '_load_profile',
        '_query_dynamic_capabilities',
        '_reapply_frame_callbacks',
        'set_pixel_format',
        'exposure_t',
        'set_frame_size',
        '_configure_free_run',
    ):
        setattr(cam, name, MagicMock())
    cam.profile = MagicMock(pixel_formats=['Mono8'])

    with pytest.raises(CameraSetupFailedError, match='its configuration failed') as raised:
        cam.connect()
    assert isinstance(raised.value.__cause__, CameraReadFailedError)
    assert 'grab state' in str(raised.value)
    cam.set_frame_size.assert_not_called()
    # The camera the connect opened is released before the raise reaches the registry.
    assert cam.active is None
    assert cam.cam_image_handler is None
