"""A camera's black level is read, set where the camera offers it, and recorded.

The black level is the camera's own offset parameter, in the camera's own
units. A setter makes it a capture variable, so every frame's record states
it beside the gain. A camera that does not offer it refuses before anything
reaches the camera; a value outside the camera's live range is refused the
same way; a camera holding its black level automatically refuses a manual
one.
"""

from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from pypylon import genicam

from ids_peak import ids_peak

from _lumascope.drivers.exceptions import (
    CameraReadFailedError,
    CameraWriteFailedError,
    HardwareError,
)
from _lumascope.modules.exceptions import (
    ArgumentRefusedError,
    CameraSettingFailedError,
    CameraSettingUnsupportedError,
    HardwareCommandRefusedError,
    MissingPart,
)
from _lumascope.modules.scope_parts import Part
from _lumascope.modules.scope_session import ScopeSession
from tests.camera_fakes import bare_ids_camera, bare_pylon_camera, grab_a_frame_made_after_now
from tests.pypylon_stub import PlaceholderParameter
from tests.settings_fixtures import complete_settings


def test_the_simulated_camera_offers_it_and_offsets_its_frames(sim_scope):
    imaging = sim_scope.imaging
    assert sim_scope.capabilities.camera_supports_black_level is True
    assert sim_scope.camera.read_black_level() == 0.0
    sim_scope._camera_driver.set_test_pattern(enabled=True, pattern='Black')

    assert sim_scope.camera.set_black_level(4.0) == 4.0
    assert sim_scope.camera.read_black_level() == 4.0
    still = imaging.capture_still(force_to_8bit=False, accept_dark=True, timeout_s=2.0)

    assert np.all(still.image == 4)
    assert still.record.black_level == 4.0


def test_a_full_scale_pixel_saturates_under_the_offset_and_does_not_wrap(sim_scope):
    imaging = sim_scope.imaging
    sim_scope._camera_driver.set_test_pattern(enabled=True, pattern='White')
    # The pattern is a simulator poke, which frame validity never hears of:
    # wait out the frame being made when it changed, so the capture's frame
    # is a white one.
    grab_a_frame_made_after_now(sim_scope._camera_driver)
    full_scale = imaging.capture_still(force_to_8bit=False, timeout_s=2.0).image

    sim_scope.camera.set_black_level(4.0)
    image = imaging.capture_still(force_to_8bit=False, timeout_s=2.0).image

    assert full_scale is not None and image is not None
    assert np.array_equal(image, full_scale)


def test_a_camera_refusal_is_a_rejection_in_the_black_levels_words(sim_scope):
    with (
        patch.object(
            sim_scope._camera_driver,
            'set_black_level',
            side_effect=CameraWriteFailedError('the camera refused BlackLevel'),
        ),
        pytest.raises(CameraSettingFailedError) as rejected,
    ):
        sim_scope.camera.set_black_level(4.0)
    assert str(rejected.value).startswith('The camera did not accept the black level 4.')


def test_the_simulator_reloads_its_default_black_level_at_connect(sim_scope):
    driver = sim_scope._camera_driver
    sim_scope.camera.set_black_level(4.0)
    driver.init_camera_config()
    assert driver.get_black_level() == 0.0


def test_a_negative_value_is_refused_and_nothing_moves(sim_scope):
    camera = sim_scope.camera
    with pytest.raises(ArgumentRefusedError) as refused:
        camera.set_black_level(-1.0)
    assert refused.value.reason == 'out_of_range'
    assert camera.read_black_level() == 0.0


def test_the_range_is_the_one_the_setter_holds_a_value_to(sim_scope):
    camera = sim_scope.camera
    limits = camera.read_black_level_range()
    assert (limits.min, limits.max) == sim_scope._camera_driver.read_black_level_range()
    assert camera.set_black_level(limits.max) == limits.max
    assert camera.set_black_level(limits.max + 1.0) == limits.max


def test_a_failed_range_read_raises(sim_scope):
    with (
        patch.object(
            sim_scope._camera_driver,
            'read_black_level_range',
            side_effect=CameraReadFailedError('BlackLevel range read failed'),
        ),
        pytest.raises(HardwareError, match='BlackLevel range read failed'),
    ):
        sim_scope.camera.read_black_level_range()


def test_with_no_active_camera_the_range_read_is_refused_naming_it(sim_scope):
    with (
        patch.object(sim_scope._camera_driver, '_active', None),
        pytest.raises(HardwareCommandRefusedError) as exc,
    ):
        sim_scope.camera.read_black_level_range()
    assert (exc.value.reason, exc.value.missing) == ('not_connected', MissingPart(Part.CAMERA))


@pytest.fixture(scope='module')
def fx2_session():
    session = ScopeSession.create(
        complete_settings(microscope='LS620'), simulate=True, warn_pre_release=False
    )
    yield session
    session.shutdown()


def test_the_fx2_reports_its_row_black_target_and_offers_no_setting(fx2_session):
    scope = fx2_session.scope
    assert scope.capabilities.camera_supports_black_level is False
    assert scope.camera.read_black_level() == 0.0
    assert scope.camera.read_black_level_range() is None
    with pytest.raises(CameraSettingUnsupportedError) as caught:
        scope.camera.set_black_level(4.0)
    assert caught.value.reason == 'black_level_unsupported'
    assert caught.value.offered == ()
    assert caught.value.title == 'Not Available on This Camera'
    assert str(caught.value) == (
        'This camera has no black level setting. The black level stays as it is.'
    )
    assert scope.imaging.capture_still(accept_dark=True, timeout_s=2.0).record.black_level == 0.0


# --- Pylon --------------------------------------------------------------------


def _pylon(nodes=('BlackLevel', 'BlackLevelSelector')):
    cam = bare_pylon_camera()

    def get_node(name):
        if name not in nodes:
            return PlaceholderParameter(name)
        return getattr(cam.active, name)

    cam.active.GetNodeMap.return_value.GetNode.side_effect = get_node
    return cam


def test_pylon_sets_the_selector_then_the_value_and_reads_it_back():
    cam = _pylon()
    cam.active.BlackLevel.GetValue.return_value = 4.0625
    assert cam.set_black_level(4.07) == 4.0625
    cam.active.BlackLevelSelector.SetValue.assert_called_once_with('All')
    cam.active.BlackLevel.SetValue.assert_called_once_with(4.07)


def test_pylon_without_the_selector_writes_the_value_alone():
    cam = _pylon(nodes=('BlackLevel',))
    cam.active.BlackLevel.GetValue.return_value = 2.0
    assert cam.set_black_level(2.0) == 2.0
    cam.active.BlackLevelSelector.SetValue.assert_not_called()


def test_pylon_failed_write_raises_and_keeps_the_camera():
    cam = _pylon()
    cam.active.BlackLevel.SetValue.side_effect = genicam.OutOfRangeException('refused')
    with pytest.raises(HardwareError, match=r'BlackLevel = 2\.0'):
        cam.set_black_level(2.0)
    cam._mark_disconnected.assert_not_called()


def test_pylon_failed_read_back_answers_nothing():
    """The write took; only the level in effect is unknown, so nothing is
    answered and nothing is raised."""
    cam = _pylon()
    cam.active.BlackLevel.GetValue.side_effect = genicam.OutOfRangeException('refused')
    assert cam.set_black_level(2.0) is None
    cam.active.BlackLevel.SetValue.assert_called_once_with(2.0)


def test_pylon_failed_probe_raises():
    cam = bare_pylon_camera()
    cam.active.GetNodeMap.side_effect = genicam.RuntimeException('transient')
    with pytest.raises(HardwareError, match='BlackLevel probe failed'):
        cam.supports_black_level()
    cam._mark_disconnected.assert_not_called()


def test_pylon_failed_read_raises_and_keeps_the_camera():
    cam = _pylon()
    cam.active.BlackLevel.GetValue.side_effect = genicam.RuntimeException('transient')
    with pytest.raises(HardwareError, match='BlackLevel read failed'):
        cam.get_black_level()
    cam._mark_disconnected.assert_not_called()


def test_pylon_without_the_node_reports_none_and_offers_nothing():
    cam = _pylon(nodes=())
    assert cam.get_black_level() is None
    assert cam.read_black_level_range() is None
    assert cam.supports_black_level() is False


# --- IDS ----------------------------------------------------------------------


def _ids(auto):
    cam = bare_ids_camera()
    nodes = {'BlackLevel': MagicMock(), 'BlackLevelAuto': ids_peak.EnumerationNode(auto)}
    nodes['BlackLevel'].Value.return_value = 3.0
    cam.remote_nodemap.HasNode.side_effect = lambda name: name in nodes
    cam.remote_nodemap.FindNode.side_effect = nodes.__getitem__
    return cam, nodes['BlackLevel']


def test_ids_with_auto_black_level_on_refuses_and_writes_nothing():
    cam, node = _ids(auto='Continuous')
    with pytest.raises(CameraWriteFailedError, match='BlackLevelAuto is Continuous'):
        cam.set_black_level(3.0)
    node.SetValue.assert_not_called()


def test_ids_with_auto_black_level_off_writes_and_reads_back():
    cam, node = _ids(auto='Off')
    assert cam.set_black_level(3.0) == 3.0
    node.SetValue.assert_called_once_with(3.0)


def test_ids_with_auto_black_level_holding_an_offset_writes_the_offset():
    """Under ContinuousWithOffset the camera holds the true black and BlackLevel
    is the offset above it, so the write lands: the U3-34L on 3.95 reads this
    mode, and refusing it left no black level settable on the camera."""
    cam, node = _ids(auto='ContinuousWithOffset')
    assert cam.set_black_level(3.0) == 3.0
    node.SetValue.assert_called_once_with(3.0)


def test_ids_failed_write_raises():
    cam, node = _ids(auto='Off')
    node.SetValue.side_effect = ids_peak.Exception('peak: write failed')
    with pytest.raises(HardwareError, match=r'BlackLevel = 3\.0'):
        cam.set_black_level(3.0)


def test_ids_failed_probe_raises():
    cam, _node = _ids(auto='Off')
    cam.remote_nodemap.HasNode.side_effect = RuntimeError('peak: probe failed')
    with pytest.raises(HardwareError, match='BlackLevel probe failed'):
        cam.supports_black_level()
