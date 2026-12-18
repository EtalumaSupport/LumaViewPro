# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""A Pylon gain write the camera refused is reported as refused, not as applied.

``pyloncamera.gain`` caught every exception its SDK write could raise and
returned ``None`` on the way out. ``_camera_write`` treats a return as applied
-- a ``None`` means "this driver cannot confirm", which is believed -- so a
REFUSED write stamped the requested value into the camera cache and into the
``'gain'`` frame-validity chunk target. On a chunk-capable camera
the poisoned target then mismatches every frame the camera can produce and
captures are refused until the next applied gain write; on a camera without
chunk data the frames pass unverified at a gain nobody achieved.

The trigger is not the disconnect path. ``gain`` has no range reconciliation,
and the GenICam rejection classes are SIBLINGS of
``RuntimeException``, not subclasses -- checked against the installed pypylon,
and mirrored by ``tests/pypylon_stub.py``. So an out-of-range gain on a LIVE,
streaming camera arrived as one of them, which a handler of RuntimeException
alone does not see. The
engineering plugin records this from the field: a requested 29.99999986 dB
normalised to 30.0, "which the SDK rejects".

Driver-level tests assert the return contract on each path; the end-to-end test
drives the real ``CameraAPI`` over the real driver and asserts the consequence
the contract exists for -- that the refusal is raised to an L2 caller and that
neither the cache nor the chunk target moved.

A write the camera did not answer is not a refusal. A ``TimeoutException`` on
the access that decides whether a setting write happened leaves every setting
writer the API reaches as ``CameraNoAnswerError``: the camera is still on the
bus, so removal is not latched, and the API may send the write again. A timeout
on a read the setter only uses to skip a redundant write is tolerated, and one
on the read-back after the write took is the write applied, its value unknown.
"""

from unittest.mock import PropertyMock

import pytest
from pypylon import genicam

from _lumascope.drivers.exceptions import (
    CameraNoAnswerError,
    CameraReadFailedError,
    CameraWriteFailedError,
)
from _lumascope.modules.exceptions import CameraSettingFailedError
from _lumascope.modules.lumascope_api import Lumascope
from _lumascope.modules.notification_center import Severity
from tests.camera_fakes import bare_pylon_camera
from tests.pypylon_stub import PlaceholderParameter
from tests.scope_fakes import give_camera_and_imaging, give_camera_capabilities, give_stub_lanes

# Every GenICam class a refused SetValue can arrive as that is NOT a
# RuntimeException subclass, with the camera still live. Each must be raised
# as a refusal rather than swallowed.
# TimeoutException is a sibling too, but it is the camera not answering, not a
# refusal: TestAWriteTheCameraDidNotAnswer owns it.
SIBLING_REJECTIONS = [
    'OutOfRangeException',
    'AccessException',
    'LogicalErrorException',
]


@pytest.fixture
def pylon_cam():
    """A real PylonCamera over a fake SDK handle, at a known gain.

    ``Gain.GetValue`` answers 0.0 so a request for any other value takes the
    write path rather than the short-circuit. A completed ``SetValue`` moves
    what ``GetValue`` answers, as the node does, because the driver reads the
    gain back after writing it.
    """
    cam = bare_pylon_camera()
    gain = cam.active.Gain
    gain.GetValue.return_value = 0.0
    gain.SetValue.side_effect = lambda v: setattr(gain.GetValue, 'return_value', v)
    # frame_validity reads frames_delivered on every invalidate, which reads
    # cam_image_handler. None is the documented never-streamed state and
    # answers 0 -- seeded here rather than in the shared bare_pylon_camera so
    # the other users of that harness keep the shape they were written against.
    cam.cam_image_handler = None
    # The API asks is_device_removed() when a write reports refused, to tell a
    # refusal apart from a camera that vanished mid-write. __new__ skips the
    # Camera.__init__ that seeds it.
    cam._device_removed = False
    return cam


@pytest.fixture
def pylon_camera(pylon_cam):
    """The real CameraAPI over that driver."""
    scope = Lumascope.__new__(Lumascope)
    scope._camera_driver = pylon_cam
    give_stub_lanes(scope)
    give_camera_capabilities(scope, pylon_cam)
    camera = give_camera_and_imaging(scope)
    return camera, pylon_cam


class TestEverySwallowedRejectionIsReported:
    @pytest.mark.parametrize('exc_name', SIBLING_REJECTIONS)
    def test_a_sibling_rejection_raises_refused(self, pylon_cam, exc_name):
        """Not RuntimeException -- and the camera is still live, so the
        caller's next capture is real."""
        exc_cls = getattr(genicam, exc_name)
        pylon_cam.active.Gain.SetValue.side_effect = exc_cls('refused by the SDK')

        with pytest.raises(CameraWriteFailedError, match='Gain'):
            pylon_cam.gain(30.0)

    @pytest.mark.parametrize('exc_name', SIBLING_REJECTIONS)
    def test_a_sibling_rejection_does_not_mark_the_camera_gone(self, pylon_cam, exc_name):
        """A refused value is not a disconnect; only the comms path is."""
        exc_cls = getattr(genicam, exc_name)
        pylon_cam.active.Gain.SetValue.side_effect = exc_cls('refused by the SDK')

        with pytest.raises(CameraWriteFailedError):
            pylon_cam.gain(30.0)

        pylon_cam._mark_disconnected.assert_not_called()


class TestACommunicationFailureIsTheWritesFailure:
    """One RuntimeException on the write is that write's failure, not a removal.

    The camera is marked removed only on a definite signal (the SDK's removal
    callback, DEVICE_NOT_FOUND, the failed-grab cascade), and a removal refuses
    every later command; the driver-level answer for every writer is
    ``test_pylon_setter_transient_writes``.
    """

    def test_the_write_is_rejected_and_the_next_one_is_sent(self, pylon_camera):
        camera, cam = pylon_camera
        # The real latch: the fixture's MagicMock would let a removal pass unseen.
        del cam._mark_disconnected
        takes_the_write = cam.active.Gain.SetValue.side_effect
        cam.active.Gain.SetValue.side_effect = genicam.RuntimeException('comms lost')

        with pytest.raises(CameraSettingFailedError) as excinfo:
            camera.set_gain_db(30.0)

        assert excinfo.value.reason == 'camera_rejected'
        assert not camera.camera_removed
        cam.active.Gain.SetValue.side_effect = takes_the_write
        assert camera.set_gain_db(12.0) == pytest.approx(12.0)
        cam.active.Gain.SetValue.assert_called_with(12.0)


class TestTheAppliedPathsSayApplied:
    def test_a_completed_write_answers_applied(self, pylon_cam):
        assert pylon_cam.gain(30.0) == pytest.approx(30.0)

    def test_a_short_circuited_write_answers_applied(self, pylon_cam):
        """The value IS in effect, so it is applied -- the SDK write is just
        skipped. Reporting "cannot confirm" here would be a lie in the other
        direction."""
        pylon_cam.active.Gain.GetValue.return_value = 30.0

        assert pylon_cam.gain(30.0) == pytest.approx(30.0)
        pylon_cam.active.Gain.SetValue.assert_not_called()

    def test_an_inactive_camera_raises_and_sends_nothing(self, pylon_cam):
        """No camera open (a teardown racing the write) raises, as every
        write_node does; the API answers it as not connected."""
        pylon_cam.active = None

        with pytest.raises(CameraWriteFailedError, match='no camera is open'):
            pylon_cam.gain(30.0)


class TestARefusalIsNotRecordedAsTruth:
    """The end-to-end consequence, through the real API over the real driver."""

    def test_the_refusal_reaches_an_l2_caller(self, pylon_camera):
        camera, cam = pylon_camera
        cam.active.Gain.SetValue.side_effect = genicam.OutOfRangeException('out of range')

        with pytest.raises(CameraSettingFailedError) as excinfo:
            camera.set_gain_db(30.0)

        assert excinfo.value.setting == 'gain_db'
        assert excinfo.value.requested == 30.0

    def test_the_cache_stays_where_the_camera_is_and_the_chunk_target_clears(self, pylon_camera):
        camera, cam = pylon_camera
        camera.set_gain_db(3.0)
        assert camera.gain_db == 3.0, 'precondition: the applied write was recorded'
        assert camera._frame_validity.target('gain') == 3.0

        cam.active.Gain.SetValue.side_effect = genicam.OutOfRangeException('out of range')
        with pytest.raises(CameraSettingFailedError):
            camera.set_gain_db(30.0)

        assert camera.gain_db == 3.0, 'a refused gain must not be cached as truth'
        assert camera._frame_validity.target('gain') is None, (
            'a refused write may have landed part of itself: the next capture '
            'settles by frame count, never on a target no frame may carry'
        )

    def test_the_api_shows_nothing_itself(self, pylon_camera, centre_posts):
        camera, cam = pylon_camera
        cam.active.Gain.SetValue.side_effect = genicam.OutOfRangeException('out of range')

        with pytest.raises(CameraSettingFailedError) as excinfo:
            camera.set_gain_db(30.0)

        assert not [n for n in centre_posts if n.severity == Severity.ERROR], (
            'the refusal is shown by its reporter, not by the API'
        )
        assert excinfo.value.title, 'and it carries the words the reporter shows'


def _timeout(what):
    return genicam.TimeoutException(f'{what} timed out')


def _no_answer_on_write(cam, node):
    """The camera does not answer the write of ``node``; its reads answer
    a value no request matches, so no setter short-circuits past the write."""
    getattr(cam.active, node).GetValue.return_value = -1.0
    getattr(cam.active, node).SetValue.side_effect = _timeout(f'{node}.SetValue')


def _gain(cam):
    _no_answer_on_write(cam, 'Gain')
    return cam.gain(30.0)


def _exposure_t(cam):
    _no_answer_on_write(cam, 'ExposureTime')
    return cam.exposure_t(10.0)


def _auto_gain(cam):
    cam.active.GainAuto.SetValue.side_effect = _timeout('GainAuto.SetValue')
    return cam.auto_gain(state=False)


def _auto_exposure_t(cam):
    cam.active.ExposureAuto.SetValue.side_effect = _timeout('ExposureAuto.SetValue')
    return cam.auto_exposure_t(True)


def _set_frame_size(cam):
    for node in (cam.active.Width, cam.active.Height):
        node.GetInc.return_value = 4
        node.GetMax.return_value = 2048
        node.GetMin.return_value = 16
        node.GetValue.return_value = 2048
    cam.active.Width.SetValue.side_effect = _timeout('Width.SetValue')
    return cam.set_frame_size(1000, 1000)


def _set_binning_size(cam):
    cam.active.BinningVertical.SetValue.side_effect = _timeout('BinningVertical.SetValue')
    return cam.set_binning_size(2)


def _set_pixel_format(cam):
    cam.active.PixelFormat.GetSymbolics.return_value = ('Mono8', 'Mono12')
    cam.active.PixelFormat.GetValue.return_value = 'Mono8'
    cam.active.PixelFormat.SetValue.side_effect = _timeout('PixelFormat.SetValue')
    return cam.set_pixel_format('Mono12')


def _set_conversion_gain_mode(cam):
    cam.active.BslConversionGainMode.SetValue.side_effect = _timeout(
        'BslConversionGainMode.SetValue'
    )
    return cam.set_conversion_gain_mode('High')


def _set_line_noise_reduction(cam):
    cam.active.BslLineNoiseReductionEnable.SetValue.side_effect = _timeout(
        'BslLineNoiseReductionEnable.SetValue'
    )
    return cam.set_line_noise_reduction(True)


def _set_black_level(cam):
    _no_answer_on_write(cam, 'BlackLevel')
    return cam.set_black_level(5.0)


def _update_auto_gain_target_brightness(cam):
    _no_answer_on_write(cam, 'AutoTargetBrightness')
    return cam.update_auto_gain_target_brightness(0.5)


def _auto_gain_once(cam):
    cam.active.GainAuto.SetValue.side_effect = _timeout('GainAuto.SetValue')
    return cam.auto_gain_once(state=False)


# The twelve setting writers CameraAPI._camera_write reaches, each driven to
# the write that decides whether the setting was sent.
SETTING_WRITERS = {
    'gain': _gain,
    'exposure_t': _exposure_t,
    'auto_gain': _auto_gain,
    'auto_exposure_t': _auto_exposure_t,
    'set_frame_size': _set_frame_size,
    'set_binning_size': _set_binning_size,
    'set_pixel_format': _set_pixel_format,
    'set_conversion_gain_mode': _set_conversion_gain_mode,
    'set_line_noise_reduction': _set_line_noise_reduction,
    'set_black_level': _set_black_level,
    'update_auto_gain_target_brightness': _update_auto_gain_target_brightness,
    'auto_gain_once': _auto_gain_once,
}


def _outcome(cam, drive):
    """What the writer did, in words a failure message can name."""
    try:
        result = drive(cam)
    except CameraNoAnswerError as e:
        outcome = f'raised CameraNoAnswerError (reason {e.reason!r})'
        if e.reason != 'camera_no_answer':
            return outcome
        if cam._mark_disconnected.called:
            return outcome + ' and marked the camera removed'
        return None
    except Exception as e:
        return f'raised {type(e).__name__}: {e}'
    return f'returned {result!r}'


class TestAWriteTheCameraDidNotAnswer:
    def test_every_setting_writer_raises_no_answer_and_keeps_the_camera(self):
        offenders = {}
        for name, drive in SETTING_WRITERS.items():
            cam = bare_pylon_camera()
            cam._device_removed = False
            outcome = _outcome(cam, drive)
            if outcome is not None:
                offenders[name] = outcome

        assert not offenders, (
            'a timeout on the write that decides the setting must raise '
            'CameraNoAnswerError and leave the camera attached: '
            + '; '.join(f'{name} {outcome}' for name, outcome in offenders.items())
        )

    def test_the_words_name_the_setting_and_carry_the_sdks_text(self, pylon_cam):
        pylon_cam.active.Gain.SetValue.side_effect = genicam.TimeoutException('USB stalled')

        with pytest.raises(CameraNoAnswerError) as excinfo:
            pylon_cam.gain(30.0)

        assert 'Gain = 30.0' in str(excinfo.value)
        assert 'USB stalled' in str(excinfo.value)

    def test_a_timed_out_short_circuit_read_falls_through_to_the_write(self, pylon_cam):
        """The read only skips a redundant write; not knowing the value means
        the write is sent, and the write's own answer decides."""
        pylon_cam.active.Gain.GetValue.side_effect = [_timeout('Gain.GetValue'), 30.0]
        pylon_cam.active.Gain.SetValue.side_effect = None

        assert pylon_cam.gain(30.0) == pytest.approx(30.0)
        pylon_cam.active.Gain.SetValue.assert_called_once_with(30.0)

    def test_a_timed_out_read_back_is_the_write_applied(self, pylon_cam):
        """The node took the write; only its confirmation went unanswered, so
        the value in effect is unknown and nothing is answered."""
        pylon_cam.active.Gain.GetValue.side_effect = [0.0, _timeout('Gain.GetValue')]
        pylon_cam.active.Gain.SetValue.side_effect = None

        assert pylon_cam.gain(30.0) is None
        pylon_cam.active.Gain.SetValue.assert_called_once_with(30.0)
        pylon_cam._mark_disconnected.assert_not_called()

    def test_a_timed_out_black_level_read_back_is_the_write_applied(self, pylon_cam):
        pylon_cam.active.BlackLevel.GetValue.side_effect = _timeout('BlackLevel.GetValue')

        assert pylon_cam.set_black_level(5.0) is None
        pylon_cam.active.BlackLevel.SetValue.assert_called_once_with(5.0)
        pylon_cam._mark_disconnected.assert_not_called()

    def test_an_auto_function_write_unanswered_inside_auto_gain_is_auto_gains_no_answer(
        self, pylon_cam
    ):
        _no_answer_on_write(pylon_cam, 'AutoTargetBrightness')

        with pytest.raises(CameraNoAnswerError):
            pylon_cam.auto_gain(state=True)
        pylon_cam.active.GainAuto.SetValue.assert_not_called()
        pylon_cam._mark_disconnected.assert_not_called()


def _refused(node):
    return genicam.OutOfRangeException(f'{node}.SetValue refused')


# An arm's nested write the camera refused: the node, and the arm's own call.
ARM_NESTED_WRITES = {
    'the target': 'AutoTargetBrightness',
    'the lower gain limit': 'AutoGainLowerLimit',
    'the upper gain limit': 'AutoGainUpperLimit',
    'the lower exposure bound': 'AutoExposureTimeLowerLimit',
    'the upper exposure bound': 'AutoExposureTimeUpperLimit',
}
ARMS = {
    'auto_gain': lambda cam: cam.auto_gain(state=True, min_gain_db=1.0, max_gain_db=20.0),
    'auto_gain_once': lambda cam: cam.auto_gain_once(state=True, min_gain_db=1.0, max_gain_db=20.0),
}


class TestAnArmWhoseTargetOrLimitsWereNotTakenIsRefused:
    """An auto-gain arm is its target and its limits: one the camera refused
    leaves an arm it would not have chosen, so the arm raises the refusal and
    the mode is never set (Eric 2026-10-16: a failed limit write refuses the arm,
    so a step using auto-gain is not captured)."""

    def test_each_refused_nested_write_refuses_the_arm_before_its_mode(self):
        offenders = []
        for arm, call in ARMS.items():
            for what, node in ARM_NESTED_WRITES.items():
                cam = bare_pylon_camera()
                _no_answer_on_write(cam, node)
                getattr(cam.active, node).SetValue.side_effect = _refused(node)
                try:
                    result = call(cam)
                except CameraWriteFailedError as e:
                    if node not in str(e):
                        offenders.append(f'{arm} with {what} refused named another: {e}')
                else:
                    offenders.append(f'{arm} with {what} refused returned {result!r}')
                if cam.active.GainAuto.SetValue.called:
                    offenders.append(f'{arm} with {what} refused set the mode')
        assert offenders == []

    def test_an_unanswered_limit_write_is_the_arms_no_answer(self):
        offenders = []
        for arm, call in ARMS.items():
            for what, node in ARM_NESTED_WRITES.items():
                cam = bare_pylon_camera()
                _no_answer_on_write(cam, node)
                outcome = _outcome(cam, call)
                if outcome is not None:
                    offenders.append(f'{arm} with {what} unanswered {outcome}')
        assert offenders == []

    def test_a_sensor_without_exposure_bounds_still_arms(self):
        cam = bare_pylon_camera()
        nodemap = cam.active.GetNodeMap.return_value
        offered = nodemap.GetNode.side_effect
        nodemap.GetNode.side_effect = lambda name: (
            PlaceholderParameter(name) if name.startswith('AutoExposureTime') else offered(name)
        )

        cam.auto_gain(state=True)
        cam.active.AutoExposureTimeUpperLimit.SetValue.assert_not_called()
        cam.active.GainAuto.SetValue.assert_called_with('Continuous')


def _frame_grid_unread(cam):
    cam.active.Width.GetInc.side_effect = _timeout('Width.GetInc')
    return cam.set_frame_size(1000, 1000)


def _conversion_gain_probe_unread(cam):
    cam.active.GetNodeMap.return_value.GetNode.side_effect = _timeout('GetNode')
    return cam.set_conversion_gain_mode('High')


def _line_noise_probe_unread(cam):
    cam.active.GetNodeMap.return_value.GetNode.side_effect = _timeout('GetNode')
    return cam.set_line_noise_reduction(True)


def _black_level_probe_unread(cam):
    cam.active.GetNodeMap.return_value.GetNode.side_effect = _timeout('GetNode')
    return cam.set_black_level(5.0)


def _gain_limits_range_unread(cam):
    """The auto-gain limits' range, read for a bound left to the camera's own end."""
    type(cam.active.AutoGainLowerLimit).Min = PropertyMock(
        side_effect=_timeout('AutoGainLowerLimit.Min')
    )
    return cam.update_auto_gain_min_max(None, 12.0)


def _pixel_formats_unread(cam):
    cam.active.PixelFormat.GetSymbolics.side_effect = _timeout('PixelFormat.GetSymbolics')
    return cam.set_pixel_format('Mono8')


# Reads a setter must make before it can send its write at all: the lookup of
# the node written, or the entries it is chosen from. Part of the write, so
# unanswered they are its no-answer; each names the node that was not sent.
READS_BEFORE_THE_WRITE = {
    'set_conversion_gain_mode (the node lookup)': (
        _conversion_gain_probe_unread,
        'BslConversionGainMode',
    ),
    'set_line_noise_reduction (the node lookup)': (
        _line_noise_probe_unread,
        'BslLineNoiseReductionEnable',
    ),
    'set_black_level (the selector lookup)': (_black_level_probe_unread, 'BlackLevel'),
    'set_pixel_format (the supported formats)': (_pixel_formats_unread, 'PixelFormat'),
    "update_auto_gain_min_max (the limits' range)": (
        _gain_limits_range_unread,
        'AutoGainLowerLimit',
    ),
}

# The getters a setter reads first, the value computed from them: unanswered,
# each raises its own read failure, and nothing is sent.
GETTERS_BEFORE_THE_WRITE = {
    'set_frame_size (the Width/Height grid)': (_frame_grid_unread, 'SetValue'),
}


class TestAReadTheWriteNeedsWasNotAnswered:
    def test_the_setter_raises_no_answer_and_writes_nothing(self):
        """A read the write cannot be made without is part of the write: the
        camera did not answer the setter, which may be sent again. The node
        is never written."""
        offenders = {}
        for name, (drive, node) in READS_BEFORE_THE_WRITE.items():
            cam = bare_pylon_camera()
            cam._device_removed = False
            outcome = _outcome(cam, drive)
            if outcome is not None:
                offenders[name] = outcome
            elif getattr(cam.active, node).SetValue.called:
                offenders[name] = f'wrote {node}'

        assert not offenders, '; '.join(f'{n} {o}' for n, o in offenders.items())

    def test_a_getter_the_write_reads_first_raises_its_read_and_nothing_is_sent(self):
        """A getter the write is computed from raises ``CameraReadFailedError``
        with the SDK's words, a timeout included: the API refuses that as a
        write not sent, never sends it again. Nothing is written and the
        camera is kept."""
        offenders = {}
        for name, (drive, write) in GETTERS_BEFORE_THE_WRITE.items():
            cam = bare_pylon_camera()
            cam._device_removed = False
            try:
                result = drive(cam)
            except CameraReadFailedError as e:
                if 'timed out' not in str(e):
                    offenders[name] = f"dropped the SDK's words: {e}"
            except Exception as e:
                offenders[name] = f'raised {type(e).__name__}: {e}'
            else:
                offenders[name] = f'returned {result!r}'
            for node in ('Width', 'Height', 'PixelFormat'):
                if getattr(getattr(cam.active, node), write).called:
                    offenders[name] = f'wrote {node}'
            if cam._mark_disconnected.called:
                offenders[name] = 'marked the camera removed'
        assert not offenders, '; '.join(f'{n} {o}' for n, o in offenders.items())
