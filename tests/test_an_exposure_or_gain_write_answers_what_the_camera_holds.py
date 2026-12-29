# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""A Basler's or IDS's exposure or gain write answers what the camera holds after it.

A camera sets both on steps of its own, so what it holds can differ from what
was asked: a U3-34L asked for 100.3 us holds 104.1. The answer is what the API
holds, what a saved file states, and what a frame's own exposure is matched
against. A value the camera already holds is not written again, and the answer
is still the camera's.
"""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from _lumascope.drivers.exceptions import CameraReadFailedError
from tests.camera_fakes import bare_ids_camera, bare_pylon_camera
from tests.test_ids_driver import _RecordingNode, _RecordingNodemap


class _SteppedNode(_RecordingNode):
    """A node that takes a value onto its own step, as a sensor does.

    A stand-in by design: the simulated camera runs neither SDK driver.
    """

    def __init__(self, value, step, **limits):
        super().__init__(value=value, **limits)
        self._step = step
        self.writes = []
        self.reads_fail_after_a_write = False

    def SetValue(self, v):
        self.writes.append(v)
        self.value = round(v / self._step) * self._step

    def GetValue(self):
        if self.reads_fail_after_a_write and self.writes:
            from _lumascope.drivers.pyloncamera import genicam

            raise genicam.GenericException('no answer', '', 0)
        return self.value

    def Value(self):
        if self.reads_fail_after_a_write and self.writes:
            from ids_peak import ids_peak

            raise ids_peak.Exception('no answer')
        return super().Value()


def _pylon(name, node):
    cam = bare_pylon_camera()
    stand_in = cam.range_nodes[name]
    stand_in.GetValue.side_effect = node.GetValue
    stand_in.SetValue.side_effect = node.SetValue
    return cam


def _ids(name, node):
    cam = bare_ids_camera()
    cam.remote_nodemap = _RecordingNodemap({name: node})
    cam._gain_selector = 'AnalogAll'
    cam.cam_image_handler = None
    return cam


@pytest.mark.parametrize('camera', [_pylon, _ids])
class TestExposure:
    def test_the_answer_is_the_step_the_camera_took(self, camera):
        node = _SteppedNode(5000.0, step=8.0)
        assert camera('ExposureTime', node).exposure_t(0.1003) == 104.0

    def test_a_held_exposure_is_answered_and_not_written_again(self, camera):
        node = _SteppedNode(104.0, step=8.0)
        assert camera('ExposureTime', node).exposure_t(0.1045) == 104.0
        assert node.writes == []

    def test_a_write_the_camera_took_and_did_not_read_back_answers_none(self, camera):
        node = _SteppedNode(5000.0, step=8.0)
        node.reads_fail_after_a_write = True
        assert camera('ExposureTime', node).exposure_t(0.1003) is None
        assert len(node.writes) == 1


class TestIdsGain:
    """The IDS node holds a factor; the answer is in dB. Basler's gain is
    ``test_camera_gain_reports_the_applied_db.py``'s."""

    def _node(self, factor):
        return _SteppedNode(factor, step=0.5, minimum=1.0, maximum=32.0)

    def test_the_answer_is_the_step_the_camera_took_in_db(self):
        # 6.5 dB is a factor of 2.113, which the node takes as 2.0.
        assert _ids('Gain', self._node(1.0)).gain(6.5) == pytest.approx(6.0206, abs=1e-4)

    def test_a_held_gain_is_answered_and_not_written_again(self):
        node = self._node(2.0)
        assert _ids('Gain', node).gain(6.0205) == pytest.approx(6.0206, abs=1e-5)
        assert node.writes == []

    def test_the_gain_held_is_read_under_the_analog_amplifier(self):
        """Gain's value is the selected amplifier's: another's holding the
        value asked for must not skip the write."""
        node = self._node(1.0)
        cam = _ids('Gain', node)
        selector = cam.remote_nodemap.FindNode('GainSelector')
        analog = node.Value
        node.Value = lambda: analog() if selector.entry == 'AnalogAll' else 2.0
        cam.gain(6.0206)
        assert node.value == 2.0

    def test_a_factor_with_no_gain_in_db_after_the_write_answers_none(self):
        """The write was taken, so an answer that cannot be converted is an
        unconfirmed value, never a failed read that says nothing was sent."""
        node = self._node(1.0)
        node.SetValue = lambda v: setattr(node, 'value', 0.0)
        try:
            answered = _ids('Gain', node).gain(6.0)
        except CameraReadFailedError as e:
            pytest.fail(f'a write the camera took was raised as a failed read: {e}')
        assert answered is None


def test_a_held_ids_exposure_still_sets_the_wait_and_the_frame_rate():
    """Both follow the exposure and are first set by its write, so a camera
    that comes up already at the exposure asked for needs them all the same."""
    cam = _ids('ExposureTime', _SteppedNode(3_000_000.0, step=8.0))
    cam.remote_nodemap.nodes['AcquisitionFrameRate'] = _RecordingNode(maximum=0.3)
    for axis in ('BinningVertical', 'BinningHorizontal'):
        cam.remote_nodemap.nodes[axis] = _RecordingNode(value=1)

    cam.cam_image_handler = MagicMock(timeout_ms=2000)
    assert cam.exposure_t(3000.0) == 3_000_000.0
    assert cam.remote_nodemap.nodes['ExposureTime'].writes == []
    assert cam.cam_image_handler.timeout_ms == 6500
    assert cam.remote_nodemap.nodes['AcquisitionFrameRate'].value == 0.3
