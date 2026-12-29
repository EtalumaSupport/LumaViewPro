# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""A camera whose sensor averages a binned block delivers the block's sum.

An IDS U3-34L averages the four pixels of a 2x2 and refuses to sum them, so
its 2x2 was no brighter than its 1x1, where a Basler's is four times as
bright. The driver multiplies the average back by the pixels it was taken
over: in the 12-bit modes every value is kept, 14 bits deep and white at 12;
in the 8-bit mode the sum clips at 255, as a summing camera's does.
"""

from types import SimpleNamespace
from unittest.mock import DEFAULT, MagicMock

import numpy as np
import pytest
from ids_peak import ids_peak

from _lumascope.drivers import idscamera
from _lumascope.drivers.exceptions import CameraStreamStartFailedError
from _lumascope.modules.image_mode import ImageMode
from tests.camera_fakes import bare_ids_camera
from tests.scope_fakes import bind_settings_like_a_session, build_scope

# --- the IDS driver -----------------------------------------------------------
# Stand-ins by design: the simulated scope does not run the IDS driver, so the
# SDK's nodes and images stand for the camera.


def _started(*, vertical, horizontal):
    """A bare IDS camera whose stream was started, each axis a (factor, mode);
    a mode of ``'absent'`` is a node the body lacks, an exception one that fails its read."""
    cam = bare_ids_camera()
    cam.is_grabbing = MagicMock(return_value=False)
    cam._configure_free_run = MagicMock()
    cam.cam_image_handler = MagicMock()
    cam.data_stream.NumBuffersAnnouncedMinRequired.return_value = 1
    cam.data_stream.AnnouncedBuffers.return_value = []
    nodes, absent = {}, set()
    for axis, (factor, mode) in {'Vertical': vertical, 'Horizontal': horizontal}.items():
        nodes[f'Binning{axis}'] = MagicMock()
        nodes[f'Binning{axis}'].Value.return_value = factor
        if mode == 'absent':
            absent.add(f'Binning{axis}Mode')
        else:
            nodes[f'Binning{axis}Mode'] = ids_peak.EnumerationNode(mode)
    cam.remote_nodemap.HasNode.side_effect = lambda name: name not in absent
    cam.remote_nodemap.FindNode.side_effect = lambda name: nodes.get(name, DEFAULT)
    cam.start_grabbing()
    return cam


def _image(wire, counts):
    """An SDK image of ``counts`` on the wire format, converted as the SDK converts."""
    ipl = idscamera.ids_peak_ipl
    shown = {
        ipl.PixelFormatName_Mono12: counts,
        ipl.PixelFormatName_Mono10: counts,
        ipl.PixelFormatName_Mono8: (counts >> 2).astype(np.uint8),
    }
    image = MagicMock()
    image.PixelFormat.return_value = wire
    image.ConvertTo.side_effect = lambda target: SimpleNamespace(get_numpy=lambda: shown[target])
    return image


def _stored(monkeypatch, cam, wire, counts):
    """What the unpack worker stores of one buffer of ``counts``."""
    cam.get_pixel_format = lambda: wire
    handler = idscamera.ImageHandler.__new__(idscamera.ImageHandler)
    handler._parent = cam
    handler.frame_window = None
    monkeypatch.setattr(
        idscamera.ids_peak_ipl_extension, 'BufferToImage', lambda buffer: _image(wire, counts)
    )
    image, _, depth, white = handler._unpack(object())
    return image, depth, white


AVERAGED = {'vertical': (2, 'Average'), 'horizontal': (2, 'Average')}


def test_a_12_bit_average_is_stored_as_its_sum_and_nothing_clips(monkeypatch):
    counts = np.array([[0, 1, 1000, 4095]], dtype=np.uint16)

    image, depth, white = _stored(monkeypatch, _started(**AVERAGED), 'Mono12g24IDS', counts)

    assert image.dtype == np.uint16
    assert (image.tolist(), depth, white) == ([[0, 4, 4000, 16380]], 14, 12)


def test_an_8_bit_average_is_stored_as_its_sum_clipped_at_255(monkeypatch):
    """Four times a 10-bit average, reduced to 8 bits, is the average's own
    count: no step is lost under 255, and what passes it is white."""
    counts = np.array([[0, 1, 254, 255, 256, 1023]], dtype=np.uint16)

    image, depth, white = _stored(monkeypatch, _started(**AVERAGED), 'Mono10g40IDS', counts)

    assert image.dtype == np.uint8
    assert (image.tolist(), depth, white) == ([[0, 1, 254, 255, 255, 255]], 8, 8)


def test_a_stream_multiplies_by_the_pixels_its_camera_averaged():
    """Read from the camera at each stream start, never from the size asked
    for: one axis can land alone, and a camera can come up binned."""
    streams = {
        'unbinned': _started(vertical=(1, 'Average'), horizontal=(1, 'Average')),
        '2x2 averaged': _started(**AVERAGED),
        'one axis landed': _started(vertical=(2, 'Average'), horizontal=(1, 'Average')),
        'one axis summed': _started(vertical=(2, 'Sum'), horizontal=(2, 'Average')),
        'summed': _started(vertical=(2, 'Sum'), horizontal=(2, 'Sum')),
        'no mode stated': _started(vertical=(2, 'absent'), horizontal=(2, 'absent')),
    }

    assert {name: cam.averaged_pixels for name, cam in streams.items()} == {
        'unbinned': 1,
        '2x2 averaged': 4,
        'one axis landed': 2,
        'one axis summed': 2,
        'summed': 1,
        'no mode stated': 1,
    }


def test_a_mode_the_camera_does_not_answer_fails_the_start():
    """The factor is never guessed: a stream started without it would be four
    times too dark or too bright."""
    with pytest.raises(CameraStreamStartFailedError, match='BinningVerticalMode'):
        _started(vertical=(2, ids_peak.Exception('no answer')), horizontal=(2, 'Average'))


def test_an_unbinned_frame_is_stored_as_it_was(monkeypatch):
    cam = _started(vertical=(1, 'Average'), horizontal=(1, 'Average'))
    counts = np.array([[0, 1000, 4095]], dtype=np.uint16)

    image, depth, white = _stored(monkeypatch, cam, 'Mono12g24IDS', counts)

    assert (image.tolist(), depth, white) == ([[0, 1000, 4095]], 12, 12)


# --- a scope on an averaging camera -------------------------------------------


@pytest.fixture
def averaging_scope():
    """A simulated scope whose camera averages a binned block, as an IDS U3-34L does."""
    scope = build_scope(simulate=True, sim_model='LS850')
    bind_settings_like_a_session(scope)
    camera = scope._camera_driver
    camera.profile.binning_modes = ['Average']
    camera.set_timing_mode('fast')
    scope.imaging.enable_streaming()
    yield scope
    scope.imaging.disable_streaming()
    scope.disconnect()


def _still(scope, **kwargs):
    return scope.imaging.capture_still(
        force_to_8bit=False, accept_dark=True, timeout_s=5.0, measure_saturation=True, **kwargs
    )


def test_a_2x2_still_is_four_times_a_1x1_and_keeps_every_value(averaging_scope):
    scope = averaging_scope
    scope.camera.set_image_mode(ImageMode.SCIENTIFIC)
    scope._camera_driver.set_test_pattern(True, 'White')
    one = _still(scope)

    scope.camera.set_binning(2)
    four = _still(scope)

    assert (int(one.image.max()), one.significant_bits) == (4095, 12)
    assert (int(four.image.max()), four.significant_bits) == (4 * 4095, 14)
    assert (four.record.frame_white_bits, four.record.saturated_fraction) == (12, 1.0)


def test_the_published_depth_is_the_frames_own_at_every_binning(averaging_scope):
    scope = averaging_scope
    depths = {}
    for mode in (ImageMode.SCIENTIFIC, ImageMode.EIGHT_BIT):
        scope.camera.set_image_mode(mode)
        for binning in (1, 2):
            scope.camera.set_binning(binning)
            depths[mode, binning] = (
                scope.imaging.significant_bits,
                _still(scope).record.frame_significant_bits,
            )

    assert depths == {
        (ImageMode.SCIENTIFIC, 1): (12, 12),
        (ImageMode.SCIENTIFIC, 2): (14, 14),
        (ImageMode.EIGHT_BIT, 1): (8, 8),
        (ImageMode.EIGHT_BIT, 2): (8, 8),
    }


def test_a_blown_8_bit_2x2_reads_saturated_alone_and_summed(averaging_scope):
    scope = averaging_scope
    scope.camera.set_image_mode(ImageMode.EIGHT_BIT)
    scope._camera_driver.set_test_pattern(True, 'White')
    scope.camera.set_binning(2)

    alone, summed = _still(scope), _still(scope, frames_summed=4)

    assert (int(alone.image.max()), alone.record.saturated_fraction) == (255, 1.0)
    assert (int(summed.image.max()), summed.record.saturated_fraction) == (4 * 255, 1.0)
