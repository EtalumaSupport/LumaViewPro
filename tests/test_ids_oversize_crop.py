# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""Wiring tests for the IDS oversize-then-crop framing path.

The pure geometry (plan_aoi / center_crop / reorient_image_center) is covered by
tests/test_aoi_geometry.py. These tests pin the IDS DRIVER wiring around it: that
set_frame_size acquires the next legal AOI up, centers it, records the window, and
that the public frame size is the delivered (cropped) target while the hardware
AOI is reported separately; that a frame the worker unpacks is cut to the window in
its one copy; and that the optical-center bias stays neutral until the bench collimator
calibration pins the sensor orientation.

Built on tests/camera_fakes.py (real IDSCamera via __new__ + a fake SDK), plus a
small stateful nodemap that reproduces the one GenICam interdependency that
matters here: an AOI's max width/height shrinks as its offset grows.
"""

from __future__ import annotations

from unittest.mock import MagicMock

import numpy as np
import pytest
from ids_peak import ids_peak

from _lumascope.drivers.camera import FrameWindow, ImageHandlerBase, OwedReverse
from _lumascope.drivers.camera_profiles import CameraProfile
from _lumascope.drivers.exceptions import CameraReadFailedError, CameraWriteFailedError
from tests.camera_fakes import IDS_NODES_A_BARE_BODY_LACKS, bare_ids_camera

# The IMX676's AOI maxima with the offsets at zero (the U3-34L bench, 2026-11-18):
# 3552x3552. The 3504x3544 an earlier probe read was taken under the Default
# user set's offsets.
SENSOR_W, SENSOR_H = 3552, 3552


class _FakeIdsAoiNodemap:
    """FindNode-style IDS nodemap holding Width/Height/OffsetX/OffsetY state.

    Reproduces the GenICam constraint the planner relies on: an AOI's max
    width/height is the sensor extent minus its current offset, so reading the
    true sensor max requires the offsets at zero first (what set_frame_size
    does). Records every SetValue in ``writes`` for sequence assertions.
    """

    def __init__(self, sensor=(SENSOR_W, SENSOR_H), offset_step=(8, 2), fail_on=(), minimums=None):
        self.sensor_w, self.sensor_h = sensor
        self.off_step_x, self.off_step_y = offset_step
        self.width, self.height = sensor
        self.off_x = self.off_y = 0
        # Each axis's binning: a binned axis's sensor extent is divided by it.
        self.bin_h = self.bin_v = 1
        self.writes: list[tuple[str, int]] = []
        # Node names whose SetValue raises, to exercise mid-call failure paths.
        self.fail_on = set(fail_on)
        # Node Minimums. The default is phase-0 (Min % Inc == 0); pass an
        # override (e.g. {'Height': 418} with Inc 4) to model a binned node
        # whose legal grid is Min + k*Inc, off the plain-multiple grid.
        self.minimums = {'Width': 48, 'Height': 4, 'OffsetX': 0, 'OffsetY': 0}
        if minimums:
            self.minimums.update(minimums)

    def HasNode(self, name):
        # Holds every name but those a bare body lacks: FindNode answers a
        # node for any.
        return name not in IDS_NODES_A_BARE_BODY_LACKS

    def FindNode(self, name):
        return _FakeIdsAoiNode(self, name)


class _FakeIdsAoiNode(ids_peak.IntegerNode):
    def __init__(self, nm, name):
        super().__init__()
        self._nm = nm
        self._name = name

    def Value(self):
        nm = self._nm
        return {
            'Width': nm.width,
            'Height': nm.height,
            'OffsetX': nm.off_x,
            'OffsetY': nm.off_y,
            'BinningHorizontal': nm.bin_h,
            'BinningVertical': nm.bin_v,
        }[self._name]

    def Minimum(self):
        return self._nm.minimums[self._name]

    def Maximum(self):
        nm = self._nm
        raw = {
            'Width': nm.sensor_w // nm.bin_h - nm.off_x,
            'Height': nm.sensor_h // nm.bin_v - nm.off_y,
            'OffsetX': nm.sensor_w - nm.width,
            'OffsetY': nm.sensor_h - nm.height,
        }[self._name]
        # Real GenICam floors Maximum to the node increment; model that so a
        # fixture can't mask an increment-rounding bug in the driver.
        inc = self.Increment()
        return (raw // inc) * inc

    def Increment(self):
        return {
            'OffsetX': self._nm.off_step_x,
            'OffsetY': self._nm.off_step_y,
            'Width': 48,
            'Height': 4,
        }[self._name]

    def SetValue(self, value):
        nm = self._nm
        if self._name in nm.fail_on:
            raise ids_peak.Exception(f'simulated SDK failure on {self._name}.SetValue({value})')
        if self._name in ('BinningHorizontal', 'BinningVertical'):
            nm.writes.append((self._name, value))
            setattr(nm, 'bin_h' if self._name == 'BinningHorizontal' else 'bin_v', value)
            return
        # Mirror GenICam: the legal set is Minimum + k*Increment, and an off-grid
        # write raises OUT_OF_RANGE (the exact bench failure on a 2x-binned
        # Height, Min=418 Inc=4). A phase-0 fixture can't surface a phased-grid
        # bug, so enforce the real predicate on every write.
        inc = self.Increment()
        if (value - self.Minimum()) % inc != 0:
            raise ids_peak.Exception(
                f'simulated OUT_OF_RANGE on {self._name}.SetValue({value}): '
                f'(value - Min={self.Minimum()}) not divisible by Inc={inc}'
            )
        nm.writes.append((self._name, value))
        setattr(
            nm,
            {'Width': 'width', 'Height': 'height', 'OffsetX': 'off_x', 'OffsetY': 'off_y'}[
                self._name
            ],
            value,
        )


def _ids_camera_with_aoi(**nodemap_kwargs):
    cam = bare_ids_camera()
    cam.profile = CameraProfile(alignment={'width': 48, 'height': 4})
    cam.remote_nodemap = _FakeIdsAoiNodemap(**nodemap_kwargs)
    return cam


def test_set_frame_size_oversizes_centers_and_records_crop():
    """1900 cannot land on the 48-px width grid, so the AOI rounds UP to 1920,
    centers on the sensor, and the crop trims the 20-px surplus back to 1900."""
    cam = _ids_camera_with_aoi()

    assert cam.set_frame_size(1900, 1900) == {'width': 1900, 'height': 1900}

    # Hardware AOI is the oversized acquisition; height (mult of 4) is exact.
    assert cam._hardware_frame_size() == {'width': 1920, 'height': 1900}
    # The crop window centers the 1900 request in the 1920 AOI (10 px each side
    # in X); height has no surplus. (0,0) bias -> geometric center.
    assert cam._frame_window == FrameWindow(1920, 1900, (10, 0, 1900, 1900))
    # The delivered (public) frame size is the cropped target, not the AOI.
    assert cam.get_frame_size() == {'width': 1900, 'height': 1900}


def test_2x_binning_request_below_min_width_delivers_square():
    """At 2x binning the Width minimum (1056) exceeds a half-resolution 950
    request, so the AOI must floor UP to 1056 -- but the DELIVERED frame must
    still be the square 950x950 the caller asked for, trimmed from the 1056 AOI
    by the oversize-then-crop window. Flooring the crop TARGET to the node
    minimum instead delivered 1056x950 (non-square) because the crop then had
    nothing to trim."""
    # 2x-binned IMX676 node bounds (bench-probed): Width Min=1056 Inc=48,
    # Height Min=418 Inc=4, max AOI ~1776x1774.
    cam = _ids_camera_with_aoi(sensor=(1776, 1774), minimums={'Width': 1056, 'Height': 418})

    assert cam.set_frame_size(950, 950) == {'width': 950, 'height': 950}

    # The AOI floors up to the 1056 width minimum; 950 is on the 418 + k*4 grid.
    assert cam._hardware_frame_size() == {'width': 1056, 'height': 950}
    # The delivered (public) size is the exact square request, not the floored AOI.
    assert cam.get_frame_size() == {'width': 950, 'height': 950}
    assert cam._frame_window.crop is not None
    assert cam._frame_window.crop[2:] == (950, 950)


def test_request_near_sensor_max_delivers_clamped_size_truthfully():
    """When no legal AOI can supply the request (within one alignment step of the
    sensor max), set_frame_size delivers the largest legal size and reports it
    truthfully via get_frame_size, still returning True (the op applied)."""
    cam = _ids_camera_with_aoi(sensor=(1900, 1900))

    assert cam.set_frame_size(1900, 1900) == {'width': 1872, 'height': 1900}
    # 1900 width cannot land on the 48-px grid below an 1900 max -> 1872.
    assert cam.get_frame_size() == {'width': 1872, 'height': 1900}


def test_set_frame_size_uses_nodemap_increment_not_profile():
    """The alignment step comes from the SDK nodemap (Width.Increment), not the
    profile: an unrecognized model gets a default profile (alignment 4) the
    hardware rejects (Inc=48). With a wrong profile alignment (4) but the real
    nodemap increment (48), the AOI must still land on the 48 grid."""
    cam = _ids_camera_with_aoi()
    cam.profile = CameraProfile(alignment={'width': 4, 'height': 4})  # default/wrong

    cam.set_frame_size(1900, 1900)

    # acq width on the 48 grid (from the nodemap increment), not the profile's 4.
    assert cam._hardware_frame_size()['width'] == 1920
    assert cam._hardware_frame_size()['width'] % 48 == 0


def test_set_frame_size_zeroes_offsets_before_reading_max():
    """Offsets must be set to 0 before Width/Height so the planner reads the true
    sensor max, not max-minus-current-offset, and the AOI fits on a fresh open."""
    cam = _ids_camera_with_aoi()
    cam.set_frame_size(1900, 1900)

    names = [name for name, _ in cam.remote_nodemap.writes]
    # OffsetX/OffsetY are zeroed before Width/Height are sized.
    assert names.index('OffsetX') < names.index('Width')
    assert names.index('OffsetY') < names.index('Height')


def test_exact_size_request_records_no_crop():
    """A request already on the grid (1920 wide) has no surplus, so plan.needs_crop
    is False and the window records no crop -- a stored frame is not sliced, and
    get_frame_size is the acquired AOI, which equals the request."""
    cam = _ids_camera_with_aoi()

    cam.set_frame_size(1920, 1900)

    assert cam._hardware_frame_size() == {'width': 1920, 'height': 1900}
    assert cam._frame_window.crop is None
    assert cam.get_frame_size() == {'width': 1920, 'height': 1900}


def test_get_frame_size_falls_back_to_aoi_before_first_set():
    """Before any set_frame_size, no window is recorded, so the public size falls
    back to the live hardware AOI rather than returning None."""
    cam = _ids_camera_with_aoi()
    assert cam._frame_window is None
    assert cam.get_frame_size() == {'width': SENSOR_W, 'height': SENSOR_H}


def test_max_frame_size_is_offset_independent():
    """Centering the AOI leaves a non-zero offset, but the reported sensor max
    must stay the full sensor extent (Width.Max + OffsetX), not shrink with it."""
    cam = _ids_camera_with_aoi()
    cam.set_frame_size(1900, 1900)

    # Offset is now non-zero, yet the sensor max is recovered in full.
    assert cam.remote_nodemap.off_x > 0
    assert cam.get_max_frame_size() == {'width': SENSOR_W, 'height': SENSOR_H}


class _FakeIdsNodemapWithUserSet(_FakeIdsAoiNodemap):
    """The AOI nodemap with the Default user set and the reverse nodes a
    connect's configuration reaches. Loading the set leaves the window at
    ``default_offsets``, as the U3-34L's does: its first frame plan after the
    load read the maxima 3504x3544, not the sensor's 3552x3552 (the bench,
    2026-11-18). Every other node is absent, so the configuration's steps for
    them are not applied, as on a body that lacks them.
    """

    def __init__(self, reverse_nodes, default_offsets, **kwargs):
        super().__init__(**kwargs)
        self.reverse_nodes = reverse_nodes
        self.default_offsets = default_offsets

    def HasNode(self, name):
        return name in self.reverse_nodes or name in (
            'Width',
            'Height',
            'OffsetX',
            'OffsetY',
            'BinningHorizontal',
            'BinningVertical',
            'UserSetSelector',
            'UserSetLoad',
        )

    def FindNode(self, name):
        if name in self.reverse_nodes:
            return self.reverse_nodes[name]
        if name == 'UserSetSelector':
            return MagicMock()
        if name == 'UserSetLoad':
            load = MagicMock()
            load.Execute.side_effect = self._load_default
            return load
        return super().FindNode(name)

    def _load_default(self):
        self.off_x, self.off_y = self.default_offsets
        self.width = self.sensor_w - 48
        self.height = self.sensor_h - 8


def test_a_connect_offers_the_whole_sensor_after_the_default_user_set_moves_the_window():
    """The camera's configuration at connect loads the Default user set,
    which leaves the offsets off zero; the largest frame the camera then
    offers is still the whole sensor, not the sensor less those offsets."""
    cam = bare_ids_camera()
    cam.profile = CameraProfile(alignment={'width': 48, 'height': 4})
    cam.remote_nodemap = _FakeIdsNodemapWithUserSet(cam.reverse_nodes, default_offsets=(24, 8))
    # Stand-ins by design: the subject is the window, not the pixel format,
    # a node every GenICam camera offers and this map does not.
    cam.get_supported_pixel_formats = MagicMock(return_value=('Mono8',))
    cam.get_pixel_format = MagicMock(return_value='Mono8')

    cam.init_camera_config()

    assert 'the Default user set' not in cam.config_not_applied
    assert 'the 1900x1900 frame' not in cam.config_not_applied
    assert cam.get_max_frame_size() == {'width': SENSOR_W, 'height': SENSOR_H}


def test_set_binning_size_clears_the_window():
    """Binning changes the AOI/buffer pixel dimensions, so the recorded window
    no longer fits. set_binning_size must clear it, or every rebinned frame is
    refused as made under another window."""
    cam = bare_ids_camera()
    cam._frame_window = FrameWindow(1920, 1900, (10, 0, 1900, 1900))

    cam.set_binning_size(2)
    assert cam._frame_window is None


def test_a_binning_refused_after_one_axis_landed_leaves_the_grid_read_from_the_camera():
    """A binning write is two nodes: one may land before the other is refused.
    The offsets are zeroed and the sensor maximum forgotten before either, so
    the next frame grid reads the maximum the camera now has, from zero
    offsets, not the maximum cached before the write."""
    cam = _ids_camera_with_aoi(fail_on=('BinningHorizontal',))
    cam._max_binning = 2
    cam.set_frame_size(1900, 1900)
    assert cam.remote_nodemap.off_x > 0, 'precondition: a centered window'

    with pytest.raises(CameraWriteFailedError, match='BinningHorizontal'):
        cam.set_binning_size(2)

    # BinningVertical landed: the sensor is half as tall, as wide as it was.
    assert cam._frame_grid().max_size == (SENSOR_W, SENSOR_H // 2)


def test_set_frame_size_failure_clears_the_stale_window():
    """A mid-call SDK failure (here Height.SetValue, after Width was applied)
    must not leave the previous window in place against the new buffer --
    set_frame_size clears it on the error path."""
    cam = _ids_camera_with_aoi(fail_on=('Height',))
    cam._frame_window = FrameWindow(110, 110, (5, 5, 100, 100))  # from a prior call

    with pytest.raises(CameraWriteFailedError, match='Height'):
        cam.set_frame_size(1900, 1900)
    assert cam._frame_window is None


def test_an_inactive_camera_refuses_a_frame_size_without_writing():
    """With the camera gone there is no grid to plan on: the frame size is
    refused and nothing reaches the nodemap or the window."""
    cam = _ids_camera_with_aoi()
    cam.active = None

    with pytest.raises(CameraWriteFailedError, match='no camera is open'):
        cam.set_frame_size(1900, 1900)
    assert cam.remote_nodemap.writes == []
    assert cam._frame_window is None


def test_an_unreadable_aoi_node_raises_the_read_and_writes_no_window():
    """A node read that fails leaves no grid to plan on: the read's failure
    is raised, nothing is written, and no window is recorded."""
    cam = _ids_camera_with_aoi()
    cam.remote_nodemap = MagicMock()
    cam.remote_nodemap.FindNode.side_effect = ids_peak.Exception('node read failed')

    with pytest.raises(CameraReadFailedError, match='node read failed'):
        cam.set_frame_size(1900, 1900)
    assert cam._frame_window is None


def test_set_frame_size_on_phased_height_grid_2x_binning():
    """The 2x-binning bench failure: the binned Height node reports Min=418,
    Inc=4, so its legal AOI grid is 418+4k. A plain multiple-of-4 snap produces
    an off-grid height (948) and the SDK throws OUT_OF_RANGE; the driver must
    feed the node Minimum as the grid phase so the AOI lands on a legal value
    (950) and crops back to the exact request (948)."""
    cam = _ids_camera_with_aoi(sensor=(1056, 1050), minimums={'Height': 418})

    assert cam.set_frame_size(950, 948) == {'width': 950, 'height': 948}
    aoi = cam._hardware_frame_size()
    assert (aoi['height'] - 418) % 4 == 0  # legal Min + k*Inc, not off-grid 948
    assert aoi['height'] == 950
    assert cam.get_frame_size()['height'] == 948  # exact request delivered


def test_an_unpacked_frame_is_cut_to_the_window_in_its_one_copy(monkeypatch):
    """The unpack worker hands on the converted frame cut to the recorded
    window, a contiguous copy, and names the window it cut to; the store keeps
    that frame as it is, so what leaves the driver is exactly the requested
    size."""
    from _lumascope.drivers import idscamera

    handler = idscamera.ImageHandler.__new__(idscamera.ImageHandler)
    parent = bare_ids_camera()
    parent.get_pixel_format = lambda: 'Mono12g24IDS'
    handler._parent = parent
    window = FrameWindow(1920, 1900, (10, 0, 1900, 1900))
    handler.frame_window = window

    full = np.arange(1920 * 1900, dtype=np.uint16).reshape(1900, 1920)
    target_fmt = idscamera._ids_delivery_target('Mono12g24IDS')
    fake_img = MagicMock()
    fake_img.PixelFormat.return_value = target_fmt  # already target -> skip ConvertTo
    fake_img.get_numpy.return_value = full
    monkeypatch.setattr(idscamera.ids_peak_ipl_extension, 'BufferToImage', lambda buffer: fake_img)

    array, cut_to, significant_bits, white_bits = handler._unpack(object())

    assert array.shape == (1900, 1900)
    assert cut_to == window
    assert (significant_bits, white_bits) == (12, 12)
    # A contiguous copy, not a view of the SDK image.
    assert array.flags['C_CONTIGUOUS']
    assert array.base is None

    store = ImageHandlerBase()
    store.frame_window = window
    store._store_frame(
        array,
        cut_to=cut_to,
        handed_over=store.hand_over(),
        significant_bits=significant_bits,
        white_bits=white_bits,
        wire_bytes=0,
    )
    # Exactly the centered 1900-wide window of the 1920 frame.
    assert np.array_equal(store.get_last_image().image, full[0:1900, 10:1910])


def test_unpack_passes_the_whole_frame_through_with_no_window_set(monkeypatch):
    """With no window recorded there is nothing to cut to: the unpack worker
    returns the full converted frame and says it cut none."""
    from _lumascope.drivers import idscamera

    handler = idscamera.ImageHandler.__new__(idscamera.ImageHandler)
    parent = bare_ids_camera()
    parent.get_pixel_format = lambda: 'Mono12g24IDS'
    handler._parent = parent
    handler.frame_window = None

    full = np.zeros((1900, 1920), dtype=np.uint16)
    fake_img = MagicMock()
    fake_img.PixelFormat.return_value = idscamera._ids_delivery_target('Mono12g24IDS')
    fake_img.get_numpy.return_value = full
    monkeypatch.setattr(idscamera.ids_peak_ipl_extension, 'BufferToImage', lambda buffer: fake_img)

    array, cut_to, *_ = handler._unpack(object())
    assert array.shape == (1900, 1920)
    assert cut_to is None


def _what_the_worker_stores(monkeypatch, full, window, *, columns_owed=False, meanwhile=None):
    """The frame the IDS unpack worker stores of one buffer holding ``full``, or None.

    ``meanwhile`` is called with the handler after the frame is copied out of
    the SDK's image and before it is stored.
    """
    from _lumascope.drivers import idscamera

    # Stand-ins by design: the simulator runs no IDS buffer or SDK image.
    image = MagicMock()
    image.PixelFormat.return_value = idscamera._ids_delivery_target('Mono12g24IDS')
    image.get_numpy.return_value = full
    monkeypatch.setattr(idscamera.ids_peak_ipl_extension, 'BufferToImage', lambda buffer: image)
    parent = bare_ids_camera()
    parent.get_pixel_format = lambda: 'Mono12g24IDS'
    parent.owed_reverse = OwedReverse(columns=columns_owed)
    handler = idscamera.ImageHandler(MagicMock(), parent)
    handler.frame_window = window
    buffer = MagicMock()

    def frame_id():
        if meanwhile is not None:
            meanwhile(handler)
        return 1

    buffer.FrameID.side_effect = frame_id
    buffer.DeliveredDataSize.return_value = full.nbytes
    # The worker gives the buffer back last, which ends its loop here.
    handler._requeue = lambda returned: handler._slot.stop()
    handler._slot.put(buffer, handler.hand_over())
    handler._worker_loop()
    return handler.get_last_image()


def test_a_default_ids_frame_is_stored_as_its_own_pixels_alone(monkeypatch):
    """1900 is acquired at 1920 on an IDS, so every default frame is cropped:
    it is stored turned and cut, its rows together, with nothing else held."""
    full = np.arange(1920 * 1900, dtype=np.uint16).reshape(1900, 1920)
    window = FrameWindow(1920, 1900, (10, 0, 1900, 1900))
    stored = _what_the_worker_stores(monkeypatch, full, window, columns_owed=True)

    assert np.array_equal(stored.image, full[:, ::-1][:, 10:1910])
    assert stored.image.flags.c_contiguous, 'each reader copies the frame again'
    assert stored.image.base is None, 'the stored frame keeps the acquired one in memory'


def test_an_ids_frame_copied_before_the_window_changed_is_not_stored(monkeypatch):
    """The window can change between the copy and the store. A frame of the old
    window is dropped even where both windows deliver the same size."""
    full = np.zeros((1900, 1920), dtype=np.uint16)

    def change_the_window(handler):
        handler.frame_window = FrameWindow(1900, 1900, None)

    window = FrameWindow(1920, 1900, (10, 0, 1900, 1900))
    assert _what_the_worker_stores(monkeypatch, full, window, meanwhile=change_the_window) is None
    assert _what_the_worker_stores(monkeypatch, full, window) is not None


def test_an_ids_frame_made_under_another_window_is_not_stored(monkeypatch):
    full = np.zeros((1000, 1008), dtype=np.uint16)
    window = FrameWindow(1920, 1900, (10, 0, 1900, 1900))
    assert _what_the_worker_stores(monkeypatch, full, window) is None
