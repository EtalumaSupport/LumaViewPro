# Copyright Etaluma, Inc.
"""Regression test: get_pixel_format() serves from a cache, not a live read.

The imaging API reads the camera's PixelFormat to work out the depth a
frame carries (``significant_bits_for_format``). PixelFormat only changes through
set_pixel_format(), so the pylon and ids drivers cache it (refreshed in the
setter, cleared on disconnect) instead of hitting the SDK node map on every
capture.

Behavioral since the typed pypylon stub + bare-driver builders landed:
each test drives the real getter/setter and watches the node map.
"""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from ids_peak import ids_peak

from _lumascope.drivers.exceptions import CameraReadFailedError, CameraWriteFailedError
from tests.camera_fakes import bare_ids_camera, bare_pylon_camera


class TestPylonPixelFormatCache:
    def test_getter_consults_cache(self):
        cam = bare_pylon_camera()
        cam._pixel_format_cache = 'Mono12'
        assert cam.get_pixel_format() == 'Mono12'
        cam.active.PixelFormat.GetValue.assert_not_called()

    def test_getter_populates_cache_on_first_live_read(self):
        cam = bare_pylon_camera()
        cam._pixel_format_cache = None
        cam.active.PixelFormat.GetValue.return_value = 'Mono8'
        assert cam.get_pixel_format() == 'Mono8'
        assert cam._pixel_format_cache == 'Mono8'

    def test_setter_refreshes_cache(self):
        cam = bare_pylon_camera()
        cam._pixel_format_cache = None
        cam.active.PixelFormat.GetSymbolics.return_value = ('Mono12',)
        cam.active.PixelFormat.GetValue.return_value = 'Mono8'
        cam.set_pixel_format('Mono12')
        assert cam._pixel_format_cache == 'Mono12'


def _offers_formats(cam, *names):
    """The IDS body's PixelFormat node offers ``names``."""
    cam.remote_nodemap.FindNode.return_value.AvailableEntries.return_value = [
        SimpleNamespace(SymbolicValue=lambda name=name: name) for name in names
    ]


class TestIdsPixelFormatCache:
    def test_getter_consults_cache(self):
        cam = bare_ids_camera()
        cam._pixel_format_cache = 'Mono8'
        assert cam.get_pixel_format() == 'Mono8'
        cam.remote_nodemap.FindNode.assert_not_called()

    def test_setter_refreshes_cache(self):
        cam = bare_ids_camera()
        cam._pixel_format_cache = None
        _offers_formats(cam, 'Mono8')
        cam.set_pixel_format('Mono8')
        assert cam._pixel_format_cache == 'Mono8'

    def test_cache_updates_before_grab_restart(self):
        # update_camera_config()'s __exit__ restarts grabbing. The cache must be
        # written INSIDE the guard (before the restart), or frames flow under the
        # new format while get_pixel_format() still reports the
        # old cached value. Drive a real stop/start bounce and capture the cache
        # value at the instant grabbing restarts.
        cam = bare_ids_camera()
        cam._pixel_format_cache = 'Mono8'
        _offers_formats(cam, 'Mono8', 'Mono12')
        cam.is_grabbing = lambda: True  # force update_camera_config to bounce
        cam.stop_grabbing = MagicMock()
        seen = {}

        def _spy_start():
            seen['cache_at_restart'] = cam._pixel_format_cache

        cam.start_grabbing = _spy_start
        cam.set_pixel_format('Mono12')
        assert seen['cache_at_restart'] == 'Mono12'  # already updated pre-restart
        assert cam._pixel_format_cache == 'Mono12'


class TestIdsSupportedPixelFormats:
    def test_a_format_the_camera_does_not_offer_is_refused_and_not_substituted(self):
        """A 12-bit request on a body with no 12-bit format is refused: a
        10-bit format in its place is delivered as 8 bits, recorded as 12."""
        cam = bare_ids_camera()
        cam._pixel_format_cache = 'Mono8'
        _offers_formats(cam, 'Mono8', 'Mono10g40IDS')
        with pytest.raises(CameraWriteFailedError, match='does not offer the pixel format Mono12 '):
            cam.set_pixel_format('Mono12')
        assert cam.get_pixel_format() == 'Mono8'

    def test_empty_tuple_when_inactive(self):
        cam = bare_ids_camera()
        cam.active = None
        assert cam.get_supported_pixel_formats() == ()

    def test_empty_tuple_when_removed_even_though_active_is_set(self):
        # _mark_disconnected() sets _device_removed but leaves active set, so the
        # guard must key off _device_removed to keep the query off a dead nodemap.
        cam = bare_ids_camera()
        cam._device_removed = True  # active is still True (release deferred)
        assert cam.get_supported_pixel_formats() == ()
        cam.remote_nodemap.FindNode.assert_not_called()  # never touched the nodemap

    def test_wedge_raises_the_read_and_does_not_mark_disconnected(self):
        # A wedged nodemap is never masked as "no formats": the read raises with
        # the SDK's words, and this query never owns removal -- it leaves
        # _mark_disconnected to the DeviceLost callback.
        cam = bare_ids_camera()
        cam.remote_nodemap.FindNode.side_effect = ids_peak.Exception(
            'InvalidInstanceException: nodemap invalid'
        )
        with pytest.raises(CameraReadFailedError, match='nodemap invalid'):
            cam.get_supported_pixel_formats()
        cam._mark_disconnected.assert_not_called()
