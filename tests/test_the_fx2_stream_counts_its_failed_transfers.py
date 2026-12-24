# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The FX2 stream counts the transfers and packets that failed.

The stream-health line and the stop line both print a USB error count. Only
the bulk fallback fed it, and no constructed camera can take that path, so
on every stream that runs the count was 0 whatever happened: the ISO
callback resubmitted a failed transfer, and skipped a failed packet inside a
completed one, without a record. A failed packet is bytes missing from the
stream, the cause of a partial frame, so a count of zero beside partial
frames told a reader the link was clean when it was not. A failed transfer
carries no bytes, and the grab loop's pass that took one with no bytes and
no frame dropped it, so an unplug's stop line said 0 USB errors.
"""

from __future__ import annotations

import logging
import time
from types import SimpleNamespace

import pytest

from _lumascope.drivers import fx2driver
from _lumascope.modules.scope_session import ScopeSession
from tests.camera_fakes import fx2_stream
from tests.log_capture import messages, records_of
from tests.settings_fixtures import complete_settings

COMPLETED = fx2driver.usb1.TRANSFER_COMPLETED
CANCELLED = fx2driver.usb1.TRANSFER_CANCELLED
FAILED = object()  # any status that is neither completed nor cancelled


def _camera():
    """The libusb transport's ISO callback, feeding a stream that is running."""
    transport = fx2driver._LibusbTransport()
    transport._stream = fx2_stream()
    transport._streaming = True
    return transport


def _received(cam):
    """Each frame the stream ended, with whether a failure fell inside it."""
    return [(bytes(data), damaged) for data, damaged, _ in cam._stream.take_frames()]


def _transfer(status, packets=()):
    # Resubmitted while the stream runs; no device takes it here.
    return SimpleNamespace(
        getStatus=lambda: status, iterISO=lambda: iter(packets), submit=lambda: None
    )


def _errors(cam):
    return cam._stream.take_counts().usb_errors


def test_a_transfer_that_fails_is_counted():
    cam = _camera()
    cam._iso_callback(_transfer(FAILED))
    assert _errors(cam) == 1


def test_each_failed_packet_in_a_completed_transfer_is_counted_and_its_bytes_are_not_kept():
    cam = _camera()
    packets = [(COMPLETED, b'ab'), (FAILED, b'xx'), (COMPLETED, b'cd'), (FAILED, b'')]
    cam._iso_callback(_transfer(COMPLETED, packets))
    assert _errors(cam) == 2
    # Each short packet ends a frame. The failed packet's bytes are in none,
    # and the frame it fell in is marked, so it is never stored.
    assert _received(cam) == [(b'ab', False), (b'cd', True)]


def test_a_clean_transfer_counts_nothing():
    cam = _camera()
    cam._iso_callback(_transfer(COMPLETED, [(COMPLETED, b'ab'), (COMPLETED, b'')]))
    assert _errors(cam) == 0
    assert _received(cam) == [(b'ab', False)]


def test_a_cancelled_transfer_is_the_stream_stopping_not_an_error():
    cam = _camera()
    cam._iso_callback(_transfer(CANCELLED))
    assert _errors(cam) == 0


def test_a_transfer_the_stop_takes_back_is_not_counted_or_warned(caplog):
    """Windows ends each transfer a stop takes back as failed, libusb status 1:
    on the 2026-11-25 Windows bench every healthy stop logged that data was
    lost and counted 8 USB errors, where nothing was lost."""
    caplog.set_level(logging.WARNING, logger='LVP')
    cam = _camera()
    cam._streaming = False  # the stop has begun
    cam._iso_callback(_transfer(1))
    cam._iso_callback(_transfer(COMPLETED, [(4, b'')]))
    assert cam._stream.take_counts().usb_failures == {}
    assert messages(records_of(caplog, fx2driver)) == []


def test_each_failure_is_counted_under_its_cause_and_each_cause_is_logged_once(caplog):
    """A stream that lost data says why: on the 2026-11-12 Windows build PC an
    LS620 streamed nothing and its log said only "265 USB errors"."""
    caplog.set_level(logging.WARNING, logger='LVP')
    cam = _camera()
    packets = [(COMPLETED, b'ab'), (4, b''), (4, b''), (COMPLETED, b'cd')]
    cam._iso_callback(_transfer(COMPLETED, packets))
    cam._iso_callback(_transfer(1))

    assert cam._stream.take_counts().usb_failures == {
        'ISO packet failed, libusb status 4': 2,
        'ISO transfer failed, libusb status 1': 1,
    }
    assert messages(records_of(caplog, fx2driver)) == [
        '[FX2 Conn  ] a USB transfer lost data: ISO packet failed, libusb status 4',
        '[FX2 Conn  ] a USB transfer lost data: ISO transfer failed, libusb status 1',
    ]


@pytest.mark.slow
def test_the_stop_line_counts_each_cause(caplog):
    caplog.set_level(logging.INFO, logger='LVP')
    settings = complete_settings()
    settings['microscope'] = 'LS620'
    settings['simulator_tier'] = 'fast'
    session = ScopeSession.create(settings, simulate=True)
    try:
        session.scope.imaging.enable_streaming()
        stream = session.scope._led_driver._fx2.stream
        stream.fail('ISO packet failed, USBD status 0xC0000011')
        stream.fail('ISO packet failed, USBD status 0xC0000011')
        stream.fail('ISO read failed, Windows error 31')

        session.scope._camera_driver.stop_grabbing()

        stopped = [m for m in messages(records_of(caplog, fx2driver)) if 'streaming stopped' in m]
        assert len(stopped) == 1
        assert (
            '3 USB errors (ISO packet failed, USBD status 0xC0000011 x2; '
            'ISO read failed, Windows error 31 x1)'
        ) in stopped[0]
    finally:
        session.shutdown()


@pytest.mark.slow
def test_the_stop_line_counts_the_failures_of_an_unplug(caplog):
    caplog.set_level(logging.INFO, logger='LVP')
    settings = complete_settings()
    settings['microscope'] = 'LS620'
    settings['simulator_tier'] = 'fast'
    session = ScopeSession.create(settings, simulate=True)
    try:
        session.scope.imaging.enable_streaming()
        connection = session.scope._led_driver._fx2
        # The macOS bench's unplug (2026-11-13): transfers failed and were
        # resubmitted, then the bytes stopped; the silence removes the device.
        session.scope.simulation.unplug('led')
        # Failed after the last bytes were taken: a failed transfer carries none.
        while connection.stream.seconds_since_arrival(time.monotonic()) < 0.2:
            time.sleep(0.02)
        for _ in range(3):
            connection.stream.fail('ISO transfer failed, libusb status 1')

        # The removal's teardown, on its own thread, stops the stream; it
        # gives no signal of its end but the camera it releases.
        deadline = time.monotonic() + 6.0
        while session.scope._camera_driver.active is not None and time.monotonic() < deadline:
            time.sleep(0.05)

        stopped = [m for m in messages(records_of(caplog, fx2driver)) if 'streaming stopped' in m]
        assert len(stopped) == 1, stopped
        assert '3 USB errors' in stopped[0], stopped[0]
    finally:
        session.shutdown()
