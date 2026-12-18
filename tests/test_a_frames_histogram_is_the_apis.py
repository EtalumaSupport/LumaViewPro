# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""A frame's histogram is the API's: one routine samples, converts and bins.

The clause pinned: ``ImagingAPI.histogram`` answers the counts of the newest
buffered frame's 8-bit values in ``HISTOGRAM_BINS`` equal bins over 0-255,
sampled at every ``HISTOGRAM_STRIDE``-th pixel of every
``HISTOGRAM_STRIDE``-th row and converted as the live picture is, with the
``seq`` of the frame binned as ``frame_seq``; None with no frame. Each window bins a frame
itself no longer: it draws these counts.
"""

from __future__ import annotations

import threading

import numpy as np
import pytest

from _lumascope.modules import image_utils
from _lumascope.modules.image_mode import ImageMode
from _lumascope.modules.lumascope_api.imaging import HISTOGRAM_BINS, HISTOGRAM_STRIDE
from _lumascope.modules.scope_session import ScopeSession
from tests.settings_fixtures import complete_settings

_WAIT_S = 30.0


@pytest.fixture
def session():
    built = ScopeSession.create(complete_settings(), simulate=True)
    yield built
    built.shutdown()


def _held_frame(session):
    """The buffered frame once one has arrived, held there by a stalled stream."""
    imaging = session.scope.imaging
    arrived = threading.Event()

    def on_frame(_frame):
        arrived.set()

    imaging.add_frame_listener(on_frame, name='histogram_test')
    try:
        assert arrived.wait(_WAIT_S), 'the simulated camera delivered no frame'
    finally:
        imaging.remove_frame_listener(on_frame)
    session.scope.simulation.stall_stream(after_s=0.0, for_s=_WAIT_S)
    _image, frame = imaging.buffered_image(force_to_8bit=False, stride=1)
    return frame


# parametrize-justified: two behaviours, an 8-bit frame binned as it is and a
# 12-bit one converted first.
@pytest.mark.parametrize(('mode', 'bits'), [(ImageMode.EIGHT_BIT, 8), (ImageMode.SCIENTIFIC, 12)])
def test_the_counts_are_the_strided_sample_of_the_buffered_frame_in_8_bits(session, mode, bits):
    session.scope.camera.set_image_mode(mode)
    frame = _held_frame(session)
    assert frame.significant_bits == bits

    answer = session.scope.imaging.histogram

    sample = frame.image[::HISTOGRAM_STRIDE, ::HISTOGRAM_STRIDE]
    eight = image_utils.convert_to_8bit(sample, frame.significant_bits)
    expected = np.bincount(eight.ravel() // (256 // HISTOGRAM_BINS), minlength=HISTOGRAM_BINS)
    assert answer.frame_seq == frame.seq
    assert answer.counts == tuple(int(n) for n in expected)


def test_there_is_no_histogram_without_a_frame(session):
    session.scope.simulation.remove_camera()

    assert session.scope.imaging.histogram is None
