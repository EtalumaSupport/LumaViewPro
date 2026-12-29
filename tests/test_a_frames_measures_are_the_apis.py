# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""A live frame's statistics and focus score are the API's, for every window and client.

The clause pinned: ``ImagingAPI.frame_measures`` answers the statistics of
the newest buffered frame's 8-bit values, on the histogram's sample, with the
``seq`` of the frame read; the focus score only when asked for, and then
autofocus's own of that same frame; None with no frame.
"""

from __future__ import annotations

import logging
import threading

import pytest

from _lumascope.modules import autofocus_functions, image_utils
from _lumascope.modules.image_mode import ImageMode
from _lumascope.modules.lumascope_api.imaging import HISTOGRAM_STRIDE
from _lumascope.modules.scope_session import ScopeSession
from tests.settings_fixtures import complete_settings

_WAIT_S = 30.0
# Bright enough to score and short of blowing the simulated frame out.
_LIT_MA = 5


@pytest.fixture
def session():
    built = ScopeSession.create(complete_settings(), simulate=True)
    yield built
    built.shutdown()


def _held_frame(session, *, lit):
    """The buffered frame, lit or black as asked, held there by a stalled stream."""
    imaging = session.scope.imaging
    if lit:
        session.scope.illumination.led_on('BF', _LIT_MA)
    arrived = threading.Event()

    def on_frame(frame):
        if bool(frame.image.any()) is lit:
            arrived.set()

    imaging.add_frame_listener(on_frame, name='measures_test')
    try:
        assert arrived.wait(_WAIT_S), 'the simulated camera delivered no such frame'
    finally:
        imaging.remove_frame_listener(on_frame)
    session.scope.simulation.stall_stream(after_s=0.0, for_s=_WAIT_S)
    _image, frame = imaging.buffered_image(force_to_8bit=False, stride=1)
    return frame


# parametrize-justified: two behaviours, an 8-bit frame measured as it is and
# a 12-bit one converted first.
@pytest.mark.parametrize(('mode', 'bits'), [(ImageMode.EIGHT_BIT, 8), (ImageMode.SCIENTIFIC, 12)])
def test_the_measures_are_the_buffered_frames_and_the_score_is_autofocuss(session, mode, bits):
    session.scope.camera.set_image_mode(mode)
    frame = _held_frame(session, lit=True)
    assert frame.significant_bits == bits
    eight = image_utils.convert_to_8bit(
        frame.image, frame.significant_bits, white_bits=frame.white_bits
    )

    answer = session.scope.imaging.frame_measures(focus_score=True)

    assert answer.frame_seq == frame.seq
    assert answer.statistics == image_utils.image_statistics(
        eight[::HISTOGRAM_STRIDE, ::HISTOGRAM_STRIDE]
    )
    assert answer.focus_score is not None
    assert answer.focus_score == autofocus_functions.autofocus_score(eight)


def test_the_score_is_answered_only_when_asked_for(session):
    _held_frame(session, lit=True)

    assert session.scope.imaging.frame_measures().focus_score is None


def test_a_frame_with_nothing_to_focus_on_has_no_score(session):
    frame = _held_frame(session, lit=False)
    assert not frame.image.any()

    answer = session.scope.imaging.frame_measures(focus_score=True)

    assert answer.focus_score is None
    assert answer.statistics.maximum == 0


def test_a_live_score_is_not_written_to_the_autofocus_log(session, caplog):
    _held_frame(session, lit=True)
    autofocus_functions.enable_af_score_logging(True)
    try:
        with caplog.at_level(logging.INFO):
            session.scope.imaging.frame_measures(focus_score=True)
    finally:
        autofocus_functions.enable_af_score_logging(False)

    assert not [r for r in caplog.records if 'Focus Score' in r.getMessage()]


def test_there_are_no_measures_without_a_camera(session):
    session.scope.simulation.remove_camera()

    assert session.scope.imaging.frame_measures(focus_score=True) is None
