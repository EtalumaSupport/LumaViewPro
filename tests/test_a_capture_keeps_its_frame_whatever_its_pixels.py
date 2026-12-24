# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""A capture keeps the first frame its changes count, whatever its pixels.

The frame-validity owner row: capture readiness is tracked state, never
pixel content. A frame that comes out dark under a lit channel, or blown,
is the capture -- it is not passed over for a lit one, nor grabbed again
for a clean one, since its pixels cannot tell a stale frame from a dark or
bright sample. What the frame is stays on its record (``dark``,
``saturated_fraction``, ``blown``), measured against one frame's full
scale with an integer compare, and whoever took the capture tells it.
"""

import logging
import math

import numpy as np

from _lumascope.modules.image_mode import ImageMode
from _lumascope.modules.lumascope_api.imaging import ImagingAPI
from tests.camera_fakes import frames_carrying
from tests.stock_channels import LED0

_DARK = np.full((8, 8), 6, dtype=np.uint8)  # max 2.4% of full scale -- no signal
_LIT = np.full((8, 8), 120, dtype=np.uint8)
_BLOWN = np.full((8, 8), 255, dtype=np.uint8)
_CLEAN = np.full((8, 8), 120, dtype=np.uint8)


def _settled_under(scope, channel):
    """``channel`` lit, and every change counted by a capture before the one
    under test, so nothing is owed when it starts and its first grab is the
    first frame handed to it. The depth one frame carries."""
    scope.illumination.led_on(channel, 100)
    return scope.imaging.capture_still(timeout_s=1.0, force_to_8bit=False).significant_bits


def _drawn_from(monkeypatch, scope, sequence):
    """Each frame the camera hands a grab carries the next array of
    ``sequence``, the last one repeating; the count of arrays drawn."""
    drawn = []

    def pixels():
        drawn.append(None)
        return sequence[min(len(drawn), len(sequence)) - 1]

    frames_carrying(monkeypatch, scope._camera_driver, pixels)
    return drawn


def test_a_dark_frame_under_a_lit_channel_is_the_capture(sim_scope, monkeypatch):
    """The first counted frame is dark, the next lit: the dark one is kept
    and recorded dark, and no lit one is waited for."""
    _settled_under(sim_scope, 'BF')
    _drawn_from(monkeypatch, sim_scope, [_DARK, _LIT])

    still = sim_scope.imaging.capture_still(timeout_s=5.0)

    assert still.image.max() == _DARK.max(), 'the dark frame is the capture, not a later lit one'
    assert still.record.dark is True


def test_a_blown_frame_is_the_capture(sim_scope, monkeypatch):
    """The first counted frame is blown, the next clean: the blown one is
    kept, its saturation on its record, and no second frame is grabbed."""
    _settled_under(sim_scope, 'BF')
    _drawn_from(monkeypatch, sim_scope, [_BLOWN, _CLEAN])

    still = sim_scope.imaging.capture_still(measure_saturation=True, timeout_s=1.0)

    assert np.array_equal(still.image, _BLOWN), 'the blown frame is the capture'
    assert (still.record.saturated_fraction, still.record.blown) == (1.0, True)


def test_a_sum_is_judged_dark_as_summed(sim_scope, monkeypatch):
    """Frames each at the floor sum past it: the sum carries signal, so it is
    not dark, and every frame of it is taken at once."""
    scope = sim_scope
    bits = _settled_under(scope, LED0)
    # The brightest value one frame can hold and still be dark.
    at_the_floor = math.floor(((1 << bits) - 1) * 0.03)
    frame = np.full((8, 8), at_the_floor, dtype=np.uint16)
    drawn = _drawn_from(monkeypatch, scope, [frame])

    still = scope.imaging.capture_still(LED0, frames_summed=3, timeout_s=5.0, force_to_8bit=False)

    assert still.record.dark is False, 'three frames at the floor sum past it'
    assert len(drawn) == 3, f'a sum takes its frames as they come; drew {len(drawn)}'


def test_a_sum_that_clips_its_container_is_saturated_where_it_clips(sim_scope, monkeypatch):
    """No frame is near its own full scale, and half of each is bright enough
    for the total to pass the 16 bits a sum is stored in: those pixels lost
    their counts, so the record says half the image is saturated."""
    scope = sim_scope
    scope.camera.set_image_mode(ImageMode.SCIENTIFIC)
    bits = _settled_under(scope, LED0)
    bright = math.floor(((1 << bits) - 1) * 0.9)
    frame = np.full((8, 8), 10, dtype=np.uint16)
    frame[:, :4] = bright
    _drawn_from(monkeypatch, scope, [frame])
    clipping = math.ceil(65536 / bright)

    taken = {
        count: scope.imaging.capture_still(
            LED0,
            frames_summed=count,
            measure_saturation=True,
            force_to_8bit=False,
            timeout_s=5.0,
        )
        for count in (3, clipping)
    }

    assert int(taken[clipping].image.max()) == 65535, 'the total reached the container'
    assert {n: still.record.saturated_fraction for n, still in taken.items()} == {
        3: 0.0,
        clipping: 0.5,
    }


def test_one_blown_frame_of_a_sum_is_saturated(sim_scope, monkeypatch):
    """The pixels a blown frame lost stay lost in a total well under its
    ceiling, so the sum is as saturated as its most saturated frame."""
    scope = sim_scope
    _settled_under(scope, LED0)
    _drawn_from(monkeypatch, scope, [_CLEAN, _BLOWN, _CLEAN])

    record = scope.imaging.capture_still(
        LED0, frames_summed=3, measure_saturation=True, force_to_8bit=False, timeout_s=5.0
    ).record

    assert (record.saturated_fraction, record.blown) == (1.0, True)


def test_a_single_frame_at_the_floor_is_dark(sim_scope, monkeypatch):
    """The other side of the sum's case: one frame at the floor is dark."""
    scope = sim_scope
    bits = _settled_under(scope, LED0)
    at_the_floor = math.floor(((1 << bits) - 1) * 0.03)
    _drawn_from(monkeypatch, scope, [np.full((8, 8), at_the_floor, dtype=np.uint16)])

    still = scope.imaging.capture_still(timeout_s=1.0, force_to_8bit=False)

    assert still.record.dark is True


def test_the_measures_count_the_pixels_their_fractions_name():
    """At every depth a frame has, the saturated and lit counts are those of
    the fractional thresholds, over every value the depth holds, compared
    as integers."""
    wrong = []
    for bits in range(1, 17):
        full = (1 << bits) - 1
        for dtype in (np.uint8, np.uint16) if bits <= 8 else (np.uint16,):
            every = np.arange(full + 1, dtype=dtype)
            saturated = (
                np.count_nonzero(every >= full * ImagingAPI._SATURATION_NEAR_MAX_FRACTION)
                / every.size
            )
            lit = np.count_nonzero(every > full * ImagingAPI._DARK_FLOOR_FRACTION) / every.size
            got = (
                ImagingAPI.saturated_fraction(every, bits),
                ImagingAPI._lit_fraction(every, bits),
            )
            if got != (saturated, lit):
                wrong.append((bits, dtype.__name__, got, (saturated, lit)))
    assert wrong == [], wrong


def test_a_kept_blown_frame_is_on_its_record_and_not_told(sim_scope, monkeypatch, caplog):
    """The capture records a blown frame and leaves the telling to whoever
    took it: a run once per step, a still once."""
    frames_carrying(monkeypatch, sim_scope._camera_driver, lambda: _BLOWN)

    with caplog.at_level(logging.WARNING):
        record = sim_scope.imaging.capture_still(measure_saturation=True).record
    assert (record.saturated_fraction, record.blown) == (1.0, True)
    told = [line for line in caplog.messages if 'saturated' in line]
    assert told == [], told


def test_a_capture_that_does_not_ask_records_no_saturation(sim_scope, monkeypatch):
    frames_carrying(monkeypatch, sim_scope._camera_driver, lambda: _BLOWN)

    record = sim_scope.imaging.capture_still().record
    assert (record.saturated_fraction, record.blown) == (None, None)
