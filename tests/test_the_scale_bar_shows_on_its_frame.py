# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The scale bar shows on the frame it is drawn on: its colour is the frame's.

``image_utils.add_scale_bar`` draws the bar black where the frame inside the
bar's box is bright and white where it is dark, so the bar is seen on whatever
it is drawn over and every capture of one frame gets one bar, whoever made it.
Bright is a mean at or above half the white the frame is shown at, which for a
sum is one frame's white: a sum is rendered and recorded against it. A white
bar is the frame's stored full scale, so it is full white in the file.

A black bar is drawn too: the bar's geometry is a mask apart from its value,
so a value of 0 still lands (an empty mask once left the black bar undrawn).

The label is readable at any binning: never smaller than the recording
timestamp's text unless the frame cannot hold it, and only the pixels its
text covers at least half are written.

Scale-bar rendering is pure numpy/cv2, so the draw's tests run without the
Kivy app; they need a scale, which the scale_capabilities fixture supplies.
The capture's test runs on the simulated scope, no GUI, so the colour is the
API's.

Whether the bar is drawn is the Session's setting, and it cannot change while
a run, a diagnostic, a home or a recording holds the scope.
"""

from __future__ import annotations

import cv2
import numpy as np
import pytest

import _lumascope.modules.image_utils as image_utils
from _lumascope.modules.exceptions import HardwareCommandRefusedError
from tests.objective_records import objective
from tests.protocol_drives import run_identity
from tests.scope_fakes import bind_settings_like_a_session

_OBJECTIVE = objective(focal_length_mm=10.0, magnification=20)


_OPTICS = None


@pytest.fixture
def _scale(scale_capabilities):
    """The draw's tests draw a scale bar, which needs a known pixel size."""
    global _OPTICS
    _OPTICS = scale_capabilities
    yield
    _OPTICS = None


def _add(image, *, frames_summed=1, frame_bits=8):
    image_utils._scale_bar_cache = {}  # module-global cache; isolate each call
    return image_utils.add_scale_bar(
        image=image,
        objective=_OBJECTIVE,
        binning_size=1,
        frames_summed=frames_summed,
        frame_bits=frame_bits,
        white_bits=frame_bits,
        capabilities=_OPTICS,
    )


def _bar_pixels(shape, dtype, *, frames_summed=1, frame_bits=8):
    """Where the bar and its text land on such a frame: a white bar on a black one."""
    black = np.zeros(shape, dtype=dtype)
    return _add(black, frames_summed=frames_summed, frame_bits=frame_bits) != 0


def _bar_value(image, *, frames_summed=1, frame_bits=8):
    """The one value the bar was drawn in on ``image``."""
    drawn = _add(image, frames_summed=frames_summed, frame_bits=frame_bits)
    bar = _bar_pixels(image.shape, image.dtype, frames_summed=frames_summed, frame_bits=frame_bits)
    values = np.unique(drawn[bar])
    assert len(values) == 1, f'the bar was drawn in {values}, not one value'
    return int(values[0])


@pytest.mark.usefixtures('_scale')
def test_a_bright_frame_gets_a_black_bar_and_a_dark_one_a_white_bar():
    bright = np.full((400, 400), 200, dtype=np.uint8)
    dark = np.full((400, 400), 50, dtype=np.uint8)

    assert _bar_value(bright) == 0
    assert _bar_value(dark) == 255


@pytest.mark.usefixtures('_scale')
def test_a_frame_is_bright_by_half_its_own_white():
    """A 12-bit frame in a 16-bit array: 3000 is bright, 1500 dark, its white 4095."""
    assert _bar_value(np.full((400, 400), 3000, dtype=np.uint16), frame_bits=12) == 0
    assert _bar_value(np.full((400, 400), 1500, dtype=np.uint16), frame_bits=12) == 4095


@pytest.mark.usefixtures('_scale')
def test_a_sum_is_bright_by_one_frames_white_and_white_at_its_own_full_scale():
    """Four 12-bit frames summed: 5000 is past one frame's white, so shown white and given a black bar."""
    assert (
        _bar_value(np.full((400, 400), 5000, dtype=np.uint16), frames_summed=4, frame_bits=12) == 0
    )
    # Dark, the bar is the sum's full scale (14 bits), full white in its file.
    assert (
        _bar_value(np.full((400, 400), 1000, dtype=np.uint16), frames_summed=4, frame_bits=12)
        == 16383
    )
    # Sixteen 12-bit frames reach the 16-bit container.
    assert (
        _bar_value(np.zeros((400, 400), dtype=np.uint16), frames_summed=16, frame_bits=12) == 65535
    )


@pytest.mark.usefixtures('_scale')
def test_the_colour_is_chosen_from_what_is_under_the_bar_not_the_whole_frame():
    """A dim frame bright under the bar gets black; a bright one dark under the bar gets white."""
    under = _bar_pixels((400, 400), np.uint8)
    rows = np.flatnonzero(under.any(axis=1))
    cols = np.flatnonzero(under.any(axis=0))
    box = (slice(rows[0], rows[-1] + 1), slice(cols[0], cols[-1] + 1))

    dim_with_a_bright_patch = np.full((400, 400), 20, dtype=np.uint8)
    dim_with_a_bright_patch[box] = 240
    bright_with_a_dark_patch = np.full((400, 400), 240, dtype=np.uint8)
    bright_with_a_dark_patch[box] = 20

    assert _bar_value(dim_with_a_bright_patch) == 0
    assert _bar_value(bright_with_a_dark_patch) == 255


@pytest.mark.usefixtures('_scale')
def test_the_bar_is_at_the_bottom_right_of_the_picture_with_its_text_above_it():
    """A frame's row 0 is the top of the picture, so the bottom is its last rows."""
    drawn = _bar_pixels((400, 400), np.uint8)
    rows = np.flatnonzero(drawn.any(axis=1))
    cols = np.flatnonzero(drawn.any(axis=0))
    # The bar is the row drawn widest; its text is the rows above it.
    bar_row = int(np.argmax(drawn.sum(axis=1)))

    assert rows[-1] >= 400 * 0.9 and cols[0] >= 200, (rows[[0, -1]], cols[[0, -1]])
    assert rows[0] < bar_row <= rows[-1], (rows[[0, -1]], bar_row)
    assert drawn[rows[0] : bar_row - 3].any(), 'no text above the bar'


@pytest.mark.usefixtures('_scale')
def test_a_black_bar_is_drawn():
    image = np.full((400, 400), 200, dtype=np.uint8)
    # A black bar introduces a run of 0-valued pixels on a frame with none.
    assert (_add(image) == 0).sum() > 20


@pytest.mark.usefixtures('_scale')
def test_the_bar_is_drawn_on_a_copy_of_a_read_only_frame():
    # A camera's delivered frame is read-only and shared with every other
    # consumer: the bar is drawn on a copy, and the frame keeps its pixels.
    image = np.zeros((400, 400), dtype=np.uint8)
    image.flags.writeable = False

    result = _add(image)

    assert (result == 255).any(), 'no bar was drawn'
    assert not image.any(), 'the frame the bar was drawn from was changed'


@pytest.mark.parametrize(
    ('pattern', 'bar_is_black'),
    [('white', True), ('black', False)],
)
def test_a_capture_draws_the_bar_its_frame_needs_with_no_gui(sim_scope, pattern, bar_is_black):
    """Through the API alone, a white frame's bar is black and a black frame's bar is white."""
    bind_settings_like_a_session(sim_scope, scale_bar={'enabled': True})
    # The pattern is the scene, set while the stream is stopped: a frame
    # already in the pipeline when it is written still shows the specimen,
    # and a capture may take it (``grab_new_capture``), so every frame the
    # capture can take is one the restarted stream numbered.
    sim_scope.imaging.disable_streaming()
    sim_scope._camera_driver.set_test_pattern(enabled=True, pattern=pattern)
    sim_scope.imaging.enable_streaming()

    image = sim_scope.imaging.capture_image(force_to_8bit=True)

    frame_value = 255 if pattern == 'white' else 0
    bar = image != frame_value
    assert bar.sum() > 20, 'no bar was drawn'
    bar_value = 0 if bar_is_black else 255
    stray = bar & (image != bar_value)
    values, counts = np.unique(image[bar], return_counts=True)
    rows, columns = np.nonzero(stray)
    assert not stray.any(), (
        f'the bar is not all {bar_value}: values off the frame and their counts '
        f'{dict(zip(values.tolist(), counts.tolist(), strict=True))}; the stray ones in rows '
        f'{rows.min()}-{rows.max()}, columns {columns.min()}-{columns.max()} of '
        f'{image.shape}; the frame mean {image.mean():.2f}'
    )


@pytest.mark.parametrize('kind', ['protocol', 'diagnostic', 'recording', 'home'])
def test_the_setting_is_refused_while_the_scope_is_held(sim_session, kind):
    """A run's stills, a diagnostic's and a recording's live view keep the bar they started under."""
    before = sim_session.scale_bar_enabled
    held = sim_session._activity_claim.try_claim(
        kind, run=run_identity() if kind == 'protocol' else None
    )
    try:
        with pytest.raises(HardwareCommandRefusedError) as refused:
            sim_session.set_scale_bar_enabled(not before)
        # The setting it already has is no change, and is admitted.
        sim_session.set_scale_bar_enabled(before)
    finally:
        held.release()
    assert (refused.value.reason, refused.value.holder) == ('scope_held', kind)
    assert sim_session.scale_bar_enabled is before
    sim_session.set_scale_bar_enabled(not before)
    assert sim_session.scale_bar_enabled is (not before)


@pytest.mark.usefixtures('_scale')
def test_a_frame_drawn_while_another_shape_takes_the_cache_gets_its_own_bar():
    """The cache slot is read once: a frame keeps the mask it checked, whoever replaces the slot.

    Kivy's display thread and a capture draw at once; a thread that replaced
    the slot between this draw's check and its read once handed this frame
    the other shape's mask (an IndexError) or another objective's (a bar of
    the wrong length).
    """
    small = np.zeros((300, 500), dtype=np.uint8)
    large = np.zeros((400, 400), dtype=np.uint8)
    expected = _add(large)
    _add(small)
    other_shapes_slot = image_utils._scale_bar_cache
    _add(large)

    class _ReplacedAsItIsChecked(dict):
        # a stand-in by design: the other thread's write, placed between this
        # draw's check of the slot and anything it reads after
        def get(self, key, default=None):
            image_utils._scale_bar_cache = other_shapes_slot
            return super().get(key, default)

    image_utils._scale_bar_cache = _ReplacedAsItIsChecked(image_utils._scale_bar_cache)
    try:
        drawn = image_utils.add_scale_bar(
            image=large,
            objective=_OBJECTIVE,
            binning_size=1,
            frames_summed=1,
            frame_bits=8,
            white_bits=8,
            capabilities=_OPTICS,
        )
    finally:
        image_utils._scale_bar_cache = {}

    assert np.array_equal(drawn, expected)


@pytest.mark.usefixtures('_scale')
@pytest.mark.parametrize(
    ('shape', 'dtype', 'frames_summed', 'frame_bits'),
    [((400, 400), np.uint8, 1, 8), ((400, 400, 3), np.uint8, 1, 8), ((400, 400), np.uint16, 4, 12)],
    ids=['mono', 'colour', 'summed'],
)
def test_the_bar_changes_its_pixels_and_no_others(shape, dtype, frames_summed, frame_bits):
    """Every channel of every bar pixel is the bar's value, and every pixel off it is the frame's."""
    rng = np.random.default_rng(0)
    image = rng.integers(0, 40, size=shape).astype(dtype)
    bar = _bar_pixels(shape, dtype, frames_summed=frames_summed, frame_bits=frame_bits)
    value = _bar_value(image, frames_summed=frames_summed, frame_bits=frame_bits)

    drawn = _add(image, frames_summed=frames_summed, frame_bits=frame_bits)

    assert (drawn[bar] == value).all()
    assert np.array_equal(drawn[~bar], image[~bar])


@pytest.mark.parametrize('enabled', [True, False])
def test_a_window_is_given_the_bar_a_capture_of_its_frame_carries(sim_scope, enabled):
    """``pixels_with_scale_bar`` is the buffered read's drawing of the same frame, read-only, the frame unchanged.

    Off, it is the frame's own pixels.
    """
    bind_settings_like_a_session(sim_scope, scale_bar={'enabled': enabled})
    sim_scope._camera_driver.set_test_pattern(enabled=True, pattern='black')
    # A capture waits for a frame, so the buffer holds one after it.
    sim_scope.imaging.capture_image(force_to_8bit=False)
    buffered, frame = sim_scope.imaging.buffered_image(force_to_8bit=False)
    before = frame.image.copy()

    pixels = sim_scope.imaging.pixels_with_scale_bar(frame)

    assert not pixels.flags.writeable
    assert np.array_equal(frame.image, before)
    if enabled:
        assert np.array_equal(pixels, buffered)
        assert not np.array_equal(pixels, frame.image), 'no bar was drawn'
    else:
        assert pixels is frame.image


# The simulated LS850's frame at 20x: 1900 px unbinned, 474 at 4x4, where the
# bar is 83 px. The label's text for it.
_LS850_LABEL = '125um, 20x'
# add_timestamp's font floor: the label is never drawn smaller.
_TIMESTAMP_FONT = 0.75


def _drawn_on_the_ls850_at_20x(sim_scope, shape, binning):
    """Where the bar and its label land on a black 12-bit frame of ``shape`` at ``binning``."""
    return _drawn_on_the_ls850(sim_scope, shape, binning, '20x Oly')


def _drawn_on_the_ls850(sim_scope, shape, binning, objective_id):
    """Where the bar and its label land on a black 12-bit frame of ``shape`` at ``binning`` through ``objective_id``."""
    image_utils._scale_bar_cache = {}  # module-global cache; isolate each call
    drawn = image_utils.add_scale_bar(
        image=np.zeros(shape, dtype=np.uint16),
        objective=objective(objective_id),
        binning_size=binning,
        frames_summed=1,
        frame_bits=12,
        white_bits=12,
        capabilities=sim_scope.capabilities,
    )
    return drawn != 0


def _bar_and_label(drawn):
    """(the bar's columns, the label's pixels): the bar is the rows drawn widest, the label every row above them."""
    widths = drawn.sum(axis=1)
    bar_rows = np.flatnonzero(widths == widths.max())
    return np.flatnonzero(drawn[bar_rows[0]]), drawn[: bar_rows[0]]


def _cropped(pixels):
    rows = np.flatnonzero(pixels.any(axis=1))
    cols = np.flatnonzero(pixels.any(axis=0))
    return pixels[rows[0] : rows[-1] + 1, cols[0] : cols[-1] + 1]


def _the_font_draws(text, font_scale):
    """``text`` as the font draws it at ``font_scale``: the pixels its antialiased strokes cover at least half."""
    return _cropped(_drawn_from_column_2(text, font_scale))


def _ink_starts_after_the_origin(text, font_scale):
    """How many columns right of where the text is drawn from its first stroke lies (the glyph's left bearing)."""
    return int(np.flatnonzero(_drawn_from_column_2(text, font_scale).any(axis=0))[0]) - 2


def _drawn_from_column_2(text, font_scale):
    (width, height), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)
    canvas = np.zeros((height + baseline + 4, width + 4), dtype=np.uint8)
    cv2.putText(
        canvas, text, (2, height + 2), cv2.FONT_HERSHEY_SIMPLEX, font_scale, 255, 1, cv2.LINE_AA
    )
    return canvas >= 128


def test_a_binned_frames_label_is_the_timestamps_size_with_strokes_as_the_font_draws_them(
    sim_scope,
):
    """At 4x4 the label is drawn at the timestamp's font, not shrunk to its 83 px bar, and without a fringe.

    Shrunk to fit the bar, the 4x4 label was about 10 px tall, and every
    pixel its antialiased edge touched was written at full value: shown 4x
    in the window, its glyphs closed up and could not be read.
    """
    _, label = _bar_and_label(_drawn_on_the_ls850_at_20x(sim_scope, (474, 474), binning=4))

    assert np.array_equal(_cropped(label), _the_font_draws(_LS850_LABEL, _TIMESTAMP_FONT))


def test_a_label_wider_than_its_bar_ends_where_the_bar_ends(sim_scope):
    """The 4x4 label, about twice its bar's width, runs left from the bar's end, inside the frame."""
    bar_cols, label = _bar_and_label(_drawn_on_the_ls850_at_20x(sim_scope, (474, 474), binning=4))
    label_cols = np.flatnonzero(label.any(axis=0))

    assert label_cols[-1] <= bar_cols[-1], (label_cols[[0, -1]], bar_cols[[0, -1]])
    assert label_cols[0] < bar_cols[0], 'the label is no wider than its bar here'


def test_an_unbinned_label_keeps_its_font_and_starts_where_its_bar_starts(sim_scope):
    """Unbinned, the label already fits its bar at the frame's own font (0.95 at 1900 px), and stays so."""
    bar_cols, label = _bar_and_label(_drawn_on_the_ls850_at_20x(sim_scope, (1900, 1900), binning=1))
    label_cols = np.flatnonzero(label.any(axis=0))

    font = 1900 / 2000

    assert np.array_equal(_cropped(label), _the_font_draws(_LS850_LABEL, font))
    assert label_cols[0] == bar_cols[0] + _ink_starts_after_the_origin(_LS850_LABEL, font)


def test_a_label_names_its_length_and_magnification_in_their_shortest_form(sim_scope):
    """A fractional length or magnification keeps its decimals, and a whole one has none.

    The label is burned into the saved pixels; 2.3.0 drew "125um, 20x", and
    the length's numpy float drew "125.0um". The unbinned 20x label is pinned
    by the test above; here a 1.25x objective's whole length and a 100x
    objective's fractional one, on frames where the label fits at the frame's
    own font.
    """
    for objective_id, side, label_text in (
        ('1.25x Oly', 1900, '2000um, 1.25x'),
        ('100x U Plan Oly', 950, '12.5um, 100x'),
    ):
        _, label = _bar_and_label(_drawn_on_the_ls850(sim_scope, (side, side), 1, objective_id))
        font = max(_TIMESTAMP_FONT, side / 2000)

        assert np.array_equal(_cropped(label), _the_font_draws(label_text, font)), objective_id


def test_on_a_frame_too_short_for_the_timestamps_font_the_label_shrinks_whole(sim_scope):
    """A frame a few rows taller than its bar gets a smaller label, whole, not the 0.75 label cut at the top.

    The camera can be set to a frame this short (its smallest frame is its
    alignment step).
    """
    _, label = _bar_and_label(_drawn_on_the_ls850_at_20x(sim_scope, (16, 474), binning=4))
    drawn_label = _cropped(label)
    # The fonts the label can be drawn at: the timestamp's, then each three-quarters of the last.
    fonts = [_TIMESTAMP_FONT * 0.75**step for step in range(8)]

    assert any(
        np.array_equal(drawn_label, _the_font_draws(_LS850_LABEL, font)) for font in fonts
    ), f'the label is no font of {fonts} drawn whole: {drawn_label.shape}'


def test_a_frame_of_one_shape_at_another_binning_gets_its_own_bars_length(sim_scope):
    """The cached bar is keyed by the pixel size: one frame shape at two binnings draws two bar lengths.

    The binning sets the pixel size, so a frame of the shape the cache holds,
    drawn at another binning, needs another bar; a key without the pixel
    size would hand it the cached one.
    """
    image_utils._scale_bar_cache = {}

    def bar_length(binning):
        drawn = image_utils.add_scale_bar(
            image=np.zeros((474, 474), dtype=np.uint16),
            objective=objective('20x Oly'),
            binning_size=binning,
            frames_summed=1,
            frame_bits=12,
            white_bits=12,
            capabilities=sim_scope.capabilities,
        )
        bar_cols, _ = _bar_and_label(drawn != 0)
        return len(bar_cols)

    try:
        assert bar_length(4) != bar_length(1)
    finally:
        image_utils._scale_bar_cache = {}
