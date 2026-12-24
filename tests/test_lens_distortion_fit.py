"""The lens-distortion instrument gives a known lens back, and says so when it cannot.

The instrument (``tests/capability/lens_instrument.py``) is the measure the
stitch's lens correction (#838, #860) is planned from: its shipped values,
and whether a stitch may trust its own, are read off it. Each case here cuts
tiles or a ruling through a lens the test chose.
"""

import numpy as np
import pytest

from tests.capability import lens_instrument as li

LENS = li.Correction(-0.0035, -6.0, 73.0)
UM_PER_PX = 0.75


def _measured(**scene):
    tiles = li.synthetic_tiles(scene.pop('lens', LENS), um_per_px=UM_PER_PX, **scene)
    seams = li.match(tiles)
    return tiles, seams, li.measure(seams, tiles.stage_px, tiles.frame)


@pytest.fixture(scope='module')
def ten_percent():
    return _measured(overlap=0.1)


def _centre_off(correction, lens=LENS):
    return float(np.hypot(*(correction.centre - lens.centre)))


@pytest.mark.slow
def test_tiles_through_a_known_lens_give_the_lens_and_the_scale_back(ten_percent):
    """At 50 %, and at 10 % to a looser tolerance: k, the centre 73 px off the middle, um per pixel."""
    for (tiles, _seams, measured), k_within, centre_within in (
        (_measured(overlap=0.5, grid=2), 0.00002, 3.0),
        (ten_percent, 0.00005, 6.0),
    ):
        assert measured.trusted, measured.why
        found = measured.fit.correction
        assert found.k == pytest.approx(LENS.k, abs=k_within), tiles.name
        assert _centre_off(found) < centre_within, (tiles.name, found)
        assert li.stage_scale(tiles, measured)['um_per_px'] == pytest.approx(UM_PER_PX, rel=2e-4)


@pytest.mark.slow
def test_a_tile_s_own_yaw_and_magnification_are_not_read_as_the_lens():
    """Each alone, past what the fit expects of it: the lens is as it was, and the tiles carry it."""
    for name, scene in (
        ('yaw_rad', {'yaw_sd_deg': 0.05}),
        ('magnification', {'yaw_sd_deg': 0.0, 'magnification_sd': 3e-4}),
    ):
        tiles = li.synthetic_tiles(LENS, grid=2, **scene)

        fit = li.fit_seams(li.match(tiles), tiles.stage_px, tiles.frame)

        whole = li.whole_seams(tiles.stage_px, tiles.frame)
        assert li.bend_between(fit.correction, LENS, whole, tiles.frame) < 0.3, name
        assert np.median(np.abs(fit.residuals_px)) < 0.1, name
        assert np.ptp(getattr(fit, name)) > 2e-4, name


@pytest.mark.slow
def test_false_matches_do_not_move_the_lens(ten_percent):
    """One patch in ten matched 10 px off, as a repeating pattern gives."""
    tiles, seams, _ = ten_percent
    rng = np.random.default_rng(0)
    false = [
        li.Seam(s.first, s.second, s.p, s.q + 10.0 * (rng.random((len(s.q), 1)) < 0.1))
        for s in seams
    ]

    fit = li.fit_seams(false, tiles.stage_px, tiles.frame)

    whole = li.whole_seams(tiles.stage_px, tiles.frame)
    assert li.bend_between(fit.correction, LENS, whole, tiles.frame) < 0.1


@pytest.mark.slow
def test_a_tilted_slide_moves_the_centre_and_the_tilt_term_puts_it_back():
    """The scale slopes 0.05 % per half width; the fit without the term is shown off by it."""
    tiles = li.synthetic_tiles(LENS, grid=2, overlap=0.5, tilt=(3e-4, -4e-4))
    seams = li.match(tiles)

    tilted = li.fit_seams(seams, tiles.stage_px, tiles.frame, with_tilt=True)
    without = li.fit_seams(seams, tiles.stage_px, tiles.frame)

    assert _centre_off(tilted.correction) < 5
    assert _centre_off(without.correction) > 15
    assert tilted.tilt == pytest.approx([3e-4, -4e-4], rel=0.2)


@pytest.mark.slow
def test_no_bend_measures_none_and_pincushion_measures_negative(ten_percent):
    _, _, straight = _measured(lens=li.UNCORRECTED, grid=2)

    assert abs(straight.fit.correction.k) < 0.0001
    assert ten_percent[2].fit.correction.k < -0.003


@pytest.mark.slow
def test_too_little_to_match_is_said_and_the_shipped_value_is_kept(ten_percent):
    """A field with nothing in it, and one seam with content at one end: no value from either."""
    tiles, seams, _ = ten_percent
    shipped = li.Correction(-0.0030, 1.0, 2.0)
    one_end = li.thinned(seams, 'one seam, one end')
    assert len(one_end) == 1, 'the case holds a match, or it is the empty field again'

    for measured in (
        _measured(content='nothing', grid=2)[2],
        li.measure(one_end, tiles.stage_px, tiles.frame),
    ):
        assert measured.fit is None
        assert measured.why.startswith('not enough to measure')
        assert li.judge(LENS, measured) is None
        assert li.choose(measured, shipped) == (shipped, 'shipped')


@pytest.mark.slow
def test_a_fit_known_too_poorly_may_not_judge_and_is_not_chosen(ten_percent):
    """Enough seams, but 25 patches among them: a value is given and not trusted."""
    tiles, seams, whole = ten_percent
    # A pixel of matching noise, a real plate's.
    rng = np.random.default_rng(0)
    noisy = [
        li.Seam(s.first, s.second, s.p, s.q + rng.normal(0, 1, s.q.shape))
        for s in li.thinned(seams, '25 patches')
    ]
    assert len(noisy) >= li.SEAMS_MIN

    measured = li.measure(noisy, tiles.stage_px, tiles.frame)

    assert measured.fit is not None
    assert measured.own_error_px >= li.OWN_ERROR_MAX_PX
    assert li.judge(LENS, measured) is None
    assert li.choose(measured, LENS) == (LENS, 'shipped')
    assert li.choose(whole, LENS) == (whole.fit.correction, 'measured')


@pytest.mark.slow
def test_the_judge_fails_a_wrong_k_and_passes_the_right_one_under_noise():
    """The noise alone leaves both past the mark, so the raw bend left would fail both."""
    tiles, seams, measured = _measured(overlap=0.1, grain_px=8, noise=14)
    wrong = li.Correction(-0.0025, LENS.cx, LENS.cy)

    raw = [li.bend_left(value, seams, tiles.frame)[1] for value in (LENS, wrong)]

    assert min(raw) > li.MARK_PX
    assert li.judge(LENS, measured) < li.MARK_PX
    assert li.judge(wrong, measured) > li.MARK_PX


@pytest.mark.slow
def test_one_lens_at_two_binnings_has_one_k_in_the_image_plane():
    k = []
    for binning in (1, 2):
        tiles, _, measured = _measured(overlap=0.5, grid=2, binning=binning)
        assert _centre_off(measured.fit.correction) < 5, (
            'the centre is at binning 1 whatever the frame'
        )
        k.append(li.image_plane_k(measured.fit.correction.k, tiles.frame[0], pitch_um=2.0))

    assert k[1] == pytest.approx(k[0], rel=0.02)
    # 1900 px of 2 um: the half width is 1.9 mm.
    assert k[0] == pytest.approx(LENS.k / 1.9**2, rel=0.02)


@pytest.mark.slow
def test_a_ruling_in_x_and_y_gives_the_lens_and_the_scale_back():
    """Coarse and fine, each still turned its own way; every line's spacing is the scale."""
    for period in (13.4, 72.0):
        stills = [
            li.ruling_edges(
                li.synthetic_ruling(
                    LENS, period=period, rotation_deg=turn, lines_along_y=along_y, noise=4
                )
            )
            for along_y, turn in ((True, 0.35), (False, -1.5))
        ]

        assert [s.lines_along_y for s in stills] == [True, False]
        for fit in (li.fit_ruling(stills), *(li.fit_ruling([s]) for s in stills)):
            assert fit.correction.k == pytest.approx(LENS.k, abs=0.00006), period
            assert _centre_off(fit.correction) < 4, (period, fit)
            assert fit.period_px == pytest.approx([period] * len(fit.period_px), rel=2e-4)


@pytest.mark.slow
def test_a_tilted_plate_is_told_from_the_lens_only_by_the_two_directions_together():
    stills = [
        li.ruling_edges(li.synthetic_ruling(LENS, lines_along_y=along_y, tilt=(4e-4, -4e-4)))
        for along_y in (True, False)
    ]

    assert _centre_off(li.fit_ruling(stills).correction) > 10
    assert _centre_off(li.fit_ruling(stills, with_tilt=True).correction) < 4


@pytest.mark.slow
def test_a_mark_on_the_plate_does_not_renumber_the_lines_after_it():
    """A mark midway across bars of the middle row: each row still counts as many lines as a clean one."""
    clean = li.synthetic_ruling(LENS, period=72.0)
    marked = clean.copy()
    for x in range(400, 1500, 90):
        marked[930:970, x : x + 12] = 255 - clean[930:970, x : x + 12]

    def lines_in_each_row(image):
        found = li.ruling_edges(image)
        return {
            (y, edge): int(np.ptp(found.line[(found.along == y) & (found.rising == edge)]))
            for y in np.unique(found.along)
            for edge in (True, False)
        }

    assert lines_in_each_row(marked) == lines_in_each_row(clean)
    assert _centre_off(li.fit_ruling([li.ruling_edges(marked)]).correction) < 5
