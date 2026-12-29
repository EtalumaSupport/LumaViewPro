# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The live view says at which step a frame's time went, and only of what it painted since the last reading.

``LiveView.frames_since`` answers three times for each paint a frame asked
for: the wait for the window's thread, the paint, and the hand-over to the
screen. A step that is slow shows under its own name alone, a slow spell is
not hidden by the fast frames before it, and a spell with nothing painted
has no figure. Driven by ``live_view_frame_path_drive`` in a process of its
own, from an installation of its own, in a native window: the GL live view
does not paint offscreen.
"""

import pytest

from qt.testing import drive_report, make_installation

pytestmark = [pytest.mark.slow, pytest.mark.native_windows]

REPORT_MARK = 'LIVE_VIEW_FRAME_PATH_REPORT '
_STEPS = ('wait', 'paint', 'swap')


@pytest.fixture(scope='module')
def report() -> dict:
    installation = make_installation(prefix='lvp_qt_frame_path_')
    try:
        done = installation.run_drive('live_view_frame_path_drive', str(installation.root))
        return drive_report(done, REPORT_MARK)
    finally:
        installation.remove()


def _slow_steps(report: dict, spell: str) -> list[str]:
    """The steps whose middle time in ``spell`` is over half the hold."""
    return [step for step in _STEPS if report[spell][step]['p50_ms'] > report['hold_ms'] / 2]


def test_a_slow_step_shows_under_its_own_name_alone(report):
    assert _slow_steps(report, 'healthy') == [], report
    assert _slow_steps(report, 'thread_busy') == ['wait'], report
    assert _slow_steps(report, 'paint_slow') == ['paint'], report
    assert _slow_steps(report, 'swap_blocked') == ['swap'], report


def test_a_few_slow_frames_after_many_fast_ones_read_slow(report):
    fast, slow = report['healthy'], report['paint_slow']
    assert fast['paints'] > 2 * slow['paints'], report
    assert slow['intervals']['p50'] > report['hold_ms'], report


def test_held_pictures_alone_have_a_frame_path_and_no_interval(report):
    held = report['held_only']
    assert held['paints'] > 0 and all(held[step] for step in _STEPS), report
    assert held['intervals'] == {}, report


def test_the_time_the_view_was_hidden_is_no_frames_wait(report):
    shown_again = report['hidden_then_shown']
    assert shown_again['paints'] > 0, report
    assert shown_again['wait']['max_ms'] < 1000, report


def test_the_time_no_live_frame_was_due_is_no_interval(report):
    spells = ('live_around_a_held_picture', 'live_around_hidden', 'live_around_a_freeze')
    assert all(report[spell]['intervals'] for spell in spells), report
    counted = [s for s in spells if report[s]['intervals']['max'] >= report['away_ms']]
    assert counted == [], report


def test_a_spell_with_nothing_painted_has_no_figure(report):
    nothing = report['nothing_painted']
    assert nothing == {'paints': 0, 'intervals': {}, 'wait': None, 'paint': None, 'swap': None}
