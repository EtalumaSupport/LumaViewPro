# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""Every page of both side panels fits the panel's width, and every control in the window is as wide as what it holds.

The drive (``side_panel_width_drive``) opens the real window on the
simulator, as the platform draws it, since a page's width is its buttons,
spacing and font as drawn; so it opens windows on the screen. It
is started once for a scope with a turret and once for a Classic, with a
plugin's panel whose words are long (``_WIDE_PLUGIN``), and every test reads
what it reports.
"""

import pytest

from qt.style import BUTTON_PX
from qt.testing import drive_report, install_plugin, make_installation

pytestmark = [pytest.mark.slow, pytest.mark.native_windows]

# A panel as an outside developer describes one, saying nothing of widths: a
# choice and a label too long for one row, a number, a name, a run in a fold.
_WIDE_PLUGIN = """
from _lumascope.modules.plugins import PluginSpec
from lumascope import (
    Check, Choice, Folded, NumberField, Panel, PanelRunResult, RunButton, Tab, TextField
)

spec = PluginSpec(
    name='qt_test_wide_plugin',
    version='1.0.0',
    requires_lvp_version='>=4.0.0',
    description='Registers a panel with long words.',
)


def register(ctx):
    ctx.plugins.panels.register(
        spec,
        Panel(
            'Wide Words',
            (
                Tab(
                    'Main',
                    (
                        Choice('kind', 'Kind', ('unspecified', 'fluorescent_beads'), 'unspecified'),
                        Check('quick', 'Quick run (proves the test; not a measurement)'),
                        NumberField('n', 'Lines per mm', hint='optional'),
                        TextField('note', 'Note'),
                        RunButton('go', 'Go', lambda i: PanelRunResult('ok')),
                        Folded('More', (RunButton('one', 'Run One', lambda i: PanelRunResult('ok')),)),
                    ),
                ),
            ),
        ),
    )
"""


@pytest.fixture(scope='module', params=['LS850T', 'LS620'])
def report(request) -> dict:
    """What the drive read of one model's window, every page and dialog opened."""
    installation = make_installation(microscope=request.param, prefix='lvp_qt_width_test_')
    try:
        install_plugin(installation.root, 'qt_test_wide_plugin', _WIDE_PLUGIN)
        done = installation.run_drive('side_panel_width_drive', timeout_s=300)
        read = drive_report(done, 'SIDE_PANEL_WIDTH_REPORT ')
    finally:
        installation.remove()
    assert read['exit'] == 0 and 'raised' not in read, (read.get('raised'), read['exit'])
    return read


def test_every_side_panel_page_fits_the_panels_width(report):
    """Each left section and each channel's drawer: no page is wider than its room."""
    measured = dict(report['pages'])
    # Every section and every drawer was opened and read, each with a scroll area shown.
    for name in report['sections'] + [f'Image Settings: {c}' for c in report['channels']]:
        assert measured.get(name, 0) > 0, (name, report['pages'])
    over = '\n'.join(f'{o["page"]}: needs {o["need"]} px, has {o["room"]}' for o in report['over'])
    assert not report['over'], f'pages wider than their room:\n{over}'


def test_every_button_box_and_drop_down_is_as_wide_as_what_it_holds(report):
    """A button and a drop-down as wide as their words, none cut, buttons stacked one under another all
    as wide as the widest, a lone button centered (a dialog's Close at its right), a text box as wide as the number or name it says it
    holds, in every section, drawer and dialog."""
    assert 'Wide Words' in report['sections']
    # Every page and dialog was opened and read, each but Session, which only states facts, with a control on it.
    for name in report['sections'] + report['dialogs']:
        assert report['controls'][name] > 0 or name == 'Session', (name, report['controls'])
    # A turret's slots were read holding the catalogue's longest names.
    assert not report['slots'] or ['100x', 'M', 'Plan', 'Oly'] in report['slots'], report['slots']
    # The stacks are found as they stand on the screen; one known to be there was.
    assert ['Quality Stitch', 'Fast Preview Stitch'] in report['stacks'], report['stacks']
    misfits = '\n'.join(report['misfits'])
    assert not report['misfits'], f'controls not as wide as what they hold:\n{misfits}'


def test_every_button_in_the_window_has_one_look(report):
    """10 px beside a button's words and 5 above and below, in the panels and the dialogs alike; 6 beside
    them in the two rows with no room for more; and every one as tall as the boxes made to match it."""
    crowded = {'Home', 'Set Z', 'Set All Z', 'Save Focus', 'Go to Focus', 'To All Steps'}
    looks = {room: {words for _page, words in drawn} for room, drawn in report['looks'].items()}
    in_a_crowded_row = looks.pop('12x10', set())
    assert set(looks) == {'20x10'}, report['looks']
    # A scope with no focus motor has neither row.
    assert in_a_crowded_row <= crowded, in_a_crowded_row
    assert not looks['20x10'] & crowded, looks['20x10'] & crowded
    assert list(report['heights']) == [str(BUTTON_PX)], report['heights']


def test_the_side_panels_words_are_in_the_faces_the_window_ships(report):
    """Headers in Inter Medium and every other word in Roboto, never the platform's own font."""
    drawn = {where: sorted(faces) for where, faces in report['faces'].items()}
    assert drawn == {'headers': ['Inter 500'], 'rows': ['Roboto']}, report['faces']
