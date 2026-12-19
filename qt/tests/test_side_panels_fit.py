# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""Every page of both side panels fits the panel's width, as every page of Kivy's does.

The drive (``side_panel_width_drive``) opens the real window on the
simulator, with the platform's own style and fonts, since a page's width is
the style's buttons, spacing and font; so it opens windows on the screen.
"""

import pytest

from qt.testing import drive_report, make_installation

pytestmark = [pytest.mark.slow, pytest.mark.native_windows]


def test_every_side_panel_page_fits_the_panels_width():
    """Each left section, each Post Processing tool and each channel's drawer: no page is wider than its room."""
    installation = make_installation(prefix='lvp_qt_width_test_')
    try:
        done = installation.run_drive('side_panel_width_drive', timeout_s=300)
        report = drive_report(done, 'SIDE_PANEL_WIDTH_REPORT ')
    finally:
        installation.remove()
    assert report['exit'] == 0 and 'raised' not in report, report
    measured = dict(report['pages'])
    # Every section and every drawer was opened and read, each with a scroll area shown.
    for name in report['sections'] + [f'Image Settings: {c}' for c in report['channels']]:
        assert measured.get(name, 0) > 0, (name, report['pages'])
    assert any(name.startswith('Post Processing: ') for name in measured), report['pages']
    over = '\n'.join(f'{o["page"]}: needs {o["need"]} px, has {o["room"]}' for o in report['over'])
    assert not report['over'], f'pages wider than their room:\n{over}'
