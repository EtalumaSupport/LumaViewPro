# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The Qt window is drawn in Kivy's colours, whatever the platform's theme.

Run from an installation's root (``qt.testing.make_installation``), with no
PYTHONPATH:

    python -m qt.tests.window_colours_drive

It starts the real host (``lumaviewpro_qt.main``) on the simulator and, once
the start has finished, draws the side panels as the window draws them and
reads the colour most of the left panel's open section and of the right panel
is drawn in, and the colour of a closed section bar and of the open one; then
closes.
It prints, on one line after the mark, what it read.
"""

from __future__ import annotations

import json
import sys

import lumaviewpro_qt
from qt.testing import start_host_here

REPORT_MARK = 'WINDOW_COLOURS_REPORT '

_report: dict = {}


def _most_drawn_colour(widget) -> list[int]:
    """The colour most of ``widget`` is drawn in, as the window draws it."""
    from collections import Counter

    image = widget.grab().toImage()
    counts = Counter(
        image.pixel(x, y) for x in range(0, image.width(), 4) for y in range(0, image.height(), 4)
    )
    rgb = counts.most_common(1)[0][0]
    return [(rgb >> 16) & 0xFF, (rgb >> 8) & 0xFF, rgb & 0xFF]


def _colour_at_right_end(bar) -> list[int]:
    """The colour drawn 5 px in from ``bar``'s right end, midway down, clear of its words."""
    image = bar.grab().toImage()
    scale = image.width() / bar.width()
    colour = image.pixelColor(int((bar.width() - 5) * scale), int(bar.height() / 2 * scale))
    return [colour.red(), colour.green(), colour.blue()]


def _drive(host, arguments) -> None:
    from PySide6.QtWidgets import QAbstractButton

    from qt.tests.host_drive import Steps

    steps = Steps(host, _report)

    @steps.closing_on_raise
    def when_started(session) -> None:
        window = host.window
        _left, right = window.centralWidget().side_panels
        sections = window._left
        bars = [
            button
            for button in sections.findChildren(QAbstractButton)
            if button.objectName() == 'qt_toolbox_toolboxbutton'
        ]
        open_index = sections.currentIndex()
        _report['left_section'] = _most_drawn_colour(sections.widget(open_index))
        _report['right_panel'] = _most_drawn_colour(right)
        _report['open_bar'] = _colour_at_right_end(bars[open_index])
        _report['closed_bar'] = _colour_at_right_end(bars[open_index + 1])
        # This drive replaces the automatic finish, so it closes the window itself.
        host.request_close()

    host.run_when_started(when_started)


if __name__ == '__main__':
    lumaviewpro_qt._finish_automatically = _drive
    code = start_host_here(['--simulate', '--quit-after=0'], background=True)
    print(REPORT_MARK + json.dumps({'exit': code, **_report}))
    sys.exit(0)
