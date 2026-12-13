# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The Qt window is drawn in Kivy's colours, whatever the platform's theme.

Run from an installation's root (``qt.testing.make_installation``), with no
PYTHONPATH:

    python -m qt.tests.window_colours_drive

It starts the real host (``lumaviewpro_qt.main``) on the simulator and, once
the start has finished, draws the side panels as the window draws them and
reads the colour most of the left panel's open section and of the right panel
is drawn in, and the colour of a closed section bar and of the open one; then
opens each drop-down of every left section, in turn, and reads its open
list's ground and the lightest colour along its first row not chosen, the
row's words; then closes.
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


def _open_list_colours(combo) -> dict:
    """The open list of ``combo``: its ground beside a row not chosen, and the lightest colour along that row."""
    view = combo.view()
    image = view.viewport().grab().toImage()
    scale = image.devicePixelRatio()
    row = view.visualRect(combo.model().index(1 if combo.currentIndex() == 0 else 0, 0))
    y = int(row.center().y() * scale)
    ground = image.pixelColor(int((row.left() + 2) * scale), y)
    words = max((image.pixelColor(x, y) for x in range(image.width())), key=lambda c: c.lightness())
    return {
        'ground': [ground.red(), ground.green(), ground.blue()],
        'words': [words.red(), words.green(), words.blue()],
    }


def _drive(host, arguments) -> None:
    from PySide6.QtWidgets import QAbstractButton, QComboBox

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
        # Every drop-down a left section shows when opened, each opened in turn.
        drop_downs = []
        for index in range(sections.count()):
            title = sections.itemText(index)
            window.select_panel(title)
            drop_downs += [
                (title, combo)
                for combo in sections.widget(index).findChildren(QComboBox)
                if combo.isVisibleTo(sections.widget(index)) and combo.count() > 1
            ]
        _report['open_lists'] = []
        open_next(drop_downs)

    @steps.closing_on_raise
    def open_next(drop_downs) -> None:
        if not drop_downs:
            # This drive replaces the automatic finish, so it closes the window itself.
            host.request_close()
            return
        (title, combo), rest = drop_downs[0], drop_downs[1:]
        host.window.select_panel(title)
        combo.showPopup()

        @steps.closing_on_raise
        def read(met: bool) -> None:
            _report['open_lists'].append(
                {'section': title, 'first': combo.itemText(0), 'shown': met}
                | _open_list_colours(combo)
            )
            combo.hidePopup()
            steps.later(lambda: open_next(rest))

        steps.wait(lambda: combo.view().isVisible(), read)

    host.run_when_started(when_started)


if __name__ == '__main__':
    lumaviewpro_qt._finish_automatically = _drive
    code = start_host_here(['--simulate', '--quit-after=0'], background=True)
    print(REPORT_MARK + json.dumps({'exit': code, **_report}))
    sys.exit(0)
