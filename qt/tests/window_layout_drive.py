# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The Qt window's layout is Kivy's: the image the whole client area, two fold-tab panels and the camera row over it.

Run from an installation's root (``qt.testing.make_installation``), with no
PYTHONPATH:

    python -m qt.tests.window_layout_drive

It starts the real host (``lumaviewpro_qt.main``) on the simulator with no
engineering plugin and, once the start has finished, reads that no plugin
dock or Window menu is made, where the image, the side panels and the camera
row are, the left panel's sections, where the plate map is as XY Stage
Control and then Protocol open, and where the panels go when their tabs are
pressed, and the right one opened by the app as a go-to-step opens it;
then closes. It prints, on one line after the mark, what it read.
"""

from __future__ import annotations

import json
import sys

import lumaviewpro_qt
from qt.testing import start_host_here

REPORT_MARK = 'WINDOW_LAYOUT_REPORT '

_report: dict = {}


def _drive(host, arguments) -> None:
    from PySide6.QtWidgets import QDockWidget

    from qt.tests.host_drive import Steps

    steps = Steps(host, _report)

    @steps.closing_on_raise
    def when_started(session) -> None:
        window = host.window
        canvas = window.centralWidget()
        left, right = canvas.side_panels
        sections = window._left
        stage_map = sections._stage_map

        _report['docks'] = len(window.findChildren(QDockWidget))
        _report['window_menu'] = 'Window' in [a.text() for a in window.menuBar().actions()]
        _report['image_fills'] = window.live_view.parentWidget().geometry() == canvas.rect()
        _report['sections'] = [sections.itemText(i) for i in range(sections.count())]
        _report['open_section'] = sections.itemText(sections.currentIndex())
        _report['left_at_start'] = (left.x(), left.width(), left.height() == canvas.height())
        _report['right_at_start'] = (right.x() == canvas.width() - right.width(), right.width())
        row = canvas.camera_row
        _report['camera_row'] = (
            row.y() + row.height() == canvas.height()
            and abs(row.geometry().center().x() - canvas.width() // 2) <= 1
        )
        _report['map_shown_at_start'] = stage_map.isVisible()

        def holder_of(title: str):
            for section in sections._sections:
                if section.title == title:
                    return section.map_holder
            return None

        def map_in(title: str) -> bool:
            return stage_map.isVisible() and stage_map.parentWidget() is holder_of(title)

        # A section opened by setting its index, as the toolbox's own pick does;
        # the press on its title that leads there is not made.
        def open_section(title: str) -> None:
            index = next(i for i in range(sections.count()) if sections.itemText(i) == title)
            sections.setCurrentIndex(index)

        def xy_open() -> None:
            open_section('XY Stage Control')
            steps.later(after_xy)

        def after_xy() -> None:
            _report['map_in_xy'] = map_in('XY Stage Control')
            open_section('Protocol')
            steps.later(after_protocol)

        def after_protocol() -> None:
            _report['map_in_protocol'] = map_in('Protocol')
            left.tab.click()
            right.tab.click()
            steps.later(folded)

        def folded() -> None:
            _report['left_folded'] = left.x() + left.width() == left.tab.width()
            _report['right_folded'] = right.x() == canvas.width() - right.tab.width()
            # The app's open, as a person's go-to-step asks it: unrecorded.
            window._open_channel_panel()
            steps.later(opened_by_the_app)

        def opened_by_the_app() -> None:
            _report['right_opened_by_the_app'] = right.x() == canvas.width() - right.width()
            left.tab.click()
            steps.later(unfolded)

        def unfolded() -> None:
            _report['unfolded'] = left.x() == 0 and right.x() == canvas.width() - right.width()
            # This drive replaces the automatic finish, so it closes the window itself.
            host.request_close(confirmed=True)

        steps.later(xy_open)

    host.run_when_started(when_started)


if __name__ == '__main__':
    lumaviewpro_qt._finish_automatically = _drive
    # No engineering plugin, so the window read is the one without a plugin panel.
    code = start_host_here(['--simulate', '--quit-after=0', '--no-engineering'], background=True)
    print(REPORT_MARK + json.dumps({'exit': code, **_report}))
    sys.exit(0)
