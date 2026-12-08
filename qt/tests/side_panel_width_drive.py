# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""Every page of both side panels fits the panel's width: nothing is cut at its right edge.

Run from an installation's root (``qt.testing.make_installation``), with no
PYTHONPATH:

    python -m qt.tests.side_panel_width_drive

It starts the real host (``lumaviewpro_qt.main``) on the simulator and, once
the start has finished, opens each left section in turn, each tool of a
section that is itself an accordion (Post Processing's), and each channel's
drawer on the right, and reads every scroll area shown: the width its
content needs against the width its viewport gives it, a vertical scroll bar
that takes room (one that is not an overlay, as on Windows) counted as
there. Then it closes. It prints, on one line after the mark, what it read.
"""

from __future__ import annotations

import dataclasses
import json
import sys
from collections.abc import Callable

import lumaviewpro_qt
from qt.testing import start_host_here

REPORT_MARK = 'SIDE_PANEL_WIDTH_REPORT '

_report: dict = {'pages': [], 'over': []}


@dataclasses.dataclass
class _Page:
    """One page to open and read: ``open`` shows it, ``ready`` says it is drawn."""

    name: str
    open: Callable[[], None]
    ready: Callable[[], bool] = lambda: True
    right: bool = False
    # A left section whose tools, if it is an accordion itself, are pages too.
    section: bool = False


def _measure(side_panel, page: str) -> None:
    """Record ``page`` measured, and each scroll area shown in ``side_panel`` whose content is wider than its room."""
    from PySide6.QtWidgets import QScrollArea, QStyle

    areas = 0
    for area in side_panel.findChildren(QScrollArea):
        content = area.widget()
        if content is None or not area.isVisible():
            continue
        areas += 1
        need = max(content.minimumSizeHint().width(), content.minimumWidth())
        overlay = area.style().styleHint(QStyle.StyleHint.SH_ScrollBar_Transient, None, area)
        bar = 0 if overlay else area.verticalScrollBar().sizeHint().width()
        room = area.maximumViewportSize().width() - bar
        if need > room:
            _report['over'].append({'page': page, 'need': need, 'room': room})
    _report['pages'].append([page, areas])


def _drive(host, arguments) -> None:
    from PySide6.QtWidgets import QToolBox

    from _lumascope.modules.caller import Caller, calling
    from qt.panels.illumination import IlluminationPanel
    from qt.tests.host_drive import Steps

    steps = Steps(host, _report)

    @steps.closing_on_raise
    def when_started(session) -> None:
        window = host.window
        left, right = window.centralWidget().side_panels
        sections = window._left
        channels = [record.key_name for record in session.scope.channel_identity.channels]
        illumination = next(p for p in window.panels if isinstance(p, IlluminationPanel))
        _report['sections'] = [sections.itemText(i) for i in range(sections.count())]
        _report['channels'] = channels

        def opener(box: QToolBox, index: int) -> Callable[[], None]:
            return lambda: box.setCurrentIndex(index)

        def shower(channel: str) -> Callable[[], None]:
            def show() -> None:
                with calling(Caller.GUI):
                    session.show_channel(channel)

            return show

        def drawer_open(index: int) -> Callable[[], bool]:
            # The drawer is open once the panel's redraw has checked its bar.
            return lambda: illumination._channel_buttons.checkedId() == index

        pages = [
            _Page(sections.itemText(i), opener(sections, i), section=True)
            for i in range(sections.count())
        ]
        pages += [
            _Page(f'Image Settings: {channel}', shower(channel), drawer_open(i), right=True)
            for i, channel in enumerate(channels)
        ]

        def next_page() -> None:
            if not pages:
                host.request_close()
                return
            page = pages.pop(0)
            page.open()
            steps.wait(page.ready, lambda met: steps.later(lambda: read(page, met)))

        def read(page: _Page, met: bool) -> None:
            assert met, f'{page.name} did not open'
            _measure(right if page.right else left, page.name)
            if page.section:
                inner = [
                    box
                    for box in left.findChildren(QToolBox)
                    if box is not sections and box.isVisible()
                ]
                for box in inner:
                    pages[0:0] = [
                        _Page(f'{page.name}: {box.itemText(i)}', opener(box, i))
                        for i in range(box.count())
                    ]
            steps.later(next_page)

        steps.later(next_page)

    host.run_when_started(when_started)


if __name__ == '__main__':
    lumaviewpro_qt._finish_automatically = _drive
    code = start_host_here(['--simulate', '--quit-after=0'], background=True)
    print(REPORT_MARK + json.dumps({'exit': code, **_report}))
    sys.exit(0)
