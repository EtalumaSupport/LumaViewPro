# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The Qt window's chrome is Kivy's: opened maximized over its splash, its icon, the platform's menus, and the control banner over the image's top center.

Run from an installation's root (``qt.testing.make_installation``), with no
PYTHONPATH:

    python -m qt.tests.window_chrome_drive

It starts the real host (``lumaviewpro_qt.main``) on the simulator, watching
from before the window shows whether it can be seen when its splash is first
drawn, and whether the system's window is made again, and, once
the start has finished, reads whether the window is maximized, the
bring-up view's splash, the window's icon, the color scheme the
application asks of the system, and each menu entry with its
role (macOS's application menu takes Settings... and About by role), reads the
status line with engineering mode off and on, while a named frame is
held and with the pointer over the image, takes a control session as a client would, reads the banner, takes control back and
closes. It prints, on one line after the mark, what it read.
"""

from __future__ import annotations

import json
import sys

import numpy as np
from PySide6.QtCore import QEvent, QObject
from PySide6.QtWidgets import QApplication, QLabel

import lumaviewpro_qt
from qt.testing import start_host_here

REPORT_MARK = 'WINDOW_CHROME_REPORT '

_report: dict = {}


def _shown_icon_is_kivys(window) -> bool:
    """Whether the window's icon draws as Kivy's ``data/icons/icon.png``, not the interpreter's or none."""
    from PySide6.QtGui import QIcon

    from _lumascope.lib.build_files import build_file

    shown = window.windowIcon().pixmap(64, 64).toImage()
    kivys = QIcon(build_file('data/icons/icon.png')).pixmap(64, 64).toImage()
    return not shown.isNull() and shown == kivys


def _splash_is_kivys(window) -> bool:
    """Whether the bring-up view draws Kivy's ``data/icons/etaluma_splash.png``, scaled to fit its label."""
    from PySide6.QtGui import QPixmap
    from PySide6.QtWidgets import QLabel

    from _lumascope.lib.build_files import build_file

    drawn = [
        label for label in window.bring_up_view.findChildren(QLabel) if not label.pixmap().isNull()
    ]
    if len(drawn) != 1:
        return False
    splash = QPixmap(build_file('data/icons/etaluma_splash.png'))
    shown = drawn[0].pixmap().deviceIndependentSize()
    return (
        shown.height() <= drawn[0].height()
        and abs(shown.width() / shown.height() - splash.width() / splash.height()) < 0.02
    )


class _OpeningWatch(QObject):
    """The window's opacity as its splash is first drawn, and each native window it has had."""

    def __init__(self, window) -> None:
        super().__init__(window)
        self._window = window
        self.opacity_at_first_draw: float | None = None
        self.native_windows: set[int] = set()
        QApplication.instance().installEventFilter(self)

    def eventFilter(self, receiver: QObject, event: QEvent) -> bool:
        if event.type() == QEvent.Type.Paint and receiver is self._window.bring_up_view:
            if self.opacity_at_first_draw is None:
                self.opacity_at_first_draw = self._window.windowOpacity()
            self.native_windows.add(int(self._window.winId()))
        return False


def _drive(host, arguments) -> None:
    from qt.tests.host_drive import Steps

    steps = Steps(host, _report)
    opening = _OpeningWatch(host.window)

    @steps.closing_on_raise
    def when_started(session) -> None:
        window = host.window
        _report['maximized'] = window.isMaximized()
        _report['opacity'] = [opening.opacity_at_first_draw, window.windowOpacity()]
        _report['same_native_window'] = opening.native_windows == {int(window.winId())}
        _report['splash_is_kivys'] = _splash_is_kivys(window)
        _report['menus'] = [
            f'{entry.text()}:{entry.menuRole().name}'
            for menu in window.menuBar().actions()
            for entry in menu.menu().actions()
        ]
        _report['icon_is_kivys'] = _shown_icon_is_kivys(window)
        _report['color_scheme'] = QApplication.styleHints().colorScheme().name
        banner = window.control_banner
        image = window.live_view
        canvas = window.centralWidget()
        _report['hidden_at_start'] = not banner.isVisible()
        image_size = (image.width(), image.height())
        status = window.statusBar().findChild(QLabel)
        _report['megabytes_shown_off_engineering'] = 'MB/s' in status.text()

        def held(shown: bool) -> None:
            _report['shown'] = shown
            _report['over_the_image'] = banner.parentWidget() is canvas and canvas.isAncestorOf(
                image
            )
            _report['words'] = banner.words.text()
            _report['top_center'] = (
                banner.y() == 0 and abs(banner.geometry().center().x() - canvas.width() // 2) <= 1
            )
            _report['image_kept_its_size'] = (image.width(), image.height()) == image_size
            session.take_back_control()
            steps.wait(lambda: not banner.isVisible(), ended)

        def ended(hidden: bool) -> None:
            _report['hidden_after'] = hidden
            # This drive replaces the automatic finish, so it closes the window itself.
            host.request_close(confirmed=True)

        def taken() -> bool:
            """Take control as a client does: again while a setting or file write refuses it."""
            from _lumascope.modules.exceptions import ControlSessionRefusedError

            try:
                session.take_control('a test client')
            except ControlSessionRefusedError as refused:
                if refused.reason != 'write_in_flight':
                    raise
                return False
            return True

        def megabytes_shown(shown: bool) -> None:
            _report['megabytes_shown_in_engineering'] = shown
            session.set_engineering_mode(False)
            image.show_held(
                np.zeros((8, 8), np.uint8),
                8,
                seconds=30.0,
                channel=None,
                label='the captured still',
            )
            steps.wait(lambda: 'Showing the captured still (' in status.text(), named)

        def named(shown: bool) -> None:
            _report['hold_named'] = shown
            caption = canvas.capture_caption
            _report['hold_named_over_the_image'] = (
                caption.isVisible()
                and caption.words.text() in status.text()
                and caption.y() + caption.height() <= canvas.camera_row.y()
            )
            from PySide6.QtCore import QEvent, QPointF, Qt
            from PySide6.QtGui import QMouseEvent

            middle = QPointF(image.rect().center())
            QApplication.sendEvent(
                image,
                QMouseEvent(
                    QEvent.Type.MouseMove,
                    middle,
                    QPointF(image.mapToGlobal(middle)),
                    Qt.MouseButton.NoButton,
                    Qt.MouseButton.NoButton,
                    Qt.KeyboardModifier.NoModifier,
                ),
            )
            steps.wait(lambda: ' | Plate: (' in status.text(), pointed)

        def pointed(shown: bool) -> None:
            _report['plate_shown'] = shown
            steps.wait(taken, lambda met: steps.wait(banner.isVisible, held))

        session.set_engineering_mode(True)
        steps.wait(lambda: 'MB/s' in status.text(), megabytes_shown)

    host.run_when_started(when_started)


if __name__ == '__main__':
    lumaviewpro_qt._finish_automatically = _drive
    # Without the engineering plugin, as a customer's install has none: its
    # load turns engineering mode on, and the start is read with it off.
    code = start_host_here(['--simulate', '--quit-after=0', '--no-engineering'], background=True)
    print(REPORT_MARK + json.dumps({'exit': code, **_report}))
    sys.exit(0)
