# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The homing banner is Kivy's: 'System Homing...' over the window's middle while a home holds the scope.

The banner is built over a plain widget standing where the window's client
area is, offscreen. The module enters an installation at import, so it runs
in a pytest process of its own, started by ``test_homing_banner``.
"""

import qt.testing as testing  # before the API's first import, so its logs go to the installation

_INSTALLATION = testing.make_installation(prefix='lvp_qt_homing_banner_')
testing.enter(_INSTALLATION)

import pathlib  # noqa: E402

import pytest  # noqa: E402
from PySide6.QtWidgets import QApplication, QVBoxLayout, QWidget  # noqa: E402

from qt.dispatch import install_ui_dispatcher  # noqa: E402
from qt.tests.in_process import pump_until  # noqa: E402


@pytest.fixture(scope='module')
def started():
    app = QApplication.instance() or QApplication(['test', '-platform', 'offscreen'])
    from _lumascope.modules.scope_session import ScopeSession

    try:
        with testing.isolated_session(_INSTALLATION) as session:
            install_ui_dispatcher()
            try:
                yield app, session
            finally:
                ScopeSession.set_ui_dispatcher(None)
    finally:
        _INSTALLATION.remove()


def test_a_home_shows_the_turning_banner_over_the_middle_and_its_end_hides_it(started):
    app, session = started
    from _lumascope.modules import gui_logger
    from qt.homing_banner import HomingBanner

    shown: list[str] = []
    real_display = gui_logger.display

    def display(name, value, *args, **kwargs):
        if name == 'HOMING_BANNER':
            shown.append(str(value))
        return real_display(name, value, *args, **kwargs)

    gui_logger.display = display
    holder = QWidget()
    QVBoxLayout(holder).addWidget(QWidget())
    holder.resize(900, 600)
    holder.show()
    banner = HomingBanner(session, holder)
    try:
        app.processEvents()
        assert not banner.isVisible()

        home = session.scope.motion.start_home()
        pump_until(app, banner.isVisible, 10)
        assert banner.words.text() == 'System Homing...'
        assert banner.height() == 84
        center = banner.geometry().center()
        assert abs(center.x() - holder.width() // 2) <= 1
        assert abs(center.y() - holder.height() // 2) <= 1
        holder.grab().save(
            str(pathlib.Path(__file__).resolve().parents[1] / '_shots' / 'homing_banner.png')
        )
        # The arc turns while the banner is shown.
        angle = banner._arc.angle
        pump_until(app, lambda: banner._arc.angle != angle, 2)
        # It takes no clicks: a click on it reaches what is under it.
        under = holder.childAt(center)
        assert under is not None and under is not banner and not banner.isAncestorOf(under)

        pump_until(app, home.done, 60)
        pump_until(app, lambda: not banner.isVisible(), 10)
        assert shown[-2:] == ['True', 'False']
    finally:
        gui_logger.display = real_display
        banner.release()
        holder.close()
