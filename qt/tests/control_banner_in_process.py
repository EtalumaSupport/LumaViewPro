# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The control banner is Kivy's: over the image's top centre while a client holds the scope, with the way back.

The banner is built over a plain widget standing where the window's image
is, offscreen. The module enters an installation at import, so it runs in a
pytest process of its own, started by ``test_control_banner``.
"""

import qt.testing as testing  # before the API's first import, so its logs go to the installation

_INSTALLATION = testing.make_installation(prefix='lvp_qt_banner_')
testing.enter(_INSTALLATION)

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


def test_a_held_scope_shows_the_banner_over_the_image_top_centre_and_take_back_ends_it(started):
    app, session = started
    from qt.control_banner import ControlBanner

    # Where the window's image is: a holder whose one child fills it.
    holder = QWidget()
    image = QWidget()
    QVBoxLayout(holder).addWidget(image)
    holder.resize(900, 600)
    holder.show()
    banner = ControlBanner(session, holder)
    try:
        app.processEvents()
        assert not banner.isVisible()
        image_size = image.size()

        session.take_control('a test client')
        pump_until(app, banner.isVisible, 10)
        assert banner.words.text() == 'Under remote control: a test client'
        assert banner.y() == 0
        assert abs(banner.geometry().center().x() - holder.width() // 2) <= 1
        # Over the image, not a row of the window: the image keeps its size.
        assert image.size() == image_size

        # The holder widened: the banner stays at its top centre.
        holder.resize(1200, 600)
        app.processEvents()
        assert abs(banner.geometry().center().x() - holder.width() // 2) <= 1

        banner.take_back_button.click()
        pump_until(app, lambda: session.control is None and not banner.isVisible(), 10)
    finally:
        banner.release()
        holder.close()
