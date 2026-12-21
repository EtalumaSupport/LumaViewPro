# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The control banner is Kivy's: over the image's top center while a client holds the scope, with the way back.

The banner is built over a plain widget standing where the window's image
is, offscreen. The module enters an installation at import, so it runs in a
pytest process of its own, started by ``test_in_process_checks``.
"""

import qt.testing as testing  # before the API's first import, so its logs go to the installation

_INSTALLATION = testing.make_installation(prefix='lvp_qt_banner_')
testing.enter(_INSTALLATION)

import pytest  # noqa: E402
from PySide6.QtWidgets import QVBoxLayout, QWidget  # noqa: E402

from qt.tests.in_process import pump_until, started_session  # noqa: E402


@pytest.fixture(scope='module')
def started():
    with started_session(_INSTALLATION) as started:
        yield started


def test_a_held_scope_shows_the_banner_over_the_image_top_center_and_take_back_ends_it(started):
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

        # The holder widened: the banner stays at its top center.
        holder.resize(1200, 600)
        app.processEvents()
        assert abs(banner.geometry().center().x() - holder.width() // 2) <= 1

        banner.take_back_button.click()
        pump_until(app, lambda: session.control is None and not banner.isVisible(), 10)
    finally:
        banner.release()
        holder.close()


def test_a_long_or_marked_up_holders_name_is_shown_as_written_and_never_moves_take_back_off_the_banner(
    started,
):
    """The holder's name is a client's words: shown as written, cut short with an ellipsis where it would push the button off the image."""
    app, session = started
    from PySide6.QtCore import Qt

    from qt.control_banner import ControlBanner

    holder = QWidget()
    holder.resize(900, 600)
    holder.show()
    banner = ControlBanner(session, holder)
    # The longest name a take accepts (80 characters), of wide letters.
    name = '<b>a client with ' + 'W' * 59 + '</b>'
    try:
        session.take_control(name)
        pump_until(app, banner.isVisible, 10)
        assert banner.words.textFormat() == Qt.TextFormat.PlainText
        assert banner.words.text().startswith('Under remote control: <b>a client with')
        assert banner.words.text().endswith('\u2026')
        button = banner.take_back_button.geometry().translated(banner.pos())
        assert holder.rect().contains(button)

        # Narrowed, the name is cut shorter; the button stays on the image.
        holder.resize(600, 600)
        app.processEvents()
        button = banner.take_back_button.geometry().translated(banner.pos())
        assert holder.rect().contains(button)
    finally:
        session.take_back_control()
        pump_until(app, lambda: not banner.isVisible(), 10)
        banner.release()
        holder.close()


def test_a_banner_shown_while_a_box_holds_the_window_is_drawn_under_the_box_layer(started):
    """The canvas orders its overlays once, the box layer last: a banner showing never comes over a held box's dimmed window."""
    app, session = started
    from PySide6.QtWidgets import QMessageBox, QStackedWidget

    from qt import modality
    from qt.control_banner import ControlBanner
    from qt.main_window import Canvas

    canvas = Canvas(QStackedWidget())
    canvas.resize(900, 600)
    canvas.show()
    banner = ControlBanner(session, canvas)
    canvas.add_banners(banner)
    box = QMessageBox(canvas)
    box.setText('Held')
    modality.hold(box)
    box.show()
    try:
        app.processEvents()
        session.take_control('a test client')
        pump_until(app, banner.isVisible, 10)
        found = canvas.childAt(banner.geometry().center())
        assert found is canvas.box_layer or canvas.box_layer.isAncestorOf(found)
    finally:
        box.hide()
        session.take_back_control()
        pump_until(app, lambda: not banner.isVisible(), 10)
        banner.release()
        canvas.close()
