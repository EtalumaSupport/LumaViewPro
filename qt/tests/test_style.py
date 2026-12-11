# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The window's one style (``qt.style.KivyLayoutStyle``) draws a drop-down's open list as Kivy's options.

Kivy's ``SpinnerOption`` is its default button, mid-grey with white words;
under Kivy's palette alone Fusion drew the list in the dark panel's colour
with a text box's black words. No session: the offscreen platform carries
the widget.
"""

import pytest
from PySide6.QtGui import QColor
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QComboBox

from qt.style import KivyLayoutStyle, kivy_palette

_KIVY_OPTION_GREY = (88, 88, 88)


@pytest.fixture
def app():
    return QApplication.instance() or QApplication(['test', '-platform', 'offscreen'])


def _rgb(color: QColor) -> tuple[int, int, int]:
    return color.red(), color.green(), color.blue()


def test_an_open_drop_down_list_is_white_words_on_kivys_option_grey(app):
    combo = QComboBox()
    # The style is the combo's own, not the application's, so no other test's window changes.
    combo.setStyle(KivyLayoutStyle())
    combo.setPalette(kivy_palette())
    combo.addItems(['Blank', '6 well microplate', '96 well microplate'])
    combo.setCurrentIndex(2)
    combo.resize(240, 30)
    combo.show()
    QTest.qWaitForWindowExposed(combo)
    try:
        combo.showPopup()
        popup = combo.view().window()
        QTest.qWaitForWindowExposed(popup)
        image = combo.view().viewport().grab().toImage()
        # The first row is not the chosen one: its left margin is the list's
        # ground, and its words are the lightest pixels along its middle.
        row = combo.view().visualRect(combo.model().index(0, 0))
        ground = _rgb(image.pixelColor(row.left() + 2, row.center().y()))
        lightest = max(
            (_rgb(image.pixelColor(x, row.center().y())) for x in range(row.left(), row.right())),
            key=sum,
        )
        assert ground == _KIVY_OPTION_GREY
        assert min(lightest) >= 230, lightest
    finally:
        combo.hidePopup()
        combo.close()
