# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The window's style: ``qt.style``.

Pins that a section header's sheet names one font family, the one its font
file loaded as: with two named, Qt on Windows opens every installed font to
draw the first header.
No session: the offscreen platform carries the widget.
"""

import pytest
from PySide6.QtGui import QFontDatabase, QFontInfo
from PySide6.QtWidgets import QApplication, QPushButton

from _lumascope.lib.build_files import build_file
from qt.style import CHANNEL_BAR_NAME, SECTION_HEADERS


@pytest.fixture
def app():
    return QApplication.instance() or QApplication(['test', '-platform', 'offscreen'])


def test_a_section_header_names_only_the_family_its_font_file_loaded_as(app):
    loaded = QFontDatabase.addApplicationFont(build_file(SECTION_HEADERS.font_file))
    (family,) = QFontDatabase.applicationFontFamilies(loaded)
    bar = QPushButton('Blue')
    bar.setObjectName(CHANNEL_BAR_NAME)
    SECTION_HEADERS.dress(bar)
    bar.ensurePolished()
    assert bar.font().families() == [family]
    drawn = QFontInfo(bar.font())
    assert (drawn.family(), drawn.weight(), drawn.pixelSize()) == (family, 500, 18)
