# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The window's style: ``qt.style``.

Pins that a section header's sheet names one font family, one its font file
loaded as (a platform may give one file more than one): with two named, Qt on Windows opens every installed font to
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


def test_a_section_header_names_one_family_its_font_file_loaded_as(app):
    loaded = QFontDatabase.addApplicationFont(build_file(SECTION_HEADERS.font_file))
    families = QFontDatabase.applicationFontFamilies(loaded)
    bar = QPushButton('Blue')
    bar.setObjectName(CHANNEL_BAR_NAME)
    SECTION_HEADERS.dress(bar)
    bar.ensurePolished()
    named = bar.font().families()
    assert len(named) == 1 and named[0] in families, (named, families)
    drawn = QFontInfo(bar.font())
    assert drawn.family() in families, (drawn.family(), families)
    assert (drawn.weight(), drawn.pixelSize()) == (500, 18)
