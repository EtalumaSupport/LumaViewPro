# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""A button whose words change while it works keeps one width, that of the widest (``qt.widths.WordsButton``).

The other widths are read in the real window (``test_side_panels_fit.py``),
which shows each button at rest.
"""

from PySide6.QtWidgets import QApplication, QHBoxLayout, QPushButton, QWidget

from qt.style import ROUNDED_BUTTON_SHEET
from qt.tests.in_process import the_windows_style
from qt.widths import WordsButton


def test_a_working_buttons_width_is_its_widest_words_whatever_it_says():
    """Each word in turn, in the side panel's button sheet: the width is a plain button's saying the widest."""
    app = QApplication.instance() or QApplication(['test', '-platform', 'offscreen'])
    words = ('Acquire', 'Stopping...', 'Z 999/999')
    with the_windows_style(app):
        panel = QWidget()
        panel.setStyleSheet(ROUNDED_BUTTON_SHEET)
        panel.resize(600, 60)
        row = QHBoxLayout(panel)
        working = WordsButton(*words)
        plain = QPushButton()
        row.addWidget(working)
        row.addWidget(plain)
        panel.show()
        said, own = {}, []
        for each in words:
            working.setText(each)
            plain.setText(each)
            app.processEvents()
            said[each] = working.width()
            own.append(plain.width())
        panel.close()
    assert set(said.values()) == {max(own)}, (said, own)
