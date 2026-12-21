# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The panels' shared rows: ``qt.panels.rows``.

Pins ``fold``'s contract: a header in the tool level's look over a body,
closed until a person opens it; each press on the header opens or closes
the body and is recorded once as a toggle under the fold's name.
No session: the offscreen platform carries the widgets.
"""

import pytest
from PySide6.QtWidgets import QApplication, QLabel, QPushButton

from qt.panels.rows import fold
from qt.style import TOOL_HEADERS


@pytest.fixture
def app():
    return QApplication.instance() or QApplication(['test', '-platform', 'offscreen'])


def test_a_fold_starts_closed_and_each_press_on_its_header_opens_or_closes_it_recorded_once(
    app, caplog
):
    body = QLabel('inside')
    folded = fold('Advanced', body, 'plugin.Advanced')
    folded.show()
    (header,) = folded.findChildren(QPushButton)
    assert header.text() == 'Advanced'
    assert not body.isVisibleTo(folded)

    caplog.clear()
    header.click()
    assert body.isVisibleTo(folded)
    header.click()
    assert not body.isVisibleTo(folded)
    toggles = [r.getMessage() for r in caplog.records if r.getMessage().startswith('TOGGLE ')]
    assert toggles == ['TOGGLE plugin.Advanced ON', 'TOGGLE plugin.Advanced OFF']


def test_a_folds_header_is_drawn_in_the_tool_levels_sheet(app):
    folded = fold('Advanced', QLabel(), 'plugin.Advanced')
    (header,) = folded.findChildren(QPushButton)
    assert header.styleSheet() == TOOL_HEADERS.sheet
