# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The window's style: ``qt.style``.

Pins that a section header's sheet names one font family, one its font file
loaded as (a platform may give one file more than one): with two named, Qt on Windows opens every installed font to
draw the first header.

Pins that the mouse wheel over a closed drop-down scrolls the panel, picks
nothing, and leaves the person in the box they are typing in.

Pins that a click on a button, a checkbox, a radio button or a drop-down
leaves the keyboard on none of them, and that Tab still reaches each.
No session: the offscreen platform carries the widget.
"""

import pytest
from PySide6.QtCore import QPoint, QPointF, Qt
from PySide6.QtGui import QFontDatabase, QFontInfo
from PySide6.QtTest import QTest
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QLabel,
    QPushButton,
    QRadioButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from _lumascope.lib.build_files import build_file
from qt.commit_box import CommitBox
from qt.style import CHANNEL_BAR_NAME, SECTION_HEADERS
from qt.tests.in_process import the_windows_style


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


@pytest.fixture
def styled_app(app):
    with the_windows_style(app):
        yield app


def _drop_down() -> QComboBox:
    drop_down = QComboBox()
    drop_down.addItems(['1x1', '2x2', '4x4'])
    return drop_down


def _scrolling_panel(*controls: QWidget) -> QScrollArea:
    """A panel in front, ``controls`` at its top and more rows under them than it shows."""
    page = QWidget()
    rows = QVBoxLayout(page)
    for widget in (*controls, *(QLabel(str(row)) for row in range(60))):
        rows.addWidget(widget)
    panel = QScrollArea()
    panel.setWidget(page)
    panel.resize(300, 240)
    panel.show()
    panel.activateWindow()
    assert QTest.qWaitForWindowActive(panel)
    return panel


def _one_notch_over(widget: QWidget) -> None:
    # Sent to the window, as the system does: Qt hands on to the panel only a wheel that came this way.
    window = widget.window()
    middle = QPointF(widget.mapTo(window, widget.rect().center()))
    QTest.wheelEvent(window.windowHandle(), middle, QPoint(0, -120))


def test_the_wheel_over_a_drop_down_picks_nothing_and_scrolls_the_panel(styled_app):
    drop_down = _drop_down()
    picked = []
    drop_down.activated.connect(picked.append)
    panel = _scrolling_panel(drop_down)
    _one_notch_over(drop_down)
    assert (drop_down.currentText(), picked) == ('1x1', [])
    assert panel.verticalScrollBar().value() > 0


def test_the_wheel_over_a_drop_down_leaves_a_half_typed_number_in_its_box(styled_app):
    box = CommitBox()
    box.show_text('50')
    committed = []
    box.committed.connect(committed.append)
    drop_down = _drop_down()
    # What Qt gives a drop-down on Windows and Linux; on macOS it gives another.
    drop_down.setFocusPolicy(Qt.FocusPolicy.WheelFocus)
    panel = _scrolling_panel(box, drop_down)
    box.setFocus()
    box.selectAll()
    QTest.keyClicks(box, '7')
    _one_notch_over(drop_down)
    assert (committed, box.text(), panel.focusWidget() is box) == ([], '7', True)


def _controls_a_click_leaves() -> list[QWidget]:
    drop_down = _drop_down()
    # What Qt gives a drop-down on Windows and Linux; on macOS it gives another.
    drop_down.setFocusPolicy(Qt.FocusPolicy.WheelFocus)
    return [QPushButton('Run'), QCheckBox('Fill'), QRadioButton('One'), drop_down]


def test_a_click_on_a_button_or_a_drop_down_leaves_the_keyboard_off_it(styled_app):
    """Kept there, a Space pressed next would press it again, and an arrow would change its choice."""
    controls = _controls_a_click_leaves()
    box = CommitBox()
    panel = _scrolling_panel(box, *controls)
    window = panel.windowHandle()
    # A window opens with the keyboard on its first control, put there by no click.
    box.setFocus()
    kept = []
    for control in controls:
        # A checkbox and a radio button take a click on their box and label only.
        at = control.mapTo(panel, QPoint(8, control.height() // 2))
        QTest.mouseClick(window, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, at)
        if isinstance(control, QComboBox):
            assert control.view().isVisible(), 'the click did not reach the drop-down'
            control.hidePopup()
        if panel.focusWidget() is control:
            kept.append(type(control).__name__)
    assert controls[1].isChecked() and controls[2].isChecked()
    assert kept == []


def test_tab_still_reaches_a_button_and_a_drop_down(styled_app):
    controls = _controls_a_click_leaves()
    box = CommitBox()
    hints = styled_app.styleHints()
    tab_before = hints.tabFocusBehavior()
    # macOS's own setting may keep Tab to the text boxes; every control is Windows' and Linux's.
    hints.setTabFocusBehavior(Qt.TabFocusBehavior.TabFocusAllControls)
    try:
        panel = _scrolling_panel(box, *controls)
        box.setFocus()
        reached = []
        for _ in controls:
            QTest.keyClick(panel.windowHandle(), Qt.Key.Key_Tab)
            reached.append(panel.focusWidget())
        assert reached == controls
    finally:
        hints.setTabFocusBehavior(tab_before)
