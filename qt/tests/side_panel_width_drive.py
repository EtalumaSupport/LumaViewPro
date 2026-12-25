# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""Every page of both side panels, and each dialog: whether it fits its width, and whether each control on it is as wide as what it holds.

Run from an installation's root (``qt.testing.make_installation``), with no
PYTHONPATH:

    python -m qt.tests.side_panel_width_drive

It starts the real host (``lumaviewpro_qt.main``) on the simulator and, once
the start has finished, gives a turret's slots the longest names the
catalogue holds, opens each left section in turn and each channel's
drawer on the right, and reads every scroll area shown: the width its
content needs against the width its viewport gives it, the part of a
vertical scroll bar the style stands beside the page rather than over it
counted as there. The window is at its least size, so the pages scroll, and
every fold is open. On each page, and in the three dialogs the panels open,
it reads every push button, text box and drop-down shown and records each
that is not the width of what it holds (buttons stacked one under another
are all the width of the widest), is a lone button out of its place
(a dialog's Close at the right, any other at its row's centre), or is a
drop-down that cuts its longest choice (``_misfits``), and the room each push
button is drawn with around its words. Then it closes. It prints, on one line
after the mark, what it read.
"""

from __future__ import annotations

import dataclasses
import json
import pathlib
import sys
from collections.abc import Callable

import lumaviewpro_qt
from qt.testing import start_host_here

REPORT_MARK = 'SIDE_PANEL_WIDTH_REPORT '

_report: dict = {
    'pages': [],
    'over': [],
    'controls': {},
    'misfits': [],
    'faces': {},
    'looks': {},
    'heights': {},
    'stacks': [],
    'slots': [],
}

# How far out of its place a lone button may be: the halves' rounding.
_PLACE_PX = 2
# Two lone buttons this near, one under the other, are a stack: the rows' spacing and some.
_STACK_GAP_PX = 10


@dataclasses.dataclass
class _Page:
    """One page to open and read: ``open`` shows it, ``ready`` says it is drawn."""

    name: str
    open: Callable[[], None]
    ready: Callable[[], bool] = lambda: True
    right: bool = False


def _measure(side_panel, page: str) -> None:
    """Record ``page`` measured, and each scroll area shown in ``side_panel`` whose content is wider than its room."""
    from PySide6.QtWidgets import QScrollArea, QStyle

    areas = 0
    for area in side_panel.findChildren(QScrollArea):
        content = area.widget()
        if content is None or not area.isVisible():
            continue
        areas += 1
        need = max(content.minimumSizeHint().width(), content.minimumWidth())
        # The style's overlap is how much of the bar lies over the page rather
        # than beside it; a transient bar is not an overlay unless it says so.
        scroll_bar = area.verticalScrollBar()
        overlap = scroll_bar.style().pixelMetric(
            QStyle.PixelMetric.PM_ScrollView_ScrollBarOverlap, None, scroll_bar
        )
        bar = max(scroll_bar.sizeHint().width() - overlap, 0)
        room = area.maximumViewportSize().width() - bar
        if need > room:
            _report['over'].append({'page': page, 'need': need, 'room': room})
    _report['pages'].append([page, areas])


def _read_faces(side_panel) -> None:
    """Record the font each label, button and check box shown in ``side_panel`` is drawn in, and one control in it."""
    from PySide6.QtGui import QFontInfo
    from PySide6.QtWidgets import QAbstractButton, QLabel

    from qt.style import CHANNEL_BAR_NAME

    for kind in (QLabel, QAbstractButton):
        for widget in side_panel.findChildren(kind):
            # A section's tab is drawn by the channel bars' sheet, and its own
            # font does not say what the sheet draws.
            if (
                not widget.isVisible()
                or not widget.text()
                or widget.objectName() == 'qt_toolbox_toolboxbutton'
            ):
                continue
            header = widget.objectName() == CHANNEL_BAR_NAME
            drawn = QFontInfo(widget.font())
            family = drawn.family().removesuffix(' Medium')
            face = f'{family} {drawn.weight()}' if header else family
            faces = _report['faces'].setdefault('headers' if header else 'rows', {})
            faces.setdefault(face, widget.text())


def _layout_of(widget):
    """The layout ``widget`` is an item of, however deep in its parent's."""
    from PySide6.QtWidgets import QLayout

    def within(layout: QLayout | None):
        if layout is None:
            return None
        if layout.indexOf(widget) >= 0:
            return layout
        inner = (layout.itemAt(i).layout() for i in range(layout.count()))
        return next((found for each in inner if each and (found := within(each))), None)

    return within(widget.parentWidget().layout())


def _alone_on_its_row(widget) -> bool:
    from PySide6.QtWidgets import QDialogButtonBox, QFormLayout, QHBoxLayout

    box = widget.parentWidget()
    if isinstance(box, QDialogButtonBox):
        return len([b for b in box.buttons() if b.isVisible()]) == 1
    layout = _layout_of(widget)
    if isinstance(layout, QHBoxLayout):
        widgets = [layout.itemAt(i).widget() for i in range(layout.count())]
        return [w for w in widgets if w is not None and w.isVisible()] == [widget]
    if isinstance(layout, QFormLayout):
        _row, role = layout.getWidgetPosition(widget)
        return role == QFormLayout.ItemRole.SpanningRole
    return True


def _out_of_place(widget) -> int:
    """How far a button alone on its row is from its place; 0 for one that shares its row.

    The place is the row's right end for a dialog's own Close, else its
    middle. A stacked button fills the column that holds the stack, so its
    place is the column's.
    """
    from PySide6.QtWidgets import QDialogButtonBox, QVBoxLayout

    if not _alone_on_its_row(widget):
        return 0
    parent = widget.parentWidget()
    if isinstance(parent, QDialogButtonBox):
        return widget.geometry().right() - parent.contentsRect().right()
    layout = _layout_of(widget)
    room = layout.contentsRect()
    if (
        isinstance(layout, QVBoxLayout)
        and widget.width() == parent.width()
        and parent.parentWidget() is not None
        and _layout_of(parent) is not None
    ):
        return _out_of_place(parent)
    return widget.geometry().center().x() - room.center().x()


def _scrolls_in(widget):
    """The scroll area ``widget`` moves with; None for one that stays in view."""
    from PySide6.QtWidgets import QScrollArea

    while widget is not None and not isinstance(widget, QScrollArea):
        widget = widget.parentWidget()
    return widget


def _stacks(buttons: list) -> list[list]:
    """The runs of ``buttons`` that stand one right under another, each alone on its row, as they show on the screen.

    Two that do not scroll together are no stack, however near: one may be
    scrolled out of sight behind the strip that holds the other.
    """
    from PySide6.QtCore import QPoint, QRect

    def shown_at(button) -> QRect:
        return QRect(button.mapToGlobal(QPoint(0, 0)), button.size())

    lone = sorted(
        ((shown_at(b), b) for b in buttons if _alone_on_its_row(b)), key=lambda at: at[0].top()
    )
    runs: list[list] = []
    for at, button in lone:
        for run in runs:
            above = shown_at(run[-1])
            if (
                _scrolls_in(button) == _scrolls_in(run[-1])
                and 0 <= at.top() - above.bottom() <= _STACK_GAP_PX
                and abs(at.center().x() - above.center().x()) <= _PLACE_PX
            ):
                run.append(button)
                break
        else:
            runs.append([button])
    return [run for run in runs if len(run) > 1]


def _hint_is_cut(box) -> bool:
    """Whether Qt draws an ellipsis for the end of the text box's placeholder: it does when the words' room is any less than they take."""
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QStyle, QStyleOptionFrame

    option = QStyleOptionFrame()
    box.initStyleOption(option)
    # The 2 px QLineEdit keeps clear on each side of its words.
    room = box.style().subElementRect(QStyle.SubElement.SE_LineEditContents, option, box).width()
    hint = box.placeholderText()
    return box.fontMetrics().elidedText(hint, Qt.TextElideMode.ElideRight, room - 4) != hint


def _room_around_words(button) -> str:
    """The px the window's style adds to a button's words, across and down: ``'20x10'``."""
    from PySide6.QtCore import QSize
    from PySide6.QtWidgets import QStyle, QStyleOptionButton

    option = QStyleOptionButton()
    button.initStyleOption(option)
    # Wider than any least width a style gives a short word.
    words = QSize(200, button.fontMetrics().height())
    drawn = button.style().sizeFromContents(
        QStyle.ContentsType.CT_PushButton, option, words, button
    )
    return f'{drawn.width() - words.width()}x{drawn.height() - words.height()}'


def _misfits(root, page: str, *, dialog: bool) -> None:
    """Record each control shown in ``root`` that is not as wide as what it holds, named by its page and its words."""
    from PySide6.QtWidgets import (
        QComboBox,
        QLineEdit,
        QPushButton,
        QStyle,
        QStyleOptionComboBox,
    )

    from qt.style import CHANNEL_BAR_NAME, FOLD_HEADER_NAME
    from qt.widths import TextBox

    def wrong(words: str, what: str) -> None:
        _report['misfits'].append(f'{page}: {words!r}: {what}')

    for slot in root.findChildren(QPushButton):
        if slot.isVisible() and slot.toolTip().startswith('Select turret position'):
            _report['slots'].append(slot.text().split())
            needs = slot.sizeHint()
            if slot.width() < needs.width() or slot.height() < needs.height():
                wrong(
                    slot.text(),
                    f'slot {slot.width()} x {slot.height()} px'
                    f' for {needs.width()} x {needs.height()}',
                )
    # Not those wide on purpose: the bars a person opens, and the turret's equal slots.
    buttons = [
        button
        for button in root.findChildren(QPushButton)
        if button.isVisible()
        and button.objectName() not in (CHANNEL_BAR_NAME, FOLD_HEADER_NAME)
        and not button.toolTip().startswith('Select turret position')
    ]
    widths = {button: button.sizeHint().width() for button in buttons}
    for stack in _stacks(buttons):
        _report['stacks'].append([button.text() for button in stack])
        widths.update(dict.fromkeys(stack, max(widths[button] for button in stack)))
    counted = len(buttons)
    for button in buttons:
        look = _report['looks'].setdefault(_room_around_words(button), [])
        look.append([page, button.text()])
        _report['heights'].setdefault(button.height(), []).append([page, button.text()])
        if button.width() != widths[button]:
            wrong(button.text(), f'button {button.width()} px for {widths[button]}')
        off = _out_of_place(button)
        if abs(off) > _PLACE_PX:
            wrong(button.text(), f'button alone on its row, {off} px out of its place')
    for box in root.findChildren(QLineEdit):
        if not box.isVisible():
            continue
        counted += 1
        words = box.text() or box.placeholderText() or box.toolTip()
        own = box.sizeHint().width()
        if not isinstance(box, TextBox) or box.holds is None:
            wrong(words, f'text box {box.width()} px that does not say what it holds')
        elif box.holds == 'number' and box.width() != own:
            wrong(words, f'number box {box.width()} px for {own}')
        elif box.holds == 'name' and dialog and box.width() > own:
            wrong(words, f'name box {box.width()} px in a dialog, for {own}')
        if isinstance(box, TextBox) and box.holds == 'number' and _hint_is_cut(box):
            wrong(box.placeholderText(), f'number box {box.width()} px that cuts its hint')
    for picker in root.findChildren(QComboBox):
        if not picker.isVisible():
            continue
        counted += 1
        measured = picker.fontMetrics().horizontalAdvance
        choices = [picker.itemText(i) for i in range(picker.count())]
        longest = max([*choices, picker.placeholderText()], key=measured)
        option = QStyleOptionComboBox()
        picker.initStyleOption(option)
        room = picker.style().subControlRect(
            QStyle.ComplexControl.CC_ComboBox,
            option,
            QStyle.SubControl.SC_ComboBoxEditField,
            picker,
        )
        if picker.width() != picker.sizeHint().width():
            wrong(longest, f'drop-down {picker.width()} px for {picker.sizeHint().width()}')
        if room.width() <= measured(longest):
            wrong(longest, f'drop-down with {room.width()} px for {measured(longest)} of words')
    _report['controls'][page] = counted


def _drive(host, arguments) -> None:
    from _lumascope.modules.caller import Caller, calling
    from PySide6.QtWidgets import QDialog, QPushButton

    from qt.panels.illumination import IlluminationPanel
    from qt.panels.post_processing import PostProcessingPanel
    from qt.panels.settings import MicroscopeSettingsPanel
    from qt.style import FOLD_HEADER_NAME
    from qt.tests.host_drive import Steps

    steps = Steps(host, _report)

    @steps.closing_on_raise
    def when_started(session) -> None:
        window = host.window
        window.resize(window.minimumSizeHint().expandedTo(window.minimumSize()))
        for header in window.findChildren(QPushButton, FOLD_HEADER_NAME):
            header.setChecked(True)
        left, right = window.centralWidget().side_panels
        sections = window._left
        channels = [record.key_name for record in session.scope.channel_identity.channels]
        illumination = next(p for p in window.panels if isinstance(p, IlluminationPanel))
        _report['sections'] = [sections.itemText(i) for i in range(sections.count())]
        _report['channels'] = channels

        def opener(index: int) -> Callable[[], None]:
            return lambda: sections.setCurrentIndex(index)

        def shower(channel: str) -> Callable[[], None]:
            def show() -> None:
                with calling(Caller.GUI):
                    session.show_channel(channel)

            return show

        def drawer_open(index: int) -> Callable[[], bool]:
            # The drawer is open once the panel's redraw has checked its bar.
            return lambda: illumination._channel_buttons.checkedId() == index

        pages = [_Page(sections.itemText(i), opener(i)) for i in range(sections.count())]
        pages += [
            _Page(f'Image Settings: {channel}', shower(channel), drawer_open(i), right=True)
            for i, channel in enumerate(channels)
        ]

        def next_page() -> None:
            if not pages:
                next_dialog()
                return
            page = pages.pop(0)
            page.open()
            steps.wait(page.ready, lambda met: steps.later(lambda: read(page, met)))

        def read(page: _Page, met: bool) -> None:
            assert met, f'{page.name} did not open'
            side = right if page.right else left
            _measure(side, page.name)
            _read_faces(side)
            _misfits(side, page.name, dialog=False)
            steps.later(next_page)

        post = next(p for p in window.panels if isinstance(p, PostProcessingPanel))
        settings = next(p for p in window.panels if isinstance(p, MicroscopeSettingsPanel))
        dialogs = [
            ('Object Analysis', post.open_cell_count),
            ('Object Plotting', post.open_graphing),
            ('Advanced Settings', settings.open_advanced_settings),
        ]
        _report['dialogs'] = [name for name, _open in dialogs]

        def shown_dialogs() -> list[QDialog]:
            return [d for d in window.findChildren(QDialog) if d.isVisible()]

        def read_the_start_question() -> None:
            # A turret scope with a slot unassigned asks for its objective at the start.
            for question in shown_dialogs():
                _misfits(question, 'Objective question', dialog=True)
                question.reject()
            if session.scope.capabilities.has_turret:
                catalogue = json.loads(pathlib.Path('data/objectives.json').read_text('utf-8'))
                longest = sorted(catalogue, key=len, reverse=True)
                with calling(Caller.GUI):
                    for slot, name in zip(session.turret_objectives, longest, strict=False):
                        session.assign_turret_objective(slot, name)
            steps.later(next_page)

        def next_dialog() -> None:
            if not dialogs:
                host.request_close(confirmed=True)
                return
            name, open_it = dialogs.pop(0)
            open_it()
            steps.wait(
                lambda: len(shown_dialogs()) == 1,
                lambda met: steps.later(lambda: read_dialog(name, met)),
            )

        def read_dialog(name: str, met: bool) -> None:
            assert met, f'{name} did not open: {[d.windowTitle() for d in shown_dialogs()]}'
            (dialog,) = shown_dialogs()
            _misfits(dialog, name, dialog=True)
            dialog.close()
            steps.later(next_dialog)

        steps.later(read_the_start_question)

    host.run_when_started(when_started)


if __name__ == '__main__':
    lumaviewpro_qt._finish_automatically = _drive
    code = start_host_here(['--simulate', '--quit-after=0'], background=True)
    print(REPORT_MARK + json.dumps({'exit': code, **_report}))
    sys.exit(0)
