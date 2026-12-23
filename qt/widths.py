# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The widths that depend on what a control holds: a text box's, and a button's whose words change.

A push button and a drop-down are as wide as their words by the window's
style (``qt.style.KivyLayoutStyle.polish``), with nothing asked of a panel.
Two controls cannot be sized from what they show at the moment, so they
say what they hold:

- a text box: Qt's asks for 17 letters whatever it is for. ``TextBox``
  holds a number, and is as wide as the longest it is sized for, or a name,
  which has no longest and fills its row or stops at a number of
  characters.
- a button whose words change while it works: ``WordsButton`` is as wide as
  the widest of them, so its row does not shift.

Each is measured in the control's own font and style when its layout asks,
since both change as it joins its panel.
"""

from __future__ import annotations

import math
from typing import Literal

from PySide6.QtCore import QSize, Qt
from PySide6.QtGui import QFontMetricsF
from PySide6.QtWidgets import (
    QLineEdit,
    QPushButton,
    QSizePolicy,
    QStyle,
    QStyleOptionButton,
    QStyleOptionFrame,
    QWidget,
)

# The space QLineEdit keeps between its frame and its words on each side
# (Qt's own, ``QLineEditPrivate::horizontalMargin``), which its size hint
# counts and no public member states.
_LINE_EDIT_TEXT_MARGIN = 2

# A name box's width in a dialog, where its row is far wider than a name.
DIALOG_NAME_CHARACTERS = 30


class TextBox(QLineEdit):
    """A text box that says what it holds, a number or a name, and is as wide as that needs."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        # What the box holds; None until its panel says.
        self.holds: Literal['number', 'name'] | None = None
        # The words its width is counted from; '' leaves Qt's own 17 letters.
        self._widest = ''
        self._column_px = 0

    def holds_number(self, longest: str, *, column_px: int = 0) -> None:
        """Size the box for a number: as wide as ``longest``, or as its placeholder when that is wider.

        A longer number scrolls in the box.

        Args:
            longest: The longest number a person would ordinarily see here.
            column_px: The width a column of boxes shares, when it is wider.
        """
        self.holds = 'number'
        self._widest = longest
        self._column_px = column_px
        self.setSizePolicy(QSizePolicy.Policy.Fixed, self.sizePolicy().verticalPolicy())

    def holds_name(self, characters: int | None = None) -> None:
        """Size the box for a name, which has no longest: it fills its row, never less than Qt's 17 letters, or stops at ``characters``."""
        self.holds = 'name'
        if characters is None:
            # A form wraps a row by its field's least width: a box allowed to
            # shrink is squeezed beside a wide label, never put under it.
            self.setSizePolicy(
                QSizePolicy.Policy.MinimumExpanding, self.sizePolicy().verticalPolicy()
            )
            return
        self._widest = 'x' * characters
        self.setSizePolicy(QSizePolicy.Policy.Maximum, self.sizePolicy().verticalPolicy())

    def sizeHint(self) -> QSize:
        hint = super().sizeHint()
        if not self._widest:
            return hint
        # QLineEdit's own hint, counted the same way, for these words in
        # place of its 17 letters.
        option = QStyleOptionFrame()
        self.initStyleOption(option)
        margins = self.textMargins()
        # Rounded up: Qt cuts a placeholder that is a fraction of a pixel short.
        measured = QFontMetricsF(self.font()).horizontalAdvance
        text = (
            math.ceil(max(measured(self._widest), measured(self.placeholderText())))
            + 2 * _LINE_EDIT_TEXT_MARGIN
            + margins.left()
            + margins.right()
        )
        size = self.style().sizeFromContents(
            QStyle.ContentsType.CT_LineEdit, option, QSize(text, hint.height()), self
        )
        return QSize(max(size.width(), self._column_px), hint.height())

    def minimumSizeHint(self) -> QSize:
        return self.sizeHint() if self.holds == 'number' else super().minimumSizeHint()


class WordsButton(QPushButton):
    """A push button as wide as the widest of the words it shows while it works."""

    def __init__(self, text: str, *others: str, parent: QWidget | None = None) -> None:
        """``text`` is what it says at first; ``others`` is every other thing it says."""
        super().__init__(text, parent)
        self._every_words = (text, *others)

    def sizeHint(self) -> QSize:
        hint = super().sizeHint()
        return QSize(max(hint.width(), *map(self._width_saying, self._every_words)), hint.height())

    def minimumSizeHint(self) -> QSize:
        return self.sizeHint()

    def _width_saying(self, words: str) -> int:
        # QPushButton's own hint, counted the same way, for ``words``.
        option = QStyleOptionButton()
        self.initStyleOption(option)
        option.text = words
        size = self.fontMetrics().size(Qt.TextFlag.TextShowMnemonic, words)
        return (
            self.style()
            .sizeFromContents(QStyle.ContentsType.CT_PushButton, option, size, self)
            .width()
        )
