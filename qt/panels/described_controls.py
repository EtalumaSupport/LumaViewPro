# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""A plugin's valued controls drawn from their descriptions: a choice, a number box, a text box, a checkbox.

One routine for both places a plugin's controls are shown: its panel
(``qt.plugin_panels``) and its post-processor's box in Post Processing
(``qt.panels.post_processing``). A number or text field is a ``CommitBox``,
a choice a drop-down as wide as its words, a check a bare box, and every
label wraps, so nothing scrolls sideways.

Nothing is checked here: each control's value is read as the person left
it, a number box's as its text, and the start it is handed to judges it.
"""

from __future__ import annotations

from collections.abc import Callable

from PySide6.QtWidgets import QCheckBox, QComboBox, QFormLayout, QLabel, QWidget

from _lumascope.modules import gui_logger
from _lumascope.modules.plugins.panel import Check, Choice, NumberField, TextField
from qt.commit_box import CommitBox
from qt.control_names import name_control
from qt.style import BUTTON_PX

ValuedControl = Choice | NumberField | TextField | Check


def controls_form(widget: QWidget) -> QFormLayout:
    """A form whose every field keeps its own size, never stretched across the panel."""
    form = QFormLayout(widget)
    form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.FieldsStayAtSizeHint)
    return form


def add_control(
    control: ValuedControl,
    form: QFormLayout,
    readers: dict[str, Callable[[], object]],
    plugin: str,
    *,
    named_in: str,
) -> None:
    """Draw ``control`` as the next row of ``form``, holding its default, and keep its value's reader in ``readers`` by its key.

    What a person does with it is logged under ``plugin`` and the key. The
    control is named ``<named_in>.<key>``: a key is one control's only within
    its own description, and a plugin may describe a panel and a
    post-processor both.
    """
    name = f'{plugin}.{control.key}'
    if isinstance(control, Choice):
        box = QComboBox()
        box.setFixedHeight(BUTTON_PX)
        box.addItems(list(control.options))
        box.setCurrentText(control.default)
        box.activated.connect(lambda _i: gui_logger.select(name, box.currentText()))
        readers[control.key] = box.currentText
        drawn = box
    elif isinstance(control, Check):
        # A bare box beside its own label, which wraps, as every label here does.
        check = QCheckBox()
        check.setChecked(control.default)
        check.clicked.connect(lambda checked: gui_logger.toggle(name, bool(checked)))
        readers[control.key] = check.isChecked
        drawn = check
    else:
        field = CommitBox()
        field.setPlaceholderText(control.hint)
        if isinstance(control, NumberField):
            field.holds_number('99999.99')
            if control.default is not None:
                field.show_text(str(control.default))
        else:
            field.holds_name()
        field.setFixedHeight(BUTTON_PX)
        field.committed.connect(lambda text: gui_logger.text_input(name, text))
        readers[control.key] = field.text
        drawn = field
    name_control(drawn, f'{named_in}.{control.key}')
    form.addRow(_label(control.label), drawn)


def _label(text: str) -> QLabel:
    """A control's label, wrapping: a label on one line beside its control can be wider than the panel."""
    label = QLabel(text)
    label.setWordWrap(True)
    return label
