# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""Acquire Z Stack, at the foot of Objective Control, as Kivy's ``ZStack`` (``ui/zstack.py``).

The stored ``zstack`` settings are the one z-stack every caller uses: the
protocol's Apply Z-Stacking, New and Add with Enable Z-Stack, and the
Acquire button's run. The two boxes write them through
``ScopeSession.set_setting`` and show what the store holds: an entry
that is no number, or a value the store did not take (a negative step or
range is its refusal, reported at the boundary), puts the box back, recorded
under ``<NAME>_APPLIED``, as Kivy's ``set_steps``. A stack whose extent is
0 is refused when it is built. The slice count is the session's
(``zstack_slice_count``), from the stored values. A pick of the stored reference writes nothing.

Acquire starts ``ProtocolRunner.start_zstack`` on the shown channel, around
the stage's position, or stops the run it started, as every run button
does (``RunButton``). Its frames are held on the live view as every run's
are.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

from PySide6.QtCore import QLocale, Qt
from PySide6.QtGui import QDoubleValidator
from PySide6.QtWidgets import (
    QComboBox,
    QGridLayout,
    QLabel,
    QVBoxLayout,
    QWidget,
)

from _lumascope.modules import gui_logger, gui_request
from _lumascope.modules.run_events import RunEvents
from _lumascope.modules.scope_session import ScopeSession
from _lumascope.modules.zstack_config import ZStackReference
from qt.commit_box import CommitBox
from qt.control_names import name_control
from qt.panels.held_frames import hold_brief
from qt.panels.rows import centered, heading
from qt.panels.run_button import RunButton
from qt.style import BUTTON_PX, kivy_padded
from qt.widths import TextBox, WordsButton

if TYPE_CHECKING:
    from lumascope import SettingsChanged
    from _lumascope.modules.operation import Operation
    from _lumascope.modules.sequenced_capture_runner import RunProgress
    from qt.panels import PanelContext

# The reference picker's words, in its order: where the stage's Z sits in the stack.
_REFERENCE_WORDS = {
    ZStackReference.TOP: 'Current Position at Top',
    ZStackReference.CENTER: 'Current Position at Center',
    ZStackReference.BOTTOM: 'Current Position at Bottom',
}


class ZStack(QWidget):
    """The stored z-stack's step, range, slice count and reference; the Acquire run."""

    def __init__(self, context: PanelContext) -> None:
        super().__init__()
        self._context = context
        self.session = context.session
        self._closed = False

        column = kivy_padded(QVBoxLayout(self))
        column.addWidget(heading('Acquire Z Stack', 'Acquire and save Z-stack images'))
        # Kivy's two rows: three headings over the two boxes and the count.
        grid = QGridLayout()
        for place, words in enumerate(('Step size (um)', 'Range (um)', '# of Steps')):
            grid.addWidget(QLabel(words), 0, place, Qt.AlignmentFlag.AlignHCenter)
        # Numbers as Python writes them, whatever the system's locale.
        number = QDoubleValidator(self)
        number.setLocale(QLocale.c())
        self.step_size = self._box(
            'Z-stack slice spacing', number, 'step_size_um', 'ZSTACK_STEP_SIZE'
        )
        self.range = self._box('Total stack depth', number, 'range_um', 'ZSTACK_RANGE')
        self.slices = name_control(TextBox(), 'ZSTACK_SLICES')
        self.slices.setText('0')
        self.slices.holds_number('9999')
        self.slices.setToolTip('Resulting number of slices in the stack')
        self.slices.setEnabled(False)
        for place, box in enumerate((self.step_size, self.range, self.slices)):
            box.setAlignment(Qt.AlignmentFlag.AlignCenter)
            box.setFixedHeight(BUTTON_PX)
            grid.addWidget(box, 1, place, Qt.AlignmentFlag.AlignHCenter)
        column.addLayout(grid)
        self.reference = name_control(QComboBox(), 'ZSTACK_REFERENCE_POSITION')
        for reference, words in _REFERENCE_WORDS.items():
            self.reference.addItem(words, reference.value)
        self.reference.setToolTip('Position to start Z-Stack')
        self.reference.setFixedHeight(BUTTON_PX)
        self.reference.activated.connect(self._reference_chosen)
        column.addWidget(centered(self.reference))
        self.acquire = name_control(WordsButton('Acquire', 'Stopping...', 'Z 999/999'), 'ZSTACK')
        self.acquire.setToolTip('Acquire Z-stack')
        self._run = RunButton(
            self.acquire,
            self.session,
            label='ZSTACK',
            starter='ZStack',
            display='ZSTACK_BUTTON',
            redraw=self.redraw,
        )
        self.acquire.clicked.connect(self._acquire_pressed)
        column.addWidget(centered(self.acquire))

        self.session.add_settings_listener(self._settings_written)

    def _box(self, tooltip: str, number: QDoubleValidator, key: str, name: str) -> CommitBox:
        box = name_control(CommitBox(), name)
        box.holds_number('9999.99')
        box.setValidator(number)
        box.setToolTip(tooltip)
        box.committed.connect(lambda text: self._typed(key, name, box, text))
        return box

    # ---- the settings ----

    def _typed(self, key: str, name: str, box: CommitBox, text: str) -> None:
        gui_logger.text_input(name, text)
        path = f'zstack.{key}'
        try:
            value = float(text)
        except ValueError:
            value = None
        if value is not None:
            gui_request.run_reported(lambda: self.session.set_setting(path, value), None, name)
        stored = self.session.setting(path)
        if value is None or stored != value:
            # Not a number, or not what the store took: the box shows the store.
            box.put_back(str(stored))
            gui_logger.text_input(f'{name}_APPLIED', box.text())
        self.redraw()

    def _reference_chosen(self, index: int) -> None:
        words = self.reference.itemText(index)
        gui_logger.select('ZSTACK_REFERENCE_POSITION', words)
        value = self.reference.itemData(index)
        if value == self.session.setting('zstack.position'):
            return
        gui_request.run_reported(
            lambda: self.session.set_setting('zstack.position', value),
            self.redraw,
            'ZSTACK_REFERENCE_POSITION',
        )

    def _settings_written(self, changed: SettingsChanged) -> None:
        if any(path == 'zstack' or path.startswith('zstack.') for path in changed.paths):
            ScopeSession.post_state_to_ui((self, 'zstack'), lambda: self.redraw())

    # ---- the run ----

    def _acquire_pressed(self) -> None:
        def prepare() -> Callable[[], Operation]:
            runner = self.session.protocol_runner
            channel = self.session.shown_channel.channel
            # The protocol section's engineering switch, as Kivy's z-stack reads it.
            enable_image_saving = not self._context.protocol_editor().saving_disabled
            events = RunEvents(
                frame_captured=hold_brief(self._context.live_view),
                step_started=lambda _started: self.redraw(),
                run_ended=lambda _ended: self.redraw(),
                on_ui_thread=True,
            )
            return lambda: runner.start_zstack(
                channel=channel, events=events, enable_image_saving=enable_image_saving
            )

        self._run.press(prepare, lambda _did: gui_logger.button('ZSTACK'))

    # ---- drawing ----

    def redraw(self) -> None:
        if self._closed:
            return
        stack = self.session.setting('zstack')
        reference = ZStackReference(stack['position'])
        self.step_size.show_text(str(stack['step_size_um']))
        self.range.show_text(str(stack['range_um']))
        self.reference.setCurrentIndex(self.reference.findData(reference.value))
        self.slices.setText(str(self.session.zstack_slice_count))

        text = _running_text(self._run.progress) or 'Acquire'
        # The slice count is progress; the stage is acquiring or stopping.
        stage = text if text in ('Acquire', 'Stopping...') else 'Z running'
        self._run.draw(text, stage=stage)
        editing = not self.session.controls_lock.controls_locked
        for widget in (self.step_size, self.range, self.reference):
            widget.setEnabled(editing)

    def close_section(self) -> None:
        self._closed = True
        self.session.remove_settings_listener(self._settings_written)


def _running_text(progress: RunProgress | None) -> str | None:
    """What the button says while its run is live; None when it is not, or has no step yet."""
    if progress is None or not progress.is_live:
        return None
    if progress.is_stopping:
        return 'Stopping...'
    if progress.step_index is None or progress.num_steps is None:
        return None
    # A person counts slices from 1.
    return f'Z {progress.step_index + 1}/{progress.num_steps}'
