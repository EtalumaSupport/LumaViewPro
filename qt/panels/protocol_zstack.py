# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The z-stack settings and the Acquire Z-stack run, a section of the protocol panel.

The stored ``zstack`` settings are the one z-stack every caller uses: the
protocol's Apply Z-Stacking, New and Add with Enable Z-Stack, and the
Acquire button's run. The fields write them through
``ScopeSession.update_settings`` and show what the store holds, read back at
each draw: a negative step or range is the store's refusal, reported by the
executor, and a stack whose extent is 0 is refused when it is built. The
slice count is ``ZStackConfig``'s, from the stored values.

Acquire starts ``ProtocolRunner.start_zstack`` on the shown channel, around
the stage's position, or stops the run it started; whether a press means
Stop is the engine's answer, as for the protocol's runs.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from PySide6.QtCore import QLocale
from PySide6.QtGui import QDoubleValidator
from PySide6.QtWidgets import QComboBox, QFormLayout, QGroupBox, QLabel, QLineEdit, QPushButton

from _lumascope.modules import gui_logger, gui_request
from _lumascope.modules.run_events import RunEvents
from _lumascope.modules.ui_queue import schedule_ui_latest
from _lumascope.modules.zstack_config import ZStackConfig, ZStackReference
from qt.panels.held_frames import hold_brief

if TYPE_CHECKING:
    from _lumascope.modules.operation import Operation
    from qt.panels.protocol import ProtocolPanel

# The reference picker's words, in its order: where the stage's Z sits in the stack.
_REFERENCE_WORDS = {
    ZStackReference.TOP: 'Current Position at Top',
    ZStackReference.CENTER: 'Current Position at Center',
    ZStackReference.BOTTOM: 'Current Position at Bottom',
}


class ZStackSection(QGroupBox):
    """The stored z-stack's step, range, reference and slice count; the Acquire run."""

    def __init__(self, panel: ProtocolPanel) -> None:
        super().__init__('Z-Stack', panel)
        self._panel = panel
        self.session = panel.session
        self._run: Operation | None = None
        self._pending = False
        self._closed = False

        form = QFormLayout(self)
        # Numbers as Python writes them, whatever the system's locale.
        number = QDoubleValidator(self)
        number.setLocale(QLocale.c())
        self.step_size = QLineEdit()
        self.step_size.setValidator(number)
        self.step_size.setToolTip('Z-stack slice spacing')
        self.step_size.editingFinished.connect(
            lambda: self._typed('step_size', 'ZSTACK_STEP_SIZE', self.step_size)
        )
        self.range = QLineEdit()
        self.range.setValidator(number)
        self.range.setToolTip('Total stack depth')
        self.range.editingFinished.connect(lambda: self._typed('range', 'ZSTACK_RANGE', self.range))
        self.slices = QLabel('0')
        self.slices.setToolTip('Resulting number of slices in the stack')
        self.reference = QComboBox()
        for reference, words in _REFERENCE_WORDS.items():
            self.reference.addItem(words, reference.value)
        self.reference.setToolTip('Where the current Z sits in the stack')
        self.reference.activated.connect(self._reference_chosen)
        self.acquire = QPushButton('Acquire')
        self.acquire.setCheckable(True)
        self.acquire.setToolTip('Acquire and save a Z-stack on the shown channel, here')
        self.acquire.clicked.connect(self._acquire_pressed)
        form.addRow('Step size (um)', self.step_size)
        form.addRow('Range (um)', self.range)
        form.addRow('# of steps', self.slices)
        form.addRow('Position', self.reference)
        form.addRow(self.acquire)

        self.session.add_settings_listener(self._settings_written)

    # ---- the settings ----

    def _typed(self, key: str, name: str, box: QLineEdit) -> None:
        text = box.text()
        gui_logger.text_input(name, text)
        gui_request.run_reported(
            lambda: self.session.update_settings(f'zstack.{key}', float(text)), self.redraw, name
        )

    def _reference_chosen(self, index: int) -> None:
        value = self.reference.itemData(index)
        gui_logger.select('ZSTACK_POSITION', value)
        gui_request.run_reported(
            lambda: self.session.update_settings('zstack.position', value),
            self.redraw,
            'ZSTACK_POSITION',
        )

    def _settings_written(self, paths: tuple[str, ...]) -> None:
        if any(path == 'zstack' or path.startswith('zstack.') for path in paths):
            schedule_ui_latest((self, 'zstack'), lambda dt: self.redraw())

    # ---- the run ----

    def _acquire_pressed(self) -> None:
        gui_logger.button('ZSTACK')
        run = self._run
        progress = None if run is None else run.progress()
        self._pending = True
        self.redraw()
        if progress is not None and progress.is_live:
            gui_request.submit_reported(
                run.stop,
                self._request_done,
                'ZSTACK',
                lane=self.session.executor_bundle.worker_pool,
                stop=True,
            )
            return
        if gui_request.start_pressed_off_a_refused_edit('ZStack', self._request_done):
            return
        runner = self.session.protocol_runner()
        channel = self.session.shown_channel.channel
        events = RunEvents(
            frame_captured=hold_brief(self._panel.context.live_view),
            step_started=lambda step_index: self.redraw(),
            run_ended=lambda *ended: self.redraw(),
            on_ui_thread=True,
        )

        def _start() -> None:
            self._run = runner.start_zstack(
                channel=channel, events=events, enable_image_saving=True
            )

        gui_request.submit_reported(
            _start, self._request_done, 'ZSTACK', lane=self.session.executor_bundle.worker_pool
        )

    def _request_done(self) -> None:
        self._pending = False
        self.redraw()

    # ---- drawing ----

    def redraw(self) -> None:
        if self._closed:
            return
        stack = self.session.setting('zstack')
        reference = ZStackReference(stack['position'])
        for box, value in ((self.step_size, stack['step_size']), (self.range, stack['range'])):
            if not box.hasFocus():
                box.setText(f'{value:g}')
        self.reference.setCurrentIndex(self.reference.findData(reference.value))
        slices = ZStackConfig(
            range=stack['range'],
            step_size=stack['step_size'],
            current_z_reference=reference,
            current_z_value=None,
        ).number_of_steps()
        self.slices.setText(str(slices))

        run = self._run
        progress = None if run is None else run.progress()
        if progress is None or not progress.is_live:
            text = 'Acquire'
        elif progress.is_stopping:
            text = 'Stopping...'
        elif progress.step_index is not None and progress.num_steps is not None:
            # A person counts slices from 1.
            text = f'Z {progress.step_index + 1}/{progress.num_steps}'
        else:
            text = 'Acquiring...'
        self.acquire.setChecked(text != 'Acquire')
        if self.acquire.text() != text:
            self.acquire.setText(text)
            gui_logger.display('ZSTACK_BUTTON', text)
        held = self.session.held_by_other(run)
        self.acquire.setEnabled(not held and not self._pending)
        editing = not self.session.controls_lock.controls_locked
        for widget in (self.step_size, self.range, self.reference):
            widget.setEnabled(editing)

    def close_section(self) -> None:
        self._closed = True
        self.session.remove_settings_listener(self._settings_written)
