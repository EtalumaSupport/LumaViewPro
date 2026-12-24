# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The plugins' panels, each drawn from its description as a section of the window's left panel.

A plugin describes its panel as data (``lumascope.Panel``) and registers it
in ``session.plugins.panels``, where the description is checked whole; this
window draws each one, one widget routine per control kind, as a left
section after the built-in ones, where Kivy appended a plugin's item to its
accordion. The panel decides nothing:
its run buttons send the person's values to ``PanelRegistry.start_run``,
which checks them and refuses what it refuses, its Stop sends
``stop_run``, and a question in the panel's ``PanelRunState`` is asked in a
box on the main window and answered by its id. The run strip under the
tabs draws the state: progress, status, Stop, the last result; it is the
section's footer, in view under the scrolled tabs as Protocol's run
buttons are, so Stop is always reachable while the section is open. The one
plugin code run here is a ``Facts`` read, through
``PluginRegistry.call_plugin``: a read that raises is the plugin's failure,
and its lines are not read again until the panel is drawn again.

A section, not a dock beside the image: a dock at the right edge crowded
the channel and LED settings, and a floated one re-docked at any edge it
was dragged near, moving the whole window's layout.

Drawn as the built-in sections are, so nothing marks it as a plugin's:
each tab is a framed box under the section, its title on the frame, as
Settings' sections are, every one open, so nothing is a header inside a
header; a number or text field is a ``CommitBox``, a choice a drop-down as
wide as its words, a check a bare box, every label wrapping and a plugin's
own words ``rows.WrappedText``, which a path cannot widen, so nothing
scrolls sideways; a fold is ``rows.fold``; the strip states a run's
progress in words, as Protocol's footer does.

Each run button is the panel's own, not ``qt.panels.run_button.RunButton``:
that routine sends a starter whose return it does not follow, so a panel
run's end would never be reported, and its press on a live run is that
run's Stop, where a panel's Stop is the strip's.
"""

from __future__ import annotations

import itertools
from collections.abc import Callable, Iterable
from typing import TYPE_CHECKING

from PySide6.QtCore import Qt
from PySide6.QtGui import QShowEvent
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFormLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from _lumascope.modules import gui_logger, gui_request
from _lumascope.modules.plugins.panel import (
    Check,
    Choice,
    Control,
    Facts,
    Folded,
    NumberField,
    Panel,
    PanelRunEnd,
    PanelRunState,
    RunButton,
    Tab,
    TextField,
)
from _lumascope.modules.scope_session import ScopeSession
from qt import questions
from qt.commit_box import CommitBox
from qt.panels import Section
from qt.panels.rows import WrappedText, fold, section_box, stacked, wrap_long_rows
from qt.style import kivy_padded

if TYPE_CHECKING:
    from _lumascope.modules.lumascope_api.runtime_state import OpticsChanged

# What the strip says once a run has ended, by how it ended.
_ENDED = {PanelRunEnd.DONE: 'Done', PanelRunEnd.STOPPED: 'Stopped', PanelRunEnd.FAILED: 'Failed'}
# A typed box's, a drop-down's and a button's height, as the built-in panels' are.
_ROW_PX = 30


def _label(text: str) -> QLabel:
    """A control's label, wrapping: a label on one line beside its control can be wider than the panel."""
    label = QLabel(text)
    label.setWordWrap(True)
    return label


def _form(widget: QWidget) -> QFormLayout:
    """A form whose every field keeps its own size, never stretched across the panel."""
    form = QFormLayout(widget)
    form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.FieldsStayAtSizeHint)
    return form


def _said(state: PanelRunState) -> str:
    """The strip's status line: the live run, its percent and its phase ("Camera tests 42%: dark frames"), or that it is stopping; else how the last run ended."""
    if state.run_label is None:
        return _ENDED.get(state.last_end, '')
    if state.is_stopping:
        return 'Stopping...'
    words = state.run_label
    if state.progress_pct is not None:
        words = f'{words} {round(state.progress_pct)}%'
    return f'{words}: {state.status}' if state.status else words


class PluginPanels:
    """Every registered plugin panel, a left section each, in the order the plugins registered; built over the session, released with the window."""

    def __init__(self, session: ScopeSession, window: QMainWindow) -> None:
        self._session = session
        self._drawn = [
            _PluginPanel(session, plugin, panel, window)
            for plugin, panel in session.plugins.panels.panels
        ]
        self._sections = tuple(
            Section(title=drawn.title, log_item=drawn.plugin, widget=drawn, footer=drawn.strip)
            for drawn in self._drawn
        )
        self._listening = bool(self._drawn)
        if not self._listening:
            return
        session.plugins.panels.add_panel_state_listener(self._state_told)
        session.add_status_listener(self._status_edge)
        session.scope.runtime_state.add_optics_listener(self._optics_changed)

    @property
    def sections(self) -> tuple[Section, ...]:
        """The left sections the window lays out after its own: one per panel, its run strip the footer."""
        return self._sections

    @property
    def drawn(self) -> tuple[_PluginPanel, ...]:
        return tuple(self._drawn)

    def release(self) -> None:
        """Remove every listener the panels added and any open question; on the UI thread."""
        if not self._listening:
            return
        self._listening = False
        session = self._session
        session.plugins.panels.remove_panel_state_listener(self._state_told)
        session.remove_status_listener(self._status_edge)
        session.scope.runtime_state.remove_optics_listener(self._optics_changed)
        for drawn in self._drawn:
            drawn.take_down_the_question()

    def _state_told(self, state: PanelRunState) -> None:
        # On the thread that changed it: a state, so the UI thread draws the newest.
        ScopeSession.post_state_to_ui(
            (self, 'state', state.plugin_name), lambda: self._draw_state(state.plugin_name)
        )

    def _status_edge(self) -> None:
        ScopeSession.post_state_to_ui((self, 'status'), self._redraw)

    def _optics_changed(self, _changed: OpticsChanged) -> None:
        ScopeSession.post_state_to_ui((self, 'optics'), self._redraw)

    def _draw_state(self, plugin: str) -> None:
        if not self._listening:
            return
        for drawn in self._drawn:
            if drawn.plugin == plugin:
                drawn.state_changed()

    def _redraw(self) -> None:
        if not self._listening:
            return
        for drawn in self._drawn:
            drawn.redraw()


class _PluginPanel(QWidget):
    """One plugin's panel: its tabs drawn from the description, the section's body; and the run strip, its footer."""

    def __init__(
        self, session: ScopeSession, plugin: str, panel: Panel, window: QMainWindow
    ) -> None:
        super().__init__()
        self.plugin = plugin
        self.title = panel.title
        self._session = session
        self._window = window
        self.setObjectName(f'PLUGIN_PANEL_{plugin}')
        # Each tab's values, read from its widgets at a press; the run buttons; each facts label.
        self._values: dict[str, Callable[[], dict[str, object]]] = {}
        self._run_buttons: list[QPushButton] = []
        self._facts: list[tuple[Facts, WrappedText]] = []
        # Set from a press until the run state's next change or the request's end.
        self._pressed = False
        self._question: tuple[int, QMessageBox] | None = None

        column = QVBoxLayout(self)
        column.setContentsMargins(0, 0, 0, 0)
        for tab in panel.tabs:
            column.addWidget(self._box(tab))
        column.addStretch(1)
        self.strip = self._strip()
        self.redraw()

    def showEvent(self, event: QShowEvent) -> None:
        # Its section opened, or the left panel unfolded: the facts are read
        # for what is shown now, as at a tab shown.
        super().showEvent(event)
        self.redraw()

    # ---- drawing the description ----

    def _box(self, tab: Tab) -> QWidget:
        """One tab, framed: its controls one under another, each run of them a form, each fold the width of the box."""
        page = section_box(tab.title)
        column = QVBoxLayout(page)
        readers: dict[str, Callable[[], object]] = {}
        forms: list[QFormLayout] = []

        def formed(controls: Iterable[Control]) -> QWidget:
            holder = QWidget()
            form = _form(holder)
            forms.append(form)
            for are_runs, group in itertools.groupby(
                controls, lambda control: isinstance(control, RunButton)
            ):
                if are_runs:
                    form.addRow(stacked(*(self._run_button(tab, run) for run in group)))
                else:
                    for control in group:
                        self._add(control, form, readers)
            return holder

        for are_folds, group in itertools.groupby(
            tab.controls, lambda control: isinstance(control, Folded)
        ):
            if are_folds:
                for folded in group:
                    column.addWidget(
                        fold(
                            folded.title,
                            formed(folded.controls),
                            f'{self.plugin}.{folded.title}',
                        )
                    )
            else:
                column.addWidget(formed(group))
        # The labels' column is at least as wide as the longest word in any of
        # them, which may leave a field less than its words need.
        for each in forms:
            wrap_long_rows(each)
        column.addStretch(1)
        self._values[tab.title] = lambda: {key: read() for key, read in readers.items()}
        return page

    def _add(
        self,
        control: Control,
        form: QFormLayout,
        readers: dict[str, Callable[[], object]],
    ) -> None:
        """One control but a run, drawn by its kind's routine, its value's reader kept for its tab's runs."""
        if isinstance(control, Choice):
            name = f'{self.plugin}.{control.key}'
            box = QComboBox()
            box.setFixedHeight(_ROW_PX)
            box.addItems(list(control.options))
            box.setCurrentText(control.default)
            box.activated.connect(lambda _i: gui_logger.select(name, box.currentText()))
            readers[control.key] = box.currentText
            form.addRow(_label(control.label), box)
        elif isinstance(control, (NumberField, TextField)):
            name = f'{self.plugin}.{control.key}'
            field = CommitBox()
            field.setPlaceholderText(control.hint)
            if isinstance(control, NumberField):
                field.holds_number('99999.99')
            else:
                field.holds_name()
            field.setFixedHeight(_ROW_PX)
            field.committed.connect(lambda text: gui_logger.text_input(name, text))
            readers[control.key] = field.text
            form.addRow(_label(control.label), field)
        elif isinstance(control, Check):
            name = f'{self.plugin}.{control.key}'
            # A bare box beside its own label, which wraps, as every label here does.
            check = QCheckBox()
            check.setChecked(control.default)
            check.clicked.connect(lambda checked: gui_logger.toggle(name, bool(checked)))
            readers[control.key] = check.isChecked
            form.addRow(_label(control.label), check)
        elif isinstance(control, Facts):
            lines = WrappedText()
            self._facts.append((control, lines))
            form.addRow(lines)

    def _run_button(self, tab: Tab, run: RunButton) -> QPushButton:
        button = QPushButton(run.label)
        button.clicked.connect(lambda _checked=False: self._press(tab, run))
        self._run_buttons.append(button)
        button.setFixedHeight(_ROW_PX)
        return button

    def _strip(self) -> QWidget:
        strip = QWidget()
        column = kivy_padded(QVBoxLayout(strip))
        # The run, its percent and its phase in words, as Protocol's footer states its progress.
        self._status = WrappedText(alignment=Qt.AlignmentFlag.AlignHCenter)
        self._stop = QPushButton('Stop')
        self._stop.setFixedHeight(_ROW_PX)
        self._stop.clicked.connect(self._press_stop)
        self._result = WrappedText(selectable=True)
        column.addWidget(self._status)
        # As wide as its words and centred, as every button of the panel is.
        column.addWidget(self._stop, 0, Qt.AlignmentFlag.AlignHCenter)
        column.addWidget(self._result)
        return strip

    # ---- requests ----

    def _press(self, tab: Tab, run: RunButton) -> None:
        gui_logger.button(f'{self.plugin}.{run.name}')
        session = self._session
        plugin = self.plugin
        values = self._values[tab.title]()
        self._pressed = True
        self._draw_strip()
        gui_request.submit_reported(
            lambda: session.plugins.panels.start_run(plugin, run.name, values),
            self._request_ended,
            f'PLUGIN_RUN:{plugin}:{run.name}',
            lane=session.executor_bundle.worker_pool,
        )

    def _request_ended(self) -> None:
        self._pressed = False
        self._draw_strip()

    def _press_stop(self) -> None:
        gui_logger.button(f'{self.plugin}.STOP')
        session = self._session
        plugin = self.plugin
        gui_request.submit_reported(
            lambda: session.plugins.panels.stop_run(plugin),
            None,
            f'PLUGIN_STOP:{plugin}',
            ahead_of_queue=True,
            lane=session.executor_bundle.worker_pool,
        )

    def _answer(self, question_id: int, yes: bool) -> None:
        # A box taken down because its question left the state answers nothing.
        if self._question is None or self._question[0] != question_id:
            return
        self._question = None
        session = self._session
        plugin = self.plugin
        gui_request.submit_reported(
            lambda: session.plugins.panels.answer(plugin, question_id, yes),
            None,
            f'PLUGIN_ANSWER:{plugin}',
            lane=session.executor_bundle.worker_pool,
        )

    # ---- drawing the state ----

    def state_changed(self) -> None:
        """Draw the run strip after a change of the panel's runs; the facts are not read again."""
        self._pressed = False
        self._draw_strip()

    def redraw(self) -> None:
        """Draw the run strip and the facts: at its drawing, the section shown, a status edge or an optics change."""
        self._draw_strip()
        self._draw_facts()

    def _draw_strip(self) -> None:
        state = self._session.plugins.panels.panel_state(self.plugin)
        live = state.run_name is not None
        locked = self._session.controls_lock.run_lockout
        for button in self._run_buttons:
            button.setEnabled(not (live or locked or self._pressed))
        self._stop.setEnabled(live and not state.is_stopping)
        self._status.setText(_said(state))
        result = state.last_result
        self._result.setText(
            '' if result is None else '\n'.join((result.message, *map(str, result.outputs)))
        )
        self._draw_question(state)

    def _draw_question(self, state: PanelRunState) -> None:
        asked = state.question
        if self._question is not None and (asked is None or self._question[0] != asked.question_id):
            self.take_down_the_question()
        if asked is None or self._question is not None:
            return
        question_id = asked.question_id
        box = questions.ask(
            self._window,
            self.title,
            asked.message,
            'Yes',
            'No',
            on_confirm=lambda: self._answer(question_id, True),
            on_cancel=lambda: self._answer(question_id, False),
        )
        self._question = (question_id, box)

    def take_down_the_question(self) -> None:
        """Close the question on screen, sending nothing: it left the state."""
        if self._question is None:
            return
        _question_id, box = self._question
        self._question = None
        box.done(QMessageBox.StandardButton.Cancel)

    def _draw_facts(self) -> None:
        registry = self._session.plugins
        for entry in list(self._facts):
            facts, label = entry
            read: list[str] = []
            if not registry.call_plugin(
                self.plugin,
                'facts',
                lambda read=read, facts=facts: read.extend(facts.read(self._session)),
            ):
                # Not read again until the panel is drawn again.
                self._facts.remove(entry)
            label.setText('\n'.join(read))
