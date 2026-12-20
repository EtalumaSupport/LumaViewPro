# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The plugins' panels, each drawn from its description in a dock at the window's right edge.

A plugin describes its panel as data (``lumascope.Panel``) and registers it
in ``session.plugins.panels``, where the description is checked whole; this
window draws each one, one widget routine per control kind, and the
window's Window menu shows and hides each dock. The panel decides nothing:
its run buttons send the person's values to ``PanelRegistry.start_run``,
which checks them and refuses what it refuses, its Stop sends
``stop_run``, and a question in the panel's ``PanelRunState`` is asked in a
box on the main window and answered by its id. The run strip under the
tabs draws the state: progress, status, Stop, the last result. The one
plugin code run here is a ``Facts`` read, through
``PluginRegistry.call_plugin``: a read that raises is the plugin's failure,
and its lines are not read again until the panel is drawn again.

A departure from the window's layout, where the image fills the client
area and the panels are drawn over it: a dock takes the right edge from the
image, because an engineer watches the image and the panel side by side
for a whole run, which a panel drawn over the image would cover. A window
with no plugin panel has no dock and no Window menu.

Each run button is the panel's own, not ``qt.panels.run_button.RunButton``:
that routine sends a starter whose return it does not follow, so a panel
run's end would never be reported, and its press on a live run is that
run's Stop, where a panel's Stop is the strip's.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

from PySide6.QtCore import Qt
from PySide6.QtGui import QCloseEvent
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDockWidget,
    QFormLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMenu,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QTabWidget,
    QToolButton,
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
    PanelRunState,
    RunButton,
    RunEnd,
    Tab,
    TextField,
)
from _lumascope.modules.scope_session import ScopeSession
from qt import questions
from qt.box_layer import BoxLayer

if TYPE_CHECKING:
    from _lumascope.modules.lumascope_api.runtime_state import OpticsChanged

# What the strip says once a run has ended, by how it ended.
_ENDED = {RunEnd.DONE: 'Done', RunEnd.STOPPED: 'Stopped', RunEnd.FAILED: 'Failed'}


class PluginPanels:
    """Every registered plugin panel, docked at the main window's right edge; built over the session, released with the window."""

    def __init__(self, session: ScopeSession, window: QMainWindow) -> None:
        self._session = session
        self._window = window
        self._docks = [
            _PanelDock(session, plugin, panel, window)
            for plugin, panel in session.plugins.panels.panels
        ]
        self._menu: QMenu | None = None
        self._layer = window.findChild(BoxLayer)
        if not self._docks:
            return
        self._menu = window.menuBar().addMenu('Window')
        for dock in self._docks:
            window.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, dock)
            self._menu.addAction(dock.toggleViewAction())
        self._layer.holding_changed.connect(self._grey_the_menu)
        session.plugins.panels.add_panel_state_listener(self._state_told)
        session.add_status_listener(self._status_edge)
        session.scope.runtime_state.add_optics_listener(self._optics_changed)

    @property
    def docks(self) -> tuple[QDockWidget, ...]:
        return tuple(self._docks)

    @property
    def menu(self) -> QMenu | None:
        """The Window menu; None for a window with no plugin panel."""
        return self._menu

    def release(self) -> None:
        """Remove every listener the panels added, the Window menu and any open question; on the UI thread."""
        if self._menu is None:
            return
        session = self._session
        session.plugins.panels.remove_panel_state_listener(self._state_told)
        session.remove_status_listener(self._status_edge)
        session.scope.runtime_state.remove_optics_listener(self._optics_changed)
        self._layer.holding_changed.disconnect(self._grey_the_menu)
        self._window.menuBar().removeAction(self._menu.menuAction())
        self._menu = None
        for dock in self._docks:
            dock.take_down_the_question()

    def _grey_the_menu(self) -> None:
        held = self._layer.holds()
        for action in self._menu.actions():
            action.setEnabled(not held)

    def _state_told(self, state: PanelRunState) -> None:
        # On the thread that changed it: a state, so the UI thread draws the newest.
        ScopeSession.post_state_to_ui(
            (self, 'state', state.plugin), lambda: self._draw_state(state.plugin)
        )

    def _status_edge(self) -> None:
        ScopeSession.post_state_to_ui((self, 'status'), self._redraw)

    def _optics_changed(self, _changed: OpticsChanged) -> None:
        ScopeSession.post_state_to_ui((self, 'optics'), self._redraw)

    def _draw_state(self, plugin: str) -> None:
        if self._menu is None:
            return
        for dock in self._docks:
            if dock.plugin == plugin:
                dock.state_changed()

    def _redraw(self) -> None:
        if self._menu is None:
            return
        for dock in self._docks:
            dock.redraw()


class _PanelDock(QDockWidget):
    """One plugin's panel: its tabs drawn from the description, and the run strip under them."""

    def __init__(
        self, session: ScopeSession, plugin: str, panel: Panel, window: QMainWindow
    ) -> None:
        super().__init__(panel.title, window)
        self.plugin = plugin
        self._session = session
        self._window = window
        self.setObjectName(f'PLUGIN_PANEL_{plugin}')
        self.setFeatures(
            QDockWidget.DockWidgetFeature.DockWidgetMovable
            | QDockWidget.DockWidgetFeature.DockWidgetFloatable
            | QDockWidget.DockWidgetFeature.DockWidgetClosable
        )
        self.topLevelChanged.connect(
            lambda floating: gui_logger.window_event(
                'plugin-panel', f'{plugin} {"floated" if floating else "docked"}'
            )
        )
        # The person's own picks, not the dock's visibility, which a float
        # hides and shows: a show from the Window menu's entry here, and a
        # close, from the entry or the dock's close button, in closeEvent.
        self.toggleViewAction().triggered.connect(self._shown_from_the_menu)
        # Each tab's values, read from its widgets at a press; the run buttons; each facts label by its tab.
        self._values: dict[str, Callable[[], dict[str, object]]] = {}
        self._run_buttons: list[QPushButton] = []
        self._facts: list[tuple[int, Facts, QLabel]] = []
        # Set from a press until the run state's next change or the request's end.
        self._pressed = False
        self._question: tuple[int, QMessageBox] | None = None

        body = QWidget()
        column = QVBoxLayout(body)
        self._tabs = QTabWidget()
        for index, tab in enumerate(panel.tabs):
            self._tabs.addTab(self._page(index, tab), tab.title)
        self._tabs.currentChanged.connect(lambda _index: self.redraw())
        column.addWidget(self._tabs)
        column.addWidget(self._strip())
        self.setWidget(body)
        self.redraw()

    def _shown_from_the_menu(self, shown: bool) -> None:
        if shown:
            gui_logger.window_event('plugin-panel', f'{self.plugin} shown')

    def closeEvent(self, event: QCloseEvent) -> None:
        gui_logger.window_event('plugin-panel', f'{self.plugin} closed')
        super().closeEvent(event)

    # ---- drawing the description ----

    def _page(self, index: int, tab: Tab) -> QWidget:
        page = QWidget()
        form = QFormLayout(page)
        readers: dict[str, Callable[[], object]] = {}
        for control in tab.controls:
            if isinstance(control, Folded):
                inner = QWidget()
                inner_form = QFormLayout(inner)
                for folded in control.controls:
                    self._add(index, tab, folded, inner_form, readers)
                inner.setVisible(False)
                form.addRow(self._fold(control.title, inner))
                form.addRow(inner)
            else:
                self._add(index, tab, control, form, readers)
        self._values[tab.title] = lambda: {key: read() for key, read in readers.items()}
        return page

    def _fold(self, title: str, inner: QWidget) -> QToolButton:
        heading = QToolButton()
        heading.setText(title)
        heading.setCheckable(True)
        heading.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        heading.setArrowType(Qt.ArrowType.RightArrow)

        def opened(shown: bool) -> None:
            gui_logger.toggle(f'{self.plugin}.{title}', shown)
            heading.setArrowType(Qt.ArrowType.DownArrow if shown else Qt.ArrowType.RightArrow)
            inner.setVisible(shown)

        heading.toggled.connect(opened)
        return heading

    def _add(
        self,
        index: int,
        tab: Tab,
        control: Control,
        form: QFormLayout,
        readers: dict[str, Callable[[], object]],
    ) -> None:
        """One control drawn by its kind's routine, its value's reader kept for its tab's runs."""
        if isinstance(control, Choice):
            name = f'{self.plugin}.{control.key}'
            box = QComboBox()
            box.addItems(list(control.options))
            box.setCurrentText(control.default)
            box.activated.connect(lambda _i: gui_logger.select(name, box.currentText()))
            readers[control.key] = box.currentText
            form.addRow(control.label, box)
        elif isinstance(control, (NumberField, TextField)):
            name = f'{self.plugin}.{control.key}'
            field = QLineEdit()
            field.setPlaceholderText(control.hint)
            field.editingFinished.connect(lambda: gui_logger.text_input(name, field.text()))
            readers[control.key] = field.text
            form.addRow(control.label, field)
        elif isinstance(control, Check):
            name = f'{self.plugin}.{control.key}'
            check = QCheckBox(control.label)
            check.setChecked(control.default)
            check.clicked.connect(lambda checked: gui_logger.toggle(name, bool(checked)))
            readers[control.key] = check.isChecked
            form.addRow(check)
        elif isinstance(control, Facts):
            lines = QLabel()
            lines.setTextFormat(Qt.TextFormat.PlainText)
            lines.setWordWrap(True)
            self._facts.append((index, control, lines))
            form.addRow(lines)
        elif isinstance(control, RunButton):
            button = QPushButton(control.label)
            button.clicked.connect(lambda _checked=False: self._press(tab, control))
            self._run_buttons.append(button)
            form.addRow(button)

    def _strip(self) -> QWidget:
        strip = QWidget()
        column = QVBoxLayout(strip)
        self._progress = QProgressBar()
        self._progress.setRange(0, 100)
        self._status = QLabel()
        self._status.setTextFormat(Qt.TextFormat.PlainText)
        self._stop = QPushButton('Stop')
        self._stop.clicked.connect(self._press_stop)
        self._result = QLabel()
        self._result.setTextFormat(Qt.TextFormat.PlainText)
        self._result.setWordWrap(True)
        self._result.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        for widget in (self._progress, self._status, self._stop, self._result):
            column.addWidget(widget)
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
        """Draw the run strip and the shown tab's facts: at its drawing, a tab shown, a status edge or an optics change."""
        self._draw_strip()
        self._draw_facts()

    def _draw_strip(self) -> None:
        state = self._session.plugins.panels.panel_state(self.plugin)
        live = state.run is not None
        locked = self._session.controls_lock.run_lockout
        for button in self._run_buttons:
            button.setEnabled(not (live or locked or self._pressed))
        self._stop.setEnabled(live)
        self._progress.setValue(round(state.progress_pct or 0) if live else 0)
        if live:
            words = state.run_label if not state.status else f'{state.run_label}: {state.status}'
        else:
            words = _ENDED.get(state.last_end, '')
        self._status.setText(words)
        result = state.last_result
        self._result.setText(
            '' if result is None else '\n'.join((result.summary, *map(str, result.files)))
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
            self.windowTitle(),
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
        shown = self._tabs.currentIndex()
        registry = self._session.plugins
        for entry in list(self._facts):
            index, facts, label = entry
            if index != shown:
                continue
            read: list[str] = []
            if not registry.call_plugin(
                self.plugin,
                'facts',
                lambda read=read, facts=facts: read.extend(facts.read(self._session)),
            ):
                # Not read again until the panel is drawn again.
                self._facts.remove(entry)
            label.setText('\n'.join(read))
