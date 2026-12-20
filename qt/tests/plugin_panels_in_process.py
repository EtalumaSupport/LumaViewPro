# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""A plugin's panel drawn by the Qt window: each control from its description, the run strip from the run state.

The panel decides nothing: a press hands the typed values to
``PanelRegistry.start_run``, Stop sends ``stop_run``, a question in the
run state is asked in a box on the main window and answered by its id, and
the strip draws ``panel_state``. Each check runs over a simulated session
with one plugin loaded through the session's own discovery, its panel
drawn by ``qt.plugin_panels.PluginPanels`` on a main window of its own; a
run is the test's ``_Runs``, which waits on its own events. A ``Facts``
read that raises is reported on purpose, so the session's errors are not
judged here (``faults_injected``); that check reads the plugin's health.

The module enters an installation at import, so it runs in a pytest
process of its own, started by ``test_in_process_checks``.
"""

import qt.testing as testing  # before the API's first import, so its logs go to the installation

_INSTALLATION = testing.make_installation(prefix='lvp_qt_plugin_panels_')
testing.enter(_INSTALLATION)

import contextlib  # noqa: E402
import threading  # noqa: E402
import types  # noqa: E402
from unittest.mock import patch  # noqa: E402

import pytest  # noqa: E402
from PySide6.QtWidgets import (  # noqa: E402
    QCheckBox,
    QComboBox,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QTabWidget,
    QToolButton,
    QWidget,
)

from qt.tests.in_process import box_window, drain_redraws, pump_until, started_session  # noqa: E402

_PLUGIN = 'qt_panel_check'
_WAIT_S = 30


class _Runs:
    """The panel's run function: records what it was handed, asks when told to, and ends when let go or stopped."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.seen: list[dict] = []
        self.answers: list[bool] = []
        self.started = threading.Event()
        self.release = threading.Event()
        self.ask: str | None = None
        self.ticks = 0
        # Each tick waits to be let go, so the window draws every one.
        self.tick = threading.Semaphore(0)

    def __call__(self, inputs):
        from lumascope import RunResult

        self.seen.append(dict(inputs.values))
        inputs.on_stop(lambda closing: self.release.set())
        self.started.set()
        if self.ask is not None:
            self.answers.append(inputs.ask(self.ask))
        for tick in range(1, self.ticks + 1):
            assert self.tick.acquire(timeout=_WAIT_S)
            inputs.progress(100 * tick / self.ticks, f'tick {tick}')
        self.release.wait(_WAIT_S)
        return RunResult('done')


class _Facts:
    """A ``Facts`` read: the objective's line, counted; raises once told to."""

    def __init__(self) -> None:
        self.reads = 0
        self.raises = False

    def __call__(self, session):
        self.reads += 1
        if self.raises:
            raise RuntimeError('the facts read failed')
        return [f'objective {session.scope.runtime_state.optics_status.objective}']


_RUNS = _Runs()
_MAIN_FACTS = _Facts()
_OTHER_FACTS = _Facts()


def _panel():
    from lumascope import (
        Check,
        Choice,
        Facts,
        Folded,
        NumberField,
        Panel,
        RunButton,
        Tab,
        TextField,
    )

    return Panel(
        'Check Panel',
        (
            Tab(
                'Main',
                (
                    Choice('mode', 'Mode', ('fast', 'slow'), 'slow'),
                    NumberField('count', 'Count', integer=True, hint='frames'),
                    TextField('note', 'Note', hint='a note'),
                    Check('dark', 'Dark'),
                    Facts(_MAIN_FACTS),
                    Folded('More', (NumberField('gap', 'Gap'),)),
                    RunButton('go', 'Go', _RUNS),
                ),
            ),
            Tab('Other', (Facts(_OTHER_FACTS), Check('other', 'Other'))),
        ),
    )


class _EntryPoint:
    def __init__(self, module) -> None:
        self.name = module.spec.name
        self._module = module

    def load(self):
        return self._module


def _load(session) -> None:
    """The plugin loaded through the session's own discovery, as pip installs one."""
    from _lumascope.modules.plugins import PluginSpec

    module = types.ModuleType(_PLUGIN)
    module.spec = PluginSpec(
        name=_PLUGIN, version='1.0.0', requires_lvp_version='>=4.0.0', description=_PLUGIN
    )
    # Built before the discovery is patched: the API's first import reads the
    # entry points too (pydantic's plugins), which the patch would answer.
    panel = _panel()
    module.register = lambda ctx: ctx.plugins.panels.register(module.spec, panel)
    module.unregister = lambda ctx: None
    with patch('importlib.metadata.entry_points', return_value=[_EntryPoint(module)]):
        session.load_plugins(no_engineering=True)


@pytest.fixture(scope='module')
def started():
    with started_session(_INSTALLATION, faults_injected=True) as (app, session):
        _load(session)
        yield app, session


@contextlib.contextmanager
def _drawn(app, session):
    """The panels drawn on a main window that holds boxes, as the window draws them; released after."""
    from qt.plugin_panels import PluginPanels

    window = QMainWindow()
    window.setCentralWidget(QWidget())
    window.resize(1200, 800)
    box_window(window)
    panels = PluginPanels(session, window)
    app.processEvents()
    try:
        yield window, panels
    finally:
        panels.release()
        _RUNS.release.set()
        pump_until(app, lambda: session.plugins.panels.panel_state(_PLUGIN).run is None)
        drain_redraws(app)
        _RUNS.reset()


@pytest.fixture
def drawn(started):
    app, session = started
    with _drawn(app, session) as (window, panels):
        yield app, session, window, panels


def _dock(panels):
    (dock,) = panels.docks
    return dock


def _button(widget, text: str) -> QPushButton:
    return next(b for b in widget.findChildren(QPushButton) if b.text() == text)


def _status(dock) -> str:
    # The strip's status line, as the person reads it.
    return dock._status.text()


def _by_another_client(work) -> None:
    """What a script does: on a thread of its own, the window pressing nothing."""
    thread = threading.Thread(target=work)
    thread.start()
    thread.join(_WAIT_S)
    assert not thread.is_alive()


def _boxes(window) -> list[QMessageBox]:
    return [box for box in window.findChildren(QMessageBox) if box.isVisible()]


def test_every_control_kind_is_drawn_from_its_description(drawn):
    _app, session, _window, panels = drawn
    dock = _dock(panels)
    assert dock.windowTitle() == 'Check Panel'
    tabs = dock.findChild(QTabWidget)
    assert [tabs.tabText(i) for i in range(tabs.count())] == ['Main', 'Other']
    main = tabs.widget(0)
    (choice,) = main.findChildren(QComboBox)
    assert [choice.itemText(i) for i in range(choice.count())] == ['fast', 'slow']
    assert choice.currentText() == 'slow'
    assert [f.placeholderText() for f in main.findChildren(QLineEdit)] == ['frames', 'a note', '']
    assert [c.text() for c in main.findChildren(QCheckBox)] == ['Dark']
    objective = session.scope.runtime_state.optics_status.objective
    assert f'objective {objective}' in [label.text() for label in main.findChildren(QLabel)]
    assert _button(main, 'Go').isEnabled()
    # The fold's controls are hidden until its heading is opened.
    (heading,) = main.findChildren(QToolButton)
    gap = main.findChildren(QLineEdit)[2]
    assert heading.text() == 'More' and not gap.isVisibleTo(main)
    heading.click()
    assert gap.isVisibleTo(main)


def test_a_press_hands_the_run_its_own_tabs_typed_values_and_the_strip_follows_the_run(drawn):
    app, _session, _window, panels = drawn
    dock = _dock(panels)
    tabs = dock.findChild(QTabWidget)
    main = tabs.widget(0)
    choice = main.findChild(QComboBox)
    count, note, gap = main.findChildren(QLineEdit)
    choice.setCurrentText('fast')
    count.setText(' 7')
    note.setText('hello')
    main.findChild(QCheckBox).setChecked(True)
    gap.setText('2.5')
    tabs.widget(1).findChild(QCheckBox).setChecked(True)
    go = _button(main, 'Go')

    go.click()
    assert _RUNS.started.wait(_WAIT_S)
    pump_until(app, lambda: dock._stop.isEnabled())
    # The typed texts as the contract reads them; the other tab's box is not handed over.
    assert _RUNS.seen == [{'mode': 'fast', 'count': 7, 'note': 'hello', 'dark': True, 'gap': 2.5}]
    assert not go.isEnabled()
    assert _status(dock) == 'Go'

    _RUNS.release.set()
    pump_until(app, lambda: _status(dock) == 'Done')
    assert go.isEnabled() and not dock._stop.isEnabled()
    assert dock._result.text() == 'done'


def test_a_number_box_holding_no_number_is_refused_and_the_run_is_never_called(drawn, caplog):
    app, _session, _window, panels = drawn
    dock = _dock(panels)
    main = dock.findChild(QTabWidget).widget(0)
    main.findChildren(QLineEdit)[0].setText('seven')
    go = _button(main, 'Go')

    go.click()
    # The refusal is the request's answer, reported once under its label; the press ends.
    pump_until(app, lambda: go.isEnabled())
    refused = [r for r in caplog.records if 'not_a_number' in r.getMessage()]
    assert refused and _RUNS.seen == []


def test_stop_reaches_a_run_a_script_started(drawn):
    app, session, _window, panels = drawn
    dock = _dock(panels)
    started = session.plugins.panels.start_run(_PLUGIN, 'go', {})
    assert _RUNS.started.wait(_WAIT_S)
    pump_until(app, lambda: dock._stop.isEnabled())

    dock._stop.click()
    pump_until(app, lambda: _status(dock) == 'Stopped')
    from lumascope import PanelRunStoppedError

    with pytest.raises(PanelRunStoppedError):
        started.result(_WAIT_S)


def test_a_question_is_asked_on_the_main_window_docked_and_floated_and_answered_by_its_id(drawn):
    app, _session, window, panels = drawn
    dock = _dock(panels)
    _RUNS.ask = 'Is the slide in?'
    for floated, press, answer in ((False, 'Yes', True), (True, 'No', False)):
        dock.setFloating(floated)
        _RUNS.started.clear()
        _RUNS.release.clear()
        _button(dock, 'Go').click()
        pump_until(app, lambda: len(_boxes(window)) == 1)
        (box,) = _boxes(window)
        assert box.informativeText() == 'Is the slide in?'
        assert box.window() is window
        _button(box, press).click()
        pump_until(app, lambda answer=answer: len(_RUNS.answers) == (1 if answer else 2))
        assert _RUNS.answers[-1] is answer
        _RUNS.release.set()
        pump_until(app, lambda: _status(dock) == 'Done')
    dock.setFloating(False)


def test_a_question_that_leaves_the_state_is_taken_down_answering_nothing(drawn):
    app, session, window, panels = drawn
    dock = _dock(panels)
    _RUNS.ask = 'Is the slide in?'
    _button(dock, 'Go').click()
    pump_until(app, lambda: len(_boxes(window)) == 1)

    # The stop takes the question out of the state; the box goes with it.
    session.plugins.panels.stop_run(_PLUGIN)
    pump_until(app, lambda: _boxes(window) == [])
    pump_until(app, lambda: _status(dock) == 'Stopped')
    assert _RUNS.answers == []


def test_the_run_buttons_grey_while_the_controls_are_locked_with_no_run(drawn):
    app, session, _window, panels = drawn
    go = _button(_dock(panels), 'Go')
    taken = session.take_control('a script')
    try:
        pump_until(app, lambda: not go.isEnabled())
    finally:
        session.end_control(taken.control_session_id)
    pump_until(app, lambda: go.isEnabled())


def test_every_widget_action_is_recorded_once(drawn, caplog):
    _app, _session, _window, panels = drawn
    dock = _dock(panels)
    main = dock.findChild(QTabWidget).widget(0)
    choice = main.findChild(QComboBox)
    count = main.findChildren(QLineEdit)[0]
    caplog.clear()

    choice.activated.emit(0)
    count.setText('3')
    count.editingFinished.emit()
    main.findChild(QCheckBox).click()
    main.findChild(QToolButton).click()
    dock.setFloating(True)
    dock.toggleViewAction().trigger()
    dock.toggleViewAction().trigger()
    dock.close()

    recorded = [
        r.getMessage()
        for r in caplog.records
        if r.getMessage().split(' ', 1)[0] in ('SELECT', 'TEXT_INPUT', 'TOGGLE', 'WINDOW')
        and _PLUGIN in r.getMessage()
    ]
    # A float is recorded as a float, never as the dock closed and shown again.
    assert [line.split(' ', 1)[1] for line in recorded] == [
        f'{_PLUGIN}.mode slow',
        f'{_PLUGIN}.count 3',
        f'{_PLUGIN}.dark ON',
        f'{_PLUGIN}.More ON',
        f'plugin-panel {_PLUGIN} floated',
        f'plugin-panel {_PLUGIN} closed',
        f'plugin-panel {_PLUGIN} shown',
        f'plugin-panel {_PLUGIN} closed',
    ]


def test_a_facts_block_is_read_again_on_an_optics_change_while_shown(drawn):
    app, session, _window, panels = drawn
    main = _dock(panels).findChild(QTabWidget).widget(0)
    now = session.scope.runtime_state.optics_status.objective
    other = '20x Oly' if now != '20x Oly' else '4x Oly'
    try:
        _by_another_client(lambda: session.select_objective(other))
        pump_until(
            app,
            lambda: f'objective {other}' in [label.text() for label in main.findChildren(QLabel)],
        )
    finally:
        _by_another_client(lambda: session.select_objective(now))


def test_a_runs_progress_redraws_the_strip_and_reads_no_facts(drawn):
    app, _session, _window, panels = drawn
    dock = _dock(panels)
    _RUNS.ticks = 5
    _button(dock, 'Go').click()
    assert _RUNS.started.wait(_WAIT_S)
    pump_until(app, lambda: dock._stop.isEnabled())
    drain_redraws(app)
    reads = _MAIN_FACTS.reads
    for tick in range(1, 6):
        _RUNS.tick.release()
        pump_until(app, lambda tick=tick: _status(dock) == f'Go: tick {tick}')
    # A tick changes the run's state, not the scope's: no facts are read for it.
    assert _MAIN_FACTS.reads == reads
    _RUNS.release.set()
    pump_until(app, lambda: _status(dock) == 'Done')


def test_a_facts_read_that_raises_is_the_plugins_failure_once_and_is_not_read_again(drawn):
    app, session, _window, panels = drawn
    tabs = _dock(panels).findChild(QTabWidget)
    _OTHER_FACTS.raises = True
    try:
        tabs.setCurrentIndex(1)
        app.processEvents()
        reads = _OTHER_FACTS.reads
        tabs.setCurrentIndex(0)
        tabs.setCurrentIndex(1)
        app.processEvents()
        assert _OTHER_FACTS.reads == reads
    finally:
        _OTHER_FACTS.raises = False
        tabs.setCurrentIndex(0)
    health = {ns.namespace: ns for ns in session.plugins.health().namespaces}
    failures = [f for f in health['panels'].runtime_failures if f.plugin_name == _PLUGIN]
    assert [(f.hook, f.exc_type) for f in failures] == [('facts', 'RuntimeError')]


def test_the_window_menu_shows_and_hides_the_dock_and_greys_while_a_box_holds_the_window(drawn):
    app, _session, window, panels = drawn
    from qt import questions

    dock = _dock(panels)
    (entry,) = panels.menu.actions()
    assert entry.text() == 'Check Panel' and dock.isVisible()
    entry.trigger()
    assert not dock.isVisible()
    entry.trigger()
    assert dock.isVisible()

    box = questions.ask(window, 'Held', 'A box holds the window', 'Yes', 'No', lambda: None)
    pump_until(app, lambda: not entry.isEnabled())
    box.done(QMessageBox.StandardButton.Cancel)
    pump_until(app, lambda: entry.isEnabled())


def test_release_takes_the_window_menu_off_and_the_panel_hears_nothing_more(started):
    app, session = started
    with _drawn(app, session) as (window, panels):
        dock = _dock(panels)
        panels.release()
        assert 'Window' not in [a.text() for a in window.menuBar().actions()]
        before = _status(dock)
        session.plugins.panels.start_run(_PLUGIN, 'go', {})
        assert _RUNS.started.wait(_WAIT_S)
        drain_redraws(app)
        assert _status(dock) == before
