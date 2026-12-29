# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""A plugin's panel drawn by the Qt window: a left section, each control from its description, the run strip from the run state.

The panel decides nothing: a press hands the typed values to
``PanelRegistry.start_run``, Stop sends ``stop_run``, a question in the
run state is asked in a box on the main window and answered by its id, and
the strip draws ``panel_state``. Each check runs over a simulated session
with one plugin loaded through the session's own discovery, its panel
drawn by ``qt.plugin_panels.PluginPanels`` as a section of the window's
left accordion (``qt.main_window.LeftSections``) in the window's left side
panel (``qt.main_window.SidePanel``, its width, face and button sheet) on a
main window of its own, after a built-in section; a run is the test's
``_Runs``, which waits on its own events. A ``Facts``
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
from PySide6.QtCore import QPoint, QPointF, Qt  # noqa: E402
from PySide6.QtGui import QWheelEvent  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import (  # noqa: E402
    QCheckBox,
    QComboBox,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QStyle,
    QStyleOptionComboBox,
    QTabWidget,
    QGroupBox,
    QToolBox,
    QToolButton,
    QWidget,
)

from qt.panels.rows import WrappedText  # noqa: E402
from qt.tests.in_process import (  # noqa: E402
    box_window,
    drain_redraws,
    pump_until,
    started_session,
    the_windows_style,
)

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
        # What each tick says, and what the run answers.
        self.phase = 'tick'
        self.summary = 'done'
        self.files: tuple[str, ...] = ()
        # False: a run that goes on after its stop until it is let go.
        self.ends_at_its_stop = True
        # Each tick waits to be let go, so the window draws every one.
        self.tick = threading.Semaphore(0)

    def __call__(self, inputs):
        from lumascope import PanelRunResult

        self.seen.append(dict(inputs.values))
        if self.ends_at_its_stop:
            inputs.on_stop(lambda closing: self.release.set())
        self.started.set()
        if self.ask is not None:
            self.answers.append(inputs.ask(self.ask))
        for tick in range(1, self.ticks + 1):
            assert self.tick.acquire(timeout=_WAIT_S)
            inputs.progress(100 * tick / self.ticks, f'{self.phase} {tick}')
        self.release.wait(_WAIT_S)
        return PanelRunResult(self.summary, outputs=self.files)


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


# A real session folder on Windows, no space in it: wider than the side panel on one line.
_LONG_PATH = (
    r'C:\Users\scope\Documents\LumaViewPro_4.1.0\characterization_runs'
    r'\2026-12-21_183455_LS850_dark_current_sweep'
)
# Wider than the side panel on one line: the check's words must wrap.
_LONG_CHECK_LABEL = 'Subtract a dark frame from every frame of the run before it is saved'
# Wider than the side panel beside its box: a field's label must wrap too.
_LONG_FIELD_LABEL = 'Gap between the short and the long exposure (ms)'
# A form whose labels leave the choice less than its words need: a label's
# column is as wide as the longest word in any of them.
_LONG_WORD_LABEL = 'Quick run (proves the test; not a measurement)'
_LONG_CHOICES = ('unspecified', 'fluorescent_beads')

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
                    Check('dark', _LONG_CHECK_LABEL),
                    Facts(_MAIN_FACTS),
                    Folded('More', (NumberField('gap', _LONG_FIELD_LABEL),)),
                    RunButton('go', 'Go', _RUNS),
                ),
            ),
            Tab(
                'Other',
                (
                    Facts(_OTHER_FACTS),
                    Check('other', _LONG_WORD_LABEL),
                    Choice('sample', 'Sample type', _LONG_CHOICES, 'unspecified'),
                    TextField('lot', 'Bead lot'),
                ),
            ),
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
    from _lumascope.modules.plugins import PluginSpec, PluginsToLoad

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
        session._load_plugins(PluginsToLoad.ALL_BUT_ENGINEERING)


@pytest.fixture(scope='module')
def started():
    with started_session(_INSTALLATION, faults_injected=True) as (app, session):
        _load(session)
        yield app, session


@contextlib.contextmanager
def _drawn(app, session):
    """The panels drawn as sections of the left side panel's accordion, after a built-in section, on a main window at its minimum width that holds boxes, in the window's own style; released after."""
    from qt.main_window import LeftSections, SidePanel
    from qt.panels import Place, Section
    from qt.panels.motion_stage_map import StageMap
    from qt.plugin_panels import PluginPanels

    with the_windows_style(app):
        window = QMainWindow()
        window.resize(1024, 768)
        box_window(window)
        panels = PluginPanels(session, window)
        built_in = Section('Built In', 'built_in', QWidget())
        canvas = QWidget()
        window.setCentralWidget(canvas)
        sections = LeftSections([built_in, *panels.sections], StageMap(session))
        side = SidePanel(Place.LEFT, sections, 'LEFT_PANEL', canvas)
        side.place(canvas.width(), canvas.height())
        side.show()
        app.processEvents()
        try:
            yield window, panels
        finally:
            panels.release()
            _RUNS.release.set()
            pump_until(app, lambda: session.plugins.panels.panel_state(_PLUGIN).run_name is None)
            drain_redraws(app)
            _RUNS.reset()


@pytest.fixture
def drawn(started):
    """The panels drawn, the plugin's section opened as the app opens one."""
    app, session = started
    with _drawn(app, session) as (window, panels):
        assert _sections(window).choose('Check Panel')
        app.processEvents()
        yield app, session, window, panels


def _drawn_panel(panels):
    (panel,) = panels.drawn
    return panel


def _sections(window):
    from qt.main_window import LeftSections

    return window.findChild(LeftSections)


def _tabs(panel) -> list[QGroupBox]:
    """The panel's tabs, each a framed box, in their order."""
    return panel.findChildren(QGroupBox)


def _main(panel) -> QGroupBox:
    return _tabs(panel)[0]


def _button(widget, text: str) -> QPushButton:
    return next(b for b in widget.findChildren(QPushButton) if b.text() == text)


def _status(panel) -> str:
    # The strip's status line, as the person reads it.
    return panel._status.text()


def _by_another_client(work) -> None:
    """What a script does: on a thread of its own, the window pressing nothing."""
    thread = threading.Thread(target=work)
    thread.start()
    thread.join(_WAIT_S)
    assert not thread.is_alive()


def _boxes(window) -> list[QMessageBox]:
    return [box for box in window.findChildren(QMessageBox) if box.isVisible()]


def test_the_panel_is_a_left_section_after_the_built_in_ones_its_run_strip_in_view_under_its_scroll(
    drawn,
):
    _app, _session, window, panels = drawn
    panel = _drawn_panel(panels)
    sections = _sections(window)
    assert [sections.itemText(i) for i in range(sections.count())] == ['Built In', 'Check Panel']
    # The tabs scroll; the strip, Stop in it, stays in view under them, outside
    # their scroll, as Protocol's run buttons do.
    tabs_scroll = _scrolled_by(panel)
    assert isinstance(tabs_scroll, QScrollArea)
    assert not tabs_scroll.isAncestorOf(panel.strip)
    assert panel.strip.isVisible() and _button(panel.strip, 'Stop').isVisible()


def test_every_button_and_box_is_its_own_size_not_the_panels_width(drawn):
    app, _session, _window, panels = drawn
    panel = _drawn_panel(panels)
    main = _main(panel)
    # The folded field shown too, so it is laid out.
    _button(main, 'More').click()
    app.processEvents()
    sized = [_button(panel, 'Go'), panel._stop, main.findChild(QComboBox)]
    sized += main.findChildren(QLineEdit)
    assert [w.width() for w in sized] == [w.sizeHint().width() for w in sized]
    assert all(w.width() < panel.width() // 2 for w in sized)
    # Each button centered in its row.
    for button in sized[:2]:
        middle = button.parentWidget().width() // 2
        assert abs(button.geometry().center().x() - middle) <= 2, button.text()


def test_a_drop_down_shows_its_longest_choice_whole_whatever_its_forms_labels_take(started):
    """In the window's own style, each drop-down's room for words is more than its longest choice takes."""
    app, session = started
    with _drawn(app, session) as (window, panels):
        assert _sections(window).choose('Check Panel')
        app.processEvents()
        short = {}
        boxes = _drawn_panel(panels).findChildren(QComboBox)
        assert len(boxes) == 2
        for box in boxes:
            option = QStyleOptionComboBox()
            box.initStyleOption(option)
            room = box.style().subControlRect(
                QStyle.ComplexControl.CC_ComboBox,
                option,
                QStyle.SubControl.SC_ComboBoxEditField,
                box,
            )
            words = max(
                (box.itemText(i) for i in range(box.count())),
                key=box.fontMetrics().horizontalAdvance,
            )
            if room.width() <= box.fontMetrics().horizontalAdvance(words):
                short[words] = (room.width(), box.fontMetrics().horizontalAdvance(words))
        assert short == {}


def test_a_name_box_keeps_its_own_width_whatever_its_forms_labels_take(drawn):
    """A box with no room beside its label goes under it whole, on any platform's font."""
    _app, _session, _window, panels = drawn
    (lot,) = _tabs(_drawn_panel(panels))[1].findChildren(QLineEdit)
    assert lot.width() == lot.sizeHint().width()


def _scrolled_by(widget: QWidget) -> QScrollArea | None:
    parent = widget.parentWidget()
    while parent is not None and not isinstance(parent, QScrollArea):
        parent = parent.parentWidget()
    return parent


def test_a_persons_open_of_the_section_is_recorded_once_and_reads_its_facts(started, caplog):
    app, session = started
    with _drawn(app, session) as (window, _panels):
        sections = _sections(window)
        assert sections.currentIndex() == 0
        reads = _MAIN_FACTS.reads
        caplog.clear()
        # As a person's press on its header opens it.
        sections.setCurrentIndex(1)
        app.processEvents()
        assert _MAIN_FACTS.reads > reads
        opened = [r.getMessage() for r in caplog.records if r.getMessage().startswith('SELECT ')]
        assert opened == [f'SELECT SETTINGS_SECTION {_PLUGIN}']


def test_every_control_kind_is_drawn_from_its_description(drawn):
    _app, session, _window, panels = drawn
    tabs = _tabs(_drawn_panel(panels))
    # Every tab open, a framed box titled with the tab's title.
    assert [tab.title() for tab in tabs] == ['Main', 'Other']
    assert all(tab.isVisible() for tab in tabs)
    main, other = tabs
    assert [f.text().startswith('objective ') for f in other.findChildren(WrappedText)] == [True]
    (choice,) = main.findChildren(QComboBox)
    assert [choice.itemText(i) for i in range(choice.count())] == ['fast', 'slow']
    assert choice.currentText() == 'slow'
    assert [f.placeholderText() for f in main.findChildren(QLineEdit)] == ['frames', 'a note', '']
    assert len(main.findChildren(QCheckBox)) == 1
    labels = [label.text() for label in main.findChildren(QLabel)]
    assert _LONG_CHECK_LABEL in labels
    objective = session.scope.runtime_state.optics_status.objective
    assert [f.text() for f in main.findChildren(WrappedText)] == [f'objective {objective}']
    assert _button(main, 'Go').isEnabled()


def test_the_panel_is_drawn_as_the_windows_own_sections_are(drawn):
    """No stock tab pane, accordion, fold button or progress bar: each control is drawn as the built-in panels draw theirs."""
    from qt.commit_box import CommitBox
    from qt.style import BUTTON_PX

    _app, _session, _window, panels = drawn
    panel = _drawn_panel(panels)
    for stock in (QTabWidget, QToolBox, QToolButton, QProgressBar):
        assert panel.findChildren(stock) == [] and panel.strip.findChildren(stock) == [], stock
    main = _main(panel)
    fields = main.findChildren(QLineEdit)
    assert fields and all(isinstance(f, CommitBox) and f.height() == BUTTON_PX for f in fields)
    choice = main.findChild(QComboBox)
    assert choice.height() == BUTTON_PX
    assert choice.sizeAdjustPolicy() == QComboBox.SizeAdjustPolicy.AdjustToContents
    # A check is a bare box beside its own label, which wraps.
    (check,) = main.findChildren(QCheckBox)
    assert check.text() == ''
    (label,) = [w for w in main.findChildren(QLabel) if w.text() == _LONG_CHECK_LABEL]
    assert label.wordWrap()
    for button in (_button(main, 'Go'), panel._stop):
        assert button.height() == BUTTON_PX, button.text()


def test_nothing_in_the_section_scrolls_sideways_at_the_side_panels_width(drawn):
    app, _session, window, panels = drawn
    panel = _drawn_panel(panels)
    _button(_main(panel), 'More').click()
    app.processEvents()
    scrolls = _sections(window).findChildren(QScrollArea)
    assert scrolls
    sideways = [s for s in scrolls if s.isVisibleTo(window) and s.horizontalScrollBar().isVisible()]
    assert sideways == []
    # The section's own scroll the one in it: no tab scrolls inside the section.
    assert [s for s in scrolls if _drawn_panel(panels).isAncestorOf(s)] == []


def _sideways(window) -> list[QScrollArea]:
    return [
        s
        for s in _sections(window).findChildren(QScrollArea)
        if s.isVisibleTo(window) and s.horizontalScrollBar().maximum() > 0
    ]


def test_a_path_a_run_says_or_answers_never_makes_the_section_scroll_sideways(drawn):
    app, _session, window, panels = drawn
    panel = _drawn_panel(panels)
    _RUNS.ticks = 1
    _RUNS.phase = f'complete -> {_LONG_PATH}'
    _RUNS.summary = '1 passed, 0 failed'
    _RUNS.files = (_LONG_PATH,)
    room = panel.strip.width()

    _button(panel, 'Go').click()
    _RUNS.tick.release()
    pump_until(app, lambda: _LONG_PATH in _status(panel))
    app.processEvents()
    assert _sideways(window) == [] and panel.strip.width() == room

    _RUNS.release.set()
    pump_until(app, lambda: _status(panel) == 'Done')
    app.processEvents()
    assert _sideways(window) == [] and panel.strip.width() == room
    # Every line of it in view, and the path as the run gave it.
    assert panel._result.height() >= panel._result.document().size().height()
    assert panel._result.text() == f'1 passed, 0 failed\n{_LONG_PATH}'


def test_a_persons_selection_in_the_result_outlives_a_redraw(drawn):
    app, _session, _window, panels = drawn
    panel = _drawn_panel(panels)
    _RUNS.files = (_LONG_PATH,)
    _RUNS.release.set()
    _button(panel, 'Go').click()
    pump_until(app, lambda: panel._result.text() == f'done\n{_LONG_PATH}')

    panel._result.selectAll()
    panel.redraw()
    assert panel._result.createMimeDataFromSelection().text() == f'done\n{_LONG_PATH}'


def test_a_facts_line_is_drawn_as_a_label_and_leaves_the_wheel_and_tab_to_the_panel(drawn):
    app, _session, _window, panels = drawn
    main = _main(_drawn_panel(panels))
    (facts,) = main.findChildren(WrappedText)
    label = main.findChildren(QLabel)[0]

    # The palette's text box is black on light grey: its words are a label's, light on the panel's dark.
    def ground_and_words(widget):
        image = widget.grab().toImage()
        greys = [
            image.pixelColor(x, y).lightness()
            for x in range(image.width())
            for y in range(image.height())
        ]
        # The commonest is the background, the lightest the words.
        return max(set(greys), key=greys.count), max(greys)

    assert ground_and_words(facts) == ground_and_words(label)

    size = facts.font().pointSizeF(), facts.font().pixelSize()
    middle = QPointF(facts.rect().center())
    turned = QWheelEvent(
        middle,
        facts.mapToGlobal(middle),
        QPoint(),
        QPoint(0, 120),
        Qt.MouseButton.NoButton,
        Qt.KeyboardModifier.ControlModifier,
        Qt.ScrollPhase.NoScrollPhase,
        False,
    )
    app.sendEvent(facts.viewport(), turned)
    assert (facts.font().pointSizeF(), facts.font().pixelSize()) == size
    assert not facts.focusPolicy() & Qt.FocusPolicy.TabFocus


def test_a_fold_starts_closed_and_its_header_opens_and_closes_it(drawn):
    _app, _session, _window, panels = drawn
    main = _main(_drawn_panel(panels))
    heading = _button(main, 'More')
    gap = main.findChildren(QLineEdit)[2]
    assert not gap.isVisibleTo(main)
    heading.click()
    assert gap.isVisibleTo(main)
    heading.click()
    assert not gap.isVisibleTo(main)


def test_a_press_hands_the_run_its_own_tabs_typed_values_and_the_strip_follows_the_run(drawn):
    app, _session, _window, panels = drawn
    panel = _drawn_panel(panels)
    main, other = _tabs(panel)
    choice = main.findChild(QComboBox)
    count, note, gap = main.findChildren(QLineEdit)
    choice.setCurrentText('fast')
    count.setText(' 7')
    note.setText('hello')
    main.findChild(QCheckBox).setChecked(True)
    gap.setText('2.5')
    other.findChild(QCheckBox).setChecked(True)
    go = _button(main, 'Go')

    go.click()
    assert _RUNS.started.wait(_WAIT_S)
    pump_until(app, lambda: panel._stop.isEnabled())
    # The typed texts as the contract reads them; the other tab's box is not handed over.
    assert _RUNS.seen == [{'mode': 'fast', 'count': 7, 'note': 'hello', 'dark': True, 'gap': 2.5}]
    assert not go.isEnabled()
    assert _status(panel) == 'Go'

    _RUNS.release.set()
    pump_until(app, lambda: _status(panel) == 'Done')
    assert go.isEnabled() and not panel._stop.isEnabled()
    assert panel._result.text() == 'done'


def test_a_number_box_holding_no_number_is_refused_and_the_run_is_never_called(drawn, caplog):
    app, _session, _window, panels = drawn
    main = _main(_drawn_panel(panels))
    main.findChildren(QLineEdit)[0].setText('seven')
    go = _button(main, 'Go')

    go.click()
    # The refusal is the request's answer, reported once under its label; the press ends.
    pump_until(app, lambda: go.isEnabled())
    refused = [r for r in caplog.records if 'not_a_number' in r.getMessage()]
    assert refused and _RUNS.seen == []


def test_stop_reaches_a_run_a_script_started(drawn):
    app, session, _window, panels = drawn
    panel = _drawn_panel(panels)
    started = session.plugins.panels.start_run(_PLUGIN, 'go', {})
    assert _RUNS.started.wait(_WAIT_S)
    pump_until(app, lambda: panel._stop.isEnabled())

    panel._stop.click()
    pump_until(app, lambda: _status(panel) == 'Stopped')
    from lumascope import PanelRunStoppedError

    with pytest.raises(PanelRunStoppedError):
        started.result(_WAIT_S)


@pytest.mark.parametrize('stopped_by', ['the panel', 'a script'])
def test_a_stopped_run_reads_stopping_with_stop_grey_until_it_ends(drawn, stopped_by):
    app, session, _window, panels = drawn
    panel = _drawn_panel(panels)
    _RUNS.ends_at_its_stop = False
    _RUNS.ticks = 1
    _button(panel, 'Go').click()
    assert _RUNS.started.wait(_WAIT_S)
    pump_until(app, lambda: panel._stop.isEnabled())

    if stopped_by == 'the panel':
        panel._stop.click()
    else:
        _by_another_client(lambda: session.plugins.panels.stop_run(_PLUGIN))
    pump_until(app, lambda: _status(panel) == 'Stopping...')
    assert not panel._stop.isEnabled()

    # Progress said after the stop takes nothing back.
    _RUNS.tick.release()
    pump_until(app, lambda: session.plugins.panels.panel_state(_PLUGIN).status == 'tick 1')
    drain_redraws(app)
    assert _status(panel) == 'Stopping...' and not panel._stop.isEnabled()

    _RUNS.release.set()
    pump_until(app, lambda: _status(panel) == 'Stopped')


def test_a_question_is_asked_on_the_main_window_titled_for_the_panel_and_answered_by_its_id(drawn):
    app, _session, window, panels = drawn
    panel = _drawn_panel(panels)
    _RUNS.ask = 'Is the slide in?'
    for press, answer in (('Yes', True), ('No', False)):
        _RUNS.started.clear()
        _RUNS.release.clear()
        _button(panel, 'Go').click()
        pump_until(app, lambda: len(_boxes(window)) == 1)
        (box,) = _boxes(window)
        assert box.informativeText() == 'Is the slide in?'
        assert box.window() is window and box.text() == 'Check Panel'
        _button(box, press).click()
        pump_until(app, lambda answer=answer: len(_RUNS.answers) == (1 if answer else 2))
        assert _RUNS.answers[-1] is answer
        _RUNS.release.set()
        pump_until(app, lambda: _status(panel) == 'Done')


def test_a_question_that_leaves_the_state_is_taken_down_answering_nothing(drawn):
    app, session, window, panels = drawn
    panel = _drawn_panel(panels)
    _RUNS.ask = 'Is the slide in?'
    _button(panel, 'Go').click()
    pump_until(app, lambda: len(_boxes(window)) == 1)

    # The stop takes the question out of the state; the box goes with it.
    session.plugins.panels.stop_run(_PLUGIN)
    pump_until(app, lambda: _boxes(window) == [])
    pump_until(app, lambda: _status(panel) == 'Stopped')
    assert _RUNS.answers == []


def test_the_run_buttons_grey_while_the_controls_are_locked_with_no_run(drawn):
    app, session, _window, panels = drawn
    go = _button(_drawn_panel(panels), 'Go')
    taken = session.take_control('a script')
    try:
        pump_until(app, lambda: not go.isEnabled())
    finally:
        session.end_control(taken.control_session_id)
    pump_until(app, lambda: go.isEnabled())


def test_every_widget_action_is_recorded_once(drawn, caplog):
    _app, _session, _window, panels = drawn
    main = _main(_drawn_panel(panels))
    choice = main.findChild(QComboBox)
    count = main.findChildren(QLineEdit)[0]
    caplog.clear()

    choice.activated.emit(0)
    # Typed and committed with Enter, as a person commits a box.
    QTest.keyClicks(count, '3')
    QTest.keyClick(count, Qt.Key.Key_Return)
    main.findChild(QCheckBox).click()
    _button(main, 'More').click()

    recorded = [
        r.getMessage()
        for r in caplog.records
        if r.getMessage().split(' ', 1)[0] in ('SELECT', 'TEXT_INPUT', 'TOGGLE')
        and _PLUGIN in r.getMessage()
    ]
    assert [line.split(' ', 1)[1] for line in recorded] == [
        f'{_PLUGIN}.mode slow',
        f'{_PLUGIN}.count 3',
        f'{_PLUGIN}.dark ON',
        f'{_PLUGIN}.More ON',
    ]


def test_a_facts_block_is_read_again_on_an_optics_change_while_shown(drawn):
    app, session, _window, panels = drawn
    main = _main(_drawn_panel(panels))
    now = session.scope.runtime_state.optics_status.objective
    other = '20x Oly' if now != '20x Oly' else '4x Oly'
    try:
        _by_another_client(lambda: session.select_objective(other))
        pump_until(
            app,
            lambda: [f.text() for f in main.findChildren(WrappedText)] == [f'objective {other}'],
        )
    finally:
        _by_another_client(lambda: session.select_objective(now))


def test_a_runs_progress_redraws_the_strip_and_reads_no_facts(drawn):
    app, _session, _window, panels = drawn
    panel = _drawn_panel(panels)
    _RUNS.ticks = 5
    _button(panel, 'Go').click()
    assert _RUNS.started.wait(_WAIT_S)
    pump_until(app, lambda: panel._stop.isEnabled())
    drain_redraws(app)
    reads = _MAIN_FACTS.reads
    for tick in range(1, 6):
        _RUNS.tick.release()
        # The run, its percent and its phase, in words, as Protocol's footer states its progress.
        pump_until(app, lambda tick=tick: _status(panel) == f'Go {20 * tick}%: tick {tick}')
    # A tick changes the run's state, not the scope's: no facts are read for it.
    assert _MAIN_FACTS.reads == reads
    _RUNS.release.set()
    pump_until(app, lambda: _status(panel) == 'Done')


def test_a_facts_read_that_raises_is_the_plugins_failure_once_and_is_not_read_again(drawn):
    app, session, window, _panels = drawn
    sections = _sections(window)
    _OTHER_FACTS.raises = True
    try:
        # The section folded and opened again: its facts are read, and the read raises.
        before = _OTHER_FACTS.reads
        sections.setCurrentIndex(0)
        sections.setCurrentIndex(1)
        app.processEvents()
        reads = _OTHER_FACTS.reads
        assert reads > before
        # Nor read again at the next open.
        sections.setCurrentIndex(0)
        sections.setCurrentIndex(1)
        app.processEvents()
        assert _OTHER_FACTS.reads == reads
    finally:
        _OTHER_FACTS.raises = False
    health = {ns.namespace: ns for ns in session.plugins.health().namespaces}
    failures = [f for f in health['panels'].runtime_failures if f.plugin_name == _PLUGIN]
    assert [(f.hook, f.exc_type) for f in failures] == [('facts', 'RuntimeError')]


def test_after_release_the_panel_hears_nothing_more(started):
    app, session = started
    with _drawn(app, session) as (_window, panels):
        panel = _drawn_panel(panels)
        panels.release()
        before = _status(panel)
        session.plugins.panels.start_run(_PLUGIN, 'go', {})
        assert _RUNS.started.wait(_WAIT_S)
        drain_redraws(app)
        assert _status(panel) == before
