# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The walk driver (``qt.walk``): each step is performed as a person would, or stops the walk with its reason and runs nothing after it.

The window is the real one over a simulated session, its panels shown and
its image not drawn, so it needs no OpenGL; one window serves every test.
Each test hands a ``Walk`` its steps and reads what a person would find: the
outcome, the session's own state, the interactions log.

The module enters an installation at import, so it runs in a pytest
process of its own, started by ``test_in_process_checks``.
"""

import qt.testing as testing  # before the API's first import, so its logs go to the installation

_INSTALLATION = testing.make_installation(microscope='LS850', prefix='lvp_qt_walk_')
testing.enter(_INSTALLATION)

import concurrent.futures  # noqa: E402
import time  # noqa: E402
import types  # noqa: E402

import pytest  # noqa: E402
from PySide6.QtCore import QTimer  # noqa: E402
from PySide6.QtWidgets import QApplication, QComboBox  # noqa: E402

from qt import file_dialogs, modality  # noqa: E402
from qt.tests.in_process import drain_redraws, pump_until  # noqa: E402

_KEEP = {'do': 'keep_startup_notices'}


@pytest.fixture(scope='module')
def lvp():
    from _lumascope.modules.plugins import PluginsToLoad
    from _lumascope.modules.scope_session import ScopeSession
    from _lumascope.rest.served import ServedBeside

    from qt.dispatch import install_ui_dispatcher
    from qt.main_window import MainWindow

    app = QApplication.instance() or QApplication(['test', '-platform', 'offscreen'])
    try:
        with testing.isolated_session(_INSTALLATION) as session:
            session._load_plugins(PluginsToLoad.ALL_BUT_ENGINEERING)
            install_ui_dispatcher()
            window = MainWindow('walk', lambda: None)
            window.resize(1600, 1000)
            window.show()
            try:
                for _piece in window.fit(session, ServedBeside(lambda session: None)):
                    pass
                # What ``show_tools`` shows, but for the image, which needs OpenGL.
                for panel in window._canvas.side_panels:
                    panel.show()
                window._canvas.camera_row.show()
                window._canvas.place_overlays()
                window.panels_started()
                window.start_questions_settled()
                yield types.SimpleNamespace(app=app, session=session, window=window)
            finally:
                window.release()
                window.allow_close()
                window.close()
                drain_redraws(app)
                ScopeSession.set_ui_dispatcher(None)
    finally:
        _INSTALLATION.remove()


@pytest.fixture
def walk(lvp, tmp_path):
    """Perform steps on the window to their end; returns the ``Walk``, with the exit codes it ended the program with."""
    from qt.walk import Walk

    def perform(*steps: dict) -> Walk:
        ended: list[int] = []
        done = Walk(
            # Kept, so no walk here waits for the start's notices to go quiet.
            [_KEEP, *steps],
            source='test',
            window=lvp.window,
            session=lvp.session,
            shot_dir=tmp_path,
            stop_dir=tmp_path,
            end=ended.append,
        )
        done.start()
        pump_until(lvp.app, lambda: done.finished, 60)
        done.exit_codes = ended
        return done

    yield perform
    while (box := modality.held_by()) is not None:
        box.close()
        lvp.app.processEvents()
    file_dialogs.answer_by(None)


def _interactions() -> str:
    return next(_INSTALLATION.log_dir.glob('gui_interactions*.log')).read_text()


def _press(name: str) -> dict:
    return {'do': 'press', 'path': name}


def test_a_typed_value_is_recorded_before_the_press_that_leaves_the_box(walk):
    before = len(_interactions())
    done = walk(
        {'do': 'type', 'path': 'EXP', 'text': '12', 'commit': False},
        _press('AUTO_GAIN'),
        _press('AUTO_GAIN'),
    )
    assert done.outcome == 'done'
    recorded = _interactions()[before:]
    assert 0 <= recorded.index('TEXT_INPUT EXP_BF 12') < recorded.index('AUTO_GAIN'), recorded


def test_a_still_is_taken_with_the_camera_row_hidden_as_the_mouse_rests(lvp, walk):
    lvp.window._canvas.camera_row._set_row_shown(False)
    done = walk(_press('LIVE_CAPTURE'), {'do': 'wait'})
    assert done.outcome == 'done'
    assert list((_INSTALLATION.live_folder / 'Manual').glob('*.tif*'))


def test_a_step_that_cannot_be_performed_stops_the_walk_naming_its_control(lvp, walk):
    """An unknown name, a control of a closed section, a disabled one, one under a box: each stops, and the later step is not run."""
    from qt import questions

    lvp.window.select_panel('Microscope Settings')
    channel = lvp.session.shown_channel.channel
    later = _press('CHANNEL_Ex488')
    outcomes = {
        name: walk(_press(name), later).outcome for name in ('NO_SUCH_CONTROL', 'INSERT_STEP')
    }
    assert not lvp.window._canvas.camera_row._stop.isEnabled()
    outcomes['STOP'] = walk(_press('STOP'), later).outcome
    questions.ask(lvp.window, 'Really', 'Sure?', 'Yes', 'No', on_confirm=lambda: None)
    outcomes['LED'] = walk(_press('LED'), later).outcome
    outcomes['wait'] = walk({'do': 'wait'}, later).outcome
    assert {name: outcome.split('): ', 1)[1] for name, outcome in outcomes.items()} == {
        'NO_SUCH_CONTROL': "no controls are named 'NO_SUCH_CONTROL'",
        'INSERT_STEP': 'INSERT_STEP is not shown: PROTOCOL_PANEL is closed',
        'STOP': 'STOP is disabled',
        'LED': "a box is open ('Really'); answer it first",
        'wait': "a box is open ('Really'); answer it first",
    }
    assert all(outcome.startswith('stopped at step 2') for outcome in outcomes.values())
    assert lvp.session.shown_channel.channel == channel


def test_an_answer_presses_the_box_on_top_by_its_words(lvp, walk):
    from qt import questions

    answered = []
    questions.ask(
        lvp.window, 'Really', 'Sure?', 'Yes', 'No', on_confirm=lambda: answered.append('Yes')
    )
    done = walk({'do': 'answer', 'button': 'Yes'}, {'do': 'wait'})
    assert (done.outcome, answered) == ('done', ['Yes'])
    missing = walk({'do': 'answer', 'button': 'Yes', 'timeout_s': 0.2})
    assert "no box or notice is up, with no 'Yes'" in missing.outcome


def test_a_picker_takes_the_answer_given_ahead_across_the_question_before_it(walk):
    """Load with unsaved steps asks first: the answer waits for the picker behind the question."""
    protocol = _INSTALLATION.live_folder / 'saved.tsv'
    done = walk(
        _press('SETTINGS_SECTION_PROTOCOL'),
        _press('ACQUIRE_IMAGE'),
        _press('INSERT_STEP'),
        {'do': 'wait'},
        {'do': 'choose', 'path': 'SAVE_PROTOCOL_AS', 'file': str(protocol)},
        {'do': 'wait'},
        _press('INSERT_STEP'),
        {'do': 'wait'},
        {'do': 'choose', 'path': 'LOAD_PROTOCOL', 'file': str(protocol)},
        {'do': 'answer', 'button': "Don't Save"},
        {'do': 'wait'},
        {'do': 'read', 'path': 'STEP_TOTAL', 'props': ['text']},
    )
    assert done.outcome == 'done'
    assert protocol.exists()
    assert done.reads[0]['props'] == {'text': '1'}


def test_a_picker_with_no_answer_and_an_answer_no_picker_took_stop_the_walk(lvp, walk):
    lvp.window.select_panel('Protocol')
    unanswered = walk(_press('SAVE_PROTOCOL_AS'), _press('NEW_PROTOCOL'))
    assert 'a file picker (saveas_protocol) had no answer' in unanswered.outcome
    assert walk(_press('INSERT_STEP'), {'do': 'wait'}).outcome == 'done'
    untaken = walk(
        {'do': 'choose', 'path': 'LOAD_PROTOCOL', 'cancel': True},
        {'do': 'answer', 'button': 'Cancel'},
    )
    assert untaken.outcome == 'stopped at its end: no picker took the answer a choose gave'


def test_an_open_list_and_a_window_of_its_own_are_in_their_pictures_and_refuse_the_whole_windows(
    lvp, walk
):
    lvp.window.select_panel('Microscope Settings')
    done = walk(
        _press('IMAGE_MODE'),
        {'do': 'shot', 'name': 'list', 'path': 'IMAGE_MODE_LIST'},
        {'do': 'select', 'path': 'IMAGE_MODE', 'value': 'Scientific (12-bit)'},
        {'do': 'read', 'path': 'IMAGE_MODE', 'props': ['text', 'open', 'shown']},
        _press('OPEN_ADVANCED_SETTINGS'),
        {'do': 'shot', 'name': 'advanced', 'path': 'ADVANCED_SETTINGS'},
        {'do': 'shot', 'name': 'whole'},
    )
    assert "'Advanced Settings' is open in a window of its own" in done.outcome
    assert [path.name for path in done.shots] == ['list.png', 'advanced.png']
    assert done.reads[0]['props'] == {'text': 'Scientific (12-bit)', 'open': False, 'shown': True}
    assert walk(_press('CLOSE_ADVANCED_SETTINGS')).outcome == 'done'
    unlisted = walk({'do': 'select', 'path': 'IMAGE_MODE', 'value': '9-bit'})
    assert "IMAGE_MODE has no '9-bit' to pick" in unlisted.outcome


def test_a_list_closed_under_a_select_is_opened_again_and_the_value_taken(lvp, walk):
    """As the system closes it when a person clicks in another program: the pick is made, not lost."""
    lvp.window.select_panel('Microscope Settings')
    (mode,) = (
        box
        for box in lvp.window.findChildren(QComboBox)
        if box.accessibleIdentifier() == 'IMAGE_MODE'
    )
    value = next(mode.itemText(row) for row in range(mode.count()) if row != mode.currentIndex())
    closed = []

    def close_the_first_list():
        if mode.view().isVisible():
            mode.hidePopup()
            closed.append(True)
            timer.stop()

    timer = QTimer()
    timer.timeout.connect(close_the_first_list)
    timer.start(20)
    done = walk({'do': 'select', 'path': 'IMAGE_MODE', 'value': value})
    assert (done.outcome, closed, mode.currentText()) == ('done', [True], value)


def test_an_unattended_walk_ends_the_program_whatever_stopped_it(walk, monkeypatch):
    """Exit 1 with a picture of the window on a stop, the driver's own error included; 0 when it is done."""
    from qt.walk import Walk

    quit_step = {'do': 'quit'}
    assert walk(quit_step).exit_codes == [0]
    stopped = walk(_press('NO_SUCH_CONTROL'), quit_step)
    assert stopped.exit_codes == [1]
    assert [path.name for path in stopped.shots] == ['stopped_at_step_2.png']

    def broken(self, step):
        raise ZeroDivisionError('the test broke the driver')

    # A stand-in by design: a defect put in the driver, which has none to call on.
    monkeypatch.setattr(Walk, '_press', broken)
    monkeypatch.setattr('sys.excepthook', lambda *raised: None)
    raised = walk(_press('LED'), quit_step)
    assert raised.exit_codes == [1]
    assert 'the test broke the driver' in raised.outcome


def test_a_start_that_never_finishes_ends_an_unattended_walk_at_its_limit(lvp, tmp_path):
    """Exit 1 once the limit has passed since the launch; a start that finished in time is left to its walk."""
    from qt.walk import START_LIMIT_S, perform_when_started

    def exit_code(started: concurrent.futures.Future) -> int:
        # A stand-in by design: the simulator has no fault that keeps a start from finishing.
        host = types.SimpleNamespace(
            started=started,
            window=types.SimpleNamespace(bring_up_view=types.SimpleNamespace(step='Homing')),
            run_when_started=lambda use: None,
        )
        perform_when_started(
            host,
            (tmp_path / 'walk.json', [{'do': 'quit'}]),
            launched_s=time.monotonic() - START_LIMIT_S,
            stop_dir=tmp_path,
        )
        # Ends the loop only when the limit, already past, did not.
        QTimer.singleShot(200, lambda: lvp.app.exit(99))
        return lvp.app.exec()

    finished = concurrent.futures.Future()
    finished.set_result(None)
    assert exit_code(finished) == 99
    assert exit_code(concurrent.futures.Future()) == 1
