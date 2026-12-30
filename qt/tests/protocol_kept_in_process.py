# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The Protocol panel loses nothing of a person's protocol: not its unsaved steps, not a step's name, not a file that would not open.

Cancel on the question about unsaved changes keeps the protocol, for New
and for Load; a remembered protocol file the start could not open is never
written over by Save; and Change and the name box keep or give a step's
name as typed.

The module enters an installation at import, so it runs in a pytest process
of its own, started by ``test_in_process_checks``.
"""

import qt.testing as testing  # before the API's first import, so its logs go to the installation

_INSTALLATION = testing.make_installation(prefix='lvp_qt_protocol_kept_')
testing.enter(_INSTALLATION)

import threading  # noqa: E402

import pytest  # noqa: E402

from qt.tests.in_process import (  # noqa: E402
    box_window,
    drain_redraws,
    panel_context,
    pump_until,
    started_session,
)


@pytest.fixture(scope='module')
def session():
    with started_session(_INSTALLATION) as started:
        yield started


@pytest.fixture
def picker():
    """A script answering the panel's file pickers, which no check can press; one it was given no answer for is canceled and kept."""
    from qt import file_dialogs

    script = file_dialogs.ScriptedAnswers()
    file_dialogs.answer_by(script)
    yield script
    file_dialogs.answer_by(None)


@pytest.fixture
def two_steps(session, tmp_path):
    """The protocol shown: two steps of the shown channel, saved as ``mine.tsv``, the first named ``kept_name``."""
    from _lumascope.modules.acquire_mode import AcquireMode

    _app, session = session
    shown = session.shown_channel.channel
    for record in session.scope.channel_identity.channels:
        channel = record.key_name
        session.set_channel_settings(
            channel, acquire=AcquireMode.IMAGE if channel == shown else None
        )
    empty = tmp_path / 'empty.tsv'
    session.save_protocol(session.create_empty_protocol(), empty)
    protocol = _off_the_window(lambda: session.open_protocol(empty))
    for _ in range(2):
        session.add_step(protocol)
    session.rename_step(protocol, 0, 'kept_name')
    session.save_protocol(protocol, tmp_path / 'mine.tsv')
    return protocol


@pytest.fixture
def panel(session, two_steps):
    """The panel over the two steps, in a window of its own, its first step the one it is on."""
    app, session = session
    from qt.panels.protocol import ProtocolPanel

    window = box_window()
    made = ProtocolPanel(panel_context(session))
    made.setParent(window)
    made.resize(window.size())
    made.show()
    made.go_to_step(0)
    pump_until(app, lambda: made.step_number.text() == '1')
    _settle(app, session)
    yield made
    _settle(app, session)
    made.close_panel()
    drain_redraws(app)
    window.close()


def _off_the_window(call):
    """``call``'s answer, made on a thread of its own: a member that waits on the lanes is refused on the window's."""
    answer = []
    thread = threading.Thread(target=lambda: answer.append(call()))
    thread.start()
    thread.join(60)
    assert answer, 'the call did not return'
    return answer[0]


def _settle(app, session) -> None:
    """Return once every request sent before this has been answered and drawn, and the stage stands."""
    from _lumascope.modules import gui_request

    drain_redraws(app)
    answered = threading.Event()
    gui_request.submit_reported(
        lambda: None, answered.set, 'A_SETTLE', lane=session.executor_bundle.worker_pool
    )
    pump_until(app, answered.is_set)
    pump_until(app, lambda: not session.scope.motion.is_any_axis_moving())
    drain_redraws(app)


def _type(box, text: str) -> None:
    """Click in the box and replace what it holds with ``text``, the person still in it."""
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest

    box.setFocus()
    box.selectAll()
    QTest.keyClick(box, Qt.Key.Key_Delete)
    QTest.keyClicks(box, text)
    assert box.text() == text


@pytest.mark.parametrize('button', ['new_button', 'load_button'])
def test_cancel_on_the_question_keeps_the_edited_protocol(session, panel, picker, button):
    app, session = session
    from PySide6.QtWidgets import QMessageBox

    session.rename_step(session.shown_protocol, 1, 'not_saved')
    edited, steps = session.shown_protocol, session.shown_protocol.step_records

    getattr(panel, button).click()
    boxes = [b for b in panel.window().findChildren(QMessageBox) if b.isVisible()]
    assert len(boxes) == 1, 'nothing asked about the unsaved changes'
    (box,) = boxes
    assert box.informativeText() == 'mine.tsv has unsaved changes. Save them first?'
    next(b for b in box.buttons() if b.text() == 'Cancel').click()
    pump_until(app, lambda: not box.isVisible())
    _settle(app, session)

    assert picker.unanswered == [], 'a file picker opened after Cancel'
    assert session.shown_protocol is edited, 'Cancel replaced the protocol'
    assert session.shown_protocol.step_records == steps
    assert session.shown_protocol.has_unsaved_changes
    assert panel.step_total.text() == '2'


def test_a_protocol_file_that_would_not_open_at_start_is_never_written_over(
    session, picker, tmp_path
):
    """The panel names the file, and Save asks where to save: canceled or answered, the file keeps every byte."""
    app, session = session
    from qt.panels.protocol import ProtocolPanel

    # Remembered by a save, then changed by something else to what no start can open.
    broken = tmp_path / 'broken.tsv'
    session.save_protocol(session.shown_protocol, broken)
    kept = broken.read_bytes()[:-40] + b'\nhand-written notes\n'
    broken.write_bytes(kept)
    outcomes = []
    session.add_outcome_listener(outcomes.append)
    window = box_window()
    panel = ProtocolPanel(panel_context(session))
    panel.setParent(window)
    try:
        panel.start_questions_settled()
        pump_until(app, lambda: outcomes and panel.file_name.text() != '')
        _settle(app, session)
        assert panel.file_name.text() == 'broken.tsv'
        assert session.shown_protocol.num_steps == 0

        panel.save_button.click()
        _settle(app, session)
        assert broken.read_bytes() == kept, 'Save wrote over the file that would not open'
        assert picker.unanswered == ['saveas_protocol'], 'Save did not ask for a file'

        elsewhere = tmp_path / 'elsewhere.tsv'
        picker.answer_next(str(elsewhere))
        panel.save_button.click()
        pump_until(app, lambda: session.shown_protocol.file_path == elsewhere)
        assert elsewhere.exists()
        assert broken.read_bytes() == kept
    finally:
        session.remove_outcome_listener(outcomes.append)
        panel.close_panel()
        drain_redraws(app)
        window.close()


def test_change_makes_the_step_the_shown_channels_under_the_name_typed(session, panel):
    app, session = session
    from _lumascope.modules.acquire_mode import AcquireMode

    was = session.shown_protocol.step_records
    other = next(
        record.key_name
        for record in session.scope.channel_identity.channels
        if record.key_name != was[0].channel
    )
    # A step is made only of a channel set to acquire.
    session.set_channel_settings(other, acquire=AcquireMode.IMAGE)
    _off_the_window(lambda: session.show_channel(other))
    _settle(app, session)

    # Pressed with the person still in the box, as an accessibility tool
    # presses a button: Change reads the name itself, before the box commits it.
    _type(panel.step_name, 'new_name')
    panel.change_button.click()
    _settle(app, session)

    changed, untouched = session.shown_protocol.step_records
    assert (changed.channel, changed.label) == (other, 'new_name')
    assert untouched == was[1]


def test_a_blank_name_keeps_the_steps_name(session, panel):
    """Blank on Change, the step takes the live settings and keeps its name; blank in the box, the box shows it again."""
    app, session = session
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest

    outcomes = []
    session.add_outcome_listener(outcomes.append)
    try:
        channel = session.shown_channel.channel
        gain_db = session.shown_protocol.step_records[0].gain_db + 1
        _off_the_window(lambda: session.set_channel_settings(channel, gain_db=gain_db))
        _settle(app, session)

        _type(panel.step_name, '')
        panel.change_button.click()
        _settle(app, session)
        step = session.shown_protocol.step_records[0]
        assert (step.gain_db, step.label) == (gain_db, 'kept_name')

        _type(panel.step_name, '')
        QTest.keyClick(panel.step_name, Qt.Key.Key_Return)
        _settle(app, session)
        assert session.shown_protocol.step_records[0].label == 'kept_name'
        assert panel.step_name.text() == 'kept_name'
        assert [n.detail for n in outcomes if n.shown] == []
    finally:
        session.remove_outcome_listener(outcomes.append)
