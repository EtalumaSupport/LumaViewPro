# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The Qt window's objective question is the Session's event: one box holding the window, the question told last.

Each check runs over a simulated LS850T. Each starts with the slot in the
light path assigned and every other slot empty, so nothing is owed until a
check makes it owed. The asker is told by ``add_objective_question_listener``;
a box is answered by its own buttons. The module enters an installation at
import, so it runs in a pytest process of its own, started by
``test_in_process_checks``.
"""

import qt.testing as testing  # before the API's first import, so its logs go to the installation

_INSTALLATION = testing.make_installation(microscope='LS850T', prefix='lvp_qt_objective_')
testing.enter(_INSTALLATION)

import contextlib  # noqa: E402
import dataclasses  # noqa: E402
import threading  # noqa: E402

import pytest  # noqa: E402
from PySide6.QtCore import Qt  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QPushButton  # noqa: E402

from qt import modality  # noqa: E402
from qt.tests.in_process import (  # noqa: E402
    box_window,
    drain_redraws,
    inside_by,
    panel_context,
    pump_until,
    started_session,
    the_windows_style,
)


@pytest.fixture(scope='module')
def started():
    with started_session(_INSTALLATION) as started:
        yield started


def _nothing_owed(session) -> None:
    """The slot in the light path assigned its proposed objective, every other slot empty."""
    owed = session.objective_question
    if owed is not None:
        session.confirm_objective(owed.proposed, slot=owed.turret_slot)
    here = session.scope.motion.turret_status.slot
    for slot, assigned in session.turret_objectives.items():
        if slot != here and assigned is not None:
            session.clear_turret_objective(slot)


class _Window:
    """An asker listening from the start's end, as the host starts it, and what settled it."""

    def __init__(self, app, session) -> None:
        from qt.objective_question import ObjectiveAsker

        self.asker = ObjectiveAsker(session, box_window())
        self.settled: list[bool] = []
        self.asker.start_asking(lambda: self.settled.append(True))
        # The answer now, None, told once to a listener added after the start.
        pump_until(app, lambda: self.settled == [True], 10)

    @property
    def box(self):
        return self.asker._box


@contextlib.contextmanager
def _started_window(app, session):
    made = _Window(app, session)
    try:
        yield made
    finally:
        made.asker.release()
        app.processEvents()


@pytest.fixture
def window(started):
    app, session = started
    _nothing_owed(session)
    with _started_window(app, session) as made:
        yield made
    _nothing_owed(session)


def _button(box, text: str) -> QPushButton:
    return next(b for b in box.findChildren(QPushButton) if b.text() == text)


def _cancel(app, box) -> None:
    _button(box, 'Cancel').click()
    app.processEvents()


def _confirm(app, box) -> None:
    _button(box, 'Confirm').click()
    app.processEvents()


def _cancels_recorded(caplog) -> int:
    return sum(
        1 for r in caplog.records if r.getMessage().startswith('POPUP_RESPONSE CANCEL | Objective')
    )


def _by_another_client(work) -> None:
    """What a REST client or a script does: on a thread of its own, this window pressing nothing."""
    thread = threading.Thread(target=work)
    thread.start()
    thread.join(60)
    assert not thread.is_alive()


def _an_empty_slot(session) -> int:
    here = session.scope.motion.turret_status.slot
    config = session.turret_objectives
    return next(slot for slot, assigned in config.items() if slot != here and assigned is None)


def test_a_question_told_before_the_start_ends_waits_for_it(started):
    app, session = started
    from qt.objective_question import ObjectiveAsker

    _nothing_owed(session)
    waiting = ObjectiveAsker(session, box_window())
    try:
        # A window already started shows the question; the one still starting shows nothing.
        with _started_window(app, session) as shown:
            session.clear_current_turret_objective()
            pump_until(app, lambda: shown.box is not None, 10)
            assert waiting._box is None
        settled = []
        waiting.start_asking(lambda: settled.append(True))
        assert waiting._box is not None and settled == []
    finally:
        waiting.release()
        app.processEvents()
        _nothing_owed(session)


def test_a_told_question_is_one_box_holding_the_window_and_cancel_settles_writing_nothing(
    started, window, caplog
):
    app, session = started
    slot = session.scope.motion.turret_status.slot

    session.clear_current_turret_objective()
    pump_until(app, lambda: window.box is not None, 10)
    box = window.box
    assert modality.holds(box)
    buttons = box.findChildren(QPushButton)
    assert sorted(b.text() for b in buttons) == ['Cancel', 'Confirm']
    assert not any(b.isDefault() for b in buttons)

    _cancel(app, box)
    assert window.box is None and window.settled == [True, True]
    assert session.turret_objectives[slot] is None
    assert _cancels_recorded(caplog) == 1


def test_the_words_and_buttons_are_inside_the_boxs_edge(started, window):
    app, _session = started
    with the_windows_style(app):
        window.asker.ask_to_assign()
        app.processEvents()
        assert modality.holds(window.box) and window.box.isVisible()
        # Kivy's popup pads what it holds 12 dp on every side.
        assert inside_by(window.box) >= 12
        _cancel(app, window.box)


def test_escape_is_cancel_recorded_once_writing_nothing(started, window, caplog):
    """The platform's way out of a box, drawn inside the window with no title bar: Cancel, one CANCEL record, the slot left empty."""
    app, session = started
    slot = session.scope.motion.turret_status.slot
    session.clear_current_turret_objective()
    pump_until(app, lambda: window.box is not None, 10)
    box = window.box
    # Typed at the window, as a person's key reaches the box that has the keyboard.
    QTest.keyClick(box.window().windowHandle(), Qt.Key.Key_Escape)
    app.processEvents()
    assert window.box is None and window.settled == [True, True]
    assert session.turret_objectives[slot] is None
    assert _cancels_recorded(caplog) == 1


def test_enter_answers_nothing_the_box_stays_open_with_the_proposal_unconfirmed(
    started, window, caplog
):
    """No default button: an Enter meant for another box must not set an objective nobody chose."""
    app, session = started
    slot = session.scope.motion.turret_status.slot
    session.clear_current_turret_objective()
    pump_until(app, lambda: window.box is not None, 10)
    box = window.box
    QTest.keyClick(box.window().windowHandle(), Qt.Key.Key_Return)
    app.processEvents()
    assert window.box is box and box.isVisible() and window.settled == [True]
    assert session.turret_objectives[slot] is None
    assert not [r for r in caplog.records if 'POPUP_RESPONSE' in r.getMessage()]


def test_a_confirm_assigns_the_slot_the_box_named_and_settles(started, window):
    app, session = started
    from PySide6.QtWidgets import QComboBox

    slot = session.scope.motion.turret_status.slot
    session.clear_current_turret_objective()
    pump_until(app, lambda: window.box is not None, 10)
    choices = window.box.findChild(QComboBox)
    # The makers head their objectives and are no choice.
    model = choices.model()
    headers = [
        model.item(row).text()
        for row in range(model.rowCount())
        if not model.item(row).flags() & Qt.ItemFlag.ItemIsEnabled
    ]
    makers = {session.scope.objective(o).manufacturer for o in session.objective_question.choices}
    assert set(headers) == makers
    proposed = choices.currentData(Qt.ItemDataRole.UserRole)

    _confirm(app, window.box)
    # Settled by the answer, and again by the None told after it: the host latches it.
    pump_until(app, lambda: len(window.settled) >= 2, 10)
    assert session.turret_objectives[slot] == proposed
    assert session.objective_question is None and window.box is None


def test_another_clients_turret_move_to_an_empty_slot_opens_the_box(started, window):
    app, session = started
    motion = session.scope.motion
    there = _an_empty_slot(session)

    _by_another_client(lambda: motion.move_turret(there))
    pump_until(app, lambda: window.box is not None, 10)
    assert f'turret position {there}' in window.box._words


def test_a_question_told_while_the_box_is_open_replaces_it(started, window, caplog):
    app, session = started
    motion = session.scope.motion
    session.clear_current_turret_objective()
    pump_until(app, lambda: window.box is not None, 10)
    first = window.box
    there = _an_empty_slot(session)

    # The turning turret is in no slot, so None is told before the new slot's
    # question. The window handles nothing until both are told, and shows the
    # newest: handled alone, the None would close the box and settle by itself.
    landed = threading.Event()

    def _told(changed) -> None:
        if changed.question is not None and changed.question.turret_slot == there:
            landed.set()

    session.add_objective_question_listener(_told)
    try:
        _by_another_client(lambda: motion.move_turret(there))
        assert landed.wait(10), 'the new slot was never asked about'
    finally:
        session.remove_objective_question_listener(_told)
    pump_until(app, lambda: window.box is not None and window.box is not first, 10)
    assert f'turret position {there}' in window.box._words
    # The box taken down settled nothing, and is recorded as no person's
    # answer: the one on screen is owed it.
    assert window.settled == [True]
    assert not [r for r in caplog.records if 'POPUP_RESPONSE' in r.getMessage()]


def test_none_told_while_the_box_is_open_closes_it_and_settles(started, window, caplog):
    app, session = started
    session.clear_current_turret_objective()
    pump_until(app, lambda: window.box is not None, 10)

    # Another client answers: the box on screen would ask a settled question.
    _by_another_client(lambda: _nothing_owed(session))
    pump_until(app, lambda: window.box is None, 10)
    assert window.settled == [True, True]
    assert not [r for r in caplog.records if 'POPUP_RESPONSE' in r.getMessage()]


def _motion_panel(session, asker):
    from qt.panels.motion import MotionPanel

    return MotionPanel(dataclasses.replace(panel_context(session), objective=asker))


def test_reset_turret_objective_is_followed_by_the_box_and_cancel_keeps_the_slot_empty(
    started, window
):
    app, session = started
    slot = session.scope.motion.turret_status.slot
    panel = _motion_panel(session, window.asker)
    try:
        panel._reset_turret_objective()
        pump_until(app, lambda: window.box is not None, 10)
        assert f'turret position {slot}' in window.box._words
        _cancel(app, window.box)
        assert session.turret_objectives[slot] is None
    finally:
        panel.close_panel()
        drain_redraws(app)


def test_assign_objective_on_a_turret_scope_asks_about_the_slot_in_the_light_path(started, window):
    app, session = started
    slot = session.scope.motion.turret_status.slot
    panel = _motion_panel(session, window.asker)
    try:
        # Nothing owed: the slot is assigned, and Assign asks about it anyway.
        panel.redraw()
        assert panel._assign_button.text() == 'Assign Objective'
        panel._assign_button.click()
        app.processEvents()
        assert window.box is not None
        assert f'turret position {slot}' in window.box._words
        _cancel(app, window.box)
    finally:
        panel.close_panel()
        drain_redraws(app)
