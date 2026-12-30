# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The step the Protocol panel names is the one the stage went to, and opening the last protocol sends the stage nowhere.

Change and Delete act on the step the panel names. Named before the stage
has gone there, or after an edit has moved the list under it, it would have
them act on a step the person did not pick. And a window that drove the
stage and the turret to the first step as it opened would move them with
nobody asking.

The scope is a simulated LS850T. A first session makes a protocol of four
steps at two turret slots and saves it; the session the checks share is
started after it, as the next day's window is. The panel's buttons and rows
are pressed, and where the stage was sent, the slot in the light path and
the protocol's steps are read from the API. The module enters an
installation at import, so it runs in a pytest process of its own, started
by ``test_in_process_checks``.
"""

import json

import qt.testing as testing  # before the API's first import, so its logs go to the installation

_INSTALLATION = testing.make_installation(microscope='LS850T', prefix='lvp_qt_protocol_steps_')
# The subject is what the window asks of the stage, not how long the stage takes: the quick simulator.
_SETTINGS = _INSTALLATION.root / 'data' / 'settings.json'
_SETTINGS.write_text(json.dumps(json.loads(_SETTINGS.read_text()) | {'simulator_tier': 'fast'}))
testing.enter(_INSTALLATION)

import contextlib  # noqa: E402
import threading  # noqa: E402

import pytest  # noqa: E402
from PySide6.QtCore import Qt  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402

from qt.tests.in_process import (  # noqa: E402
    box_window,
    drain_redraws,
    panel_context,
    pump_until,
    started_session,
)

_PROTOCOL = _INSTALLATION.live_folder / 'four_steps.tsv'
# The objective in each turret slot the steps use.
_GLASS = {1: '10x Oly', 2: '20x Oly'}
# Each step's place in X on the plate, which tells the steps apart, and the slot it was made at.
_STEPS = ((30.0, 2), (40.0, 1), (50.0, 1), (60.0, 2))
_STEP_Y_MM = 30.0
_STEP_Z_UM = 1000.0


def _off_the_windows_thread(app, work) -> None:
    """Run ``work``, which waits on the stage, as a script would; the loop runs meanwhile."""
    raised: list[BaseException] = []

    def run() -> None:
        try:
            work()
        except BaseException as problem:
            raised.append(problem)

    thread = threading.Thread(target=run)
    thread.start()
    pump_until(app, lambda: not thread.is_alive(), 60)
    if raised:
        raise raised[0]


@pytest.fixture(scope='module')
def started():
    """The application and a session begun with the four-step protocol the one its last session left."""
    from _lumascope.modules import config_helpers
    from _lumascope.modules.acquire_mode import AcquireMode
    from _lumascope.modules.coord_transformations import PlateLocation

    with testing.isolated_session(_INSTALLATION) as session:
        for channel in config_helpers.get_channel_configs(session.settings):
            session.set_channel_settings(
                channel, acquire=AcquireMode.IMAGE if channel == 'BF' else None
            )
        for slot, objective in _GLASS.items():
            session.assign_turret_objective(slot, objective)
        protocol = session.create_empty_protocol()
        for x_mm, slot in _STEPS:
            session.scope.motion.move_turret(slot)
            session.add_step(
                protocol, at=PlateLocation(x_mm=x_mm, y_mm=_STEP_Y_MM, z_um=_STEP_Z_UM)
            )
        protocol.to_file(_PROTOCOL)
        session.open_protocol(str(_PROTOCOL))
    with started_session(_INSTALLATION) as started:
        yield started


@pytest.fixture
def panel(started):
    """The Protocol panel, new, over the shared session, as ``(app, session, panel)``."""
    app, session = started
    from qt.panels.protocol import ProtocolPanel

    panel = ProtocolPanel(panel_context(session))
    box_window(panel)
    panel.resize(760, 1400)
    app.processEvents()
    yield app, session, panel
    _requests_answered(app, session)
    panel.close_panel()
    drain_redraws(app)
    panel.close()


def _requests_answered(app, session) -> None:
    """Every request the panel has sent so far has run, and its answer is drawn."""
    from _lumascope.modules.sequential_io_executor import IOTask

    done = threading.Event()
    session.executor_bundle.worker_pool.put(
        IOTask(action=lambda: None, callback=lambda *_args, **_kwargs: done.set())
    )
    pump_until(app, done.is_set)
    drain_redraws(app)


@contextlib.contextmanager
def _held(lane):
    """What is put on ``lane`` meanwhile waits until the block ends; yields the event set once the hold has begun."""
    from _lumascope.modules.sequential_io_executor import IOTask

    gate, holding = threading.Event(), threading.Event()

    def hold() -> None:
        holding.set()
        gate.wait(60)

    lane.put(IOTask(action=hold))
    try:
        yield holding
    finally:
        gate.set()


def _click_row(panel, step: int) -> None:
    """Click the table's row of the protocol's ``step``, counted from 1."""
    view = panel.steps_view
    QTest.mouseClick(
        view.viewport(),
        Qt.MouseButton.LeftButton,
        Qt.KeyboardModifier.NoModifier,
        view.visualRect(panel.steps_model.index(step - 1, 0)).center(),
    )


def _step_xs(panel) -> list[float]:
    """The protocol's steps, each by its place in X."""
    return [round(record.x_mm, 1) for record in panel.protocol.step_records]


def _sent_to_x_mm(session) -> float:
    """Where on the plate the stage is, or is going, in X."""
    targets = session.scope.motion.target_positions
    return session.scope.runtime_state.stage_to_plate(targets['X'], targets['Y']).x_mm


def _open_at_step(app, session, panel, step: int) -> None:
    """The four-step protocol loaded, and its ``step``, counted from 1, gone to by its row."""
    panel.load(str(_PROTOCOL), navigate=False)
    pump_until(app, lambda: panel.step_number.text() == '1')
    _click_row(panel, step)
    pump_until(app, lambda: panel.step_number.text() == str(step), 60)
    pump_until(app, lambda: not session.scope.motion.is_any_axis_moving(), 60)


def test_opening_the_last_protocol_at_the_start_shows_it_and_moves_nothing(panel):
    from _lumascope.modules.coord_transformations import PlateLocation

    app, session, panel = panel
    motion = session.scope.motion
    # The turret at a slot, and the stage at a place, that are not the first step's.
    elsewhere = PlateLocation(x_mm=80.0, y_mm=_STEP_Y_MM, z_um=None)

    def away() -> None:
        motion.move_turret(1)
        motion.start_move_to_plate(elsewhere).result()

    _off_the_windows_thread(app, away)
    before = (dict(motion.target_positions), motion.turret_status.slot)

    panel.started()
    panel.start_questions_settled()
    # The number box names step 1 once the protocol is opened and drawn.
    pump_until(app, lambda: panel.step_number.text() == '1')
    _requests_answered(app, session)

    assert panel.file_name.text() == _PROTOCOL.name
    assert panel.steps_model.rowCount() == len(_STEPS)
    after = (dict(motion.target_positions), motion.turret_status.slot)
    assert after == before, f'opening it sent the stage and the turret from {before} to {after}'


def test_a_refused_go_to_leaves_change_and_delete_on_the_step_the_stage_is_at(panel):
    app, session, panel = panel
    motion = session.scope.motion
    _open_at_step(app, session, panel, 3)
    refused: list[str] = []

    def heard(outcome) -> None:
        refused.append(outcome.reason)

    session.add_outcome_listener(heard)
    # Step 4's objective is taken out of the turret, so the scope cannot go there.
    session.clear_turret_objective(2)
    try:
        panel.next_button.click()
        _requests_answered(app, session)
        assert 'turret_objectives_unassigned' in refused, refused
        assert _sent_to_x_mm(session) == pytest.approx(50.0, abs=0.1)
        assert panel.step_number.text() == '3'

        moved = motion.start_move_z(_STEP_Z_UM + 200.0)
        pump_until(app, moved.done)
        panel.change_button.click()
        changed = [round(record.z_um) for record in panel.protocol.step_records]
        assert changed == [1000, 1000, 1200, 1000], f'Change wrote Z into {changed}'
        panel.delete_button.click()
        assert _step_xs(panel) == [30.0, 40.0, 60.0]
        _requests_answered(app, session)
    finally:
        session.remove_outcome_listener(heard)
        session.assign_turret_objective(2, _GLASS[2])


def test_a_go_to_overtaken_by_a_delete_does_not_name_its_step_when_it_lands(panel):
    """Step 3 clicked, step 2 deleted while the stage travels, then Delete again: it takes the step
    the first Delete left named, step 1, not the one the overtaken go-to was for."""
    app, session, panel = panel
    _open_at_step(app, session, panel, 2)
    worker = session.executor_bundle.worker_pool
    with contextlib.ExitStack() as after:
        with _held(session.io_executor):
            _click_row(panel, 3)
            # The stage is sent to step 3; the go-to then waits on the LED lane.
            pump_until(app, lambda: _sent_to_x_mm(session) == pytest.approx(50.0, abs=0.1))
            # The first Delete's own go-to waits behind this, so only the overtaken one lands.
            overtaken_answered = after.enter_context(_held(worker))
            panel.delete_button.click()
            assert _step_xs(panel) == [30.0, 50.0, 60.0]
        pump_until(app, overtaken_answered.is_set)
        drain_redraws(app)
        panel.delete_button.click()
        assert _step_xs(panel) == [50.0, 60.0], 'the second Delete took a step it did not name'


def test_a_delete_is_shown_before_its_go_to_answers(panel):
    """The step that is gone leaves the table and the number box at once, so a second Delete takes
    the step they name and not one the person cannot see."""
    app, session, panel = panel
    _open_at_step(app, session, panel, 2)
    with _held(session.io_executor):
        panel.delete_button.click()
        app.processEvents()
        assert _step_xs(panel) == [30.0, 50.0, 60.0]
        assert panel.steps_model.rowCount() == 3
        assert panel.step_number.text() == '1'


def test_an_added_step_is_shown_before_its_go_to_answers(panel):
    """The table takes the new step at once; the number box keeps the step the stage is at until it has gone."""
    app, session, panel = panel
    _open_at_step(app, session, panel, 2)
    with _held(session.io_executor):
        panel.add_button.click()
        app.processEvents()
        assert _step_xs(panel) == [30.0, 40.0, 40.0, 50.0, 60.0]
        assert panel.steps_model.rowCount() == 5
        assert panel.step_number.text() == '2'
