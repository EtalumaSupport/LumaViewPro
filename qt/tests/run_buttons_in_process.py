# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""One press of a run button is one start or one Stop, however quick the next press and however busy the worker.

The run buttons share one class (``qt.panels.run_button.RunButton``), so it
is pressed here through one of them, the z-stack's Acquire. The camera row's
Record has code of its own for its press and is pressed itself.

A request waits for its answer while the worker pool, the one worker every
start and Stop goes through, is held by a request the check sent before it.

The module enters an installation at import, so it runs in a pytest process
of its own, started by ``test_in_process_checks``.
"""

import qt.testing as testing  # before the API's first import, so its logs go to the installation

_INSTALLATION = testing.make_installation(prefix='lvp_qt_run_buttons_')
testing.enter(_INSTALLATION)

import concurrent.futures  # noqa: E402
import contextlib  # noqa: E402
import dataclasses  # noqa: E402
import shutil  # noqa: E402
import threading  # noqa: E402
import time  # noqa: E402

import pytest  # noqa: E402

from qt.tests.in_process import (  # noqa: E402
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
def told(session):
    """Every outcome the scope reports during the check, as the window hears it."""
    _app, session = session
    heard = []
    session.add_outcome_listener(heard.append)
    yield heard
    session.remove_outcome_listener(heard.append)


@pytest.fixture
def acquire(session):
    """The z-stack's Acquire, at rest."""
    app, session = session
    from qt.panels.motion_zstack import ZStack
    from qt.panels.protocol import ProtocolPanel

    protocol = ProtocolPanel(panel_context(session))
    zstack = ZStack(dataclasses.replace(panel_context(session), protocol_editor=lambda: protocol))
    try:
        pump_until(app, lambda: not session.live_work.work)
        zstack.redraw()
        assert zstack.acquire.isEnabled()
        yield zstack.acquire
    finally:
        run = session.last_run()
        if run is not None:
            run.stop()
            pump_until(app, run.done, 60)
        pump_until(app, lambda: not session.live_work.work, 60)
        zstack.close_section()
        protocol.close_panel()
        drain_redraws(app)


@pytest.fixture
def record(session):
    """The camera row's Record, at rest."""
    app, session = session
    from qt.panels.capture import CapturePanel

    panel = CapturePanel(panel_context(session))
    try:
        pump_until(app, lambda: not session.live_work.work and panel._record.isEnabled())
        yield panel._record
    finally:
        session.manual_recording.stop()
        pump_until(app, lambda: not session.manual_recording.is_busy, 60)
        panel.close_panel()
        drain_redraws(app)


def _stack_of(session, slices: int) -> None:
    """Store a z-stack of ``slices`` slices, 1 um apart, up from where Z is."""
    session.set_setting('zstack.position', 'bottom')
    session.set_setting('zstack.step_size_um', 1.0)
    session.set_setting('zstack.range_um', float(slices - 1))
    assert session.zstack_slice_count == slices


@contextlib.contextmanager
def _worker_held(session):
    """The worker pool busy with a request sent before; a request made meanwhile waits until this ends."""
    from _lumascope.modules import gui_request

    holding, let_go = threading.Event(), threading.Event()

    def hold() -> None:
        holding.set()
        let_go.wait(60)

    gui_request.submit_reported(hold, None, 'HOLD', lane=session.executor_bundle.worker_pool)
    assert holding.wait(20), 'the worker pool never took the request that holds it'
    try:
        yield
    finally:
        let_go.set()


def _mouse_press(app, button, *, second_of_a_double_click: bool = False) -> None:
    """One press and release of the mouse on ``button``, as Qt delivers it."""
    from PySide6.QtCore import QEvent, QPointF, Qt
    from PySide6.QtGui import QMouseEvent

    kind = QEvent.Type
    at = QPointF(button.rect().center())
    pressed = kind.MouseButtonDblClick if second_of_a_double_click else kind.MouseButtonPress
    left, none = Qt.MouseButton.LeftButton, Qt.MouseButton.NoButton
    for event, held in ((pressed, left), (kind.MouseButtonRelease, none)):
        app.sendEvent(
            button,
            QMouseEvent(
                event, at, button.mapToGlobal(at), left, held, Qt.KeyboardModifier.NoModifier
            ),
        )


def _said(told) -> list[tuple[str, str]]:
    return [(outcome.category, outcome.title) for outcome in told]


def test_a_run_button_pressed_again_before_its_answer_starts_one_run_and_does_not_stop_it(
    session, acquire, told
):
    app, session = session
    from _lumascope.modules.run_outcome import RunStatus

    _stack_of(session, 10)
    before = session.last_run()

    with _worker_held(session):
        acquire.click()
        acquire.click()
    # The run goes live while the window has not yet drawn the answer: a press now would be its Stop.
    deadline = time.monotonic() + 20
    while session.last_run() is before:
        assert time.monotonic() < deadline, 'the press started no run'
        time.sleep(0.005)
    acquire.click()

    run = session.last_run()
    pump_until(app, run.done, 60)
    pump_until(app, lambda: acquire.isEnabled() and not session.live_work.work, 60)
    assert run.result().status is RunStatus.COMPLETED
    assert session.last_run() is run, 'a second run was started'
    assert _said(told) == []


def test_a_double_click_on_a_run_button_starts_one_run_and_the_next_press_stops_it(
    session, acquire, told
):
    app, session = session
    from _lumascope.modules.run_outcome import RunStatus

    _stack_of(session, 500)
    before = session.last_run()
    _mouse_press(app, acquire)
    pump_until(app, lambda: session.last_run() is not before and acquire.isEnabled())
    run = session.last_run()

    _mouse_press(app, acquire, second_of_a_double_click=True)
    assert acquire.isEnabled(), 'the second press sent a request'
    assert not run.progress().is_stopping

    _mouse_press(app, acquire)
    pump_until(app, run.done, 60)
    assert run.result().status is RunStatus.ABORTED
    assert _said(told) == []


def test_a_double_click_on_record_starts_one_recording_and_the_next_press_stops_it(
    session, record, told
):
    app, session = session
    recording = session.manual_recording
    _mouse_press(app, record)
    pump_until(app, lambda: record.isChecked() and record.isEnabled())

    _mouse_press(app, record, second_of_a_double_click=True)
    assert record.isEnabled(), 'the second press sent a request'
    assert recording.is_recording

    _mouse_press(app, record)
    pump_until(app, lambda: not recording.is_recording)
    assert _said(told) == []


def test_a_stop_goes_ahead_of_requests_already_waiting(session, acquire, told):
    app, session = session
    from _lumascope.modules import gui_request
    from _lumascope.modules.run_outcome import RunStatus

    _stack_of(session, 500)
    before = session.last_run()
    acquire.click()
    pump_until(app, lambda: session.last_run() is not before and acquire.isEnabled())
    run = session.last_run()

    stopped_when_it_ran: list[bool] = []
    with _worker_held(session):
        gui_request.submit_reported(
            lambda: stopped_when_it_ran.append(run.done() or run.progress().is_stopping),
            None,
            'ASKED_BEFORE',
            lane=session.executor_bundle.worker_pool,
        )
        acquire.click()
        assert not run.done(), 'the run ended before its Stop was sent'
    pump_until(app, lambda: bool(stopped_when_it_ran))

    assert stopped_when_it_ran == [True], 'the Stop waited behind the request made before it'
    pump_until(app, run.done, 60)
    assert run.result().status is RunStatus.ABORTED
    assert _said(told) == []


def test_a_stop_that_finds_its_run_ended_shows_nothing_and_leaves_the_button_idle(
    session, acquire, told
):
    app, session = session
    from _lumascope.modules.run_outcome import RunStatus

    _stack_of(session, 30)
    before = session.last_run()
    acquire.click()
    pump_until(app, lambda: session.last_run() is not before and acquire.isEnabled())
    run = session.last_run()

    with _worker_held(session):
        assert not run.done() and acquire.isChecked(), 'the run ended before its Stop was pressed'
        acquire.click()
        pump_until(app, run.done, 60)
        pump_until(app, lambda: not session.live_work.work, 60)
        assert not acquire.isEnabled(), 'the Stop was answered before its run ended'
    pump_until(app, acquire.isEnabled)

    assert run.result().status is RunStatus.COMPLETED
    assert session.last_run() is run, 'the late Stop started a run'
    assert (acquire.text(), acquire.isChecked()) == ('Acquire', False)
    assert _said(told) == []


def test_record_pressed_again_before_its_answer_starts_one_recording_and_is_told_nothing(
    session, record, told
):
    app, session = session
    recording = session.manual_recording
    with _worker_held(session):
        record.click()
        enabled_before_the_answer = record.isEnabled()
        record.click()
    # The recording goes live while the window has not yet drawn the answer: a press now would be its Stop.
    deadline = time.monotonic() + 20
    while not recording.is_recording:
        assert time.monotonic() < deadline, 'the press started no recording'
        time.sleep(0.005)
    record.click()
    pump_until(app, lambda: record.isChecked() and record.isEnabled())

    assert not enabled_before_the_answer
    assert recording.is_recording, 'the extra press stopped the recording'
    assert _said(told) == []


def test_a_refused_record_is_told_once_draws_idle_and_the_next_press_records(
    session, record, told, tmp_path
):
    app, session = session
    kept = session.setting('live_folder')
    drive = tmp_path / 'drive'
    drive.mkdir()

    def save_to(folder) -> None:
        with concurrent.futures.ThreadPoolExecutor(1) as pool:
            pool.submit(session.set_live_folder, str(folder)).result(timeout=30)

    save_to(drive)
    try:
        # The save folder's drive is unplugged, then plugged in again.
        shutil.rmtree(drive)
        record.click()
        pump_until(app, lambda: bool(told))
        drain_redraws(app)
        assert _said(told) == [('UI:RECORD', 'Save Location Unusable')]
        assert not session.manual_recording.is_recording
        assert (record.isChecked(), record.isEnabled()) == (False, True)

        drive.mkdir()
        record.click()
        pump_until(app, lambda: session.manual_recording.is_recording)
        pump_until(app, record.isChecked)
        assert len(told) == 1, _said(told)
    finally:
        session.manual_recording.stop()
        pump_until(app, lambda: not session.manual_recording.is_busy, 60)
        save_to(kept)


def test_records_stop_goes_ahead_of_requests_already_waiting(session, record, told):
    app, session = session
    from _lumascope.modules import gui_request

    recording = session.manual_recording
    record.click()
    pump_until(app, lambda: recording.is_recording and record.isChecked() and record.isEnabled())

    recording_when_it_ran: list[bool] = []
    with _worker_held(session):
        gui_request.submit_reported(
            lambda: recording_when_it_ran.append(recording.is_recording),
            None,
            'ASKED_BEFORE',
            lane=session.executor_bundle.worker_pool,
        )
        record.click()
        assert recording.is_recording, 'the recording ended before its Stop was sent'
    pump_until(app, lambda: bool(recording_when_it_ran))

    assert recording_when_it_ran == [False], 'the Stop waited behind the request made before it'
    assert _said(told) == []


def test_records_stop_that_finds_its_recording_ended_shows_nothing_and_leaves_it_idle(
    session, record, told
):
    app, session = session
    recording = session.manual_recording
    record.click()
    pump_until(app, lambda: recording.is_recording and record.isChecked() and record.isEnabled())

    from _lumascope.modules import gui_request

    answered: list[bool] = []
    with _worker_held(session):
        record.click()
        # Ended by another client of the session before the press's Stop is run.
        recording.stop()
        pump_until(app, lambda: not recording.is_busy, 60)
        gui_request.submit_reported(
            lambda: answered.append(True),
            None,
            'ASKED_AFTER',
            lane=session.executor_bundle.worker_pool,
        )
    pump_until(app, lambda: bool(answered))
    drain_redraws(app)

    assert not recording.is_busy, 'the late Stop started a recording'
    assert (record.isChecked(), record.isEnabled()) == (False, True)
    assert _said(told) == []
