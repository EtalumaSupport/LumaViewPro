# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The startup motion holds the scope, and not the caller that started it.

The GUI started the startup motion on its main thread and waited for it, so
the window could not draw for the whole home -- 39 s on an LS720. The
Session now starts it without waiting: the scope is the startup's from its
first move to its last, so a turret pick made meanwhile is refused rather
than undone by the startup's move to slot 1, and the claim is released
before the caller hears the motion has ended. The blocking member stays for
integrators, and refuses a call from an executor's worker, whose own lane
its sequence would wait on.
"""

from __future__ import annotations

import concurrent.futures
import threading

import pytest

from _lumascope.modules import host_resources
from _lumascope.modules.exceptions import (
    BlockingCallRefusedError,
    HardwareCommandRefusedError,
    SessionClosingError,
)
from _lumascope.modules.scope_session import ScopeSession
from _lumascope.modules.sequential_io_executor import IOTask
from tests.settings_fixtures import complete_settings

HOME_S = 60.0
# Only a failure waits this long.
ASKED_S = 5.0


@pytest.fixture
def session():
    s = ScopeSession.create(
        complete_settings(microscope='LS850T'), simulate=True, warn_pre_release=False
    )
    yield s
    s.shutdown()


class _HeldHome:
    """The board's home, held inside the driver until released."""

    def __init__(self, scope, monkeypatch):
        self.entered = threading.Event()
        self.release = threading.Event()
        real = scope._motion_driver.home

        def held(*args, **kwargs):
            self.entered.set()
            assert self.release.wait(HOME_S), 'the held home was never released'
            return real(*args, **kwargs)

        monkeypatch.setattr(scope._motion_driver, 'home', held)


@pytest.mark.slow
def test_the_startup_motion_holds_the_scope_until_it_ends(session, monkeypatch):
    scope = session.scope
    held = _HeldHome(scope, monkeypatch)

    started = session.start_startup_motion()
    locked_when_settled = []
    told = threading.Event()

    def on_done(_done):
        locked_when_settled.append(session.controls_lock.controls_locked)
        told.set()

    started.add_done_callback(on_done)
    try:
        assert held.entered.wait(HOME_S)
        assert not started.done()
        assert session.controls_lock.controls_locked
        with pytest.raises(HardwareCommandRefusedError) as pick:
            scope.motion.move_turret(3)
        assert 'home' in str(pick.value).lower(), str(pick.value)
    finally:
        held.release.set()
        started.exception(timeout=HOME_S)
    started.result(timeout=HOME_S)
    assert told.wait(ASKED_S), 'the done-callback never ran'

    assert locked_when_settled == [False]
    assert not session.controls_lock.controls_locked
    assert not (scope.motion.axes_without_position.keys() - {'T'})
    assert scope.motion.turret_status.slot == 1


def test_a_blocking_startup_asked_from_a_lane_task_is_refused(session):
    outcome: concurrent.futures.Future = concurrent.futures.Future()

    def asked_on_the_lane():
        try:
            session.startup_motion()
        except BaseException as e:
            outcome.set_result(e)
        else:
            outcome.set_result(None)

    scope = session.scope
    scope.io_lane().put(IOTask(action=asked_on_the_lane))
    refusal = outcome.result(timeout=ASKED_S)
    assert isinstance(refusal, BlockingCallRefusedError), refusal
    assert (refusal.reason, refusal.member) == ('blocking_on_worker', 'startup_motion')
    assert isinstance(refusal, RuntimeError), 'still what it was documented as'


def test_its_stop_is_the_stages_stop_refused_while_this_board_homes(session, monkeypatch):
    """The started startup motion's ``stop()`` is ``stop_motion``: on the
    LS850T's board, which cannot take a STOP while it homes, it is refused
    for the home in flight and the startup motion runs to its end."""
    held = _HeldHome(session.scope, monkeypatch)
    started = session.start_startup_motion()
    try:
        assert held.entered.wait(HOME_S)
        with pytest.raises(HardwareCommandRefusedError) as refused:
            started.stop()
    finally:
        held.release.set()

    assert (refused.value.reason, refused.value.member) == ('home_not_stoppable', 'stop_motion')
    assert str(refused.value) == ('This microscope cannot stop a home; the home runs to its end.')
    assert started.result(timeout=HOME_S) is None
    assert session.scope.motion.turret_status.slot == 1


def test_a_stop_refused_during_its_home_cancels_the_legs_after_it(session, monkeypatch):
    """The LS850T's board cannot take a STOP while it homes, so the press is
    refused and the home runs to its end -- and then nothing after it moves.
    Before, the startup motion went on to place Z at the simulated sample
    plane, a move the person had pressed STOP on."""
    motion = session.scope.motion
    held = _HeldHome(session.scope, monkeypatch)
    started = session.start_startup_motion()
    try:
        assert held.entered.wait(HOME_S)
        with pytest.raises(HardwareCommandRefusedError):
            motion.stop_motion()
    finally:
        held.release.set()

    assert started.result(timeout=HOME_S) is None
    assert not (motion.axes_without_position.keys() - {'T'})
    # Z stands where the home left it, the board's position after home, not
    # at the simulated sample plane the startup motion would have placed it.
    driver = session.scope._motion_driver
    homed_z = driver.steps_to_position('Z', driver.motorconfig.position_after_home_usteps('Z'))
    assert session.scope._camera_driver.get_nominal_focal_z() != pytest.approx(homed_z, abs=1.0)
    assert motion.get_current_position('Z') == pytest.approx(homed_z, abs=1.0)


def _closing_once_plugins_unload(session, monkeypatch, then) -> None:
    """Run *then* at the close's first step after it has begun: the plugins' unload."""
    real = session.unload_plugins

    def unload_then():
        real()
        then()

    monkeypatch.setattr(session, 'unload_plugins', unload_then)


def test_a_close_during_the_startup_motion_settles_it_as_the_closes(session, monkeypatch):
    """The close waits for the motion, then its operation settles with
    ``SessionClosingError``, the close's answer, and keeps no host reading."""
    held = _HeldHome(session.scope, monkeypatch)
    started = session.start_startup_motion()
    assert held.entered.wait(HOME_S)
    _closing_once_plugins_unload(session, monkeypatch, held.release.set)
    try:
        session.shutdown()
    finally:
        held.release.set()

    raised = started.exception(timeout=HOME_S)
    assert isinstance(raised, SessionClosingError), raised
    assert raised.reason == 'session_closing'
    assert session.host_reading is None


def test_a_close_during_a_skipped_startup_waits_for_it_and_settles_it_as_the_closes(
    session, monkeypatch
):
    """A skip takes nothing, but it is live work until it ends: the close
    waits for its host read rather than closing the lane under it, and the
    operation settles with ``SessionClosingError``, keeping no reading."""
    entered, release = threading.Event(), threading.Event()
    real_read = host_resources.read_host

    def held_read(*args, **kwargs):
        entered.set()
        assert release.wait(HOME_S), 'the held read was never released'
        return real_read(*args, **kwargs)

    monkeypatch.setattr(host_resources, 'read_host', held_read)
    started = session.start_startup_motion(skip_motion=True)
    assert entered.wait(ASKED_S)
    listed = {item.kind for item in session.live_work.work}
    _closing_once_plugins_unload(session, monkeypatch, release.set)
    try:
        session.shutdown()
    finally:
        release.set()

    raised = started.exception(timeout=ASKED_S)
    assert isinstance(raised, SessionClosingError), raised
    assert raised.reason == 'session_closing'
    assert session.host_reading is None
    assert 'startup' in listed, listed


def test_a_skipped_startup_asked_once_the_close_has_begun_is_refused(session, monkeypatch):
    refused: list[BaseException] = []

    def ask_for_a_skip():
        try:
            session.start_startup_motion(skip_motion=True)
        except SessionClosingError as e:
            refused.append(e)

    _closing_once_plugins_unload(session, monkeypatch, ask_for_a_skip)
    session.shutdown()

    assert [e.reason for e in refused] == ['session_closing']
