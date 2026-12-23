# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""A home that fails tells its caller why, by raising; it posts nothing.

A GUI Home press, a script, bring-up and REST all get the same thing. No
motor controller is a refusal ("Not Connected"): nothing was driven. A
driver that raises and a home whose position could not be read are one
fault, ``HomingFaultError``, naming the axes left
without a position and chained from the driver's
exception where there is one. The home itself shows nothing: whoever waits
on it reports it, once.

Every test drives a real ``Lumascope(simulate=True)`` through the public
``home`` member, so the dispatch, the lane and the body all run.
"""

from __future__ import annotations

import logging
import threading

import pytest

from _lumascope.drivers.exceptions import BoardNoReplyError
from _lumascope.lib.stage_interlock import INTERLOCK_TITLES
from _lumascope.modules.exceptions import (
    HardwareCommandRefusedError,
    HomingFailedError,
    HomingFaultError,
    MoveFaultError,
)
from _lumascope.modules.axes import AxisState
from tests.scope_fakes import bind_settings_like_a_session, build_scope

ROUTES = ('ALL', 'Z', 'T')
SUBJECT = {'ALL': 'Homing', 'Z': 'Z axis homing', 'T': 'Turret homing'}
DRIVER_CALL = {'ALL': 'home', 'Z': 'zhome', 'T': 'thome'}
DONE_LINE = {'ALL': 'home DONE', 'Z': 'Z home DONE', 'T': 'T home DONE'}


@pytest.fixture
def scope(centre_posts):
    scope = build_scope(simulate=True)
    bind_settings_like_a_session(scope)
    scope.motion.home('ALL')
    scope.posts = centre_posts
    return scope


def _axes_of(scope, route):
    return tuple(scope.capabilities.axes) if route == 'ALL' else (route,)


@pytest.mark.parametrize('route', ROUTES)
def test_no_motor_controller_is_a_refusal_in_the_cables_words(scope, monkeypatch, route):
    monkeypatch.setattr(type(scope), 'motor_connected', property(lambda self: False))

    with pytest.raises(HardwareCommandRefusedError) as raised:
        scope.motion.home(route)

    assert raised.value.reason == 'not_connected'
    assert raised.value.title == 'Not Connected'
    assert 'motor controller is not connected' in str(raised.value)
    assert scope.posts == []


def test_a_home_fault_says_each_fact_in_a_failed_moves_words():
    """A caller branching on a reason reads one word for one fact from a
    home and a move: every reason a home's fault carries is a failed
    move's, or an interlock's, which no move fault carries."""
    own = set(HomingFaultError.causes) - set(MoveFaultError.causes) - set(INTERLOCK_TITLES)
    assert own == set()


@pytest.mark.parametrize('route', ROUTES)
def test_a_driver_that_raises_is_chained_not_rewrapped(scope, monkeypatch, route):
    cause = BoardNoReplyError('no response from motor board')

    def _raise():
        raise cause

    monkeypatch.setattr(scope._motion_driver, DRIVER_CALL[route], _raise)

    with pytest.raises(HomingFaultError) as raised:
        scope.motion.home(route)

    assert raised.value.reason == 'driver_failed'
    axes = _axes_of(scope, route)
    assert str(raised.value) == (
        f'{SUBJECT[route]} encountered an error: {", ".join(axes)} '
        f'{"has" if len(axes) == 1 else "have"} no known position. '
        'Please home the microscope again.'
    )
    assert raised.value.__cause__ is cause
    assert raised.value.axes == _axes_of(scope, route)
    assert scope.posts == []


@pytest.mark.parametrize('route', ROUTES)
def test_a_defect_in_the_home_leaves_as_itself_with_its_axes_unknown(scope, monkeypatch, route):
    """Only the board's hardware fault is a homing fault; our own defect is never named one."""

    def defect():
        # a stand-in by design: our own defect inside the driver's home,
        # which no simulated board fault produces (a board fault is a
        # HardwareError)
        raise TypeError('scripted defect')

    monkeypatch.setattr(scope._motion_driver, DRIVER_CALL[route], defect)

    with pytest.raises(TypeError, match='scripted defect'):
        scope.motion.home(route)

    for axis in _axes_of(scope, route):
        assert scope.motion.get_axis_state(axis) == AxisState.UNKNOWN, axis
    assert scope.posts == []


@pytest.mark.parametrize('route', ROUTES)
def test_a_home_whose_position_is_unread_names_the_unread_axis(scope, route):
    unread = 'Z' if route in ('ALL', 'Z') else 'T'
    scope.simulation.drop_replies('motor', count=None, command=f'TARGET_R{unread}')

    with pytest.raises(HomingFaultError) as raised:
        scope.motion.home(route)

    assert raised.value.reason == 'position_unread_after_move'
    assert raised.value.axes == (unread,)
    assert raised.value.__cause__ is None
    assert f'position of {unread} could not be read' in str(raised.value)
    assert scope.posts == []


@pytest.mark.parametrize('route', ROUTES)
def test_the_done_line_is_logged_however_the_home_ends(scope, monkeypatch, caplog, route):
    def _raise():
        raise BoardNoReplyError('no response from motor board')

    monkeypatch.setattr(scope._motion_driver, DRIVER_CALL[route], _raise)

    with caplog.at_level(logging.INFO), pytest.raises(HomingFailedError):
        scope.motion.home(route)

    assert any(r.getMessage().endswith(DONE_LINE[route]) for r in caplog.records)


@pytest.mark.parametrize('route', ROUTES)
def test_a_home_that_works_returns_and_posts_nothing(scope, route):
    assert scope.motion.home(route) is None
    for axis in _axes_of(scope, route):
        assert scope.motion.get_axis_state(axis) == AxisState.IDLE
    assert scope.posts == []


def test_a_turret_home_on_a_scope_with_no_turret_is_refused_and_homes_nothing():
    # A scope with no turret has none to home: it is refused before Z is
    # parked, and no slot is recorded.
    scope = build_scope(simulate=True, sim_model='LS850')
    bind_settings_like_a_session(scope)
    assert 'T' not in scope.capabilities.axes

    with pytest.raises(HardwareCommandRefusedError) as caught:
        scope.motion.home('T')

    assert caught.value.reason == 'axis_absent'
    assert scope.motion.turret_status is None


def test_a_home_ends_when_its_board_ends_it_however_long_it_takes(scope, monkeypatch):
    """The API puts no bound of its own on a home: the board's or the
    driver's ends it. Before, the API's wait ran out while the home still
    drove and raised ``call_overran``, so a home that went on to succeed
    was told to its caller as given up."""
    release = threading.Event()
    zhome = scope._motion_driver.zhome

    def slow():
        release.wait(30)
        zhome()

    monkeypatch.setattr(scope._motion_driver, 'zhome', slow)
    # The bound the API's waits used to derive from is zero; a home still waits.
    monkeypatch.setattr(scope.motion, '_MOTION_WAIT_BASE_S', 0.0)
    threading.Timer(0.5, release.set).start()

    assert scope.motion.home('Z') is None
    assert scope.motion.axes_without_position == {}
