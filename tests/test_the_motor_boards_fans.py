# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The motor board's fans through the API (``MotionAPI``'s fan members).

Which fans a unit has is ``capabilities.fans``, the 5.0 board's answer at
connect; ``read_fans`` states them now; each setter sets its fan and stores
the choice, which every bring-up sets again; a fan the unit lacks, a board
that would not state its fans and a board whose firmware drives none are
refused before anything is sent. Pinned on the simulated 5.0 motor
firmware, whose unit file's ``Fan`` each test chooses. Nothing here has run
on a board.
"""

import dataclasses
import time

import pytest

from _lumascope.drivers.exceptions import BoardPortFailedError
from _lumascope.lib.fans import TACHOMETER_COUNT_S, Fan, FanSpeed
from _lumascope.modules.exceptions import (
    ArgumentRefusedError,
    ControlSessionRefusedError,
    FanAbsentNotice,
    FanOffNotice,
    HardwareCommandRefusedError,
    SessionClosingError,
)
from _lumascope.modules.lumascope_api.simulation import SimulatedScope
from _lumascope.modules.scope_parts import Board, Part
from _lumascope.modules.scope_session import ScopeSession
from _lumascope.modules.wire_encoding import plain
from tests.settings_fixtures import complete_settings
from tests.test_a_run_needs_every_axis_position import COMPLETION_TIMEOUT

_ON_OFF_FAN = {'HiLo': 'fitted', 'PWM': 'none'}


def _session(tmp_path, *, fan=None, motor_fan=None, **settings) -> ScopeSession:
    """A simulated LS850 on the 5.0 motor firmware, its unit file's ``Fan``
    ``motor_fan`` (None: both fans), with ``fan`` the stored choices."""
    return ScopeSession.create(
        complete_settings(
            microscope='LS850',
            live_folder=str(tmp_path),
            simulator_tier='firmware',
            simulator_firmware='5.0',
            motion={'fan': {'on_off': None, 'pwm_pct': None, **(fan or {})}},
            **settings,
        ),
        simulate=True,
        simulated_scope=SimulatedScope(motor_fan=motor_fan),
    )


@pytest.fixture
def closing():
    sessions = []
    yield sessions.append
    for session in sessions:
        session.shutdown()
        session.scope.disconnect()


def _motor_part(session):
    (motor,) = [part for part in session.bring_up_record.parts if part.board == Board.MOTOR]
    return motor


@pytest.mark.slow
@pytest.mark.firmware_tier
def test_each_fan_is_set_stored_and_read_back_and_answers_during_a_home(tmp_path, closing):
    session = _session(tmp_path)
    closing(session)
    motion = session.scope.motion

    assert session.scope.capabilities.fans == (Fan.ON_OFF, Fan.PWM)
    assert (motion.on_off_fan, motion.pwm_fan_pct) == (None, None), 'none stored, as shipped'
    assert (motion.read_fans().on_off_fan, motion.read_fans().pwm_fan_pct) == (FanSpeed.HIGH, 100)

    # Each setter answers its read after the write, as the wire's PUT does.
    assert (motion.set_on_off_fan(FanSpeed.LOW), motion.set_pwm_fan_pct(40)) == (FanSpeed.LOW, 40)

    now = motion.read_fans()
    assert (now.on_off_fan, now.pwm_fan_pct) == (FanSpeed.LOW, 40)
    assert (motion.on_off_fan, motion.pwm_fan_pct) == (FanSpeed.LOW, 40)
    assert session.setting('motion.fan') == {'on_off': 'low', 'pwm_pct': 40}

    homing = motion.start_home()
    during = motion.read_fans()
    homing.result(timeout=COMPLETION_TIMEOUT)
    assert (during.on_off_fan, during.pwm_fan_pct) == (FanSpeed.LOW, 40)


def _wait_for_count(motion, rpm: int) -> None:
    """Return once the tachometer states ``rpm``. The board counts a second
    at a time by its own clock, so a change shows up to two seconds later;
    one that has not shown within ten fails here."""
    deadline = time.monotonic() + 10.0
    while (counted := motion.read_fans().tachometer_rpm) != rpm:
        assert time.monotonic() < deadline, f'the tachometer still states {counted}, not {rpm}'
        time.sleep(0.05)


@pytest.mark.slow
@pytest.mark.firmware_tier
def test_the_tachometer_counts_a_fan_that_turns_and_nothing_from_one_that_stopped(
    tmp_path, closing
):
    """The on/off fan alone: counted at high, not once off; driven high again
    and stopped by a fault, not counted though its setting still reads high."""
    session = _session(tmp_path, motor_fan=_ON_OFF_FAN)
    closing(session)
    motion = session.scope.motion

    _wait_for_count(motion, 3240)
    motion.set_on_off_fan(FanSpeed.OFF)
    _wait_for_count(motion, 0)
    motion.set_on_off_fan(FanSpeed.HIGH)
    _wait_for_count(motion, 3240)
    session.scope.simulation.stop_fan(Fan.ON_OFF)
    _wait_for_count(motion, 0)
    assert motion.read_fans().on_off_fan == FanSpeed.HIGH


@pytest.mark.slow
@pytest.mark.firmware_tier
def test_the_capabilities_say_the_tachometer_is_shared_only_when_both_fans_are_fitted(
    tmp_path, closing
):
    """Both fans pulse one tachometer line, so with both fitted the count is
    neither fan's speed; with one it is that line's count alone, and with
    none, or the fans not known, there is no count to judge. A caller in
    the process and one over the wire read the same answer."""
    session = _session(tmp_path)
    closing(session)
    caps = session.scope.capabilities

    assert caps.fans == (Fan.ON_OFF, Fan.PWM)
    assert plain(caps)['tachometer_shared'] is True
    shared = {
        fans: dataclasses.replace(caps, fans=fans).tachometer_shared
        for fans in ((Fan.ON_OFF, Fan.PWM), (Fan.ON_OFF,), (Fan.PWM,), (), None)
    }
    assert shared == {
        (Fan.ON_OFF, Fan.PWM): True,
        (Fan.ON_OFF,): False,
        (Fan.PWM,): False,
        (): None,
        None: None,
    }


@pytest.mark.slow
@pytest.mark.firmware_tier
def test_a_choice_that_is_no_speed_or_a_percent_past_100_is_refused_and_nothing_is_stored(
    tmp_path, closing
):
    session = _session(tmp_path)
    closing(session)
    motion = session.scope.motion

    refused = {}
    for name, write in (
        ('medium', lambda: motion.set_on_off_fan('medium')),
        ('101', lambda: motion.set_pwm_fan_pct(101)),
    ):
        with pytest.raises(ArgumentRefusedError) as raised:
            write()
        refused[name] = raised.value.reason

    assert refused == {'medium': 'not_offered', '101': 'out_of_range'}
    assert (motion.on_off_fan, motion.pwm_fan_pct) == (None, None)


@pytest.mark.slow
@pytest.mark.firmware_tier
def test_a_fan_write_while_another_holds_the_scope_is_refused_and_the_fan_is_unchanged(
    tmp_path, closing
):
    """Refused as every write is while a control session is held, though
    the fans are read then."""
    session = _session(tmp_path)
    closing(session)
    motion = session.scope.motion
    session_id = session.take_control('plate reader').control_session_id
    try:
        with pytest.raises(ControlSessionRefusedError) as refused:
            motion.set_on_off_fan(FanSpeed.OFF)
        now = motion.read_fans()
    finally:
        session.end_control(session_id)

    assert refused.value.reason == 'control_session_held'
    assert (now.on_off_fan, motion.on_off_fan) == (FanSpeed.HIGH, None)


@pytest.mark.slow
@pytest.mark.firmware_tier
def test_a_stored_choice_is_set_at_bring_up_and_one_for_a_fan_the_unit_lacks_is_cleared(
    tmp_path, closing, center_posts
):
    """A unit with the on/off fan alone, with ``off`` and a PWM percent
    stored: the off is set over the board's start and told once; the
    percent, for a fan the unit lacks, is cleared, recorded and told."""
    session = _session(tmp_path, motor_fan=_ON_OFF_FAN, fan={'on_off': 'off', 'pwm_pct': 30})
    closing(session)
    motion = session.scope.motion

    assert session.scope.capabilities.fans == (Fan.ON_OFF,)
    assert motion.read_fans().on_off_fan == FanSpeed.OFF
    (cleared,) = [
        sub for sub in session.bring_up_record.substitutions if sub.setting == 'motion.fan.pwm_pct'
    ]
    assert (cleared.saved, cleared.used, motion.pwm_fan_pct) == (30, None, None)
    told = [post.reason for post in center_posts]
    assert told.count(FanOffNotice.reason) == 1
    assert told.count(FanAbsentNotice.reason) == 1

    with pytest.raises(HardwareCommandRefusedError) as refused:
        motion.set_pwm_fan_pct(50)
    assert (refused.value.reason, refused.value.missing.part) == ('not_on_this_scope', Part.PWM_FAN)


@pytest.mark.slow
@pytest.mark.firmware_tier
def test_a_board_that_would_not_state_its_fans_is_up_and_refuses_every_fan_command(
    tmp_path, closing
):
    session = _session(tmp_path, motor_fan={'HiLo': 'maybe', 'PWM': 'none'})
    closing(session)
    motion = session.scope.motion

    assert session.scope.capabilities.fans is None
    motor = _motor_part(session)
    assert (motor.up, motor.reason) == (True, 'fans_unread')
    assert set(session.scope.capabilities.axes) == {'X', 'Y', 'Z'}
    refused = {}
    for name, command in (
        ('read', motion.read_fans),
        ('on/off', lambda: motion.set_on_off_fan(FanSpeed.LOW)),
        ('pwm', lambda: motion.set_pwm_fan_pct(50)),
    ):
        with pytest.raises(HardwareCommandRefusedError) as raised:
            command()
        refused[name] = raised.value.reason
    assert refused == dict.fromkeys(('read', 'on/off', 'pwm'), 'fans_not_known')


def test_a_board_whose_firmware_drives_no_fan_has_none_says_nothing_and_keeps_the_choices(
    tmp_path, closing, center_posts
):
    """The field firmware's board (the fast tier's simulated one) drives no
    fan: a person is told nothing of fans at bring-up, the stored choices are
    kept for a board that drives them, and a fan command is refused naming
    the fan."""
    session = ScopeSession.create(
        complete_settings(
            microscope='LS850',
            live_folder=str(tmp_path),
            motion={'fan': {'on_off': 'off', 'pwm_pct': 30}},
        ),
        simulate=True,
    )
    closing(session)
    motion = session.scope.motion

    assert session.scope.capabilities.fans == ()
    assert (motion.on_off_fan, motion.pwm_fan_pct) == (FanSpeed.OFF, 30)
    told = {post.reason for post in center_posts}
    assert not told & {FanAbsentNotice.reason, FanOffNotice.reason}, told
    assert not [
        s for s in session.bring_up_record.substitutions if s.setting.startswith('motion.fan')
    ]
    with pytest.raises(HardwareCommandRefusedError) as refused:
        motion.read_fans()
    assert (refused.value.reason, refused.value.missing.part) == (
        'not_on_this_scope',
        Part.ON_OFF_FAN,
    )


class _TickedScheduler:
    """The session's scheduler for the fan watch, ticked by the test.

    A stand-in by design: the scheduler is the watch's interchangeable
    clock, so the test fires its ticks instead of waiting a second for each.
    Its shutdown is the real scheduler's, so the session's other timers end
    as they always do.
    """

    def __init__(self, real):
        self._real = real
        self.callbacks = []

    def schedule_interval(self, callback, interval_s):
        assert interval_s == TACHOMETER_COUNT_S
        self.callbacks.append(callback)
        return callback

    def unschedule(self, handle):
        if handle in self.callbacks:
            self.callbacks.remove(handle)

    def shutdown(self):
        self._real.shutdown()

    def tick(self):
        for callback in list(self.callbacks):
            callback()


def _ticked(session) -> _TickedScheduler:
    scheduler = _TickedScheduler(session._scheduler)
    session._scheduler = scheduler
    return scheduler


@pytest.mark.slow
@pytest.mark.firmware_tier
def test_a_fan_watch_hands_each_read_to_its_listener_until_it_is_stopped(tmp_path, closing):
    """The watch reads the board at once and on each tick, handing each
    answer to the listener; a set shows at the next tick; ``stop()`` ends
    the reads and settles the watch with None."""
    session = _session(tmp_path)
    closing(session)
    scheduler = _ticked(session)
    heard = []

    watch = session.start_fan_watch(heard.append)
    assert [state.pwm_fan_pct for state in heard] == [100], 'the first read, before it returns'
    session.scope.motion.set_pwm_fan_pct(40)
    scheduler.tick()
    scheduler.tick()
    assert [state.pwm_fan_pct for state in heard] == [100, 40, 40]

    watch.stop()
    scheduler.tick()
    assert len(heard) == 3, 'no read after the stop'
    assert scheduler.callbacks == []
    assert watch.result(timeout=0) is None


@pytest.mark.slow
@pytest.mark.firmware_tier
def test_a_fan_watch_whose_read_fails_reports_it_once_unasked_and_ends_with_it(
    tmp_path, closing, center_posts
):
    session = _session(tmp_path)
    closing(session)
    scheduler = _ticked(session)
    heard = []
    watch = session.start_fan_watch(heard.append)

    session.scope.simulation.unplug(Board.MOTOR)
    scheduler.tick()
    scheduler.tick()

    assert len(heard) == 1, 'only the read before the unplug'
    assert scheduler.callbacks == [], 'the watch is unscheduled'
    with pytest.raises(BoardPortFailedError):
        watch.result(timeout=0)
    reported = [post for post in center_posts if post.reason == 'board_port_failed']
    assert [(post.solicited, post.category) for post in reported] == [(False, 'Motion')]


def test_a_fan_watch_on_a_scope_with_no_fan_is_refused_as_the_read_is_and_starts_nothing(
    tmp_path, closing
):
    """The field firmware's board drives no fan: the watch is refused at its
    first read, with ``read_fans``'s reason, and nothing is scheduled."""
    session = ScopeSession.create(
        complete_settings(microscope='LS850', live_folder=str(tmp_path)),
        simulate=True,
    )
    closing(session)
    scheduler = _ticked(session)
    heard = []

    with pytest.raises(HardwareCommandRefusedError) as refused:
        session.start_fan_watch(heard.append)

    assert (refused.value.reason, refused.value.missing.part) == (
        'not_on_this_scope',
        Part.ON_OFF_FAN,
    )
    assert (heard, scheduler.callbacks) == ([], [])


@pytest.mark.slow
@pytest.mark.firmware_tier
def test_the_sessions_shutdown_ends_a_running_fan_watch(tmp_path):
    session = _session(tmp_path)
    scheduler = _ticked(session)
    watch = session.start_fan_watch(lambda state: None)

    session.shutdown()
    session.scope.disconnect()

    assert watch.result(timeout=0) is None
    assert scheduler.callbacks == []


@pytest.mark.slow
@pytest.mark.firmware_tier
def test_a_fan_watch_asked_for_as_the_session_closes_is_refused_and_starts_nothing(tmp_path):
    """The first read answers while the close finishes the session's work and
    the watch is asked for after the timers went down: refused as anything
    asked of a closing session is, with nothing left scheduled."""
    session = _session(tmp_path)
    scheduler = _ticked(session)
    heard = []

    def the_close_overtakes_the_read(state):
        heard.append(state.pwm_fan_pct)
        session.shutdown()

    with pytest.raises(SessionClosingError) as refused:
        session.start_fan_watch(the_close_overtakes_the_read)

    assert refused.value.reason == 'session_closing'
    assert (heard, scheduler.callbacks) == ([100], [])
