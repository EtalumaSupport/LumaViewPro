# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""Motion P23: a Stop in each part of a full home of a scope on the 5.0 motor firmware.

A full home there is the API's sequence: Z homes, then the turret, then X
and Y together, and then each axis goes to its position after home.
``MotionAPI.home``'s contract for a Stop: the part running ends, no later
part starts, an axis already homed keeps its position, and the
``HomingStoppedError`` raised names the axes left unknown and the axes
homed. One Stop is pressed in each of:

* ``in <axes>``: while those axes home, once one of them has moved;
* ``after <axes>``: between that part's end and the next part's start;
* ``in the park``: on the way to the positions after home.

After each, the probe reads the driver twice for an axis still moving, and
times one Z and one X move, where no axis is left unknown, against the
same moves made before any Stop: a home left half ended would leave an axis
at a homing speed. Then a whole home must succeed and end where the first
one did.

    python tests/capability/motion_p23_a_stop_in_each_part_of_a_full_home.py             # a simulated LS850T
    python tests/capability/motion_p23_a_stop_in_each_part_of_a_full_home.py --hardware  # the connected scope

Nothing is lit and nothing is saved. X moves only with Z at or below
``Z_HIGH_UM``, except where a home takes it. A turret is put on slot 2
before each home, so its home has a way to go. On a board that homes itself
whole (the field firmware, the LS720's) there are no parts to stop between,
and the probe says so and fails.
"""

import contextlib
import sys
import threading
import time
import traceback

from harness import HARDWARE, check, figure, hardware_session, make_session, report

from _lumascope.modules.exceptions import HomingStoppedError

Z_LOW_UM, Z_HIGH_UM = 500.0, 3000.0
TURRET_SLOT = 2
X_LOW_UM, X_HIGH_UM = 30000.0, 50000.0
# How far an axis has gone, in microsteps, when it counts as under way: about
# 0.1 mm of Z, 1 mm of X or Y, a quarter of a turret slot.
UNDER_WAY_STEPS = 20000
UNDER_WAY_TIMEOUT_S = 20.0
# Two readings this far apart, in um, are one place.
SAME_PLACE_UM = 5.0
# A move after a Stop may take this much longer than the same move before one.
SLOWED = 1.3


class _Parts:
    """The home's parts as the driver is asked for them, and the one Stop.

    ``where`` is ``('in' | 'after', axes)`` or ``('park', None)``; None
    presses nothing.
    """

    def __init__(self, motion):
        self._motion = motion
        self._driver = motion._driver
        self._real = self._driver.home_axes
        self.asked = []
        self.where = None
        self.last = None
        self.pressed = threading.Event()
        self._threads = []

    def __enter__(self):
        self._driver.home_axes = self._home_axes
        return self

    def __exit__(self, *exc):
        self._driver.home_axes = self._real

    def arm(self, where, last):
        self.asked, self.where, self.last = [], where, last
        self.pressed.clear()
        self._threads = []

    def join(self):
        for thread in self._threads:
            thread.join(UNDER_WAY_TIMEOUT_S + 5.0)

    def _home_axes(self, axes):
        self.asked.append(axes)
        if self.where == ('in', axes):
            # Each move of a home counts from zero, and the run onto the
            # switch counts down.
            self._press_once(lambda axis: self._steps(axis) < -UNDER_WAY_STEPS, axes)
        self._real(axes)
        if self.where == ('after', axes):
            self._press()
        if self.where == ('park', None) and axes == self.last:
            # Each is at its zero, and its position after home is above it.
            self._press_once(lambda axis: self._steps(axis) > UNDER_WAY_STEPS, axes)

    def _steps(self, axis):
        return self._driver.current_pos_steps(axis)

    def _press(self):
        self._motion.stop_motion()
        self.pressed.set()

    def _press_once(self, under_way, axes):
        def watch():
            deadline = time.monotonic() + UNDER_WAY_TIMEOUT_S
            while time.monotonic() < deadline:
                if any(under_way(axis) for axis in axes):
                    self._press()
                    return
                time.sleep(0.01)

        thread = threading.Thread(target=watch, name='probe-stop', daemon=True)
        self._threads.append(thread)
        thread.start()


def _positions(motion):
    return {
        str(axis): (str(at.state), None if at.position_um is None else round(at.position_um, 1))
        for axis, at in motion.axis_positions.items()
    }


def _timed(move, low, high):
    """Seconds from ``low`` to ``high``, the axis left back at ``low``."""
    move(low)
    start = time.monotonic()
    move(high)
    took = time.monotonic() - start
    move(low)
    return took


def _move_times(motion, axes):
    """The timed move of Z and of X, Z first and left low.

    Empty with any axis unknown: the scope refuses every move until a home.
    """
    if any(motion.get_axis_state(axis) != 'idle' for axis in axes):
        return {}
    times = {'Z': _timed(motion.move_z, Z_LOW_UM, Z_HIGH_UM)}
    if 'X' in axes:
        times['X'] = _timed(lambda um: motion.move_xy(x_um=um), X_LOW_UM, X_HIGH_UM)
    return times


def _at_rest(motion, axes):
    driver = motion._driver
    first = {axis: driver.current_pos_steps(axis) for axis in axes}
    time.sleep(0.5)
    second = {axis: driver.current_pos_steps(axis) for axis in axes}
    return first == second, (first, second)


def _stop_in(name, where, before, session, parts, groups, baseline, parked):
    motion = session.scope.motion
    axes = [axis for group in groups for axis in group]
    if 'T' in axes:
        motion.move_turret(TURRET_SLOT)
    parts.arm(where, groups[-1])
    ended = None
    try:
        motion.home('ALL', restore=False)
    except HomingStoppedError as e:
        ended = e
    parts.join()
    asked = list(parts.asked)
    figure(f'{name}: ended', repr(ended))
    figure(f'{name}: positions', _positions(motion))
    check(f'{name}: the Stop was pressed', parts.pressed.is_set())
    if check(f'{name}: the home ended stopped', ended is not None):
        running = where[1] if where[0] == 'in' else ()
        homed, unknown = set(ended.homed), set(ended.axes)
        done = {axis for group in before for axis in group}
        check(
            f'{name}: it names what homed and what is unknown',
            done <= homed
            and homed | unknown == done | set(running)
            and not homed & unknown
            and bool(unknown) == bool(running),
            f'homed {sorted(homed)}, unknown {sorted(unknown)}',
        )
        states = {axis: str(motion.get_axis_state(axis)) for axis in axes}
        check(
            f'{name}: only the axes it names are unknown',
            all((states[axis] == 'unknown') == (axis in unknown) for axis in axes)
            and all(states[axis] == 'idle' for axis in axes if axis not in unknown),
            str(states),
        )
    expected = list(before) + ([where[1]] if where[0] == 'in' else [])
    check(f'{name}: no later part started', asked == expected, f'asked {asked}')
    rest, reads = _at_rest(motion, axes)
    check(f'{name}: every axis is at rest', rest, str(reads))

    times = _move_times(motion, axes)
    figure(f'{name}: move s', {axis: round(s, 2) for axis, s in times.items()})
    for axis, s in times.items():
        check(
            f'{name}: a move of {axis} after it is at full speed',
            s <= baseline[axis] * SLOWED,
            f'{s:.2f} s against {baseline[axis]:.2f} s',
        )
    parts.arm(None, groups[-1])
    motion.home('ALL', restore=False)
    now = _positions(motion)
    check(
        f'{name}: the next home ends where the first did',
        parts.asked == groups
        and all(
            state == 'idle' and abs(um - parked[axis][1]) <= SAME_PLACE_UM
            for axis, (state, um) in now.items()
        ),
        str(now),
    )


def _measure(session):
    motion = session.scope.motion
    axes = session.scope.capabilities.axes
    if not check('the board homes the axes it is given', hasattr(motion._driver, 'home_axes')):
        return
    with _Parts(motion) as parts:
        motion.home('ALL', restore=False)
        groups = list(parts.asked)
        parked = _positions(motion)
        figure('the parts', groups)
        figure('after a whole home', parked)
        check(
            'Z homes first, then the turret, then X and Y',
            groups == [g for g in (('Z',), ('T',), ('X', 'Y')) if set(g) <= {str(a) for a in axes}],
        )
        baseline = _move_times(motion, axes)
        figure('move s before any Stop', {axis: round(s, 2) for axis, s in baseline.items()})
        for i, group in enumerate(groups):
            label = ' '.join(group)
            _stop_in(
                f'in {label}', ('in', group), groups[:i], session, parts, groups, baseline, parked
            )
            _stop_in(
                f'after {label}',
                ('after', group),
                groups[: i + 1],
                session,
                parts,
                groups,
                baseline,
                parked,
            )
        _stop_in('in the park', ('park', None), groups, session, parts, groups, baseline, parked)


@contextlib.contextmanager
def _simulated():
    session, _live = make_session(
        'probe_stop_home',
        home=True,
        microscope='LS850T',
        simulator_firmware='5.0',
        simulator_tier='realistic',
    )
    try:
        yield session, None
    finally:
        session.shutdown()


def main():
    with hardware_session() if HARDWARE else _simulated() as (session, _runner):
        _measure(session)


if __name__ == '__main__':
    try:
        main()
    except Exception:
        traceback.print_exc()
        check('probe completed without an unexpected raise', False)
    sys.exit(report())
