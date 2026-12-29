"""Stack P11: the calls the MATLAB examples in Python make, made on a scope.

`docs/api_examples/matlab/python/` holds five examples a MATLAB user copies:
connect, a picture, the live view, moving, a control panel. Each one's calls on
the session and its scope are made here from Python, in the example's order and
with its values. MATLAB itself, its figures and its buttons are not run here.

    python tests/capability/stack_p11_the_matlab_python_examples_calls.py             # a simulated scope
    python tests/capability/stack_p11_the_matlab_python_examples_calls.py --hardware  # the connected scope

On hardware: the stage clear. Bring-up homes it; Z then stays below Z_CEILING_UM
(a Z the home left higher is brought to Z_START_UM), X and Y go to well B2 and
200 um around it, and a turret goes to slot 2. BF is lit at 5 mA and is off at
the end. No optics shape the result, so the objective is named here and not
asked for; whether a still without one is refused is recorded first. Nothing is
saved.
"""

import collections
import json
import sys
import threading
import time
import traceback

import numpy as np
from harness import HARDWARE, check, figure, hardware_session, make_session, report

from _lumascope.modules.exceptions import LumascopeError
from _lumascope.modules.scope_parts import Board

CHANNEL = 'BF'
LIGHT_MA = 5
EXPOSURE_MS = 2
GAIN_DB = 1
WIDTH_PX = 800
OBJECTIVE = '20x Oly'
WELL = 'B2'
Z_CEILING_UM = 4000.0
Z_START_UM = 1000.0
LIVE_S = 3.0
LIVE_Z_UM = 1000.0
# The plate position a move of a known distance ends within.
XY_TOL_MM = 0.01
Z_TOL_UM = 2.0


def _near(value, wanted, tolerance):
    return abs(value - wanted) <= tolerance


def _lit(scope):
    return [r for r in (scope.illumination.led_states or ()) if r.illumination_ma]


def _settings(scope):
    scope.camera.set_auto_gain('off')
    scope.camera.set_exposure_ms(EXPOSURE_MS)
    scope.camera.set_gain_db(GAIN_DB)


def _connect(scope):
    has, takes = scope.capabilities, scope.camera.setting_limits
    axes = (['X', 'Y'] if has.has_xy_stage else []) + (['Z'] if has.has_focus else [])
    travel = {}
    for axis in axes:
        limits = scope.motion.axis_limits(axis)
        travel[axis] = (limits.min_um, limits.max_um)
    channels = list(has.led_channels)
    figure(
        'connect_to_scope',
        {
            'channels': channels,
            'max_led_ma': has.max_led_ma,
            'exposure_ms': (takes.min_exposure_ms, takes.max_exposure_ms),
            'gain_db': (takes.min_gain_db, takes.max_gain_db),
            'travel_um': travel,
            'has_turret': has.has_turret,
        },
    )
    check('connect: the scope lists the channel the examples light', CHANNEL in channels)
    check('connect: X, Y and Z each state their travel', set(travel) == {'X', 'Y', 'Z'})


def _picture(session):
    scope = session.scope
    _settings(scope)
    try:
        scope.illumination.led_on(CHANNEL, LIGHT_MA)
        still = session.capture_still()
        # What lvpy.picture and lvpy.record take from it.
        pixels = np.asarray(still.image)
        record = json.loads(json.dumps(still.record.to_dict(), default=str))
    finally:
        scope.illumination.leds_off()
    figure(
        'take_a_picture',
        {
            'pixels': pixels.shape,
            'dtype': str(pixels.dtype),
            'bits': still.significant_bits,
            'exposure_ms': record['exposure_ms'],
            'gain_db': record['gain_db'],
            'brightest': int(pixels.max()),
        },
    )
    check(
        'picture: the record states the exposure and gain asked for',
        _near(record['exposure_ms'], EXPOSURE_MS, 0.02) and _near(record['gain_db'], GAIN_DB, 0.1),
        f'{record["exposure_ms"]} ms, {record["gain_db"]} dB',
    )
    check('picture: the light is off after it', _lit(scope) == [])


class _Live:
    """The examples' live picture: a one-frame deque a listener fills and a loop empties."""

    def __init__(self, scope):
        self.scope, self.newest = scope, collections.deque(maxlen=1)
        self.shape = None

    def __enter__(self):
        self.put = self.newest.append
        self.scope.imaging.add_frame_listener(self.put, name='MATLAB live view')
        return self

    def __exit__(self, *_exc):
        self.scope.imaging.remove_frame_listener(self.put)

    def show(self, until):
        """Frames shown until `until()`, and the longest wait between two, s."""
        shown, longest, last = 0, 0.0, time.monotonic()
        while not until():
            if not self.newest:
                time.sleep(0.005)
                continue
            picture = self.scope.imaging.display_pixels(self.newest.pop(), WIDTH_PX)
            self.shape = picture.shape
            now = time.monotonic()
            shown, longest, last = shown + 1, max(longest, now - last), now
        return shown, longest


def _live_view(scope):
    _settings(scope)
    with _Live(scope) as live:
        try:
            scope.illumination.led_on(CHANNEL, LIGHT_MA)
            live.newest.clear()
            end = time.monotonic() + LIVE_S
            still_frames, still_gap = live.show(lambda: time.monotonic() >= end)
            began = time.monotonic()
            move = scope.motion.start_move_z_by(LIVE_Z_UM)
            z_frames, z_gap = live.show(move.done)
            move_s = time.monotonic() - began
            move.result()
            scope.motion.move_z_by(-LIVE_Z_UM)
            scope.illumination.led_off(CHANNEL)
        finally:
            scope.illumination.leds_off()
    figure(
        'live_view',
        {
            'picture': live.shape,
            'frames_a_second': round(still_frames / LIVE_S, 1),
            'longest_gap_s': round(still_gap, 3),
            'z_move_s': round(move_s, 2),
            'frames_during_the_z_move': z_frames,
            'longest_gap_during_it_s': round(z_gap, 3),
        },
    )
    check('live view: frames are shown', still_frames > 0)
    # The simulated Z arrives within a frame or two; only a stage can show this.
    if HARDWARE:
        check('live view: frames keep coming while Z moves', z_frames >= 2, f'{z_frames} frames')
    check('live view: the light is off after it', _lit(scope) == [])


def _move(session):
    motion, has = session.scope.motion, session.scope.capabilities
    motion.move_to_well(WELL)
    well = session.plate_position
    motion.move_xy_by(200, 0)
    stepped = session.plate_position
    motion.move_z_by(50)
    up = session.plate_position
    motion.move_z_by(-50)
    back = session.plate_position
    seen = {'well': well, 'after_x_200_um': stepped, 'z_up': up.z_um, 'z_back': back.z_um}
    slot = None
    if has.has_turret:
        motion.move_turret(2)
        slot = motion.turret_status.slot
        check('move: the turret is at slot 2', slot == 2, str(slot))
    figure('move_the_scope', {k: str(v) for k, v in seen.items()} | {'turret_slot': slot})
    check(
        "move: up on X goes 0.2 mm toward the plate's left edge, Y as it was",
        _near(stepped.x_mm - well.x_mm, -0.2, XY_TOL_MM)
        and _near(stepped.y_mm, well.y_mm, XY_TOL_MM),
        f'X {stepped.x_mm - well.x_mm:+.4f} mm, Y {stepped.y_mm - well.y_mm:+.4f} mm',
    )
    check(
        'move: Z goes up 50 um and comes back',
        _near(up.z_um - well.z_um, 50, Z_TOL_UM) and _near(back.z_um, well.z_um, Z_TOL_UM),
        f'{well.z_um:.2f}, {up.z_um:.2f}, {back.z_um:.2f} um',
    )


def _control_panel(session):
    scope = session.scope
    motion = scope.motion
    _settings(scope)
    start = session.plate_position
    with _Live(scope) as live:
        try:
            # The light's switch, as light_as_shown sets it.
            scope.illumination.leds_off()
            scope.illumination.led_on(CHANNEL, LIGHT_MA)
            lit = _lit(scope)
            scope.camera.set_exposure_ms(5)
            scope.camera.set_gain_db(3)
            for start_move, there in (
                (motion.start_move_z_by, (10,)),
                (motion.start_move_z_by, (-10,)),
                (motion.start_move_xy_by, (200, 0)),
                (motion.start_move_xy_by, (-200, 0)),
                (motion.start_move_xy_by, (0, 200)),
                (motion.start_move_xy_by, (0, -200)),
            ):
                start_move(*there).result()
            still = session.capture_still()
            full = threading.Event()
            timer = threading.Timer(1.0, full.set)
            timer.start()
            frames, _gap = live.show(full.is_set)
        finally:
            scope.illumination.leds_off()
    end = session.plate_position
    figure(
        'control_panel',
        {
            'lit': [str(r) for r in lit],
            'exposure_ms': still.record.exposure_ms,
            'gain_db': still.record.gain_db,
            'frames_in_1_s': frames,
            'start': str(start),
            'end': str(end),
        },
    )
    check('control panel: the one light asked for is lit', len(lit) == 1, str(lit))
    check(
        'control panel: the image kept has the exposure and gain set',
        _near(still.record.exposure_ms, 5, 0.05) and _near(still.record.gain_db, 3, 0.1),
    )
    check(
        'control panel: the steps out and back end where they began',
        _near(end.x_mm, start.x_mm, XY_TOL_MM)
        and _near(end.y_mm, start.y_mm, XY_TOL_MM)
        and _near(end.z_um, start.z_um, Z_TOL_UM),
    )
    check('control panel: the light is off after it', _lit(scope) == [])


def _probe(session):
    scope = session.scope
    if session.plate_position.z_um + LIVE_Z_UM >= Z_CEILING_UM:
        scope.motion.move_z(Z_START_UM)
    try:
        session.capture_still(accept_dark=True)
        unnamed = 'kept'
    except LumascopeError as ex:
        unnamed = f'{type(ex).__name__} {getattr(ex, "reason", "")}: {ex}'
    figure('a_still_before_an_objective_is_named', unnamed)
    session.select_objective(OBJECTIVE)
    _connect(scope)
    _picture(session)
    _live_view(scope)
    _move(session)
    _control_panel(session)


def main():
    if HARDWARE:
        with hardware_session(needs=(Board.CAMERA, Board.LED, Board.MOTOR)) as (session, _runner):
            _probe(session)
        return
    session, _live = make_session('probe_matlab_calls', home=True)
    try:
        _probe(session)
    finally:
        session.shutdown()


if __name__ == '__main__':
    try:
        main()
    except Exception:
        traceback.print_exc()
        check('probe completed without an unexpected raise', False)
    sys.exit(report())
