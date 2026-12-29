# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""Camera P36: how far a Basler's window can move, and which way the picture moves when it does.

LumaViewPro centers the window on the sensor (``BslCenterX`` / ``BslCenterY``)
and delivers it turned by ``ReverseX`` and ``ReverseY``. Placing the window
elsewhere needs what the camera takes for ``OffsetX`` and ``OffsetY`` (the
minimum, the maximum and the step, at 1x1 and 2x2), and whether an offset
counts along the delivered picture or along the unturned sensor. This probe
reads both.

The direction is read in the dark. A hot pixel stays at its place on the
sensor, so when the window moves by some pixels, every hot pixel moves in the
picture by as many, as a scene would. An offset that counts along the
delivered picture moves them towards column or row 0 as it grows; one that
counts along the unturned sensor moves them away. The moved picture is
compared with the first one shifted each way, not at all, and by a shift the
window never made.

    python tests/capability/camera_p36_which_way_the_picture_moves_with_the_window.py --hardware

Hardware only, with LumaViewPro closed. Nothing is homed and nothing is lit;
light that reaches the sensor from the room does no harm. The window is put
back at its center and the binning at 1x1 at the end.
"""

import sys
import threading
import traceback

import cv2
import numpy as np
from harness import HARDWARE, check, figure, hardware_session, report, void

from _lumascope.modules.scope_parts import Board

GAIN_DB = 24.0
EXPOSURE_MS = 50.0
FRAMES = 40
# Frames dropped after a window move: one may have been exposed before it.
DROPPED = 4
MOVE_PX = 64
# Read noise that differs between the two pictures dilutes even the right
# shift's correlation, so it is judged against the others', a shift the window
# never made among them: that one's is what chance and fixed patterns give.
UNRELATED_PX = 2 * MOVE_PX
TIMES_THE_OTHERS = 10


def _detail(scope):
    """The mean of the next frames with everything smooth taken out: the hot pixels and fine detail."""
    frames = []
    full = threading.Event()

    def listen(frame):
        if len(frames) < DROPPED + FRAMES:
            frames.append(frame.image)
        else:
            full.set()

    scope.imaging.add_frame_listener(listen, name='camera_p36')
    try:
        if not full.wait(timeout=20):
            raise RuntimeError(f'only {len(frames)} frames arrived in 20 s')
    finally:
        scope.imaging.remove_frame_listener(listen)
    mean = np.mean([f.astype(np.float32) for f in frames[DROPPED:]], axis=0)
    return mean - cv2.GaussianBlur(mean, (0, 0), 3)


def _agreement(before, after, shift, axis):
    """How well ``after`` matches ``before`` moved by ``shift`` px along ``axis`` (1 is x)."""
    n = before.shape[axis] - abs(shift)
    a = np.take(before, range(max(0, -shift), max(0, -shift) + n), axis=axis)
    b = np.take(after, range(max(0, shift), max(0, shift) + n), axis=axis)
    return float(np.corrcoef(a.ravel(), b.ravel())[0, 1])


def _limits(driver, name):
    low, high = driver._bounds(name)
    return {
        'min': low,
        'max': high,
        'step': driver._node(name).GetInc(),
        'value': driver.read_node(name, 'device').value,
    }


def _move(driver, name, offset):
    """Write one offset with the grab stopped: a daA3840 refuses it while grabbing."""
    with driver.update_camera_config():
        driver.write_node(name, offset)


def _direction(scope, driver, binning):
    for name, axis in (('OffsetX', 1), ('OffsetY', 0)):
        what = f'{binning}x{binning}: {name}'
        limits = _limits(driver, name)
        center = int(limits['value'])
        if center + MOVE_PX > limits['max']:
            figure(f'{what} direction', f'no room for a {MOVE_PX} px move at this frame')
            continue
        before = _detail(scope)
        _move(driver, name, center + MOVE_PX)
        try:
            after = _detail(scope)
        finally:
            _move(driver, name, center)
        scores = {
            'towards 0 (counts along the picture)': _agreement(before, after, -MOVE_PX, axis),
            'away from 0 (counts along the sensor)': _agreement(before, after, MOVE_PX, axis),
            'not at all': _agreement(before, after, 0, axis),
            'a shift never made': _agreement(before, after, UNRELATED_PX, axis),
        }
        figure(f'{what} +{MOVE_PX} px, agreement', {k: round(v, 3) for k, v in scores.items()})
        best = max(scores, key=scores.get)
        others = max(abs(v) for k, v in scores.items() if k != best)
        clear = '0 (' in best and scores[best] >= TIMES_THE_OTHERS * others
        check(f'{what}: the direction is clear', clear, f'the picture moves {best}')


def _probe(session):
    scope = session.scope
    driver = scope._camera_driver
    scope.illumination.leds_off()
    figure(
        'the reverses',
        {name: driver.read_node(name, 'device').value for name in ('ReverseX', 'ReverseY')},
    )
    try:
        for binning in (1, 2):
            scope.camera.set_binning(binning)
            scope.camera.set_gain_db(GAIN_DB)
            scope.camera.set_exposure_ms(EXPOSURE_MS)
            for name in ('Width', 'Height', 'OffsetX', 'OffsetY'):
                figure(f'{binning}x{binning}: {name}', _limits(driver, name))
            figure(f'{binning}x{binning}: the largest frame', driver.get_max_frame_size())
            _direction(scope, driver, binning)
    finally:
        scope.camera.set_binning(1)


def main():
    if not HARDWARE:
        void(
            'which way the picture moves with the window',
            False,
            'the simulated camera has no window offset; a Basler body (--hardware) decides it',
        )
        return
    with hardware_session(needs=(Board.CAMERA,), home=False) as (session, _runner):
        _probe(session)


if __name__ == '__main__':
    try:
        main()
    except Exception:
        traceback.print_exc()
        check('probe completed without an unexpected raise', False)
    sys.exit(report())
