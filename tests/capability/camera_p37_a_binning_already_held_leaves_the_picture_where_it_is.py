# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""Camera P37: setting the binning the camera already has does not move the picture on the sensor.

An IDS binning write zeroes the window's offsets. A write of the factor
already held changes no frame size, so nothing would center the window again,
and every picture after it would be off the optical center. A script that
starts with ``set_binning(1)`` is the caller that meets it.

The window's offsets are read from the camera before and after, at 1x1 and
2x2. A real change of binning is read beside them, 1x1 to 2x2 and back: it
moves the offsets and has to bring them back to where they were.

    python tests/capability/camera_p37_a_binning_already_held_leaves_the_picture_where_it_is.py --hardware

Hardware only, with LumaViewPro closed. Nothing is homed, lit or saved. The
binning is put back at the end.
"""

import sys
import traceback

from harness import HARDWARE, check, figure, hardware_session, report, void

from _lumascope.modules.scope_parts import Board

WINDOW = ('OffsetX', 'OffsetY', 'Width', 'Height')


def _window(scope, when):
    placed = {}
    for name in WINDOW:
        got = scope.diagnostics.read_camera_node(name)
        placed[name] = None if got is None else got.value
    figure(when, placed)
    return placed


def _probe(session):
    scope = session.scope
    came_up_at = scope.camera.binning
    try:
        centered = {}
        for factor in (1, 2):
            scope.camera.set_binning(factor)
            before = _window(scope, f'{factor}x{factor}')
            check(
                f'{factor}x{factor}: the window sits off the corner, so a zeroed offset would show',
                bool(before['OffsetX']) and bool(before['OffsetY']),
                str(before),
            )
            scope.camera.set_binning(factor)
            after = _window(scope, f'{factor}x{factor}, after {factor}x{factor} was set again')
            check(f'{factor}x{factor} set again leaves the window in place', after == before)
            centered[factor] = before
        scope.camera.set_binning(1)
        back = _window(scope, '1x1, after 2x2')
        check('1x1 after 2x2 is where 1x1 was', back == centered[1])
    finally:
        scope.camera.set_binning(came_up_at)


def main():
    if not HARDWARE:
        void(
            'a binning already held leaves the picture where it is',
            False,
            'the simulated camera has no window offset; a camera body (--hardware) decides it',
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
