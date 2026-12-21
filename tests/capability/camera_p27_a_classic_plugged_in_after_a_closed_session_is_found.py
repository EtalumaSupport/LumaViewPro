"""Camera P27: a Classic plugged in after a session that found none is found by the next session, and freed by its close.

A Classic's connection belongs to the scope that made it: a scope's close
releases the USB device, and a later bring-up in the same process makes its
own attempt (`_FX2Connection.release`). Before that, the first outcome was
held for the process, so an SDK or REST process whose first `create()` found
no Classic was told absent until it restarted. The simulator builds its own
connection, so only a Classic shows this:

1. With the Classic unplugged, a session is brought up and closed: the
   camera is not connected.
2. The operator plugs the Classic in (`PLUG IN NOW`); a second session in
   the same process is brought up: the camera is connected and delivers
   frames.
3. That session closes, and a second process, started while this one is
   still alive, brings up its own session: the camera is connected there
   and delivers frames, so the close left nothing held.

    python tests/capability/camera_p27_a_classic_plugged_in_after_a_closed_session_is_found.py --hardware

Hardware only, with LumaViewPro closed and the Classic unplugged at the
start. Nothing moves beyond the bring-up home and nothing is lit.
"""

import subprocess
import sys
import threading
import time

from harness import HARDWARE, check, figure, hardware_session, report, void
from _lumascope.modules.scope_parts import Board

BESIDE = '--beside' in sys.argv
# The operator's time to plug the cable in once prompted; the Classic then
# re-enumerates through its firmware upload inside the next bring-up.
PLUG_WAIT_S = 120.0
FRAMES_WITHIN_S = 5.0


def _delivers_frames(scope):
    """Whether the camera delivers a frame within FRAMES_WITHIN_S of a stream start."""
    arrived = threading.Event()

    def listener(_frame):
        arrived.set()

    scope.imaging.add_frame_listener(listener, name='p27_frames')
    try:
        scope.imaging.enable_streaming()
        return arrived.wait(FRAMES_WITHIN_S)
    finally:
        scope.imaging.remove_frame_listener(listener)


def _connected_and_streaming(label):
    with hardware_session() as (session, _runner):
        scope = session.scope
        connected = Board.CAMERA not in scope.unconnected_parts
        check(f'{label}: the camera is connected', connected, scope.unconnected_parts)
        if connected:
            check(f'{label}: the camera delivers frames', _delivers_frames(scope))


def main():
    if not HARDWARE:
        void(
            'a Classic plugged in after a closed session is found by the next one',
            False,
            'the simulator builds its own connection; a Classic (--hardware) decides it',
        )
        sys.exit(report())
    if BESIDE:
        _connected_and_streaming('the process beside')
        sys.exit(report())

    with hardware_session() as (session, _runner):
        check(
            'unplugged: the camera is not connected',
            Board.CAMERA in session.scope.unconnected_parts,
            session.scope.unconnected_parts,
        )

    print(f'PLUG IN NOW: plug the Classic in within {PLUG_WAIT_S:.0f} s', flush=True)
    time.sleep(PLUG_WAIT_S)

    _connected_and_streaming('plugged in, the same process')

    beside = subprocess.run(
        [sys.executable, __file__, '--hardware', '--beside'],
        capture_output=True,
        text=True,
        check=False,
    )
    figure('the process beside: its report', beside.stdout.splitlines()[-6:])
    check(
        'the process beside brings the camera up and streams',
        beside.returncode == 0,
        beside.returncode,
    )
    sys.exit(report())


if __name__ == '__main__':
    main()
