# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""Camera P35: a Basler whose set-up failed in a bring-up opens in another program while LumaViewPro is up.

A camera that opened and failed its set-up is released when its connect
raises, and the bring-up goes on without it. The scope and its session then
live on, and nothing they keep of the failure may hold the camera. Camera P17
asks this of the driver alone, in one process; this probe asks it of a whole
bring-up, with a second process as the other program:

1. The control: the scope comes up with its camera streaming, and another
   program is refused. An open that succeeds here means this host cannot show
   a hold, and the probe stops.
2. The scope comes up again with the camera's configuration step made to fail
   after ``Open()``. The session stays up, and the other program tries every
   half second until it opens the camera.

    python tests/capability/camera_p35_a_failed_bring_up_leaves_the_camera_for_another_program.py --hardware

Hardware only, with LumaViewPro and pylon Viewer closed: no simulated camera
runs the Pylon SDK. Nothing is homed and nothing is lit. The step that fails
is the only change, made for one bring-up and put back.
"""

import subprocess
import sys
import time
import traceback

from harness import HARDWARE, check, figure, hardware_session, report, void

from _lumascope.modules.scope_parts import Board

FREE_WITHIN_S = 10.0
RATE_WAIT_S = 5.0

# The other program: one try to open the first Basler, by Basler's SDK alone.
_OTHER_PROGRAM = """
from pypylon import genicam, pylon
try:
    camera = pylon.InstantCamera(pylon.TlFactory.GetInstance().CreateFirstDevice())
    camera.Open()
except genicam.GenericException as ex:
    print('refused:', str(ex).splitlines()[0])
else:
    print('opened', camera.GetDeviceInfo().GetSerialNumber())
    camera.Close()
"""


def _another_program_opens():
    """(whether another process opened the camera, what it said)."""
    done = subprocess.run(
        [sys.executable, '-c', _OTHER_PROGRAM], capture_output=True, text=True, timeout=60
    )
    said = (done.stdout or done.stderr).strip()
    return said.startswith('opened'), said


def _probe():
    from _lumascope.drivers.pyloncamera import PylonCamera, genicam

    with hardware_session(home=False) as (session, _runner):
        scope = session.scope
        check('the control: the camera came up', scope.camera_connected)
        rate = scope.imaging.wait_for_delivered_rate(RATE_WAIT_S)
        figure('the control: the delivered rate', str(rate))
        check('the control: the camera delivers frames', rate.frame_rate_fps > 0)
        opened, said = _another_program_opens()
        figure('the control: another program while the scope holds the camera', said)
        if not check('the control: another program is refused', not opened, said):
            return

    # A stand-in by design: a configuration step that fails after Open() is a
    # fault no simulated camera produces, since none runs the Pylon SDK.
    def fail_after_the_open(self):
        raise genicam.RuntimeException('camera_p35: the configuration step fails on purpose')

    real_step = PylonCamera.init_camera_config
    PylonCamera.init_camera_config = fail_after_the_open
    try:
        failed_bring_up = hardware_session(home=False)
        session, _runner = failed_bring_up.__enter__()
    finally:
        PylonCamera.init_camera_config = real_step
    try:
        t0 = time.monotonic()
        (camera,) = [p for p in session.bring_up_record.parts if p.board is Board.CAMERA]
        figure('the camera part of the failed bring-up', str(camera))
        check(
            'the bring-up failed at the camera set-up',
            camera.reason == 'camera_setup_failed' and 'camera_p35' in str(camera.detail),
            str(camera.reason),
        )
        opened, said = _another_program_opens()
        while not opened and time.monotonic() - t0 < FREE_WITHIN_S:
            time.sleep(0.5)
            opened, said = _another_program_opens()
        figure('another program after the failed bring-up', said)
        figure('seconds from the failed bring-up to its open', round(time.monotonic() - t0, 2))
        check('another program opens the camera with the session still up', opened, said)
    finally:
        failed_bring_up.__exit__(None, None, None)


def main():
    if not HARDWARE:
        void(
            'a failed bring-up leaves the camera free for another program',
            False,
            'no simulated camera runs the Pylon SDK; a Basler body (--hardware) decides it',
        )
        return
    _probe()


if __name__ == '__main__':
    try:
        main()
    except Exception:
        traceback.print_exc()
        check('probe completed without an unexpected raise', False)
    sys.exit(report())
