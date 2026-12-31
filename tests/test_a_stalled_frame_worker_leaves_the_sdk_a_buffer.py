# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The Basler frame handoff never holds the whole buffer pool.

Each frame waiting for the driver's worker keeps one of the SDK's buffers.
With all of them held the camera stops delivering, so the handoff's depth
follows the pool the camera reports, whatever that pool is.
"""

import json
import os
import pathlib
import subprocess
import sys

import pytest

# The production driver on Basler's emulator, its worker held on one frame.
# Stage A is asked how many frames it still takes: far more than any pool,
# or it stops once the pool is held.
_STALL = """
import json, sys, threading
sys.path.insert(0, 'src')
try:
    import pypylon  # noqa: F401
except ImportError:
    print(json.dumps({'sdk': False})); sys.exit(0)
from _lumascope.drivers import pyloncamera
pyloncamera._DEFAULT_MAX_NUM_BUFFER = int(sys.argv[1])
cam = pyloncamera.PylonCamera()  # the constructor connects
if not cam.active:
    print(json.dumps({'sdk': True, 'connected': False})); sys.exit(0)
WANTED = 30
worker = cam.cam_image_handler._worker
held, release, enough = threading.Event(), threading.Event(), threading.Event()
taken = []
process, enqueue = worker._process_frame, worker.enqueue
def hold(*args):
    held.set()
    release.wait(60)
    return process(*args)
def count(kind, *args, **kwargs):
    if held.is_set() and kind == 'frame':
        taken.append(kind)
        if len(taken) >= WANTED:
            enough.set()
    return enqueue(kind, *args, **kwargs)
worker._process_frame, worker.enqueue = hold, count
try:
    cam.start_grabbing()
    stalled = held.wait(20)
    streamed = enough.wait(15)
finally:
    release.set()
    cam.disconnect()
print(json.dumps({'sdk': True, 'connected': True, 'stalled': stalled,
                  'streamed': streamed, 'taken': len(taken)}))
"""


# parametrize-justified: each pool is its own process and its own camera
@pytest.mark.slow
@pytest.mark.parametrize('pool', [4, 10])
def test_the_camera_still_delivers_while_the_frame_worker_is_stalled(pool):
    done = subprocess.run(
        [sys.executable, '-I', '-c', _STALL, str(pool)],
        cwd=str(pathlib.Path(__file__).resolve().parents[1]),
        env={**os.environ, 'PYLON_CAMEMU': '1'},
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert done.returncode == 0, done.stderr[-3000:]
    answer = json.loads(done.stdout.strip().splitlines()[-1])
    if not answer['sdk']:
        pytest.skip('pypylon is not installed on this host')
    if not answer['connected']:
        pytest.skip("pypylon's camera emulator did not open on this host")

    assert answer['stalled'], 'no frame reached the worker'
    assert answer['streamed'], f'the camera stopped after {answer["taken"]} frames'
