# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""Hold a still at a stage of its life, so a test acts at exactly that moment."""

import concurrent.futures
import contextlib
import threading

from _lumascope.modules.sequential_io_executor import IOTask

STILL_WAIT_S = 30.0


@contextlib.contextmanager
def lane_held(lane):
    """``lane``'s worker held by a task of the test's own until the block ends."""
    running, release = threading.Event(), threading.Event()

    def hold():
        running.set()
        release.wait(STILL_WAIT_S)

    lane.put(IOTask(action=hold))
    assert running.wait(5.0), f'the hold never reached {lane.executor_name}'
    try:
        yield
    finally:
        release.set()


@contextlib.contextmanager
def a_still_being_taken(session):
    """A still asked for, the camera not finished with it, until the block ends; yields its operation."""
    with lane_held(session.camera_executor):
        still = session.manual_capture.start_save_still(bullseye=False, crosshairs=False)
        yield still
    still.result(timeout=STILL_WAIT_S)


@contextlib.contextmanager
def a_clients_still_being_taken(session, channel):
    """``session.capture_still(channel)`` on a thread of its own, held before its first frame until the block ends.

    Yields the call's future, which the test waits on for the still or the refusal.
    """
    imaging = session.scope.imaging
    take = imaging.capture_still
    begun, release = threading.Event(), threading.Event()

    def take_when_released(*args, **kwargs):
        begun.set()
        release.wait(STILL_WAIT_S)
        return take(*args, **kwargs)

    # The real capture, only later: the lanes stay free, so a change asked for
    # meanwhile is answered by its own refusal and never by a wait.
    imaging.capture_still = take_when_released
    try:
        with concurrent.futures.ThreadPoolExecutor(1) as client:
            still = client.submit(session.capture_still, channel)
            try:
                assert begun.wait(5.0), 'the still never reached the capture'
                yield still
            finally:
                release.set()
    finally:
        imaging.capture_still = take
