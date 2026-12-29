# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""Camera P34: how far the exposure and gain a write answers are from what the camera took.

A camera sets its exposure and gain on steps of its own. The value a write
answers is the one the API holds and a saved file records, so a write that
answers the request states a value the camera never had. Each value here is
off a round number, written through the API, then read back from the camera.

Each write is then timed, 100 of each, alternating two values so every one
reaches the camera: what a protocol step pays for it.

The differences and the times are figures for a person to judge. The checks are that every
write was taken and every read answered.

    python tests/capability/camera_p34_the_exposure_and_gain_the_camera_took.py             # simulator
    python tests/capability/camera_p34_the_exposure_and_gain_the_camera_took.py --hardware  # the connected scope

Nothing is lit or saved, and the stage does not move beyond the bring-up home.
"""

import statistics
import sys
import time
import traceback

from harness import HARDWARE, check, figure, hardware_session, make_session, report
from _lumascope.modules.scope_parts import Board

EXPOSURES_MS = (0.1003, 0.2507, 1.2345, 10.0037, 33.3333, 100.0123)
GAINS_DB = (0.013, 1.237, 5.555, 12.345)
TIMED_WRITES = 100


def _row(name, asked, write, held, read):
    answered = write(asked)
    row = {'asked': asked, 'write_answered': answered, 'api_holds': held(), 'camera_has': read()}
    known = row['camera_has'] is not None and row['api_holds'] is not None
    row['held_minus_camera'] = row['api_holds'] - row['camera_has'] if known else None
    figure(f'{name} {asked}', row)
    check(f'{name} {asked} was written and read back', known, str(row))


def _time_writes(name, write, values):
    took_ms = []
    for i in range(TIMED_WRITES):
        value = values[i % len(values)]
        start = time.perf_counter()
        write(value)
        took_ms.append((time.perf_counter() - start) * 1000)
    took_ms.sort()
    figure(
        f'{name}: ms a write takes',
        {
            'median': round(statistics.median(took_ms), 2),
            'p90': round(took_ms[int(0.9 * TIMED_WRITES)], 2),
            'max': round(took_ms[-1], 2),
            'writes': TIMED_WRITES,
        },
    )


def _measure(session):
    scope = session.scope
    cam = scope.camera
    figure('camera_model', scope.capabilities.camera_model)
    for asked in EXPOSURES_MS:
        _row(
            'exposure_ms',
            asked,
            cam.set_exposure_ms,
            lambda: cam.exposure_ms,
            cam.read_exposure_ms,
        )
    for asked in GAINS_DB:
        _row('gain_db', asked, cam.set_gain_db, lambda: cam.gain_db, cam.read_gain_db)
    _time_writes('set_exposure_ms', cam.set_exposure_ms, EXPOSURES_MS[2:4])
    _time_writes('set_gain_db', cam.set_gain_db, GAINS_DB[1:3])


def main():
    if HARDWARE:
        with hardware_session(needs=(Board.CAMERA,)) as (session, _runner):
            _measure(session)
        return
    session, _live = make_session('probe_what_the_camera_took')
    try:
        _measure(session)
    finally:
        session.shutdown()


if __name__ == '__main__':
    try:
        main()
    except Exception:
        traceback.print_exc()
        check('probe completed without an unexpected raise', False)
    sys.exit(report())
