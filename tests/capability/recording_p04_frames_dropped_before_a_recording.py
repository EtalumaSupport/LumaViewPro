"""Recording P04: whether a recording at the camera's full rate loses frames before the recorder.

An IDS camera's driver hands each finished buffer to a one-frame slot; an
unpack worker takes the newest and a buffer it did not reach in time is
replaced. The frame is numbered at that hand-over (``Frame.seq``), so a
replaced one is a gap in the numbers of the frames that arrive. This probe
counts those gaps, to set beside the recording's own ``frames_lost_at_camera``,
which counts the gaps in the camera's ``FrameID``: a frame lost on the link or
delivered incomplete is in that count and not in this one, and the listener
here runs a little longer than the recording.

One manual recording with no rate limit (``video.max_fps`` 0, every frame),
as long as DURATION_S, at a 1900 x 1900 8-bit frame and a 5 ms exposure, so
the exposure never bounds the rate; `--2x2` bins the same region by two,
950 x 950, and `--12bit` records at full depth. A frame listener notes every frame's
number while it runs. Beside the count: the camera's own rate over a window
just before (the stream's delivered counter), and the recording's manifest.
No frame missing: every number from the first to the last arrived, and the
recording selected and wrote what arrived. The recording needs no light, and
its files are left in the live folder. On the simulator a short recording
shows only that the probe runs: a replaced frame there is the test machine's
load, so it is stated and not checked.

    python tests/capability/recording_p04_frames_dropped_before_a_recording.py
    python tests/capability/recording_p04_frames_dropped_before_a_recording.py --hardware
    python tests/capability/recording_p04_frames_dropped_before_a_recording.py --hardware --2x2 --12bit

The settings are written on the session in memory, never saved.
"""

import itertools
import json
import pathlib
import sys
import time
import traceback

from harness import HARDWARE, check, figure, hardware_session, make_session, report
from _lumascope.modules.scope_parts import Board

LAYER = 'BF'
DURATION_S = 45 if HARDWARE else 3
CAMERA_WINDOW_S = 5 if HARDWARE else 0
EXPOSURE_MS = 5
BINNING = 2 if '--2x2' in sys.argv[1:] else 1
IMAGE_MODE = '12bit_scientific' if '--12bit' in sys.argv[1:] else '8bit'


def _manifests(folder):
    return {
        path
        for pattern in ('*_manifest.json', 'recording_manifest.json')
        for path in folder.rglob(pattern)
    }


def _measure(session):
    scope = session.scope
    live = pathlib.Path(session.settings_snapshot['live_folder'])
    session.show_channel(LAYER)
    scope.camera.set_image_mode(IMAGE_MODE)
    scope.camera.set_binning(BINNING)
    scope.camera.set_frame_size(1900 // BINNING, 1900 // BINNING)
    figure('image_mode', IMAGE_MODE)
    figure('binning', scope.camera.read_binning())
    figure('frame', scope.camera.read_frame_size().to_dict())
    figure('exposure_ms', scope.camera.set_exposure_ms(EXPOSURE_MS))
    if not scope.imaging.read_streaming():
        scope.imaging.enable_streaming()
    session.set_setting('video.max_fps', 0.0)
    session.set_setting('video.max_duration_s', float(DURATION_S))
    figure('video_recording_format', session.setting('video_recording_format'))

    probe = scope.diagnostics.run_pylon_diagnostic_probe(CAMERA_WINDOW_S)
    figure('camera_fps_before', probe.get('derived', {}).get('observed_fps'))

    seen = []

    def listener(frame):
        seen.append((frame.seq, frame.arrived_ns))

    before = _manifests(live)
    scope.imaging.add_frame_listener(listener, name='recording_p04')
    try:
        started = time.monotonic()
        result = session.manual_recording.start().result(timeout=DURATION_S * 6)
        figure('waited_s', round(time.monotonic() - started, 1))
    finally:
        scope.imaging.remove_frame_listener(listener)
    figure('result', str(result))

    handed = seen[-1][0] - seen[0][0] + 1
    gaps = [b[0] - a[0] - 1 for a, b in itertools.pairwise(seen) if b[0] - a[0] > 1]
    span_s = (seen[-1][1] - seen[0][1]) / 1e9
    figure('frames_handed_over', handed)
    figure('frames_stored', len(seen))
    figure('frames_replaced_before_the_store', sum(gaps))
    figure('largest_gap', max(gaps, default=0))
    figure('handed_over_fps', round((handed - 1) / span_s, 2))
    figure('stored_fps', round((len(seen) - 1) / span_s, 2))

    new = _manifests(live) - before
    if check('one manifest was written', len(new) == 1, str(new)):
        manifest = json.loads(new.pop().read_text())
        for key in (
            'frames_selected',
            'frames_written',
            'write_failures',
            'frames_unstamped',
            'frames_skipped',
            'frames_lost_at_camera',
            'measured_fps',
            'measured_duration_s',
            'end_reason',
            'timestamp_source',
        ):
            figure(f'manifest.{key}', manifest.get(key))
        check(
            'the recording knows how many frames it lost',
            manifest['frames_lost_at_camera'] is not None,
        )
        check(
            'every selected frame was written',
            manifest['frames_selected'] == manifest['frames_written'],
        )
    if HARDWARE:
        check('no frame was replaced before the store', not gaps, f'{sum(gaps)} of {handed}')


def main():
    if HARDWARE:
        with hardware_session(needs=(Board.CAMERA,)) as (session, _runner):
            _measure(session)
        return
    session, _live = make_session('recording_p04', home=True)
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
