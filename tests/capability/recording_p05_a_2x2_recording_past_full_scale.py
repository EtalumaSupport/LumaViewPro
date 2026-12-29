# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""Recording P05: a 12-bit 2x2 recording of a field past the camera's full scale is saved whole.

A 12-bit 2x2 frame of an averaging camera is the sum of four pixels, up to
14 bits deep and white at 12, so a field past a quarter of full scale at 1x1
passes 4095 at 2x2. Recorded as MP4 that is white; recorded as frames each
file keeps the count and states the depth and the white level. An encoder
that took the frame's depth for 12 bits would end the recording as a fault
on its first pixel past 4095.

The light is found at 1x1 (signal between 0.35 and 0.75 of full scale), the
camera binned by two, brightfield held on, and DURATION_S recorded in each
format. Read back: the centre patch of the last frame, how the recording
ended, and its manifest.

    python tests/capability/recording_p05_a_2x2_recording_past_full_scale.py
    python tests/capability/recording_p05_a_2x2_recording_past_full_scale.py --hardware

The simulated camera is told to average, as an IDS U3-34L does. The settings
are written on the session in memory, never saved; the recordings are left
in the live folder.
"""

import json
import sys
import traceback

import cv2
import numpy as np
from binning_light import CROP, LAYER, centre, light_between
from harness import HARDWARE, check, figure, hardware_session, make_session, report
from _lumascope.modules import image_utils
from _lumascope.modules.image_mode import ImageMode
from _lumascope.modules.scope_parts import Board

DURATION_S = 5 if HARDWARE else 2
FULL_SCALE = 4095


def _last_mp4_frame(path):
    video = cv2.VideoCapture(str(path))
    last = None
    try:
        while True:
            ok, image = video.read()
            if not ok:
                return last
            last = image
    finally:
        video.release()


def _record(session, recording_format):
    session.set_setting('video_recording_format', recording_format)
    finished = session.manual_recording.start().result(timeout=DURATION_S * 24)
    figure(f'{recording_format}: end_reason', str(finished.end_reason))
    check(
        f'{recording_format}: the recording ran its length',
        finished.end_reason == 'duration_elapsed',
        str(finished.end_reason),
    )
    manifests = [p for p in finished.files if p.suffix == '.json']
    if check(f'{recording_format}: one manifest', len(manifests) == 1, str(manifests)):
        manifest = json.loads(manifests[0].read_text('utf-8'))
        for key in (
            'frames_selected',
            'frames_written',
            'write_failures',
            'frames_lost_at_camera',
            'measured_fps',
        ):
            figure(f'{recording_format}: {key}', manifest.get(key))
        check(
            f'{recording_format}: every selected frame was written',
            0 < manifest['frames_selected'] == manifest['frames_written'],
        )
    return finished.files


def _measure(session):
    scope = session.scope
    camera = scope.camera
    session.show_channel(LAYER)
    camera.set_image_mode(ImageMode.SCIENTIFIC)
    camera.set_binning(1)
    illumination_ma, one = light_between(session, 0.35, 0.75)
    figure('1x1', one)
    figure('light: mA, exposure ms', (illumination_ma, camera.read_exposure_ms()))
    if not check(
        'the 1x1 signal is between 0.35 and 0.75 of full scale',
        0.35 <= one['signal'] / one['full_scale'] <= 0.75,
        str(one),
    ):
        return
    camera.set_binning(2)
    if not scope.imaging.read_streaming():
        scope.imaging.enable_streaming()
    session.set_setting('video.max_fps', 0.0)
    session.set_setting('video.max_duration_s', float(DURATION_S))
    side = CROP // 2
    try:
        scope.illumination.led_on(LAYER, illumination_ma)
        mp4 = [p for p in _record(session, 'mp4') if p.suffix == '.mp4']
        frames = [p for p in _record(session, 'frames') if image_utils.is_tiff(p)]
    finally:
        scope.illumination.leds_off()

    shown = _last_mp4_frame(mp4[0]) if mp4 else None
    if check('mp4: it opens', shown is not None, str(mp4)):
        level = float(np.median(centre(shown, side)))
        figure('mp4: centre median, of 255', level)
        check('mp4: the field past full scale is white', level >= 250, str(level))

    if check('frames: files were written', bool(frames)):
        image, significant_bits, white_bits = image_utils.load_pixels(frames[-1])
        level = float(np.median(centre(image, side)))
        figure('frames: centre median', level)
        figure('frames: highest pixel', int(image.max()))
        figure('frames: over the 1x1 signal', round(level / one['signal'], 3))
        check('frames: the count past 4095 is kept', level > FULL_SCALE, str(level))
        check(
            'frames: the file states 14 bits, white at 12',
            (significant_bits, white_bits) == (14, 12),
            str((significant_bits, white_bits)),
        )


def main():
    if HARDWARE:
        with hardware_session(needs=(Board.CAMERA, Board.LED)) as (session, _runner):
            _measure(session)
        return
    session, _live = make_session('recording_p05', home=True)
    try:
        session.scope._camera_driver.profile.binning_modes = ['Average']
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
