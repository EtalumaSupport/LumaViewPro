# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""A wire client previews a saved still by the name the live folder gives it.

``GET /api/v1/previews/<name>?max_width=`` answers the file downscaled, as a
JPEG for display: 8-bit grey, as the live view is, rendered from the file's
own depth and white, so a summed still is as bright as it is shown. The
route carries ``ScopeSession.live_folder_preview``, which reads a file a band
of rows at a time, so a stitched mosaic of any size previews without the
server holding the whole image, and a stack previews as its first plane.
"""

from __future__ import annotations

import os
import pathlib
import sys

import cv2
import numpy as np
import pytest
import tifffile as tf
from fastapi.testclient import TestClient

import _lumascope.modules.image_mode as image_mode
from _lumascope.modules import image_utils
from _lumascope.rest.app import build_app
from tests.peak_memory import measured_alone
from tests.test_manual_capture_member import _capture, _open_session, _settings, _show_summing
from tests.stock_channels import LED0


def _jpeg(answer) -> np.ndarray:
    assert answer.status_code == 200, answer.text
    assert answer.headers['content-type'] == 'image/jpeg'
    return cv2.imdecode(np.frombuffer(answer.content, np.uint8), cv2.IMREAD_UNCHANGED)


def _name(session, still) -> str:
    return still.file.relative_to(session.setting('live_folder')).as_posix()


@pytest.fixture
def summed(tmp_path):
    """A lit 12-bit frame summed three times, saved, with a client."""
    settings = _settings(tmp_path)
    settings['image_mode'] = image_mode.ImageMode.SCIENTIFIC
    with _open_session(settings) as session:
        _show_summing(session, 3)
        session.scope.motion.move_z(session.scope._camera_driver.get_nominal_focal_z())
        session.scope.illumination.led_on(LED0, 200.0)
        stills = _capture(session, bullseye=False, crosshairs=False)
        with TestClient(build_app(session)) as client:
            yield session, client, stills


@pytest.mark.slow
def test_a_summed_still_previews_as_bright_as_it_is_shown(summed):
    session, client, (still,) = summed
    pixels, bits, _ = image_utils.load_pixels(still.file)
    width = pixels.shape[1]

    shown = _jpeg(client.get(f'/api/v1/previews/{_name(session, still)}?max_width={width}'))

    as_shown = image_utils.convert_sum_to_8bit(
        pixels,
        still.record.frames_summed,
        still.record.frame_significant_bits,
        white_bits=still.record.frame_white_bits,
    )
    against_the_sums_depth = image_utils.convert_to_8bit(pixels, bits)
    assert shown.shape == as_shown.shape
    assert abs(float(shown.mean()) - float(as_shown.mean())) < 2.0
    assert float(as_shown.mean()) - float(against_the_sums_depth.mean()) > 5.0, (
        'the sum is no brighter shown than at its own depth, so this cannot tell them apart'
    )


@pytest.mark.slow
def test_the_preview_is_no_wider_than_asked_and_half_the_image_by_default(summed):
    session, client, (still,) = summed
    width = image_utils.load_pixels(still.file)[0].shape[1]
    name = _name(session, still)

    narrow = _jpeg(client.get(f'/api/v1/previews/{name}?max_width=100'))
    default = _jpeg(client.get(f'/api/v1/previews/{name}'))

    assert narrow.shape[1] == 100
    assert default.shape[1] == width // 2


def test_a_colour_file_previews_grey(tmp_path):
    # A JPG still bakes its channel's false colour into its pixels.
    with _open_session(_settings(tmp_path, live_format='JPG')) as session:
        session.show_channel(LED0)
        session.set_channel_settings(LED0, false_color=True)
        (still,) = _capture(session, bullseye=False, crosshairs=False)
        assert image_utils.load_pixels(still.file)[0].ndim == 3, 'the JPG is colour'
        with TestClient(build_app(session)) as client:
            shown = _jpeg(client.get(f'/api/v1/previews/{_name(session, still)}?max_width=200'))

    assert shown.ndim == 2


@pytest.mark.slow
def test_a_name_that_is_no_file_or_no_image_is_refused(summed):
    session, client, _ = summed
    (pathlib.Path(session.setting('live_folder')) / 'notes.txt').write_bytes(b'not an image')

    missing = client.get('/api/v1/previews/nothing_here.tiff')
    unreadable = client.get('/api/v1/previews/notes.txt')
    outside = client.get('/api/v1/previews/..%2Fescape.tiff')

    assert missing.json()['reason'] == 'path_not_found', missing.json()
    assert unreadable.json()['reason'] == 'image_unreadable', unreadable.json()
    assert outside.json()['reason'] == 'outside_live_folder', outside.json()


@pytest.mark.slow
def test_a_width_that_is_no_whole_number_of_pixels_is_refused_in_the_routes_words(summed):
    # A superscript two, U+00B2 (sent percent-encoded), is a digit to str.isdigit that int will not
    # read, and 5000 nines pass isdigit and are past int's digit cap: each
    # answered 500.
    session, client, (still,) = summed
    name = _name(session, still)

    answers = [client.get(f'/api/v1/previews/{name}?max_width={w}') for w in ('%C2%B2', '9' * 5000)]

    assert [a.status_code for a in answers] == [422, 422], [a.text for a in answers]
    assert all('max_width is a whole number of pixels above 0' in a.text for a in answers)


@pytest.mark.slow
def test_a_file_stating_a_depth_no_frame_has_is_refused_and_the_server_keeps_answering(summed):
    # Another program's file: a 16-bit container tagged 20 bits in LVP's private depth tag.
    session, client, (still,) = summed
    tf.imwrite(
        pathlib.Path(session.setting('live_folder')) / 'other.tif',
        np.zeros((8, 8), np.uint16),
        extratags=[(65123, 'H', 1, 20, True)],
    )

    refused = client.get('/api/v1/previews/other.tif')

    assert refused.status_code == 422, refused.text
    assert refused.json()['reason'] == 'image_unreadable', refused.json()
    _jpeg(client.get(f'/api/v1/previews/{_name(session, still)}?max_width=100'))


@pytest.mark.slow
@pytest.mark.skipif(
    sys.platform == 'win32' or os.geteuid() == 0,
    reason='a file mode binds neither on Windows nor for root',
)
def test_a_file_the_system_will_not_open_is_refused_as_unreadable_and_the_server_keeps_answering(
    summed,
):
    session, client, (still,) = summed
    locked = pathlib.Path(session.setting('live_folder')) / 'locked.tif'
    tf.imwrite(locked, np.zeros((8, 8), np.uint8))
    locked.chmod(0)
    try:
        refused = client.get('/api/v1/previews/locked.tif')
    finally:
        locked.chmod(0o600)

    assert refused.status_code == 422, refused.text
    assert refused.json()['reason'] == 'image_unreadable', refused.json()
    _jpeg(client.get(f'/api/v1/previews/{_name(session, still)}?max_width=100'))


# Prints the shape of a mosaic's preview over the wire, the peak of the request
# and the mosaic's size. A first request is answered before the measured one,
# so what the route loads once is not counted.
_MOSAIC_PREVIEW_PEAK = """
import json, pathlib, sys
import cv2
import numpy as np
import tifffile as tf
from fastapi.testclient import TestClient
from _lumascope.rest.app import build_app
from tests.peak_memory import peak_of
from tests.test_manual_capture_member import _open_session, _settings

# A 6000 x 6000 16-bit mosaic, 72 MB of pixels, stored in strips as LVP stores every TIFF.
rows = np.linspace(0, 4000, 6000, dtype=np.uint16)
mosaic = np.broadcast_to(rows[:, None], (6000, 6000))
with _open_session(_settings(pathlib.Path(sys.argv[1]))) as session:
    tf.imwrite(
        pathlib.Path(session.setting('live_folder')) / 'mosaic.tif',
        mosaic,
        compression='adobe_deflate',
    )
    with TestClient(build_app(session)) as client:
        answers = []
        ask = lambda: answers.append(client.get('/api/v1/previews/mosaic.tif?max_width=600'))
        ask()
        peak = peak_of(ask)
shown = cv2.imdecode(np.frombuffer(answers[-1].content, np.uint8), cv2.IMREAD_UNCHANGED)
print(json.dumps([list(shown.shape), peak, mosaic.nbytes]))
"""


@pytest.mark.slow
def test_a_mosaic_previews_without_the_server_holding_the_whole_image(tmp_path):
    shape, peak, image = measured_alone(tmp_path, _MOSAIC_PREVIEW_PEAK, str(tmp_path))

    assert shape == [600, 600]
    assert peak < image / 4, f'{peak / 2**20:.0f} MB held for a {image / 2**20:.0f} MB image'


def test_a_stack_previews_as_its_first_plane(tmp_path):
    # Five planes of 300 x 400: the first lit, the rest dark.
    stack = np.zeros((5, 300, 400), np.uint16)
    stack[0] = 60000
    with _open_session(_settings(tmp_path)) as session:
        tf.imwrite(pathlib.Path(session.setting('live_folder')) / 'stack.ome.tif', stack, ome=True)
        with TestClient(build_app(session)) as client:
            shown = _jpeg(client.get('/api/v1/previews/stack.ome.tif?max_width=200'))

    assert shown.shape == (150, 200)
    assert shown.min() > 200, 'the first plane, lit, is shown'
