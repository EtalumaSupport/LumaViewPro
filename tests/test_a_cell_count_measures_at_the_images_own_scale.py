# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""A cell count measures each image at its own scale, or in pixels, and says which.

The method carried a fixed 1.0 pixels per micron that described no image, so
every count on the default reported pixels as microns. Unknown stays unknown
(Eric, 2026-10-03): a count reads the scale the image states, a person may
override it, and an image with none is counted in pixels with its results
labelled so. Area and perimeter bounds are in microns, so they are refused for
an image with no scale rather than applied as if a pixel were a micron.
"""

from __future__ import annotations

import datetime
import csv
import json

import numpy as np
import pytest
from PIL import Image

from _lumascope.modules import image_utils, post_processing
from _lumascope.modules.exceptions import PostProcessingFailedError, PostProcessingRefusedError
from _lumascope.modules.cell_count_method import (
    CellCountFilters,
    CellCountMethod,
    FilterBounds,
    saved_form,
)
from _lumascope.modules.post_processing import (
    CellCountImage,
    PostProcessing,
    load_cell_count_method,
)
from _lumascope.modules.channel_record import release_color, release_colors
from tests.stock_channels import LED1
from tests.installation_fixtures import shipped_grids

_BLOB = np.zeros((64, 64), dtype=np.uint8)
_BLOB[20:40, 20:40] = 255  # one bright square, 20 x 20 pixels


def _capture(path, pixel_size_um):
    image_utils.write_tiff(
        data=_BLOB,
        file_loc=path,
        metadata={
            'objective': {},
            'pixel_size_um': pixel_size_um,
            'channel': LED1,
            'significant_bits': 8,
            'datetime': datetime.datetime(2026, 10, 4, 0, 0, 0),
        },
        ome=False,
        color=release_color(LED1),
        significant_bits=8,
        save_encoding='right_aligned',
        white_bits=None,
    )
    return path


def _png(path):
    Image.fromarray(_BLOB).save(path)
    return path


def _results(folder):
    with open(folder / 'results.csv', encoding='utf-8', newline='') as f:
        return {row['file']: row for row in csv.DictReader(f)}


def test_the_default_method_states_no_scale_and_filters_no_size():
    method = CellCountMethod()

    assert method.pixels_per_um is None
    assert method.filters.area_um2 == FilterBounds(None, None)
    assert method.filters.perimeter_um == FilterBounds(None, None)


@pytest.mark.parametrize(
    'override, image_pixel_size_um, expected',
    [
        (None, 0.5, 2.0),  # the image's own: 0.5 um per pixel is 2 pixels per um
        (None, None, None),  # no scale anywhere: pixels
        (4.0, 0.5, 4.0),  # a person's override wins
        (4.0, None, 4.0),
    ],
)
def test_the_count_scale_is_the_override_else_the_images_own(
    override, image_pixel_size_um, expected
):
    from _lumascope.modules.post_processing import cell_count_scale

    method = CellCountMethod(pixels_per_um=override)

    assert cell_count_scale(method, image_pixel_size_um) == expected


def test_a_folder_count_counts_an_image_whose_suffix_is_upper_case(tmp_path):
    """The folder filter compared suffixes as written, so IMG.TIF was skipped
    and results.csv read as if the folder held one image."""
    _png(tmp_path / 'lower.png')
    _png(tmp_path / 'UPPER.PNG')

    PostProcessing().apply_cell_count_to_folder(
        tmp_path, CellCountMethod(), tiling_grids=shipped_grids()
    )

    assert set(_results(tmp_path)) == {'lower.png', 'UPPER.PNG'}


def test_a_folder_count_measures_each_image_at_its_own_scale(tmp_path):
    _capture(tmp_path / 'scaled.tiff', pixel_size_um=0.5)
    _png(tmp_path / 'unscaled.png')

    PostProcessing().apply_cell_count_to_folder(
        tmp_path, CellCountMethod(), tiling_grids=shipped_grids()
    )

    rows = _results(tmp_path)
    scaled, unscaled = rows['scaled.tiff'], rows['unscaled.png']
    assert unscaled['total_object_area_um2'] == ''
    # Same pixels: the same pixel area and intensity, and the micron area is
    # the pixel area at 0.5 um per pixel.
    assert float(scaled['total_object_area_px2']) == float(unscaled['total_object_area_px2']) > 0
    assert float(scaled['total_object_area_um2']) == pytest.approx(
        float(scaled['total_object_area_px2']) * 0.25, abs=0.01
    )
    assert scaled['total_object_intensity'] == unscaled['total_object_intensity']


def test_an_override_scale_applies_to_every_image(tmp_path):
    _png(tmp_path / 'unscaled.png')
    method = CellCountMethod(pixels_per_um=2.0)

    PostProcessing().apply_cell_count_to_folder(tmp_path, method, tiling_grids=shipped_grids())

    row = _results(tmp_path)['unscaled.png']
    assert float(row['total_object_area_um2']) == pytest.approx(
        float(row['total_object_area_px2']) / 4, abs=0.01
    )


def test_a_size_filter_is_refused_for_an_image_with_no_scale(tmp_path):
    _capture(tmp_path / 'scaled.tiff', pixel_size_um=0.5)
    _png(tmp_path / 'unscaled.png')
    method = CellCountMethod(filters=CellCountFilters(area_um2=FilterBounds(10, None)))

    with pytest.raises(PostProcessingFailedError) as failed:
        PostProcessing().apply_cell_count_to_folder(tmp_path, method, tiling_grids=shipped_grids())

    assert any('unscaled.png' in error for error in failed.value.errors)
    rows = _results(tmp_path)
    assert list(rows) == ['scaled.tiff'], 'the scaled image is still counted'


def test_a_preview_of_an_image_with_no_scale_refuses_a_size_filter():
    method = CellCountMethod(filters=CellCountFilters(perimeter_um=FilterBounds(None, 50)))

    with pytest.raises(PostProcessingRefusedError) as refused:
        PostProcessing().preview_cell_count(
            image=CellCountImage(_BLOB, 8, None, None),
            method=method,
            pixels_per_um=None,
            channel_colors=release_colors(),
        )

    assert refused.value.reason == 'no_scale'


def test_a_preview_without_a_scale_measures_in_pixels():
    _, stats = PostProcessing().preview_cell_count(
        image=CellCountImage(_BLOB, 8, None, None),
        method=CellCountMethod(),
        pixels_per_um=None,
        channel_colors=release_colors(),
    )

    (region,) = stats['regions'].values()
    assert region['area']['units'] == 'px^2'
    assert region['perimeter']['units'] == 'px'
    assert stats['summary']['total_object_area_um2'] is None


def test_a_version_one_method_files_old_default_scale_is_dropped_and_said(tmp_path, monkeypatch):
    saved = saved_form(CellCountMethod(pixels_per_um=1.0))
    path = tmp_path / 'old.json'
    path.write_text(
        json.dumps({**saved, 'metadata': {'type': 'cell_count_method', 'version': '1'}})
    )
    shown = []
    monkeypatch.setattr(
        post_processing.notifications,
        'report_outcome',
        lambda outcome, **kw: shown.append((outcome, kw['category'])),
    )

    loaded = load_cell_count_method(path)

    assert loaded.pixels_per_um is None
    ((notice, category),) = shown
    assert notice.reason == 'cell_count_scale_dropped'
    # Told under the count's name as a person reads it, not its code.
    assert category == 'Cell Count'


def test_a_saved_methods_scale_is_honoured(tmp_path):
    path = tmp_path / 'new.json'
    post_processing.save_cell_count_method(CellCountMethod(pixels_per_um=1.0), path)

    assert load_cell_count_method(path).pixels_per_um == 1.0
