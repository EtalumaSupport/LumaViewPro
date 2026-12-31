# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""A trendline the data cannot take is refused in words, once per pick.

The graph fitted its trendlines inline, each in a try that logged the
exception and set the spinner back to None. The person saw the spinner reset
with no reason given. An exponential or power fit over a zero, or a NaN in
either column, gave a curve of NaN or an arbitrary one. A pick with the
trendline already on fitted twice, because the axis handlers called the fit
again. The fit now lives in ``src/_lumascope/modules/graph_analysis.py``. It refuses, naming
the values and how many, and the widget asks the session to draw once per
gesture and shows the figure it was given.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from _lumascope.modules.exceptions import (
    ArgumentRefusedError,
    PostProcessingOperation,
    PostProcessingRefusedError,
)
from _lumascope.modules.graph_analysis import fit_trendline, trendline_kinds
from _lumascope.modules.scope_session import ScopeSession
from tests.settings_fixtures import complete_settings


def _series(name, values):
    return pd.Series(values, name=name, dtype=float)


X = _series('num_cells', [1, 2, 3, 4])
Y = _series('area', [2, 4, 6, 8])


@pytest.mark.parametrize(
    ('kind', 'x', 'y', 'words'),
    [
        ('exponential', X, _series('area', [0, 4, 6, 8]), '1 of the 4 area values is 0 or below'),
        ('power', X, _series('area', [0, 4, 6, 8]), '1 of the 4 area values is 0 or below'),
        (
            'power',
            _series('num_cells', [0, 2, 3, 4]),
            Y,
            '1 of the 4 num_cells values is 0 or below',
        ),
        (
            'logarithmic',
            _series('num_cells', [0, 2, 3, 4]),
            Y,
            '1 of the 4 num_cells values is 0 or below',
        ),
        ('quadratic', _series('num_cells', [1, 1, 2, 2]), Y, 'num_cells has 2 distinct value(s)'),
        ('linear', _series('num_cells', [3, 3, 3, 3]), Y, 'num_cells has 1 distinct value(s)'),
    ],
)
def test_values_the_curve_cannot_take_are_refused_naming_them(kind, x, y, words):
    with pytest.raises(PostProcessingRefusedError) as raised:
        fit_trendline(kind, x, y)
    assert raised.value.operation == PostProcessingOperation.TRENDLINE
    assert raised.value.reason == 'fit_impossible'
    assert words in str(raised.value)


@pytest.mark.parametrize('kind', ['linear', 'quadratic', 'exponential', 'power', 'logarithmic'])
def test_a_missing_value_is_refused_for_every_kind(kind):
    with pytest.raises(PostProcessingRefusedError, match='1 of the 4 area values is missing'):
        fit_trendline(kind, X, _series('area', [2, np.nan, 6, 8]))
    with pytest.raises(PostProcessingRefusedError, match='1 of the 4 num_cells values is missing'):
        fit_trendline(kind, _series('num_cells', [1, 2, np.nan, 4]), Y)


def test_a_time_x_takes_only_the_kinds_that_use_x_as_it_is():
    times = pd.Series(
        pd.to_datetime(['2026-10-02 10:00', '2026-10-02 10:01', '2026-10-02 10:02']), name='time'
    )
    y = _series('area', [1, 2, 3])
    assert trendline_kinds(times, y) == ('linear', 'quadratic', 'exponential')
    assert trendline_kinds(X, Y) == ('linear', 'quadratic', 'exponential', 'power', 'logarithmic')
    with pytest.raises(ArgumentRefusedError) as refused:
        fit_trendline('power', times, y)
    assert (refused.value.reason, refused.value.argument, refused.value.offered) == (
        'not_offered',
        'trendline',
        ('linear', 'quadratic', 'exponential'),
    )


def test_a_time_x_is_fitted_in_seconds_from_its_first_value_and_drawn_as_times():
    times = pd.Series(
        pd.to_datetime(['2026-10-02 10:02', '2026-10-02 10:00', '2026-10-02 10:01']), name='time'
    )
    curve = fit_trendline('linear', times, _series('area', [120, 0, 60]))
    assert curve.x.tolist() == sorted(times.tolist())
    np.testing.assert_allclose(curve.y, [0, 60, 120], atol=1e-6)


@pytest.mark.parametrize(
    ('kind', 'y'),
    [
        ('linear', [2, 4, 6, 8]),
        ('quadratic', [1, 4, 9, 16]),
        ('exponential', [np.e, np.e**2, np.e**3, np.e**4]),
        ('power', [1, 8, 27, 64]),
        ('logarithmic', list(np.log([1, 2, 3, 4]))),
    ],
)
def test_each_kind_draws_its_curve_through_data_of_its_shape(kind, y):
    curve = fit_trendline(kind, X, _series('area', y))
    assert curve.kind == kind
    np.testing.assert_allclose(curve.y, y, rtol=1e-6, atol=1e-9)


@pytest.fixture
def session(monkeypatch, tmp_path):
    """A simulated session the panel asks, as the app's context holds it."""
    import ui.post_processing as panel_module

    s = ScopeSession.create(complete_settings(live_folder=str(tmp_path)), simulate=True)
    monkeypatch.setattr(panel_module._app_ctx, 'ctx', SimpleNamespace(session=s))
    yield s
    s.shutdown()
