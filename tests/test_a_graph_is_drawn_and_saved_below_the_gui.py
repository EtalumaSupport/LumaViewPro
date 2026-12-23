# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""A graph of cell-count results is drawn and saved by the API, for every caller.

The Object Plotting popup once drew its graph with pyplot and saved it with
``plt.savefig``, so only the popup could make one and a name such as
``g.v2`` reached matplotlib, which raised with nothing to report it.
``graph_analysis.draw_graph`` now draws the figure, and
``session.post_processing`` answers the form's questions (``graph_options``),
draws it for an in-process GUI (``draw_graph``) and saves it (``graph``).
Each member's valid and bad calls, in Python and over REST, are walked in
``tests/test_every_enrolled_member_answers_as_its_contract_says.py``, and the
writer's name and folder rules in
``tests/test_a_path_that_cannot_be_used_is_refused_as_a_request.py``; this
file holds what the drawing shows and the words of an incomplete save.
"""

from __future__ import annotations

import datetime
import errno
import os

import matplotlib.pyplot as plt
import pandas as pd
import pytest
from matplotlib.dates import ConciseDateFormatter
from matplotlib.figure import Figure

from _lumascope.modules import graph_analysis
from _lumascope.modules.exceptions import (
    ArgumentRefusedError,
    PostProcessingFailedError,
    PostProcessingRefusedError,
)
from _lumascope.modules.graph_analysis import Trendline
from _lumascope.modules.post_processing import RESULTS_TIME_FORMAT
from _lumascope.modules.scope_session import ScopeSession
from tests.settings_fixtures import complete_settings


@pytest.fixture
def table():
    return pd.DataFrame(
        {
            'time': pd.to_datetime(
                [
                    'Mon Oct 13 10:00:00 2025',
                    'Mon Oct 13 10:05:00 2025',
                    'Mon Oct 13 10:10:00 2025',
                ],
                format=RESULTS_TIME_FORMAT,
            ),
            'count': [3, 5, 8],
        }
    )


def test_the_graph_shows_its_points_labels_and_title(table):
    figure = graph_analysis.draw_graph(
        table, 'time', 'count', None, x_label='When', y_label='Cells', title='Growth'
    )

    (axes,) = figure.axes
    (points,) = axes.collections
    assert len(points.get_offsets()) == 3
    assert (axes.get_xlabel(), axes.get_ylabel(), axes.get_title()) == ('When', 'Cells', 'Growth')
    assert isinstance(axes.xaxis.get_major_formatter(), ConciseDateFormatter)


def test_a_trendline_is_drawn_as_a_red_dashed_line(table):
    trendline = graph_analysis.fit_trendline('linear', table['time'], table['count'])

    figure = graph_analysis.draw_graph(
        table, 'time', 'count', trendline, x_label='', y_label='', title=''
    )

    (line,) = figure.axes[0].get_lines()
    assert (line.get_color(), line.get_linestyle()) == ('r', '--')
    assert list(line.get_ydata()) == list(trendline.y)


def _time_axis(times) -> tuple[list[str], str]:
    """The tick labels and the text beside them of a graph whose X is *times*."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    figure = graph_analysis.draw_graph(
        pd.DataFrame({'time': times, 'count': range(len(times))}),
        'time',
        'count',
        None,
        x_label='',
        y_label='',
        title='',
    )
    FigureCanvasAgg(figure).draw()
    (axes,) = figure.axes
    labels = [label.get_text() for label in axes.get_xticklabels() if label.get_text()]
    return labels, axes.xaxis.get_major_formatter().get_offset()


def test_a_time_axis_is_labelled_in_its_times_own_zone_and_names_it():
    """matplotlib labels a time in UTC unless told its zone: captures taken
    at 09:00 and 11:00 -08:00 were labelled 17:00 and 19:00. Times on one
    offset are labelled in it, times read in UTC (a run across a
    daylight-saving change) say UTC, and times that state no zone are
    labelled as written."""
    pst = datetime.timezone(datetime.timedelta(hours=-8))
    local = [datetime.datetime(2026, 3, 1, 9, 0), datetime.datetime(2026, 3, 1, 11, 0)]
    stated = pd.Series([t.replace(tzinfo=pst) for t in local])

    labels, beside = _time_axis(pd.to_datetime(stated))
    assert (labels[0], labels[-1], beside) == ('09:00', '11:00', '2026-Mar-01 UTC-08:00')

    labels, beside = _time_axis(pd.to_datetime(stated, utc=True))
    assert (labels[0], labels[-1], beside) == ('17:00', '19:00', '2026-Mar-01 UTC')

    labels, beside = _time_axis(pd.to_datetime(pd.Series(local)))
    assert (labels[0], labels[-1], beside) == ('09:00', '11:00', '2026-Mar-01')


def test_no_axis_chosen_draws_the_empty_frame(table):
    figure = graph_analysis.draw_graph(
        table, None, None, None, x_label='X-Axis', y_label='Y-Axis', title=''
    )

    (axes,) = figure.axes
    assert all(len(c.get_offsets()) == 0 for c in axes.collections)
    assert axes.get_lines() == []


def test_the_figure_is_not_held_by_pyplot(table):
    before = plt.get_fignums()

    graph_analysis.draw_graph(table, 'time', 'count', None, x_label='', y_label='', title='')

    assert plt.get_fignums() == before


@pytest.fixture
def session(tmp_path):
    (tmp_path / 'results.csv').write_text('count,mean_area\n3,1.5\n5,2.5\n')
    s = ScopeSession.create(complete_settings(live_folder=str(tmp_path)), simulate=True)
    yield s
    s.shutdown()


@pytest.mark.parametrize(
    ('results', 'x', 'y'),
    [
        (None, 'count', 'mean_area'),
        ('results.csv', None, 'mean_area'),
        ('results.csv', 'count', None),
    ],
)
def test_a_save_without_a_file_and_both_axes_is_refused_in_words(session, tmp_path, results, x, y):
    given = None if results is None else tmp_path / results

    with pytest.raises(PostProcessingRefusedError) as refused:
        session.post_processing.graph(given, tmp_path / 'g.png', x=x, y=y)

    assert refused.value.reason == 'graph_incomplete'
    assert 'please choose a results file and an X and a Y axis first' in str(refused.value)
    assert not (tmp_path / 'g.png').exists()


def test_a_save_that_fails_partway_leaves_the_graph_saved_before(session, tmp_path, monkeypatch):
    graph = tmp_path / 'g.png'
    session.post_processing.graph(tmp_path / 'results.csv', graph, x='count', y='mean_area')
    before = graph.read_bytes()

    # a stand-in by design: a disk that fills partway through the PNG,
    # which no folder in a test produces.
    def cut_short(figure, file, **kwargs):
        with open(file, 'wb') as part:
            part.write(before[: len(before) // 2])
        raise OSError(errno.ENOSPC, os.strerror(errno.ENOSPC), str(file))

    monkeypatch.setattr(Figure, 'savefig', cut_short)
    with pytest.raises(PostProcessingFailedError) as failed:
        session.post_processing.graph(tmp_path / 'results.csv', graph, x='count', y='mean_area')

    assert f'could not be written to {graph}' in str(failed.value)
    assert graph.read_bytes() == before
    assert [p.name for p in tmp_path.iterdir() if p.name.startswith('g.png')] == ['g.png']


def test_the_in_process_drawing_matches_the_saved_choices(session, tmp_path):
    figure = session.post_processing.draw_graph(
        tmp_path / 'results.csv', x='count', y='mean_area', trendline='linear'
    )

    axes = figure.axes[0]
    assert (axes.get_xlabel(), axes.get_ylabel()) == ('count', 'mean_area')
    assert len(axes.get_lines()) == 1


def test_the_trendlines_offered_are_those_the_axes_given_take(session, tmp_path):
    """The panel offered all five kinds until both axes were chosen, so with a
    time X it offered Power and Logarithmic, which a time X cannot take. The
    session now answers for whichever axes are given."""
    results = tmp_path / 'timed.csv'
    results.write_text(
        'time,count,mean_area\n'
        'Mon Oct 13 10:00:00 2025,3,1.5\n'
        'Mon Oct 13 10:05:00 2025,5,2.5\n'
        'Mon Oct 13 10:10:00 2025,8,4.0\n'
    )
    every = ('linear', 'quadratic', 'exponential', 'power', 'logarithmic')
    by_time = ('linear', 'quadratic', 'exponential')
    options = session.post_processing.graph_options

    assert options(results).trendlines == every
    assert options(results, y='mean_area').trendlines == every
    assert options(results, x='time').trendlines == by_time
    assert options(results, x='time', y='count').trendlines == by_time
    assert options(results, x='count').trendlines == every


def test_the_trendlines_offered_are_members_and_a_kind_outside_the_set_is_refused(
    session, tmp_path
):
    results = tmp_path / 'results.csv'
    post = session.post_processing

    assert all(type(kind) is Trendline for kind in post.graph_options(results).trendlines)
    with pytest.raises(ArgumentRefusedError) as refused:
        post.draw_graph(results, x='count', y='mean_area', trendline='Sideways')
    assert (refused.value.reason, refused.value.argument) == ('not_offered', 'trendline')
    assert refused.value.offered == tuple(Trendline)
