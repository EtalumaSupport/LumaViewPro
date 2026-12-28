"""The camera snapshot's window, on a Basler: a rate only from counters read across a real one.

The IDS's half of the same body is in ``test_ids_diagnostics.py``.
"""

from types import SimpleNamespace

import pytest

from _lumascope.drivers import named_node_camera
from tests.camera_fakes import FakeDiagNode, diag_snapshot_pylon_camera


def _snapshot(monkeypatch, window_s, *, elapsed_s=None, **counters):
    """A Basler snapshot over ``window_s``, each counter given as its reads at the start and end.

    ``elapsed_s`` is the time the clock says passed, the window's own by default.
    """
    cam, _nodemap, _grabber = diag_snapshot_pylon_camera(
        grabber_values={
            f'Statistic_{name}': FakeDiagNode(*reads) for name, reads in counters.items()
        }
    )
    clock = iter([1000.0, 1000.0 + (window_s if elapsed_s is None else elapsed_s)])
    monkeypatch.setattr(
        named_node_camera,
        'time',
        SimpleNamespace(monotonic=lambda: next(clock), sleep=lambda s: None),
    )
    return cam.read_diagnostic_snapshot(duration_s=window_s)


def test_a_baslers_rates_are_its_counters_over_the_window(monkeypatch):
    snapshot = _snapshot(
        monkeypatch,
        3.0,
        Total_Buffer_Count=(100, 190),
        Failed_Buffer_Count=(1, 10),
        Resynchronization_Count=(0, 6),
        Missed_Frame_Count=(2, 5),
    )
    assert snapshot['duration_s_actual'] == 3.0
    assert snapshot['derived'] == pytest.approx(
        {
            'observed_fps': 30.0,
            'fail_rate_pct': 10.0,
            'failures_per_second': 3.0,
            'resyncs_per_second': 2.0,
            'misses_per_second': 1.0,
        }
    )


def test_a_basler_counter_that_went_backwards_gives_no_delta_and_no_rate(monkeypatch):
    # The grab restarted inside the window and set the count back to 0.
    snapshot = _snapshot(
        monkeypatch, 3.0, Total_Buffer_Count=(500, 40), Resynchronization_Count=(0, 6)
    )
    assert snapshot['deltas']['Statistic_Total_Buffer_Count'] is None
    assert snapshot['derived'] == pytest.approx({'resyncs_per_second': 2.0})


def test_a_basler_snapshot_with_no_window_states_no_rate(monkeypatch):
    # Two reads are never quite at one instant, so the clock moves.
    snapshot = _snapshot(monkeypatch, 0, elapsed_s=1e-5, Total_Buffer_Count=(100, 100))
    assert snapshot['deltas']['Statistic_Total_Buffer_Count'] == 0
    assert snapshot['derived'] == {}
