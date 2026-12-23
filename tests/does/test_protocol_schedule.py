# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""A schedule runs every scan it was set for: as set, saved and loaded, and as six decimals hold it."""

from __future__ import annotations

from _lumascope.modules.protocol import schedule_from_units

# An interval and a duration in seconds, and how many of the one the other holds.
_SCHEDULES = (
    (300.0, 1200.0, 4),
    (10.0, 3600.0, 360),
    (2.5, 3600.0, 1440),
    (1.667, 5.001, 3),
    (3600 / 13, 3600.0, 13),
)


def _set(session, period_s: float, duration_s: float):
    protocol = session.create_empty_protocol()
    session.set_protocol_schedule(protocol, period_s=period_s, duration_s=duration_s)
    return protocol


def test_a_schedule_keeps_its_timing_and_its_scans_through_a_save_and_a_load(sim_session, tmp_path):
    found, wanted = {}, {}
    for period_s, duration_s, scans in _SCHEDULES:
        protocol = _set(sim_session, period_s, duration_s)
        loaded = sim_session.load_protocol(
            sim_session.save_protocol(protocol, tmp_path / f'{scans}.tsv')
        )
        found[period_s, duration_s] = (
            protocol.num_scans,
            (loaded.period_s, loaded.duration_s, loaded.num_scans),
        )
        wanted[period_s, duration_s] = (scans, (protocol.period_s, protocol.duration_s, scans))
    assert found == wanted


def test_a_file_from_an_earlier_release_runs_the_scans_it_was_set_for(sim_session, tmp_path):
    # 4.0.0 and before wrote the minutes and the hours to six decimals.
    found = {}
    for period_s, duration_s, scans in _SCHEDULES:
        path = sim_session.save_protocol(
            _set(sim_session, period_s, duration_s), tmp_path / f'{scans}.tsv'
        )
        rows = path.read_text(encoding='utf-8').split('\n')
        assert [row.split('\t')[0] for row in rows[2:4]] == ['Period', 'Duration']
        rows[2:4] = [
            f'Period\t{round(period_s / 60, 6)}',
            f'Duration\t{round(duration_s / 3600, 6)}',
        ]
        path.write_text('\n'.join(rows), encoding='utf-8')
        loaded = sim_session.load_protocol(path)
        found[period_s, duration_s] = (loaded.num_scans, loaded.has_unsaved_changes)
    assert found == {(period, duration): (scans, False) for period, duration, scans in _SCHEDULES}


def test_twenty_minutes_typed_in_hours_runs_its_scans(sim_session):
    # Both windows read their Interval and Duration boxes through this call.
    typed = {
        key: schedule_from_units(key, text, judged=False).total_seconds()
        for key, text in (('period', '5'), ('duration', '0.333333'))
    }
    assert _set(sim_session, typed['period'], typed['duration']).num_scans == 4


def test_a_duration_a_second_short_of_the_next_scan_does_not_take_it(sim_session):
    assert _set(sim_session, 300.0, 1199.0).num_scans == 3
