# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""A schedule runs every scan it was set for: as set, typed, saved and loaded, and as six decimals hold it."""

from __future__ import annotations

from _lumascope.modules.protocol import (
    ProtocolScheduleRefusedError,
    schedule_from_parts,
    schedule_from_units,
    schedule_parts,
)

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
    # The Kivy window reads its Interval and Duration boxes through this call.
    typed = {
        key: schedule_from_units(key, text, judged=False).total_seconds()
        for key, text in (('period', '5'), ('duration', '0.333333'))
    }
    assert _set(sim_session, typed['period'], typed['duration']).num_scans == 4


def test_a_duration_a_second_short_of_the_next_scan_does_not_take_it(sim_session):
    assert _set(sim_session, 300.0, 1199.0).num_scans == 3


def test_twenty_minutes_typed_in_minutes_runs_its_scans(sim_session):
    period, duration = (
        schedule_from_parts(key, ('0', minutes, '0')).total_seconds()
        for key, minutes in (('period', '5'), ('duration', '20'))
    )
    assert _set(sim_session, period, duration).num_scans == 4


def test_the_parts_are_what_they_add_up_to_and_an_empty_one_is_0():
    typed = {
        ('0', '90', '0'): 5400.0,
        ('0', '0', '90'): 90.0,
        ('1', ' 2 ', '3.5'): 3723.5,
        ('.5', '1.', ''): 1860.0,
        ('', '', ''): 0.0,
    }
    assert {
        parts: schedule_from_parts('duration', parts).total_seconds() for parts in typed
    } == typed


def test_a_part_that_is_no_number_is_refused_by_what_was_typed():
    no_number = 'was not read: please type a number, 0 or more, such as 20 or 2.5'
    too_long = 'was not read: it is longer than a protocol can hold'
    wanted = {
        ('0', '20', text): ('schedule_not_runnable', f'the duration {text!r} {no_number}')
        for text in ('2,5', '-5', '1O', '1:30', '1e3', 'nan', '.', '1 0')
    }
    wanted |= {
        (hours, '0', '0'): (
            'schedule_not_runnable',
            f'the duration {f"{hours} h 0 m 0 s"!r} {too_long}',
        )
        for hours in ('99999999999', '9' * 5000)
    }
    found = {}
    for parts in wanted:
        try:
            found[parts] = schedule_from_parts('duration', parts)
        except ProtocolScheduleRefusedError as refused:
            found[parts] = (refused.reason, refused.problem)
    assert found == wanted


def test_a_schedule_is_shown_in_its_parts_and_reads_back_the_same():
    shown = {
        0.0: ('0', '0', '0'),
        1.0: ('0', '0', '1'),
        2.5: ('0', '0', '2.5'),
        276.923077: ('0', '4', '36.923077'),
        1200.0: ('0', '20', '0'),
        5400.0: ('1', '30', '0'),
        172800.0: ('48', '0', '0'),
        604800.0: ('168', '0', '0'),
    }
    for key in ('period', 'duration'):
        assert {seconds: schedule_parts(key, seconds) for seconds in shown} == shown
        assert [
            schedule_from_parts(key, parts).total_seconds() for parts in shown.values()
        ] == list(shown)
    assert schedule_parts('duration', None) == ('0', '0', '0')


def test_a_schedule_an_earlier_release_rounded_is_shown_as_the_second_it_was():
    assert schedule_parts('duration', 0.333333 * 3600) == ('0', '20', '0')
    assert schedule_parts('period', 0.166667 * 60) == ('0', '0', '10')
