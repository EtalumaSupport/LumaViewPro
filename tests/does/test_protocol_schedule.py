# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""A schedule runs every scan it was set for: as set, typed, saved and loaded, and as six decimals hold it."""

from __future__ import annotations

from _lumascope.modules.protocol import (
    ProtocolScheduleRefusedError,
    schedule_from_text,
    schedule_from_units,
    schedule_text,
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


def test_twenty_minutes_typed_as_hours_minutes_seconds_runs_its_scans(sim_session):
    period, duration = (
        schedule_from_text(key, text).total_seconds()
        for key, text in (('period', '0:5:0'), ('duration', '0:20:0'))
    )
    assert _set(sim_session, period, duration).num_scans == 4


def test_minutes_and_seconds_past_59_are_what_they_add_up_to():
    typed = {'0:90:0': 5400.0, '0:0:90': 90.0, ' 1:2:3.5 ': 3723.5, '0:0:0': 0.0}
    assert {text: schedule_from_text('duration', text).total_seconds() for text in typed} == typed


def test_text_not_in_the_form_is_refused_in_words_that_show_it():
    form = 'was not read: please type hours:minutes:seconds, such as 00:20:00 for 20 minutes'
    too_long = 'was not read: it is longer than a protocol can hold'
    wanted = {
        text: ('schedule_not_runnable', f'the duration {text!r} {form}')
        for text in ('20', '0.33', '5:00', '0:0:2,5', '-0:5:0', '0:1O:0', '1:2:3:4', '')
    }
    wanted |= {
        text: ('schedule_not_runnable', f'the duration {text!r} {too_long}')
        for text in ('99999999999:0:0', '9' * 5000 + ':0:0')
    }
    found = {}
    for text in wanted:
        try:
            found[text] = schedule_from_text('duration', text)
        except ProtocolScheduleRefusedError as refused:
            found[text] = (refused.reason, refused.problem)
    assert found == wanted


def test_a_schedule_is_shown_as_hours_minutes_seconds_and_reads_back_the_same():
    shown = {
        0.0: '00:00:00',
        1.0: '00:00:01',
        2.5: '00:00:02.5',
        276.923077: '00:04:36.923077',
        1200.0: '00:20:00',
        172800.0: '48:00:00',
        604800.0: '168:00:00',
    }
    for key in ('period', 'duration'):
        assert {seconds: schedule_text(key, seconds) for seconds in shown} == shown
        assert [schedule_from_text(key, text).total_seconds() for text in shown.values()] == list(
            shown
        )
    assert schedule_text('duration', None) == '00:00:00'


def test_a_schedule_an_earlier_release_rounded_is_shown_as_the_second_it_was():
    assert schedule_text('duration', 0.333333 * 3600) == '00:20:00'
    assert schedule_text('period', 0.166667 * 60) == '00:00:10'
