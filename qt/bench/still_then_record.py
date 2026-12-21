# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""A still, then a recording about a second later, several times over, in the whole Qt window.

Run from an installation's root (``qt.testing.make_installation``), with no
PYTHONPATH, on the native platform:

    python -m qt.bench.still_then_record <report.json> [trials] [--no-still]

It starts the real host (``lumaviewpro_qt.main``), lights the shown channel
from Image Settings, then for each trial presses Capture, waits for the
still to finish, presses Record, records 3 s and presses Record again, as
the full-window drive does once. ``--no-still`` leaves out the still, the
comparison. It writes each trial's outcomes as the session reported them
(a dropped frame is reported as ``VideoFramesDroppedError``'s outcome) and
closes the window. A wait that ran out is a step of its own, ``wait timed
out``, and the report is ``finished`` only when every trial ran and no wait
timed out.
"""

from __future__ import annotations

import json
import pathlib
import sys
import time

import lumaviewpro_qt

REPORT = pathlib.Path(sys.argv[1])
TRIALS = int(sys.argv[2]) if len(sys.argv) > 2 and not sys.argv[2].startswith('--') else 5
WITH_STILL = '--no-still' not in sys.argv


def _scenario(host, report: dict):
    window = host.window
    session = host.session
    panels = {panel.title: panel for panel in window.panels}
    capture = panels['Capture']
    started = time.monotonic()

    def idle() -> bool:
        return not session.controls_lock.run_lockout and not session.live_work.work

    def note(step: str, **facts) -> None:
        report['steps'].append(
            {
                'step': step,
                't': round(time.monotonic() - started, 2),
                'outcomes_so_far': len(report['outcomes']),
                **facts,
            }
        )

    window.select_panel('Image Settings')
    panels['Image Settings']._led.click()
    yield 2.0
    note('led', lit=session.shown_channel.lit)
    for trial in range(TRIALS):
        if WITH_STILL:
            capture._capture.click()
            yield 1.0
            yield (idle, 30)
            note('still', trial=trial)
        capture._record.click()
        yield 3.0
        note('recording', trial=trial, recording=session.manual_recording.is_recording)
        capture._record.click()
        yield (lambda: not session.manual_recording.is_recording and idle(), 30)
        note('recording_stopped', trial=trial)
        yield 1.0
    report['finished'] = not any(step['step'] == 'wait timed out' for step in report['steps'])


def _drive(host, arguments) -> None:
    from PySide6.QtCore import QTimer

    report: dict = {
        'with_still': WITH_STILL,
        'trials': TRIALS,
        'outcomes': [],
        'steps': [],
        'finished': False,
    }
    # The guard's close and the scenario's end each come once; the first
    # writes the report, and no step runs after it.
    closed = [False]

    def write_and_close() -> None:
        if closed[0]:
            return
        closed[0] = True
        REPORT.write_text(json.dumps(report, indent=2, default=str), encoding='utf-8')
        host.request_close(confirmed=True)

    def when_started(session) -> None:
        session.add_outcome_listener(
            lambda n: report['outcomes'].append(
                {'kind': str(n.kind), 'title': n.title, 'message': n.detail}
            )
        )
        steps = _scenario(host, report)
        QTimer.singleShot(int(TRIALS * 60 * 1000 + 30_000), write_and_close)

        def advance() -> None:
            if closed[0]:
                return
            step = next(steps, None)
            if step is None:
                write_and_close()
            elif isinstance(step, tuple):
                done, timeout_s = step
                deadline = time.monotonic() + timeout_s

                def poll() -> None:
                    if done():
                        advance()
                    elif time.monotonic() > deadline:
                        report['steps'].append({'step': 'wait timed out', 'timeout_s': timeout_s})
                        advance()
                    else:
                        QTimer.singleShot(100, poll)

                poll()
            else:
                QTimer.singleShot(int(step * 1000), advance)

        advance()

    host.run_when_started(when_started)


if __name__ == '__main__':
    lumaviewpro_qt._finish_automatically = _drive
    sys.exit(lumaviewpro_qt.main(['--simulate', '--quit-after=0']))
