# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""A message box is 60% as wide as its window, as Kivy's popups are, never wider than Qt allows, every word inside it.

Pins ``qt.questions.headed``'s sizing, which every message box the window
shows goes through (``test_every_message_box_is_headed_once``): a long body
opens in a box 60% of its window's width (of the screen's with no window
behind it), capped at Qt's widest for the screen, with the body reaching
the box's right margin and no further, whether an icon is set after the
heading or not and whatever its buttons. Left to Qt, the box takes its
heading's width and the body wraps to it in six or seven lines; past Qt's
widest, the body's words run off the box's edge; a body narrower than the
box wraps into more lines than its box needs. The body is measured against
the box's own margin, not counted in lines, since its lines are the
platform font's: 3 on the Mac's offscreen font, 4 on Linux's. Driven by ``message_box_width_drive`` in one process per
screen, since Qt reads the screen once a process: 1024 px (Qt's widest is
the screen), 1280 (where 60% is just under the cap) and 1920 (where 60% is
over it).
"""

import json
import os
import pathlib
import subprocess
import sys

CHECKOUT = pathlib.Path(__file__).resolve().parents[2]

REPORT_MARK = 'MESSAGE_BOX_WIDTH_REPORT '

SCREENS = (1024, 1280, 1920)


def _qts_widest(screen_width: int) -> int:
    # Qt's own limit as measured on 1024 to 2560 px screens, written here, not read from qt.questions.
    return screen_width if screen_width <= 1024 else min(screen_width - 480, 1000)


def _report(screen_width: int, tmp_path) -> dict:
    config = tmp_path / f'screen_{screen_width}.json'
    config.write_text(
        json.dumps(
            {
                'screens': [
                    {
                        'name': 's',
                        'x': 0,
                        'y': 0,
                        'width': screen_width,
                        'height': 1080,
                        'logicalDpi': 96,
                        'logicalBaseDpi': 96,
                        'dpr': 1,
                    }
                ]
            }
        )
    )
    environment = dict(os.environ)
    environment['QT_QPA_PLATFORM'] = f'offscreen:configfile={config}'
    # The checkout's own API and window, as pytest's pythonpath gives this process; no installation, no host.
    environment['PYTHONPATH'] = os.pathsep.join([str(CHECKOUT / 'src'), str(CHECKOUT)])
    done = subprocess.run(
        [sys.executable, '-m', 'qt.tests.message_box_width_drive'],
        cwd=CHECKOUT,
        env=environment,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert done.returncode == 0, done.stderr[-4000:]
    line = next(line for line in done.stdout.splitlines() if line.startswith(REPORT_MARK))
    return json.loads(line[len(REPORT_MARK) :])


def test_a_message_box_is_a_share_of_its_window(tmp_path):
    offenders = []
    for screen_width in SCREENS:
        report = _report(screen_width, tmp_path)
        assert report['screen_width'] == screen_width
        for row in report['rows']:
            beneath = row['window_width'] if row['over_the_window'] else screen_width
            expected = min(int(0.6 * beneath), _qts_widest(screen_width))
            if (
                row['box_width'] != expected
                or row['body_end'] + row['right_margin'] != row['box_width']
            ):
                offenders.append({'screen_width': screen_width, 'expected_width': expected, **row})
    assert offenders == [], json.dumps(offenders, indent=1)
