# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The Qt window's plugins: which the session loaded by the start's end, and whether engineering mode is on.

Run from an installation's root (``qt.testing.make_installation``), with no
PYTHONPATH, its window flags after the module:

    python -m qt.tests.plugins_drive [--no-engineering]

It starts the real host (``lumaviewpro_qt.main``) on the simulator and,
once the start has finished, reads the session's plugin health and
engineering mode, then closes the window. It prints, on one line after
the mark, the window's exit code and what it read.
"""

from __future__ import annotations

import json
import sys

import lumaviewpro_qt
from qt.testing import start_host_here

REPORT_MARK = 'PLUGINS_DRIVE_REPORT '

_report: dict = {}


def _drive(host, arguments) -> None:
    def when_started(session) -> None:
        health = session.plugin_health
        _report['asked'] = health is not None
        if health is not None:
            _report['loaded'] = sorted(
                {status.name for space in health.namespaces for status in space.loaded}
            )
            _report['not_loaded'] = [repr(each) for each in health.not_loaded]
        _report['engineering_mode'] = session.engineering_mode
        host.request_close()

    host.run_when_started(when_started)


if __name__ == '__main__':
    lumaviewpro_qt._finish_automatically = _drive
    code = start_host_here(['--simulate', '--quit-after=0', *sys.argv[1:]], background=True)
    print(REPORT_MARK + json.dumps({'exit': code, **_report}))
    sys.exit(0)
