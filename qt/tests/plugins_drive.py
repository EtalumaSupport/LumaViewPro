# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The Qt window's plugins: which the session loaded by the start's end, and whether engineering mode is on.

Run from an installation's root (``qt.testing.make_installation``), with no
PYTHONPATH, its window flags after the module:

    python -m qt.tests.plugins_drive [--no-engineering]

It starts the real host (``lumaviewpro_qt.main``) on the simulator and,
once the start has finished, reads the session's plugin health and
engineering mode, then closes the window. It prints, on one line after
the mark, the window's exit code, what it read and the window's warnings.
A plugin the test installed in the installation's root reports whether its
panel's builder was called (``MOUNT_PLUGIN``).
"""

from __future__ import annotations

import json
import logging
import sys

import lumaviewpro_qt
from qt.testing import start_host_here

REPORT_MARK = 'PLUGINS_DRIVE_REPORT '
# The module of the plugin ``test_qt_host.py`` installs, which registers a panel.
MOUNT_PLUGIN = 'qt_test_mount_plugin'

_report: dict = {}
_warnings: list[str] = []


class _Warnings(logging.Handler):
    def emit(self, record: logging.LogRecord) -> None:
        _warnings.append(record.getMessage())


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
    logging.getLogger('LVP.qt.host').addHandler(_Warnings(logging.WARNING))
    lumaviewpro_qt._finish_automatically = _drive
    code = start_host_here(['--simulate', '--quit-after=0', *sys.argv[1:]], background=True)
    plugin = sys.modules.get(MOUNT_PLUGIN)
    if plugin is not None:
        _report['mount_built'] = plugin.built
    print(REPORT_MARK + json.dumps({'exit': code, 'warnings': _warnings, **_report}))
    sys.exit(0)
