# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""A close asked while a plugin loads is answered while it loads.

Run from an installation's root (``qt.testing.make_installation``), with no
PYTHONPATH:

    python -m qt.tests.close_during_plugin_load_drive

It starts the real host (``lumaviewpro_qt.main``) on the simulator with one
installed plugin, whose ``register`` asks the window to close and waits to
be told that the close was answered. A window held by the load cannot answer
until ``register`` gives up. It prints, on one line after the mark, whether
the close was answered in time, the Closing box's words then, whether the
plugin was unloaded, and the exit code.
"""

from __future__ import annotations

import json
import sys
import threading
import types
from unittest.mock import patch

import lumaviewpro_qt
from qt.testing import start_host_here

REPORT_MARK = 'CLOSE_DURING_PLUGIN_LOAD_REPORT '
# How long the plugin waits for the close to be answered: reached only by a
# window the load holds.
HOLD_S = 10.0

_report: dict = {'unregistered': 0}


class _EntryPoint:
    def __init__(self, module) -> None:
        self.name = module.spec.name
        self._module = module

    def load(self):
        return self._module


def _plugin(host):
    from qt.host import ClosingBox

    from _lumascope.modules.plugins import PluginSpec
    from _lumascope.modules.scope_session import ScopeSession

    answered = threading.Event()

    def close_and_read() -> None:
        try:
            # Confirmed, so a window that answers late, once fitted, asks nobody.
            host.request_close(confirmed=True)
            shown = [box for box in host.window.findChildren(ClosingBox) if box.isVisible()]
            _report['words'] = shown[0].words() if shown else None
        finally:
            answered.set()

    def register(_ctx) -> None:
        ScopeSession.post_to_ui(close_and_read)
        _report['answered_while_loading'] = answered.wait(HOLD_S)

    def unregister(_ctx) -> None:
        _report['unregistered'] += 1

    module = types.ModuleType('waits_as_it_loads')
    module.spec = PluginSpec(
        name='waits_as_it_loads',
        version='1.0.0',
        requires_lvp_version='>=4.0.0',
        description='Waits as it loads.',
    )
    module.register = register
    module.unregister = unregister
    return module


def _drive(host, arguments) -> None:
    entry_point = _EntryPoint(_plugin(host))
    # For the rest of the process: the plugins are discovered on another thread.
    patch('importlib.metadata.entry_points', lambda **_group: [entry_point]).start()


if __name__ == '__main__':
    lumaviewpro_qt._finish_automatically = _drive
    code = start_host_here(['--simulate', '--quit-after=0'], background=True)
    print(REPORT_MARK + json.dumps({'exit': code, **_report}))
    sys.exit(0)
