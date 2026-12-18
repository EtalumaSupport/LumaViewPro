# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""A Qt window whose start fails after the scope is up still closes the session before it lets go of the window and the lock.

Run from an installation's root (``qt.testing.make_installation``), with no
PYTHONPATH:

    python -m qt.tests.start_fails_drive [--shutdown-raises]

It starts the real host (``lumaviewpro_qt.main``) on the simulator with the
startup motion skipped and makes the window's ``panels_started`` raise, a
raise on the UI thread before the start has finished, which ends the event
loop. It records, in order, the session's shutdown, the window's disposal
and the instance lock's release, and whether the live view, deleted, was
still handed a frame. With ``--shutdown-raises`` the session's shutdown
raises after it has run. It prints, on one line after the mark, the exit
code and what it recorded.
"""

from __future__ import annotations

import json
import logging
import sys

import lumaviewpro_qt
from qt.testing import start_host_here

REPORT_MARK = 'START_FAILS_REPORT '

_events: list[str] = []
_deleted_source: list[str] = []


class _DeletedSourceSeen(logging.Handler):
    def emit(self, record: logging.LogRecord) -> None:
        if 'Signal source has been deleted' in record.getMessage():
            _deleted_source.append(record.getMessage())


def _drive(host, arguments, shutdown_raises: bool) -> None:
    from _lumascope.lvp_logger import logger

    # Added once the program's logging has started, which sets the logger's handlers.
    logger.addHandler(_DeletedSourceSeen())

    def panels_started() -> None:
        raise RuntimeError('the drive made panels_started raise')

    # A stand-in by design: a defect injected; no simulator fault makes a
    # panel's start raise.
    host.window.panels_started = panels_started

    def came_up(done) -> None:
        if done.exception() is not None:
            return
        session = done.result()
        real_shutdown = session.shutdown

        def shutdown(*args, **kwargs):
            _events.append('shutdown')
            result = real_shutdown(*args, **kwargs)
            if shutdown_raises:
                # A stand-in by design: no simulator fault makes the close raise.
                raise RuntimeError('the drive made the shutdown raise')
            return result

        session.shutdown = shutdown

    real_start = host.start

    def start() -> None:
        # The bring-up's operation exists once the host has started it.
        real_start()
        host.bring_up.add_done_callback(came_up)

    host.start = start
    real_dispose = host.dispose

    def dispose() -> None:
        _events.append('disposed')
        real_dispose()

    host.dispose = dispose


if __name__ == '__main__':
    import _lumascope.modules.lvp_lock as lvp_lock

    shutdown_raises = '--shutdown-raises' in sys.argv[1:]
    real_take = lvp_lock.take_instance_lock

    def take_instance_lock(path):
        lock = real_take(path)
        real_close = lock.close

        def close() -> None:
            _events.append('lock released')
            real_close()

        lock.close = close
        return lock

    lvp_lock.take_instance_lock = take_instance_lock
    lumaviewpro_qt._finish_automatically = lambda host, arguments: _drive(
        host, arguments, shutdown_raises
    )
    code = start_host_here(
        ['--simulate', '--skip-startup-motion', '--quit-after=0'], background=True
    )
    print(
        REPORT_MARK
        + json.dumps({'exit': code, 'events': _events, 'deleted_source': _deleted_source})
    )
    sys.exit(0)
