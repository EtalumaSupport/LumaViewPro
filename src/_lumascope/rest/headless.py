# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The headless REST server, run as ``python -m lumascope.rest [--simulate] [--installation FOLDER]``.

Brings the scope up as the GUI does -- the single-instance lock, the
prepared settings, ``ScopeSession.create``, the startup motion, the
plugins, the metrics -- and serves the declared API through
``_lumascope.rest.server.build_server`` on ``rest_api.address`` and ``rest_api.port``
(shipped ``127.0.0.1:8000``, this computer only). ``--installation`` names
the installation folder it runs on, its ``data/`` the settings and the
catalogs, as ``ScopeSession.create`` takes it; by default this one. A
copy of ``data/`` keeps a simulated server's writes out of the user's
files; it carries the same instance-lock port, so one server runs at a
time whichever folder it runs on. It has no credentials:
anyone who can reach the address drives the scope, unless
``rest_api.allowed_clients`` names the clients served. A ``current.json``
that cannot be used, an installation whose shipped ``settings.json`` is
missing or unusable (an ``--installation`` that holds none), a scope model it
names that this version does not
know (on a scope whose board names none), a ``rest_api`` setting that
cannot be used, or an address and port that cannot be taken, is printed
and it exits 1. SIGINT or SIGTERM
closes it with its clients connected (``_lumascope.rest.server``); it exits 0, or 1
when the session did not close cleanly.
"""

from __future__ import annotations

import argparse
import sys
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from _lumascope.modules.scope_session import ScopeSession


def _close(session: ScopeSession) -> None:
    """Close the session, reporting what the close raises, once.

    Every close the launcher runs off the server's own ends its flight here,
    so its raise goes to the one reporter, never out of ``main`` to the
    crash hook; the exit code says the run did not end cleanly.
    """
    from _lumascope.modules.notification_center import notifications

    notifications.reported(session.shutdown, category='Hardware')


def main(argv: list[str] | None = None) -> int:
    """Run the server until it is closed."""
    parser = argparse.ArgumentParser(
        prog='python -m lumascope.rest',
        description='Serve the Lumascope API over HTTP, where rest_api in the settings says.',
    )
    parser.add_argument(
        '--simulate', action='store_true', help='drive the simulated scope, not hardware'
    )
    parser.add_argument(
        '--installation',
        metavar='FOLDER',
        help="the installation folder whose data/ the server runs on; by default this one's",
    )
    args = parser.parse_args(argv)

    from _lumascope.lvp_logger import log_dir, logger, start_program_logging

    # The server owns its process, so it starts the logging first, the bundle
    # on the root logger and the crash hooks with it; importing the API before
    # this wrote nothing.
    start_program_logging()

    # An installed server takes the installer's logs from TEMP, as the GUI
    # does; any other run captures nothing.
    from _lumascope.modules.app_environment import capture_installer_logs

    capture_installer_logs(log_dir)

    from _lumascope.modules import lvp_lock
    from _lumascope.modules.exceptions import InstallationFileError
    from _lumascope.modules.path_utils import get_source_root

    installation_path = get_source_root(args.installation)
    # The lock's port is the installation's own setting, so a folder with no
    # installation in it is refused here, naming the file it lacks.
    try:
        instance_lock = lvp_lock.take_instance_lock(installation_path)
    except InstallationFileError as e:
        logger.error(f'[REST     ] {e}')
        print(e, file=sys.stderr)
        return 1
    if instance_lock is None:
        message = 'Another LumaViewPro or REST server is already running on this computer.'
        logger.error(f'[REST     ] {message}')
        print(message, file=sys.stderr)
        return 1

    # Imported at the call, after the lock. ``python -m lumascope.rest`` has
    # loaded the whole API, the server's dependencies with it, before this runs.
    from _lumascope.modules.exceptions import CatalogNameRefusedError, RestServerNotStartedError
    from _lumascope.modules.notification_center import notifications
    from _lumascope.modules.scope_session import ScopeSession
    from _lumascope.modules.settings_init import SettingsFileError
    from _lumascope.rest.server import build_server

    # An unusable current.json is the user's to fix, told as the refusal it
    # is; the GUI would ask, and a server has nobody to ask.
    try:
        settings = ScopeSession.load_user_settings(str(installation_path))
    except SettingsFileError as e:
        logger.error(f'[REST     ] {e}')
        print(e, file=sys.stderr)
        instance_lock.close()
        return 1

    # So is a stored name the installation's catalogues do not hold -- a
    # model, on a scope whose board names none: the GUI would come up on the
    # template and ask. The factory has logged it; the terminal is told.
    # A simulated server saves nothing: its settings file is the one a real
    # start from this installation reads.
    try:
        session = ScopeSession.create(
            settings=settings,
            installation_path=str(installation_path),
            simulate=args.simulate,
            warn_pre_release=False,
            settings_file=(
                None if args.simulate else ScopeSession.user_settings_file(installation_path)
            ),
        )
    except CatalogNameRefusedError as e:
        print(e, file=sys.stderr)
        instance_lock.close()
        return 1
    try:
        try:
            server = build_server(session, shut_down=session.shutdown)
        except RestServerNotStartedError as e:
            logger.error(f'[REST     ] {e}')
            print(e, file=sys.stderr)
            _close(session)
            return 1
        # Before the motion, whose end starts the metrics at the cadence the
        # session reads then: a plugin that turns engineering mode on has
        # done it first.
        session.load_plugins()
        # A failed home is reported and the motion ends; the server still
        # serves, so a client can home again.
        session.startup_motion()
        reach = server.reach
        logger.info(f'[REST     ] Serving {reach}')
        print(f'LumaViewPro REST server: {reach.url} ({reach}; reference: /docs)', flush=True)
        server.run()
        if not server.close_begun:
            # It stopped without its close: it did not start serving, or was stopped before it did.
            _close(session)
            return 1
        if server.close_error is not None:
            # Its flight stops here, so this is its one report.
            notifications.report_outcome(server.close_error, solicited=False, category='Hardware')
            return 1
        return 0
    except BaseException:
        # The start's own raise goes on; the close's is reported beside it.
        _close(session)
        raise
    finally:
        instance_lock.close()
