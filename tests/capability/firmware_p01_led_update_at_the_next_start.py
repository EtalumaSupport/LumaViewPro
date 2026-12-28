"""Firmware P01: the LED board's update, asked for in one session and installed at the next start.

The update a person asks for in Settings (`firmware_offer`,
`request_firmware_update`), made here through two sessions as two starts of
LumaViewPro make it: the first reads the offer and records the request in
engineering mode; the second's scope installs the build as it is built,
before any board is opened, and reports the outcome
(`firmware_update_at_start`); its offer then states the build installed.

    python tests/capability/firmware_p01_led_update_at_the_next_start.py             # a simulated LS850
    python tests/capability/firmware_p01_led_update_at_the_next_start.py --hardware  # the connected scope

On the simulator the board refuses a file session, so the install ends
`backup_failed`: the probe shows the two starts run. On the connected scope
it is the install itself, and its backup folder is named in the verdict.

Neither session runs the startup motion: the update is taken before the
scope's boards open and asked for with nothing holding the scope, so it
needs no stage, and a home on a mainboard with no motors would only run
out its time. Nothing else here moves or lights anything.
"""

import sys
import traceback

from harness import HARDWARE, check, figure, make_session, report

from _lumascope.drivers.exceptions import FirmwareUpdateFailedError
from _lumascope.modules.exceptions import FirmwareUpdatedNotice
from _lumascope.modules.lumascope_api import firmware
from _lumascope.modules.scope_parts import Board


def _offer(session, name):
    offer = session.firmware_offer(Board.LED)
    check(f'{name}: the scope offers an LED update', offer is not None, offer)
    if offer is not None:
        figure(
            name,
            {
                'installed': offer.installed,
                'package_build': offer.package_build,
                'waiting': None if offer.waiting is None else str(offer.waiting),
                'update_at_start': repr(offer.update_at_start),
                'refusal': repr(offer.refusal),
            },
        )
    return offer


def _ask(session):
    before = _offer(session, 'offer_before')
    if before is None:
        return None
    request = session.request_firmware_update(Board.LED, confirmed_needs_lvp=before.needs_lvp)
    figure('request', str(request))
    check(
        'the request names the build the offer would install',
        request.build == before.package_build,
        request,
    )
    return before


def _hardware_session():
    from _lumascope.modules.path_utils import get_source_root
    from _lumascope.modules.scope_session import ScopeSession

    root = get_source_root()
    current = root / 'data' / 'current.json'
    if not current.is_file():
        print(f'REFUSED: no {current}: start LumaViewPro once on this machine first.', flush=True)
        sys.exit(2)
    return ScopeSession.create(
        ScopeSession.load_user_settings(str(root)),
        installation_path=str(root),
        engineering_mode=True,
    )


def _simulated_session():
    session, _live = make_session(
        'probe_firmware_update',
        microscope='LS850',
        simulator_tier='firmware',
        simulator_led_firmware='5.0',
    )
    return session


def main():
    open_session = _hardware_session if HARDWARE else _simulated_session
    first = open_session()
    try:
        if not HARDWARE:
            first.set_engineering_mode(True)
        before = _ask(first)
    finally:
        first.shutdown()
    if before is None:
        return
    # The outcome is held for the process until a session takes it.
    firmware.take_updates_at_start()

    second = open_session()
    try:
        outcome = second.firmware_update_at_start(Board.LED)
        figure('update_at_start', repr(outcome))
        if HARDWARE:
            check(
                'the install at the next start reports the build installed',
                isinstance(outcome, FirmwareUpdatedNotice)
                and outcome.build == before.package_build,
                outcome,
            )
            after = _offer(second, 'offer_after')
            check(
                'the board states the build installed',
                after is not None and after.installed == before.package_build,
                after,
            )
        else:
            check(
                'the install at the next start ran, and the simulated board refused its file session',
                isinstance(outcome, FirmwareUpdateFailedError)
                and outcome.reason == 'backup_failed',
                outcome,
            )
    finally:
        second.shutdown()


if __name__ == '__main__':
    try:
        main()
    except Exception:
        traceback.print_exc()
        check('probe completed without an unexpected raise', False)
    sys.exit(report())
