# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""Support P02: what reading a board's files costs a running scope.

A board's files are read through a file session (`BoardFiles`), which needs
the port to itself and restarts the board's firmware. This measures that
cost, for a support report that would carry each board's config files, in
three parts, each run by name (``--part``, all three by default):

``lit``: an LED is lit, its driver let go of the port with it still lit, and
    the board's files opened. A person sees whether the light goes out; the
    board's own count of what is lit is read after it.
``reconnect``: Z is homed and sent to 2 mm; the session is closed, both
    boards' files are read, and a session is opened again, ``--cycles``
    times. After each: whether Z still knows its position, an LED lit at the
    current asked for, Z homed and moved, with no power cycle. One cycle
    before them reads no file, so what the read costs is told apart from what
    the closing costs. The time a home of Z takes from 2 mm is stated for
    each: a board that restarts counts from zero, so a Z that dropped shows
    only as a shorter home. Homes from 1 mm before them say how small a drop
    that can show.
``time``: every file on each board is read ``--cycles`` times with no session
    open: the time to get in, to read each file, and until the restarted
    firmware answers, and whether each read returned the same bytes.

    python tests/capability/support_p02_what_reading_a_boards_files_costs.py                         # simulated: no file is read
    python tests/capability/support_p02_what_reading_a_boards_files_costs.py --hardware --part lit   # the connected scope

A simulated board has no files, so on the simulator only ``reconnect`` runs,
with nothing read. Nothing is written to a board. Z goes no higher than a
full home leaves it, and only Brightfield is lit, at 5 mA.
"""

import argparse
import contextlib
import hashlib
import statistics
import sys
import time
import traceback

from harness import HARDWARE, banner, check, figure, hardware_session, make_session, report

import _lumascope.modules.lumascope_api  # noqa: F401 -- registers the board drivers
from _lumascope.drivers.board_files import BoardFiles
from _lumascope.drivers.bootloader import board_port
from _lumascope.drivers.registry import led_registry
from _lumascope.drivers.serial_backend import PYSERIAL

BOARDS = ('led', 'motor')
CHANNEL = 'BF'
LIT_MA = 5.0
Z_UM = 2000.0
# How far Z may read from where it was sent, um.
_ARRIVED_UM = 5.0
# How long a person is given to look at the light or at Z.
_WATCH_S = 6.0
_CONFIG_SUFFIXES = ('.json', '.ini')


def _arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument('--hardware', action='store_true')
    parser.add_argument('--part', action='append', choices=('lit', 'reconnect', 'time'))
    parser.add_argument('--cycles', type=int, default=10)
    parser.add_argument('--led-address', type=int, default=3, help="Brightfield's, for lit")
    return parser.parse_args()


def _spread(seconds):
    return {
        'n': len(seconds),
        'median_s': round(statistics.median(seconds), 3),
        'min_s': round(min(seconds), 3),
        'max_s': round(max(seconds), 3),
    }


def _read_every_file(board):
    """Every file in the ``board``'s root, read in one session: its hashes and its times."""
    port = board_port(PYSERIAL, board)
    if port is None:
        raise RuntimeError(f'no {board} board is listed on this machine')
    began = time.monotonic()
    with BoardFiles(PYSERIAL, port, '[P02]') as files:
        entered = time.monotonic()
        listing = files.listing()
        listed = time.monotonic()
        hashes, sizes, seconds = {}, {}, {}
        for name, is_folder in listing:
            if is_folder:
                continue
            start = time.monotonic()
            data = files.read(name)
            seconds[name] = time.monotonic() - start
            sizes[name] = len(data)
            hashes[name] = hashlib.sha256(data).hexdigest()
        read = time.monotonic()
    ended = time.monotonic()
    configs = [name for name in seconds if name.endswith(_CONFIG_SUFFIXES)]
    fixed = (entered - began) + (listed - entered) + (ended - read)
    return {
        'hashes': hashes,
        'sizes': sizes,
        'folders': [name for name, is_folder in listing if is_folder],
        'configs': configs,
        'opened': files.opened,
        'answered': files.answered,
        'enter_s': entered - began,
        'list_s': listed - entered,
        'read_s': read - listed,
        'restart_s': ended - read,
        'whole_s': ended - began,
        'configs_only_s': fixed + sum(seconds[name] for name in configs),
    }


def _time(args):
    for board in BOARDS:
        banner(f'time: the {board} board, {args.cycles} reads of every file')
        reads = [_read_every_file(board) for _ in range(args.cycles)]
        first = reads[0]
        figure(f'time.{board}.files', first['sizes'])
        figure(f'time.{board}.folders', first['folders'])
        figure(f'time.{board}.config_files', first['configs'])
        figure(f'time.{board}.answered', list(first['answered']))
        for stage in ('enter_s', 'list_s', 'read_s', 'restart_s', 'whole_s', 'configs_only_s'):
            figure(f'time.{board}.{stage}', _spread([read[stage] for read in reads]))
        check(
            f'time.{board}: every read returned the same files, byte for byte',
            bool(first['hashes']) and all(read['hashes'] == first['hashes'] for read in reads),
        )
        check(
            f'time.{board}: the firmware answered before and after every read',
            all(read['opened'] and read['answered'] for read in reads),
        )


def _led_board():
    board, fallback = led_registry.create_with_fallback('auto')
    if fallback is not None:
        raise RuntimeError(f'no LED board answered: {fallback}')
    return board


def _lit(args):
    banner(f'lit: LED {args.led_address} at {LIT_MA:g} mA, then the files opened')
    board = _led_board()
    try:
        board.led_on(args.led_address, LIT_MA)
        print(f'WATCH: the LED is lit now, for {_WATCH_S:g} s', flush=True)
        time.sleep(_WATCH_S)
    finally:
        # Lets go of the port alone: the LED stays as it is.
        board.disconnect()
    print('WATCH: the port is let go; the LED should still be lit', flush=True)
    time.sleep(_WATCH_S)
    with BoardFiles(PYSERIAL, board_port(PYSERIAL, 'led'), '[P02]') as files:
        print(f'WATCH: the files are open; the LED should be DARK, for {_WATCH_S:g} s', flush=True)
        time.sleep(_WATCH_S)
        files.listing()
    print('WATCH: the board has restarted; the LED should still be dark', flush=True)
    check('lit: the firmware answered after the restart', bool(files.answered))
    board = _led_board()
    try:
        if hasattr(board, 'led_state_now'):
            counted = board.led_state_now().commanded_ma
            check('lit: the board counts every LED dark after the read', not any(counted), counted)
    finally:
        board.leds_off()
        board.disconnect()


@contextlib.contextmanager
def _session():
    """A session with nothing homed, on the connected scope or a simulated 5.0 one."""
    if HARDWARE:
        with hardware_session(home=False) as (session, _runner):
            yield session
        return
    session, _live = make_session(
        'support_p02',
        microscope='LS850',
        simulator_tier='firmware',
        simulator_firmware='5.0',
        simulator_led_firmware='5.0',
    )
    try:
        yield session
    finally:
        session.shutdown()


def _home_from_z(motion):
    """Seconds a home of Z takes from where Z stands; the other axes a scope
    has are homed after it, since a move of Z is refused without them."""
    start = time.monotonic()
    motion.home('Z', restore=False)
    seconds = time.monotonic() - start
    if motion.axes_without_position:
        motion.home('ALL', restore=False)
    return seconds


def _to_z(motion, name, z_um=Z_UM):
    motion.move_z(z_um)
    position = motion.axis_positions['Z'].position_um
    check(
        f'{name}: Z moved to {z_um:g} um',
        position is not None and abs(position - z_um) <= _ARRIVED_UM,
        position,
    )


def _led_works(session, name):
    illumination, diagnostics = session.scope.illumination, session.scope.diagnostics
    address = illumination.led_address_of(CHANNEL)
    illumination.led_on(CHANNEL, LIT_MA)
    try:
        measured = diagnostics.measure_led_currents_ma()[address]
        if measured is None:
            figure(f'{name}.led', 'this board measures no current')
        else:
            ma = getattr(measured, 'current_ma', None)
            check(
                f'{name}: Brightfield is lit, by the measured current',
                ma is not None and ma > LIT_MA / 2,
                measured,
            )
    finally:
        illumination.led_off(CHANNEL)


def _knows_z(session):
    return 'Z' not in session.scope.motion.axes_without_position


def _reconnect(args):
    banner('reconnect: Z homed, and the time a home takes from 2 mm')
    with _session() as session:
        motion = session.scope.motion
        _home_from_z(motion)
        # From half the height too: the difference is what a drop is worth in
        # seconds, which says how small a drop the home's time can show.
        for z_um in (Z_UM / 2, Z_UM):
            before = []
            for trial in range(3):
                _to_z(motion, f'before.{trial}', z_um)
                before.append(_home_from_z(motion))
            figure(f'reconnect.home_z_s.before_from_{z_um:g}_um', _spread(before))
        _led_works(session, 'before')
        _to_z(motion, 'before')

    banner('reconnect: closed and opened again, no file read')
    with _session() as session:
        known = _knows_z(session)
        figure('reconnect.z_known_after_a_close_alone', known)
        motion = session.scope.motion
        if motion.axes_without_position:
            _home_from_z(motion)
        _to_z(motion, 'closed alone')
        closing = time.monotonic()

    known_after, homes, away, reads = [], [], [], {board: [] for board in BOARDS}
    for cycle in range(args.cycles):
        name = f'cycle.{cycle}'
        banner(f'reconnect: {name}')
        if HARDWARE:
            if cycle == 0:
                print(f'WATCH: Z at 2 mm; the board restarts in {_WATCH_S:g} s', flush=True)
                time.sleep(_WATCH_S)
                closing += _WATCH_S
            for board in BOARDS:
                reads[board].append(_read_every_file(board)['whole_s'])
        with _session() as session:
            motion = session.scope.motion
            known_after.append(_knows_z(session))
            _led_works(session, name)
            homes.append(_home_from_z(motion))
            away.append(time.monotonic() - closing)
            _to_z(motion, name)
            closing = time.monotonic()
    figure('reconnect.z_known_after_a_read', known_after)
    figure('reconnect.home_z_s.after', [round(seconds, 3) for seconds in homes])
    figure('reconnect.home_z_s.after_spread', _spread(homes))
    figure('reconnect.close_to_homed_again_s', _spread(away))
    for board, seconds in reads.items():
        if seconds:
            figure(f'reconnect.read_s.{board}', _spread(seconds))


PARTS = {'lit': _lit, 'reconnect': _reconnect, 'time': _time}


if __name__ == '__main__':
    arguments = _arguments()
    parts = arguments.part or list(PARTS)
    if not HARDWARE:
        print('SIMULATED: a simulated board has no files; reconnect alone runs', flush=True)
        parts = ['reconnect']
    try:
        for part in parts:
            PARTS[part](arguments)
    except Exception:
        traceback.print_exc()
        check('probe completed without an unexpected raise', False)
    sys.exit(report())
