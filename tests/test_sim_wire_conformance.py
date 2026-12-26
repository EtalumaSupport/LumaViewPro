# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The simulated motor and LED boards against real ones, through the API.

The fixture is the board characterization tool's record of an LS850T bench
unit on field firmware: four runs of the same API calls, with each reply and
how long each call took. The simulated motor board is booted as that unit
(its own config, read from its CONFIG reply), the calls are replayed through
the API, and each result is held to the bench:

- a reply must equal the reply of the one run that began at power-up, as
  the simulated board does; the other runs began where an earlier session
  left the stage, so their replies before the first home are not this
  board's. A position must fall within the bench's positions, give or take
  one microstep.
- a duration must fall within every bench sample of the same call from the
  same state, pooled across runs and repetitions. Four samples of one record
  are too few: correct query times fall outside them half the time.

One repetition of each call is replayed; the pools hold all of them. The
replay runs twice: once in realistic timing, where a home and a move take
as long as on the board (about a minute of real waits, so the tests that
need it are marked slow), and once in instant timing, which answers every
reply the same except where the record stopped a move in flight. Instant
timing takes the board's delays away, not the host's: a command the field
firmware does not know (DRVSTAT, CURRENT, MOTORDETECT) is answered with an
error and no end marker, and the host waits out its reply timeout, 5 s on a
multi-line drain, as on the bench. So
the instant replay also takes about a minute, all of it in the first test
on its worker, which fetches the shared replay. Durations and the stopped
positions read the realistic replay; every other reply reads the instant one.

Where the model does not yet behave like the board, the check is a strict
xfail naming the difference, so it turns red when the model is fixed and the
marker goes with the fix.
"""

import ast
import subprocess

import pytest

import _lumascope.drivers.sim_wire.backend as sim_backend

from _lumascope.modules.lumascope_api.simulation import SimulatedScope
from _lumascope.modules.scope_session import ScopeSession
from tests.settings_fixtures import complete_settings
from tests.sim_wire_bench import (
    BENCH,
    FRESH,
    LED_ON_RECORDED_BEFORE_ITS_RETURN,
    LED_COMMAND_RECORDED_BEFORE_ITS_REFUSAL,
    RUNS,
    groups,
    marked,
    replay,
    reply_group,
)


# The replays are module fixtures, the realistic one about a minute; under
# xdist each worker that draws one of these tests would run them again. One
# group sends them all to one worker (`--dist loadgroup`, in the pytest addopts).
pytestmark = [pytest.mark.firmware_tier, pytest.mark.xdist_group('sim_wire_conformance')]


def _unit_config() -> dict:
    config = ast.literal_eval(next(r['reply'] for r in FRESH if r['command'] == 'CONFIG'))
    # The unit's XY register table is not in the simulator's image; the
    # field table stands in until the unit's own is added, and XY timing is
    # held as a known difference until then.
    config['IniFiles']['XY'] = 'xymotorconfig.ini'
    return config


_UNIT_CONFIG = _unit_config()


def _state_keys(records) -> list:
    """For each record, the key of the calls that are the same call from the
    same state. A query to one board, a move of a given size, or an LED
    switched on or off is; a turret move is the same from the same slot;
    anything else is only itself."""
    keys = []
    slot = 1  # every turret move follows a turret home
    for index, r in enumerate(records):
        kind = r['kind']
        if kind in ('query', 'query_multiline', 'error_probe'):
            keys.append((r['board'], kind, r['command']))
        elif kind in ('led_on', 'led_off'):
            keys.append((kind, r['channel']))
        elif kind == 'move':
            keys.append((kind, r['axis'], round(r['distance_um'], 3), r['direction']))
        elif kind == 'turret':
            keys.append((kind, slot, r['slot']))
            slot = r['slot']
        else:
            keys.append((kind, index))
    return keys


_KEYS = _state_keys(FRESH)


def _pools(field) -> dict:
    pools = {}
    for run in RUNS:
        for key, record in zip(_KEYS, run['records'], strict=True):
            pools.setdefault(key, []).append(record[field])
    return pools


_DURATIONS = _pools('api_ms')
_POSITIONS = _pools('reply')


def _replayed(simulator_tier: str) -> dict:
    """The bench's calls replayed on the simulated unit on ``simulator_tier``; index -> (reply, ms).

    The tier is what sets the boards' timing: ``'realistic'`` moves at the
    bench-fitted ramp, ``'firmware'`` at once. The unit is this bench's,
    booted on the field firmware with its own config.
    """
    session = ScopeSession.create(
        complete_settings(simulator_tier=simulator_tier, microscope=BENCH['unit']['model']),
        simulate=True,
        simulated_scope=SimulatedScope(unit_config=_UNIT_CONFIG),
    )
    return replay(session)


@pytest.fixture(scope='module')
def replayed_on_the_firmware():
    """The replay in realistic timing: what durations and stopped positions are held to."""
    return _replayed('realistic')


@pytest.fixture(scope='module')
def replayed_instantly():
    """The replay in instant timing: every other reply, in seconds."""
    return _replayed('firmware')


def _duration_group(record) -> str | None:
    """Durations are grouped by what sets them. A position read is answered
    from the API's cache and never reaches the board, so it has none."""
    kind = record['kind']
    if record['board'] == 'led':
        return 'LED exchanges'
    if kind in ('query', 'error_probe'):
        return 'one-line exchanges'
    if kind == 'query_multiline':
        return 'multi-line drains'
    if kind == 'home':
        return 'homes'
    if kind in ('position', 'move'):
        return f'moves {record["axis"]}'
    if kind == 'turret':
        return 'turret'
    if kind == 'stop_position':
        return None
    return 'STOP'


_REPLY_GROUPS = groups(reply_group)
_DURATION_GROUPS = groups(_duration_group)
# A reply that depends on the boards' timing: where the record stopped a move
# in flight, the position it rests at is set by how far the move had got.
_TIMED_REPLY_GROUPS = frozenset(name for name in _REPLY_GROUPS if name.startswith('stop_position'))
# The reply groups that take 5 s or more: the timed ones, and INFO's, which
# took 59 s on the Mac (2026-11-03).
_SLOW_REPLY_GROUPS = _TIMED_REPLY_GROUPS | {'query INFO'}

# What the model does not yet do as the board does. Each is fixed in the
# model, and its entry removed, on its own.
_STALLGUARD = 'StallGuard status (bit 13) is not modelled'
_REPLY_GAPS = {
    'query STATUS_RX': _STALLGUARD,
    'query STATUS_RY': _STALLGUARD,
    'query STATUS_RZ': _STALLGUARD,
    'query STATUS_RT': f"{_STALLGUARD}, nor the turret's two switch bits at power-up",
    'query CONFIG': "the key order follows the unit's own motorconfig.json file, which the "
    'simulator does not have',
    # Not the model's: the recording is older than the return it compares.
    'LED led_on': LED_ON_RECORDED_BEFORE_ITS_RETURN,
    # Not the model's: the recording is older than the refusal.
    'LED error_probe LED9_10': LED_COMMAND_RECORDED_BEFORE_ITS_REFUSAL,
    **{
        f'LED query LEDREAD{channel}': LED_COMMAND_RECORDED_BEFORE_ITS_REFUSAL
        for channel in range(6)
    },
}
# A gap whose outcome varies from run to run cannot be strict.
_STOP_REST = (
    'after STOP mid-move the position sometimes reads up to 94 um short of the target; '
    'on the board it always read within a microstep of it'
)
_FLAKY_REPLY_GAPS = {'stop_position X': _STOP_REST, 'stop_position Y': _STOP_REST}
_FLAKY_DURATION_GAPS = {
    'multi-line drains': 'the drain ends a few ms sooner than on the board, which sometimes '
    "still falls inside the bench's window",
    # Measured idle 2026-10-22: 2036-2048 ms against the bench's 2119-2251;
    # a loaded host's delay stretches the wall-clock timing into the window.
    'turret': 'a slot change finishes about 4% sooner than on the board, which a loaded host '
    "sometimes stretches inside the bench's window",
}
_DURATION_GAPS = {
    'one-line exchanges': 'the board takes longer to answer than the simulator: a few ms on a '
    'short reply, up to 85 ms on a long one (CONFIG, FULLINFO)',
    'homes': 'a home takes about half the time it takes on the board',
    'moves X': "short X moves lack the board's floor of about 160 ms, and the unit's own XY "
    'register table is not in the simulator',
    'moves Y': "the unit's own XY register table is not in the simulator; moves finish a few "
    'percent sooner than on the board',
    'moves Z': 'moves finish 1-5% sooner than on the board',
    'STOP': 'the settle after STOP on X ends about 110 ms sooner than on the board',
    'LED exchanges': 'the LED board takes about 10 ms longer to answer each exchange than the '
    'simulator',
}


def _microstep_um(axis: str) -> float:
    return 1000.0 / _UNIT_CONFIG['Axis Microsteps per mm / Objective'][axis]


# parametrize-justified: each group carries its own slow or flaky mark
@pytest.mark.parametrize(
    'group', marked(_REPLY_GROUPS, _REPLY_GAPS, _FLAKY_REPLY_GAPS, slow=_SLOW_REPLY_GROUPS)
)
def test_replies_match_the_bench(request, group):
    replayed = request.getfixturevalue(
        'replayed_on_the_firmware' if group in _TIMED_REPLY_GROUPS else 'replayed_instantly'
    )
    wrong = []
    for index in _REPLY_GROUPS[group]:
        record = FRESH[index]
        reply, _ms = replayed[index]
        if record['kind'] == 'stop_position':
            slack = _microstep_um(record['axis'])
            bench = _POSITIONS[_KEYS[index]]
            if not min(bench) - slack <= reply <= max(bench) + slack:
                wrong.append((record['command'], reply, (min(bench), max(bench))))
        elif reply != record['reply']:
            wrong.append((record['command'], reply, record['reply']))
    assert not wrong, '\n'.join(f'{c}: simulator {s!r}, bench {b!r}' for c, s, b in wrong)


@pytest.mark.slow
# parametrize-justified: each group carries its own flaky mark
@pytest.mark.parametrize('group', marked(_DURATION_GROUPS, _DURATION_GAPS, _FLAKY_DURATION_GAPS))
def test_durations_fall_within_the_bench(replayed_on_the_firmware, group):
    outside = []
    for index in _DURATION_GROUPS[group]:
        _reply, ms = replayed_on_the_firmware[index]
        bench = _DURATIONS[_KEYS[index]]
        if not min(bench) <= ms <= max(bench):
            outside.append((FRESH[index]['command'], round(ms), (min(bench), max(bench))))
    assert not outside, '\n'.join(
        f'{c}: simulator {s} ms, bench {lo:.0f}-{hi:.0f} ms' for c, s, (lo, hi) in outside
    )


def test_a_unit_config_is_booted_exactly_as_it_is_on_its_own_model_and_axes():
    spec = sim_backend.MotorBoardSpec.for_unit(_UNIT_CONFIG)
    assert (spec.model, spec.axes) == ('LS850T', frozenset('XYZT'))
    assert spec.motorconfig() == _UNIT_CONFIG


def test_a_unit_config_for_another_scope_is_refused():
    with pytest.raises(
        ValueError, match="unit config is a LS850T with axes \\['T', 'X', 'Y', 'Z'\\]"
    ):
        sim_backend.MotorBoardSpec('LS820', frozenset('Z'), unit_config=_UNIT_CONFIG)


# parametrize-justified: each pinned runtime is its own binary and its own process
@pytest.mark.parametrize('dialect', sim_backend.RUNTIME_TAGS)
def test_the_runtime_computes_in_single_precision_as_the_board_does(dialect):
    # 2**24 + 1 is the smallest integer a single-precision float cannot hold.
    out = subprocess.run(
        [str(sim_backend.runtime_path(dialect)), '-c', 'print(16777217.0 == 16777216.0, 47.92)'],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.split()
    assert out == ['True', '47.92']


_BYTES_THROUGH_STDIO = (
    'import sys\n'
    'got = [sys.stdin.buffer.read(1) for _ in range(4)]\n'
    'sys.stdout.buffer.write(repr((got, sys.stdin.buffer.readline())).encode())\n'
)


# parametrize-justified: each pinned runtime is its own binary and its own process
@pytest.mark.parametrize('dialect', sim_backend.RUNTIME_TAGS)
def test_the_runtime_reads_and_writes_its_console_as_bytes_as_the_board_does(dialect):
    # A firmware that reads sys.stdin.buffer gets each byte as it was sent. Read
    # as text, a byte that is not ASCII takes the bytes after it with it, so
    # the request that follows it is lost.
    out = subprocess.run(
        [str(sim_backend.runtime_path(dialect)), '-c', _BYTES_THROUGH_STDIO],
        input=b'A\xffB\nINFO\n',
        capture_output=True,
        check=True,
    ).stdout
    assert out == repr(([b'A', b'\xff', b'B', b'\n'], b'INFO\n')).encode()
