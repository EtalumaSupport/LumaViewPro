# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The one harness for the capability probes.

A probe answers a single question: can a SCRIPT do what the GUI does, going
through `ScopeSession` / `_lumascope.modules.lumascope_api` only? The probe's outcome is
the classification -- every verdict here was produced by a run, never a read.

Two verbs, and the second is why these probes can live in the repo at all:

  `check(name, cond)`  the capability works; it must PASS.
  `void(name, cond, reason)`  a known hole; it is EXPECTED TO FAIL.

A void that starts passing is progress, and it fails the run demanding its pin
be lowered -- the same shape `tests/guards/test_architecture_fixes.py` uses for
the reach proxies. Without the second verb a probe that correctly documents a
hole can only ever be red, which is why the census that produced these probes
had to leave them outside the suite.

Each probe runs as its own process, by hand: the suite never collects one
(a probe defines no `test_` function), and only
`tests/test_a_probe_reaches_hardware_only_through_its_door.py` runs two as
subprocesses. A process of its own is not a style choice:
`tests/conftest.py` installs stand-ins at import time, and the
load-bearing assertion here is that no GUI toolkit is in `sys.modules`.

A probe's "GUI entry" names the control whose job it does. The `ui/` files and
kv lines are the Kivy window's, at the tag `last-kivy-window`.

THE TARGET. A probe asks its question of the simulator unless it is run with
`--hardware` on its command line, and then of the scope connected to this
machine, through `hardware_session()`. That is the only door to hardware. A
simulated constructor refuses under `--hardware`, so a probe with no hardware
path can never print a simulator's verdict for a hardware question. The suite
never passes the flag.

THE RECORD. Every run leaves two files under ``<log folder>/bench_results/``,
one stamp for both: ``<probe>_<stamp>_console.log``, every line the probe
printed to stdout and stderr, written as it is printed, so a refusal, a crash
or a hand-timed step is in it; and ``<probe>_<stamp>_verdict.json``, the checks
and figures, written by `report()`, or at exit by a run that never reached
it (a Ctrl-C, a raise, a refusal). The support zip carries the log folder,
so a bench run reaches the reader with nothing copied off a terminal. The
suite runs each probe from a folder of links into the checkout, so its runs
write into that folder and never into the checkout's own logs.
"""

import atexit
import contextlib
import datetime
import json
import os
import pathlib
import sys
import tempfile
import time
import traceback

# Links are not followed, as the app's launch_root does not follow them: a
# probe run from a scratch folder of links into a clone imports, reads and
# logs in that folder, not the clone's.
REPO = pathlib.Path(os.path.abspath(__file__)).parents[2]
# The repo root for `tests`, and src/ for LumaViewPro itself, as
# lumaviewpro.py puts it; ahead of anything else on the path, so a probe runs
# this checkout's LumaViewPro and never another one's.
for _entry in (REPO, REPO / 'src'):
    if str(_entry) not in sys.path:
        sys.path.insert(0, str(_entry))
# Probes resolve their relative paths (data/, output folders) against the repo root.
os.chdir(REPO)

# Each probe subprocess is handed its own scratch root, so concurrent probes
# never share a live_folder or data/current.json.
SCRATCH = pathlib.Path(
    os.environ.get('LVP_CAPABILITY_SCRATCH') or tempfile.mkdtemp(prefix='lvp_capability_')
)
SCRATCH.mkdir(parents=True, exist_ok=True)

TILING_JSON = REPO / 'data' / 'tiling.json'

HARDWARE = '--hardware' in sys.argv[1:]
PROBE = pathlib.Path(sys.argv[0]).stem

# The highest a probe sends Z, um: below the stage floor's focus on the EL-0940
# scopes (4 mm), so clear of the stage with any objective fitted. The LS720's
# floor is at 2 mm, where a 60x or 100x, 0.2 mm of working distance, is not
# clear of it at this height. An autofocus started here sweeps above it by the
# objective's half-range.
Z_CLEAR_UM = 3500.0


class _Tee:
    """A console stream that also writes every line to the run's console file."""

    def __init__(self, stream, file):
        self._stream = stream
        self._file = file

    def write(self, text):
        self._file.write(text)
        return self._stream.write(text)

    def flush(self):
        self._file.flush()
        self._stream.flush()

    def __getattr__(self, name):
        return getattr(self._stream, name)


def _open_record():
    from tests.bench_results import bench_results_dir

    stamp = datetime.datetime.now(datetime.UTC).strftime('%Y%m%dT%H%M%SZ')
    stem = bench_results_dir() / f'{PROBE}_{stamp}'
    console = open(f'{stem}_console.log', 'w', encoding='utf-8', buffering=1)  # noqa: SIM115
    sys.stdout = _Tee(sys.stdout, console)
    sys.stderr = _Tee(sys.stderr, console)
    print(f'CONSOLE FILE: {stem}_console.log', flush=True)
    return stem


# The run's two files share this path stem (THE RECORD).
RECORD = _open_record()

# A probe owns its process's logging, as LumaViewPro does, so its sessions'
# records and every root record land in the log folder the support zip
# carries; started before the API's imports below.
import _lumascope.lvp_logger

_lumascope.lvp_logger.start_program_logging()

# Imported once the repo is on the path and the console is recorded, as a
# probe's own imports are.
from tests.stock_channels import LED0

# (name, passed, kind) where kind is 'check' or 'void'.
RESULTS: list[tuple[str, bool, str]] = []

# What a probe measured, by name, for the reader to judge (`figure`).
FIGURES: dict[str, object] = {}

# The connected scope's identity, set by `hardware_session()` at bring-up.
IDENTITY: dict[str, object] = {}


def check(name, cond, detail=''):
    """A capability that must work. Recorded PASS/FAIL."""
    RESULTS.append((name, bool(cond), 'check'))
    print(('PASS ' if cond else 'FAIL ') + name + (f'   [{detail}]' if detail else ''), flush=True)
    return bool(cond)


def void(name, cond, reason):
    """A known hole: a script cannot do this, and the probe proves it.

    `cond` is the same condition `check` would take -- TRUE means the
    capability works. A void is satisfied when it is FALSE.
    """
    RESULTS.append((name, bool(cond), 'void'))
    state = 'VOID FILLED' if cond else 'VOID'
    print(f'{state} {name}   [{reason}]', flush=True)
    return bool(cond)


# A figure's printed line stops here; the whole value is in the verdict file.
_FIGURE_LINE_CHARS = 2000


def figure(name, value):
    """A measurement the probe reports without judging it."""
    FIGURES[name] = value
    text = str(value)
    if len(text) > _FIGURE_LINE_CHARS:
        text = (
            text[:_FIGURE_LINE_CHARS]
            + f' ... ({len(text)} chars; the whole value is in the verdict file)'
        )
    print(f'FIGURE {name} = {text}', flush=True)
    return value


# `ok` is the settings slice's spelling of `check`; one implementation, two
# names, so the rescued probes keep their call sites (Rule 35).
ok = check


def banner(text):
    print('\n' + '=' * 8 + ' ' + text + ' ' + '=' * 8, flush=True)


def imported_ui_modules():
    """Kivy / `ui.*` modules that reached `sys.modules`. Empty is the contract."""
    return [
        m
        for m in sys.modules
        if m == 'kivy' or m.startswith('kivy.') or m == 'ui' or m.startswith('ui.')
    ]


def assert_no_ui():
    """The contract a capability probe exists to hold: it drove src/_lumascope/modules/ only.

    Only one of the five slice harnesses this replaced had this; the other
    four relied on nobody writing the import. `report()` checks it for every
    probe now, and this stays for the probes that state it inline.
    """
    bad = imported_ui_modules()
    print('UI/KIVY MODULES IMPORTED:', bad if bad else 'NONE', flush=True)
    return not bad


def report():
    """Print the verdict and return the process exit code.

    Green means every `check` passed AND every `void` still fails. A filled
    void is a FAILURE here on purpose: it is the ratchet demanding its pin be
    lowered in the same commit that filled it.
    """
    checks = [(n, p) for n, p, k in RESULTS if k == 'check']
    voids = [(n, p) for n, p, k in RESULTS if k == 'void']
    failed_checks = [n for n, p in checks if not p]
    filled_voids = [n for n, p in voids if p]

    bad = imported_ui_modules()
    print(f'\nUI/KIVY MODULES IMPORTED: {bad if bad else "NONE"}', flush=True)
    print(
        f'=== {len(checks) - len(failed_checks)}/{len(checks)} checks passed; '
        f'{len(voids) - len(filled_voids)}/{len(voids)} voids still open ===',
        flush=True,
    )
    for name in failed_checks:
        print(f'FAILED CHECK: {name}', flush=True)
    for name in filled_voids:
        print(
            f'VOID FILLED: {name} -- the capability now works. Lower the pin in this commit.',
            flush=True,
        )
    if bad:
        print(
            f'UI LEAK: a probe imported {bad}; a capability probe drives src/_lumascope/modules/ only.'
        )
    failed = bool(failed_checks or filled_voids or bad)
    print(f'TARGET: {"hardware" if HARDWARE else "simulator"}', flush=True)
    _write_verdict(failed)
    return 1 if failed else 0


def _write_verdict(failed, ended='reported'):
    """Leave the run's verdict in the log folder, beside its console file.

    Stamped with the build and the scope it ran on (empty on the simulator),
    so the file answers on its own which code asked which instrument; the
    probe's scratch folder is temporary and nobody collects it (THE RECORD).
    """
    import _lumascope.lvp_logger

    global _VERDICT_WRITTEN
    _VERDICT_WRITTEN = True
    verdict = {
        'probe': PROBE,
        'target': 'hardware' if HARDWARE else 'simulator',
        'passed': not failed,
        'ended': ended,
        'lvp_commit': _lumascope.lvp_logger.git_revision(),
        'scope': IDENTITY,
        'checks': [{'name': n, 'passed': p, 'kind': k} for n, p, k in RESULTS],
        'figures': FIGURES,
        'log_folder': _lumascope.lvp_logger.log_dir,
    }
    path = pathlib.Path(f'{RECORD}_verdict.json')
    path.write_text(json.dumps(verdict, indent=2, default=str), encoding='utf-8')
    print(f'VERDICT FILE: {path}', flush=True)
    print(f'LOG FOLDER: {_lumascope.lvp_logger.log_dir}', flush=True)


_VERDICT_WRITTEN = False


@atexit.register
def _verdict_at_exit():
    """A run that never reached `report()` still leaves what it measured.

    A Ctrl-C, an uncaught raise or a refusal ends a probe before its
    verdict; the checks and figures recorded until then are written,
    failed, with how the run ended.
    """
    if not _VERDICT_WRITTEN:
        _write_verdict(True, ended='before report(): interrupted, raised or refused')


def _refuse_hardware():
    """A simulated session asked for under `--hardware` is refused, by name."""
    if HARDWARE:
        print(
            f'REFUSED: {PROBE} has no hardware target -- it builds a simulated session, '
            'so under --hardware its verdict would describe the simulator.',
            flush=True,
        )
        sys.exit(2)


def live_dir(name):
    """A fresh live_folder for one probe."""
    d = SCRATCH / name
    d.mkdir(parents=True, exist_ok=True)
    return pathlib.Path(tempfile.mkdtemp(prefix=f'{name}_', dir=str(d)))


# The post-processing slice's spelling of the same thing.
def probe_dir(name):
    return live_dir(name)


def make_session(name='probe', *, home=False, settings_file=None, plugins=None, **overrides):
    """A headless simulated session, built the way an L2 caller builds one.

    `settings_file` is the file the session saves its settings to (None
    saves nothing) and `plugins` the plugins to load (None loads none), each
    as `ScopeSession.create` takes it.

    `home` runs `ScopeSession.startup_motion()`, the one bring-up
    seam, and waits for the queued home to drain. Without it every protocol
    move is refused with `AxisStateUnknownError` and the run dies at
    `position_lost`, so a protocol probe MUST ask for it.
    """
    from _lumascope.modules.scope_session import ScopeSession

    from tests.settings_fixtures import complete_settings

    _refuse_hardware()
    live = live_dir(name)
    session = ScopeSession.create(
        complete_settings(live_folder=str(live), **overrides),
        simulate=True,
        settings_file=settings_file,
        plugins=plugins,
    )
    if home:
        session.startup_motion()
        deadline = time.monotonic() + 60
        while time.monotonic() < deadline and session.scope.motion.axes_without_position.keys() - {
            'T'
        }:
            time.sleep(0.25)
    return session, live


def new_session(**overrides):
    """The session alone, for a probe that does not need its live_folder."""
    session, _live = make_session(**overrides)
    return session


def run(body):
    """Run a probe body against a fresh session and exit with its verdict."""
    session = new_session()
    try:
        body(session)
    except BaseException:
        # A raise is a failed check, not only a crash: the traceback, then the
        # verdict it leaves.
        traceback.print_exc()
        check('probe completed without an unexpected raise', False)
    finally:
        with contextlib.suppress(BaseException):
            session.shutdown()
    sys.exit(report())


@contextlib.contextmanager
def headless_session(live_folder, acquiring=('BF', LED0), **extra):
    """A homed session with its executors up and a protocol runner attached."""
    import _lumascope.modules.common_utils as common_utils
    from _lumascope.modules.scope_session import ScopeSession

    from tests.scope_fakes import TEST_TURRET_OBJECTIVES, home_sim_scope
    from tests.settings_fixtures import complete_settings, offered_by

    _refuse_hardware()
    overrides = {'live_folder': str(live_folder), 'stage_offset': {'x': 0.0, 'y': 0.0}}
    for layer in common_utils.get_channels():
        overrides[layer] = offered_by(
            layer,
            {
                # 'image' / 'none' is the stored vocabulary; a bool reads as 'off'.
                'acquire': 'image' if layer in acquiring else None,
                'composite_brightness_threshold_pct': 25,
            },
        )
    overrides['turret_objectives'] = dict(TEST_TURRET_OBJECTIVES)
    overrides.update(extra)

    session = ScopeSession.create(complete_settings(**overrides), simulate=True)
    scope = session.scope
    scope._led_driver.set_timing_mode('fast')
    scope._motion_driver.set_timing_mode('fast')
    scope._camera_driver.set_timing_mode('fast')
    home_sim_scope(scope)
    runner = session.protocol_runner
    try:
        yield session, runner
    finally:
        session.shutdown()


@contextlib.contextmanager
def hardware_session(
    objective=None,
    needs=(),
    before_startup_motion=None,
    home=True,
    installation=None,
    plugins=None,
):
    """The scope connected to this machine, brought up the way any script does.

    `needs`, the `Board`s the probe measures, is checked against the scope's
    `unconnected_parts` once it is up: a part it needs that is not
    connected is refused by name, so a camera probe on a desk with no
    camera says so instead of failing on the camera's absent limits. A part
    the probe does not name may be missing: a camera probe runs on a camera
    with no scope around it.

    `objective`, a catalogue key, is selected after bring-up and before the
    objective is asked about: on a turret scope that turns the turret to the
    one slot a person assigned it (`select_objective`), so a probe on another
    slot's glass is not stopped by slot 1's. It assigns nothing. A probe that
    names one is a probe whose result the optics shape, and an objective
    nobody has confirmed stops it. A probe that names none is one whose
    result they do not shape: it runs on the objective as it stands, states
    it as the `objective` figure, and confirms nothing. Unconfirmed, the
    objective is unknown, and a capture is refused for it
    (`ObjectiveUnknownError`, `'objective_not_confirmed'` or `'slot_unassigned'`).

    `before_startup_motion` is called with the session once it is up and
    before anything has moved: a probe on a stage with something mounted
    homes Z there, ahead of the turret and the stage.

    `home=False` skips the startup motion, for a probe that moves nothing: no
    axis is homed, so a scope whose turret or stage must not move can run it.

    `installation` is a folder the probe copied this installation's `data`
    into, for a probe of what a saved setting does at the next start: the
    settings are read from the copy and saved to it, as the app does with
    its own, and this installation's file stays as it is.

    `plugins` names the plugins to load, as `ScopeSession.create` takes it;
    None loads none.

    Only under `--hardware`. The settings are the installation's own
    `current.json`, read from the root the app reads: a root without one is
    refused, because the shipped template would configure a scope that is not
    the one on the desk. Bring-up is the one host bring-up,
    `startup_motion`, which returns once the stage has homed; a
    scope with no motor board comes straight up. The harness never tells the
    scope what is in the light path. Nothing here saves to that file, and it
    is checked unchanged at the end.
    """
    if not HARDWARE:
        print(f'REFUSED: hardware_session() is the --hardware door; {PROBE} was run without it.')
        sys.exit(2)

    from _lumascope.modules.path_utils import get_source_root
    from _lumascope.modules.scope_session import ScopeSession

    root = get_source_root()
    current = root / 'data' / 'current.json'
    if not current.is_file():
        print(
            f'REFUSED: no {current} -- the session would come up on the shipped template, '
            'not this installation. Start LumaViewPro once on this machine first.',
            flush=True,
        )
        sys.exit(2)
    stamp = current.stat().st_mtime_ns
    print(f'SETTINGS: {current}', flush=True)
    print(
        (
            'BRING-UP: homes the stage and turns the turret to slot 1; a layer with autofocus on '
            'moves Z during a run. '
            if home
            else 'BRING-UP: nothing is homed. '
        )
        + 'Close LumaViewPro first: it holds the camera.',
        flush=True,
    )

    if installation is None:
        session = ScopeSession.create(
            ScopeSession.load_user_settings(str(root)),
            installation_path=str(root),
            plugins=plugins,
        )
    else:
        session = ScopeSession.create(
            ScopeSession.load_user_settings(str(installation)),
            installation_path=str(installation),
            settings_file=ScopeSession.user_settings_file(str(installation)),
            plugins=plugins,
        )
    try:
        if before_startup_motion is not None:
            before_startup_motion(session)
        if home:
            session.startup_motion()
        scope = session.scope
        IDENTITY.update(
            model=scope.channel_identity.model,
            motor=scope.diagnostics.motor_info.to_dict(),
            camera={
                'model': scope.capabilities.camera_model,
                'serial': scope.capabilities.camera_serial_number,
                'tick_hz': scope.capabilities.camera_timestamp_tick_hz,
            },
        )
        print(f'SCOPE: {IDENTITY}', flush=True)
        missing = [part for part in scope.unconnected_parts if part in needs]
        if missing:
            print(
                f'REFUSED: {PROBE} needs the {" and the ".join(p.noun for p in missing)}, '
                f'not connected. Connect {"it" if len(missing) == 1 else "them"} '
                'and run the probe again.',
                flush=True,
            )
            sys.exit(2)
        if objective is not None:
            session.select_objective(objective)
        question = session.objective_question
        if question is not None and objective is None:
            figure(
                'objective',
                {
                    'id': scope.runtime_state.get_current_objective_id(),
                    'confirmed': False,
                    'why': f'{PROBE} names no objective: its result does not depend on it',
                },
            )
        elif question is not None:
            print(
                f'STOPPED: the objective is not confirmed ({question}). '
                'Confirm it in LumaViewPro, close it, and run the probe again.',
                flush=True,
            )
            sys.exit(2)
        runner = session.protocol_runner
        yield session, runner
    finally:
        with contextlib.suppress(BaseException):
            session.shutdown()
        check("the installation's current.json is unchanged", current.stat().st_mtime_ns == stamp)
