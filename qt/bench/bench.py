# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""Run the GUI benchmark: each condition several times, alternated, each in an installation of its own.

    python -m qt.bench.bench --rounds=3 --seconds=60

from the checkout's root. The conditions:

- ``qt``: the Qt window (``lumaviewpro_qt.py``), maximized once started so
  it draws about the area the Kivy window's full screen does; its live view
  draws every frame the camera delivers (it reads no display cap).
- ``qtsmall``: the Qt window at the size it opens at.
- ``qtnoframes``: a diagnosis, not a GUI condition: the maximized Qt window
  with its live view frozen, so the window's cost without the per-frame
  upload and paint shows.
- ``kivy30``: the Kivy window at the shipped display cap, ``live_view_fps`` 30.
- ``kivymax``: the Kivy window uncapped, ``live_view_fps`` 0 (Max).
- ``headless``: the same session with no window, the floor both GUIs add to.
- ``bare``: the probe alone, once, the OS's timer slack.

Each run is a fresh installation (``qt.testing.make_installation``, plus the
Kivy window's files), on the simulated scope the template names, the shown
channel (BF) lit as the window's LED button lights it (Qt: ``--light``, the
request the button makes). A run waits up to ten minutes for the whole
machine's CPU busy to fall under ``--cpu-limit`` (percent, psutil's
system-wide figure), and one that starts over it is marked so; a run whose
median during its window was over it, or that measured nothing (no figures
written, or written incomplete), is run again once. ``plan.json`` records
each run's state and its redo's, and the table names every run it leaves
out, redid or started over the limit. Each run's figures, its raw samples
and any errors log are written under ``qt/bench/results/<stamp>/``, and a
picture of the window to ``qt/_shots/bench_<label>.png``; ``aggregate``
reads that folder.

``--real`` measures a real scope instead (no ``--simulate``): the installation
is this checkout itself, so its ``data/current.json`` names the scope; each
condition's settings are written into that file for its run, and the file is
put back as it was when the bench ends (see ``README.md``).
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import math
import os
import pathlib
import shutil
import subprocess
import sys
import time

import psutil

from qt.bench.probe import SETTLE_S
from qt.testing import REPO, Installation, make_installation
from tools.profiling.profile_session import tool_path

RESULTS = REPO / 'qt' / 'bench' / 'results'
SHOTS = REPO / 'qt' / '_shots'

# What the Kivy window needs beside what make_installation links: its own
# package and the files the launch reads, as the simulator recipe links them.
_KIVY_LINKED = (
    'ui',
    'tools',
    'scripts',
    'firmware',
    'docs',
    'tests',
    'requirements-dev.txt',
)
_KIVY_COPIED = ('lumaviewpro.py',)

CONDITIONS = {
    'qt': {'target': 'qt', 'settings': {}, 'probe': ['--maximize']},
    'qtsmall': {'target': 'qt', 'settings': {}},
    'qtnoframes': {'target': 'qt', 'settings': {}, 'probe': ['--maximize', '--frames-off']},
    'kivy30': {'target': 'kivy', 'settings': {'live_view_fps': 30}},
    'kivymax': {'target': 'kivy', 'settings': {'live_view_fps': 0}},
    'headless': {'target': 'headless', 'settings': {}},
    'bare': {'target': 'bare', 'settings': {}},
}
# Seconds past the window's end before the host closes itself, so the
# picture and the close are never inside the measured window.
_CLOSE_AFTER_S = 3.0
# The span the machine's CPU is read over before a run starts.
_QUIET_SAMPLE_S = 5.0
# How long a host asked to stop has before it is killed.
_END_GRACE_S = 10.0
# py-spy's rate, W3c's.
PY_SPY_RATE_HZ = 100
# What ``--py-spy`` with no path asks for: the py-spy of the dev requirements.
PY_SPY = 'py-spy'


def installation_for(condition: str) -> Installation:
    """A fresh installation for ``condition``: ``make_installation``'s, with what Kivy's launch needs beside it and the condition's settings."""
    installation = make_installation(prefix=f'lvp_bench_{condition}_')
    for name in _KIVY_LINKED:
        if (REPO / name).exists():
            (installation.root / name).symlink_to(REPO / name)
    for name in _KIVY_COPIED:
        shutil.copy2(REPO / name, installation.root / name)
    settings_path = installation.root / 'data' / 'settings.json'
    settings = json.loads(settings_path.read_text(encoding='utf-8'))
    settings.update(CONDITIONS[condition]['settings'])
    settings_path.write_text(json.dumps(settings, indent=2), encoding='utf-8')
    return installation


def _qt_tree() -> dict:
    """The Qt window's code as the run found it: its panels and a digest of its ``qt/`` files.

    Other work changes the Qt window between runs; two runs with one digest
    ran the same ``qt/`` code (the API under ``src/`` is not digested).
    """
    digest = hashlib.sha256()
    for path in sorted((REPO / 'qt').rglob('*.py')):
        # Judged inside the repository, so a checkout under a folder named
        # bench or tests still digests its window.
        relative = path.relative_to(REPO)
        if 'bench' in relative.parts or 'tests' in relative.parts:
            continue
        digest.update(relative.as_posix().encode())
        digest.update(path.read_bytes())
    registry = (REPO / 'qt' / 'panels' / 'registry.py').read_text(encoding='utf-8')
    panels = [
        line.strip().strip("',")
        for line in registry.splitlines()
        if line.strip().startswith("'qt.panels.")
    ]
    return {'sha256': digest.hexdigest()[:12], 'panels': panels}


def _set_live_settings(values: dict) -> None:
    """Put a condition's settings into this checkout's live settings, for a real-scope run."""
    path = REPO / 'data' / 'current.json'
    settings = json.loads(path.read_text(encoding='utf-8'))
    settings.update(values)
    path.write_text(json.dumps(settings, indent=2), encoding='utf-8')


def _host_flags(
    condition: str, root: pathlib.Path, seconds: float, shot: pathlib.Path, real: bool
) -> list[str]:
    target = CONDITIONS[condition]['target']
    simulate = [] if real else ['--simulate']
    close_after = SETTLE_S + seconds + _CLOSE_AFTER_S
    if target == 'qt':
        return [
            *simulate,
            '--no-engineering',
            '--light',
            f'--quit-after={close_after:g}',
            f'--screenshot={shot}',
        ]
    if target == 'kivy':
        walk = root / 'bench_walk.json'
        walk.write_text(
            json.dumps(
                [
                    {
                        'do': 'press',
                        'path': 'ChannelDrawer[channel=BF]/control/enable_led_btn',
                        'settle_s': close_after,
                        'note': 'the shown channel lit, as the Qt window lights it; the window is measured meanwhile',
                    },
                    {'do': 'shot', 'name': shot.stem},
                    {'do': 'quit'},
                ]
            ),
            encoding='utf-8',
        )
        return [*simulate, '--no-engineering', f'--walk={walk}']
    return simulate


def _wait_for_quiet(limit: float, most_s: float) -> float:
    """Wait until the machine's CPU busy over ``_QUIET_SAMPLE_S`` is under ``limit`` percent, at most ``most_s``; the figure then."""
    deadline = time.monotonic() + most_s
    busy = psutil.cpu_percent(interval=_QUIET_SAMPLE_S)
    while busy >= limit and time.monotonic() < deadline:
        print(f'  CPU {busy:.0f} % >= {limit:g} %, waiting', flush=True)
        time.sleep(10)
        busy = psutil.cpu_percent(interval=_QUIET_SAMPLE_S)
    return busy


def py_spy_program(asked: str | None) -> str | None:
    """The py-spy a run is sampled with: the path asked for, or this Python's own; None samples nothing."""
    return tool_path(PY_SPY) if asked == PY_SPY else asked


def _sample_the_window(
    py_spy: str, host: subprocess.Popen, out: pathlib.Path, sample: pathlib.Path, seconds: float
) -> int | None:
    """Run ``py-spy record --gil --native --threads`` on the host over the probe's window, as W3c ran it.

    The probe marks the window's opening with ``<out>.open``, which holds
    the PID of the process it measures: ``host``'s own PID is a launcher's
    when a Windows venv's Python started it. The sampler starts then and
    runs for the window's length. py-spy pauses the process for each sample,
    so a sampled run's latency figures are perturbed; it is a run of its
    own, never one of the latency runs. Returns py-spy's return code, or
    None when the host ended before its window opened and nothing was
    sampled.
    """
    opened = out.with_suffix('.open')
    while not opened.exists():
        if host.poll() is not None:
            return None
        time.sleep(0.1)
    command = [
        py_spy,
        'record',
        '--gil',
        '--native',
        '--threads',
        '--pid',
        opened.read_text(encoding='utf-8'),
        '--format',
        'raw',
        '--rate',
        str(PY_SPY_RATE_HZ),
        '--duration',
        str(math.ceil(seconds)),
        '--output',
        str(sample),
    ]
    return subprocess.run(command, check=False).returncode


def _end(host: subprocess.Popen) -> None:
    """End a host still running: asked to stop, then killed after ``_END_GRACE_S``."""
    if host.poll() is not None:
        return
    host.terminate()
    try:
        host.wait(timeout=_END_GRACE_S)
    except subprocess.TimeoutExpired:
        host.kill()
        host.wait()


def run_one(
    condition: str,
    label: str,
    out_dir: pathlib.Path,
    seconds: float,
    real: bool,
    py_spy: str | None = None,
) -> dict:
    if real:
        installation = Installation(REPO)
        _set_live_settings(CONDITIONS[condition]['settings'])
    else:
        installation = installation_for(condition)
    root = installation.root
    out = out_dir / f'{label}.json'
    shot = (
        (SHOTS / f'bench_{label}.png')
        if CONDITIONS[condition]['target'] == 'qt'
        else (root / f'bench_{label}.png')
    )
    flags = _host_flags(condition, root, seconds, shot, real)
    command = [
        sys.executable,
        '-m',
        'qt.bench.run_target',
        f'--target={CONDITIONS[condition]["target"]}',
        f'--seconds={seconds:g}',
        f'--out={out}',
        *CONDITIONS[condition].get('probe', []),
        '--',
        *flags,
    ]
    qt_tree = _qt_tree()
    environment = dict(os.environ)
    environment.pop('PYTHONPATH', None)
    began = time.monotonic()
    stdout_path = out_dir / f'{label}.stdout.txt'
    sample = out_dir / f'{label}.pyspy.txt'
    host = None
    # A real scope's checkout logs every session to one file; the run's
    # errors are those written after its host starts.
    errors_from = installation.errors_log_size()
    # Whatever ends the run (a host past its time, a sampler that cannot
    # start), the host is ended and its files removed here, before the
    # bench's own end puts a real scope's settings back.
    try:
        with stdout_path.open('w', encoding='utf-8') as stdout:
            host = subprocess.Popen(
                command, cwd=root, env=environment, stdout=stdout, stderr=subprocess.STDOUT
            )
            sampler_returncode = (
                _sample_the_window(py_spy, host, out, sample, seconds)
                if py_spy is not None
                else None
            )
            returncode = host.wait(timeout=seconds + 300)
        wall = time.monotonic() - began
        errors = installation.errors_log(since=errors_from)
        if errors:
            (out_dir / f'{label}.errors.log').write_text(errors, encoding='utf-8')
        if shot.parent == root and shot.exists():
            (shutil.move if real else shutil.copy2)(shot, SHOTS / shot.name)
        if not real and installation.log_dir.is_dir():
            shutil.copytree(installation.log_dir, out_dir / f'{label}_logs', dirs_exist_ok=True)
    finally:
        if host is not None:
            _end(host)
        if real:
            (root / 'bench_walk.json').unlink(missing_ok=True)
        else:
            installation.remove()
        out.with_suffix('.open').unlink(missing_ok=True)
    figures = json.loads(out.read_text(encoding='utf-8')) if out.exists() else {'missing': True}
    figures['condition'] = condition
    figures['returncode'] = returncode
    figures['wall_s'] = round(wall, 1)
    # A sampled run says what its sampler did: py-spy can fail to attach
    # (no root on the Mac) and leave no sample.
    figures['py_spy'] = (
        {'returncode': sampler_returncode, 'sample': sample.exists()}
        if py_spy is not None
        else None
    )
    figures['qt_tree'] = qt_tree
    out.write_text(json.dumps(figures, indent=2), encoding='utf-8')
    return figures


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(prog='qt.bench.bench', description=__doc__.splitlines()[0])
    parser.add_argument('--rounds', type=int, default=3)
    parser.add_argument('--seconds', type=float, default=60.0)
    parser.add_argument('--conditions', default='qt,kivy30,qtsmall,kivymax,headless')
    parser.add_argument('--bare', action='store_true', help='also run the probe alone once, first')
    parser.add_argument(
        '--cpu-limit',
        type=float,
        default=50.0,
        help='the whole machine CPU busy, in percent, over which a run waits or is run again',
    )
    parser.add_argument(
        '--real', action='store_true', help='a real scope: this checkout, no --simulate'
    )
    parser.add_argument('--out', help='the results folder; default qt/bench/results/<stamp>')
    parser.add_argument(
        '--py-spy',
        nargs='?',
        const=PY_SPY,
        help="sample each run with py-spy --gil --native over its window (the py-spy executable; default this Python's own)",
    )
    arguments = parser.parse_args(argv)
    arguments.py_spy = py_spy_program(arguments.py_spy)

    conditions = arguments.conditions.split(',')
    out_dir = (
        pathlib.Path(arguments.out)
        if arguments.out
        else RESULTS / datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    SHOTS.mkdir(parents=True, exist_ok=True)
    plan = [('bare', 'bare_r1')] if arguments.bare else []
    for number in range(1, arguments.rounds + 1):
        order = conditions if number % 2 else list(reversed(conditions))
        plan.extend((condition, f'{condition}_r{number}') for condition in order)

    record = {
        'started': datetime.datetime.now().isoformat(timespec='seconds'),
        'cpu_count': os.cpu_count(),
        'cpu_limit': arguments.cpu_limit,
        'runs': [],
    }
    live_settings = REPO / 'data' / 'current.json'
    kept = live_settings.read_bytes() if arguments.real else None
    try:
        _run_plan(plan, out_dir, record, arguments)
    finally:
        # A real-scope bench puts each condition's settings into the live
        # file; the file is as it was before the bench once it ends.
        if kept is not None:
            live_settings.write_bytes(kept)
    print(out_dir)
    return 0


def run_state(figures: dict, cpu_before: float, cpu_limit: float) -> dict:
    """One run's state as ``plan.json`` records it: how it started and whether it measured."""
    return {
        'cpu_before': round(cpu_before, 1),
        'started_over_limit': cpu_before >= cpu_limit,
        'returncode': figures['returncode'],
        'busy': (figures.get('system_cpu_percent') or {}).get('p50', 0) >= cpu_limit,
        'missing': bool(figures.get('missing')),
        'incomplete': figures.get('incomplete'),
    }


def needs_redo(state: dict) -> bool:
    return state['busy'] or state['missing'] or bool(state['incomplete'])


def _run_plan(plan: list[tuple[str, str]], out_dir: pathlib.Path, record: dict, arguments) -> None:
    for condition, label in plan:
        busy = _wait_for_quiet(arguments.cpu_limit, 600)
        print(f'{label}: CPU before {busy:.0f} %', flush=True)
        figures = run_one(
            condition, label, out_dir, arguments.seconds, arguments.real, arguments.py_spy
        )
        state = run_state(figures, busy, arguments.cpu_limit)
        entry = {'label': label, **state, 'redone': None}
        if needs_redo(state):
            print(f'  {label}: {state} - running it again', flush=True)
            for path in out_dir.glob(f'{label}*'):
                target = path.with_name(path.name.replace(label, f'{label}_discarded', 1))
                path.rename(target)
            busy = _wait_for_quiet(arguments.cpu_limit, 600)
            figures = run_one(
                condition, label, out_dir, arguments.seconds, arguments.real, arguments.py_spy
            )
            # The redo's own state: a redo that measured nothing is left
            # out by the aggregate, which reads it here and in its figures.
            entry['redone'] = run_state(figures, busy, arguments.cpu_limit)
        print(
            f'  {label}: rc={figures["returncode"]} cam={figures.get("camera_fps")} disp={figures.get("display_fps")} '
            f'gil={figures.get("gil_late_ms")} f2s={figures.get("frame_to_screen_ms")} in={figures.get("input_ms")}',
            flush=True,
        )
        record['runs'].append(entry)
        (out_dir / 'plan.json').write_text(json.dumps(record, indent=2), encoding='utf-8')


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
