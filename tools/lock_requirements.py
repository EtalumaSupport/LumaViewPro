# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""Generate the requirements locks from the hand-written ``.in`` files.

Each ``requirements*.in`` states what LumaViewPro needs, each package at the
lowest version it accepts. Each ``requirements*.txt`` beside it is generated
here and states the exact version of every package an install of it puts in
place, the ones the named packages pull in included, for every platform and
supported Python from one resolve, so an install is the same on every machine
and every day until a commit changes the lock.

The three are resolved in order, each constrained to the one before: the app
lock, then the build lock to the app lock, then the dev lock to the build
lock. So the Windows build packs, and CI and a developer test, exactly the
versions a source install runs.

Without ``--upgrade`` a package keeps the version its lock already states
while its ``.in`` still allows it, so an edit to one line moves only what that
line needs. With ``--upgrade`` every package moves to its newest release the
``.in`` allows. Either way each version that moved is printed.

Usage:
    python tools/lock_requirements.py
    python tools/lock_requirements.py --upgrade
"""

from __future__ import annotations

import argparse
import pathlib
import subprocess
import sys

REPO = pathlib.Path(__file__).resolve().parent.parent

# The oldest Python LumaViewPro supports; the resolve is universal, so the lock
# also holds every newer supported Python and every platform.
PYTHON_VERSION = '3.12'

# (the hand-written file, its lock, the lock it is constrained to)
LOCKS = (
    ('requirements.in', 'requirements.txt', None),
    ('requirements-build.in', 'requirements-build.txt', 'requirements.txt'),
    ('requirements-dev.in', 'requirements-dev.txt', 'requirements-build.txt'),
)


def pins(path: pathlib.Path) -> dict[str, str]:
    """Each package a lock states, by name, with its exact version; empty for no file."""
    if not path.is_file():
        return {}
    found = {}
    for raw in path.read_text(encoding='utf-8').splitlines():
        line = raw.split('#', 1)[0].split(';', 1)[0].strip()
        if line:
            name, _, version = line.partition('==')
            found[name.strip().lower()] = version.strip()
    return found


def lock(source: str, output: str, constraint: str | None, *, upgrade: bool) -> list[str]:
    """Resolve ``source`` into ``output``; return each move, one line each.

    Raises:
        subprocess.CalledProcessError: The resolve failed; uv has printed why.
    """
    before = pins(REPO / output)
    command = [
        sys.executable,
        '-m',
        'uv',
        'pip',
        'compile',
        '--quiet',
        '--universal',
        '--python-version',
        PYTHON_VERSION,
        source,
        '-o',
        output,
    ]
    if constraint is not None:
        command += ['-c', constraint]
    if upgrade:
        command.append('--upgrade')
    # Run from the repo with relative paths, so the command in each lock's
    # header is the same on every machine.
    subprocess.run(command, cwd=REPO, check=True)
    after = pins(REPO / output)
    moves = []
    for name in sorted(before.keys() | after.keys()):
        old, new = before.get(name), after.get(name)
        if old != new:
            moves.append(f'{output}: {name} {old or "(none)"} -> {new or "(none)"}')
    return moves


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        '--upgrade',
        action='store_true',
        help='move every package to its newest release the .in files allow',
    )
    args = parser.parse_args(argv)
    for source, output, constraint in LOCKS:
        for move in lock(source, output, constraint, upgrade=args.upgrade):
            print(move)
    return 0


if __name__ == '__main__':
    sys.exit(main())
