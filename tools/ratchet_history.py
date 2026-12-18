# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""Measure the architecture ratchets across history.

A ratchet tells you today's count beside its pin. It cannot tell you whether
the number is falling because the migration is working, flat because nothing
is migrating, or flat because the instrument cannot see the work. This walks
the trunk and measures each sampled tree, so a trend can be read instead of
guessed.

METHOD, and it is the whole point: the instrument is held fixed and the code
varies. Every tree is measured with the detector functions as they exist in
the WORKING COPY, never with that commit's own guard file. Measuring each
tree with its contemporary guard would vary the instrument and the subject
together, and no two numbers in the series would be comparable. It also lets
a detector added today be run backwards over trees that predate it, which is
usually the interesting question.

The detectors are imported from the guard module rather than restated, so a
series can never drift from what the test suite actually enforces.

A detector that cannot run against an old tree -- a file it reads did not
exist yet -- records None and prints `n/a`. It must never record 0: a missing
file reading as "zero violations" is the plausible-wrong-value failure the
ratchets exist to catch, and it would show up as the migration's best week.

Reading a series:

  A count can fall because logic moved, or because the file holding it was
  deleted, or because the program shrank. The size columns are printed for
  that reason -- a fall alongside a matching fall in lines is not progress.

Usage:
    python3 tools/ratchet_history.py --since 2026-06-22
    python3 tools/ratchet_history.py --since 2026-01-01 --every 14 --json out.json
"""

from __future__ import annotations

import argparse
import contextlib
import datetime as _dt
import json
import pathlib
import shutil
import subprocess
import sys
import tempfile

REPO = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
# This checkout's own API, whatever lumascope.pth the interpreter holds.
sys.path.insert(0, str(REPO / 'src'))

from tests import ast_seams as _seams
from tests.guards import test_a_scope_is_the_simulator_not_a_stand_in as _stand_ins
from tests.guards import test_architecture_fixes as _guards
from tests.guards import test_source_pin_ratchet as _source_pins


def _scope_stand_in_counts():
    """{'tests': scope-shaped stand-ins with no by-design mark}, the allowlist's count."""
    return {'tests': len(_stand_ins._entries_with_a_site())}


# (column label, detector). Each returns a dict whose values are summed.
# The two test ratchets read the tree as the GUI ones do, by AST, so they
# run against any sampled tree. The REST untyped-places ratchet and the
# simulator-only-names ratchets are not here: each imports the tree's own
# code (the served app; the driver classes), and an old tree's code cannot
# be imported beside today's, so their history is read from pytest logs.
DETECTORS = (
    ('answers below API', _guards._ui_answerer_call_counts),
    ('private reaches', _guards._ui_private_reach_counts),
    ('except handlers', _guards._ui_except_counts),
    ('orchestration', _guards._gui_orchestration_counts),
    ('_app_ctx reads', _guards._modules_context_read_counts),
    ('.ids[ reads', _guards._modules_widget_read_counts),
    ('fragile src pins', _source_pins._fragile_pin_counts),
    ('scope stand-ins', _scope_stand_in_counts),
)

# Every module whose repository root a measurement points at the sampled
# tree. The GUI guard keeps a str; the AST seams and the guards that import
# their root from it keep a Path, each as its own module-level name bound at
# import, so each is redirected by name.
ROOTS = (
    (_guards, 'REPO_ROOT', str),
    (_seams, 'REPO_ROOT', pathlib.Path),
    (_source_pins, 'REPO_ROOT', pathlib.Path),
    (_stand_ins, 'REPO_ROOT', pathlib.Path),
)


def _git(*args, cwd=REPO):
    return subprocess.run(
        ['git', *args], cwd=str(cwd), capture_output=True, text=True, check=True
    ).stdout.strip()


def sample_points(since, until, every_days, branch):
    """One commit per interval: the last commit on or before each boundary.

    The walk follows the branch's first-parent line, so a point is a tree the
    branch itself held: on rebased or merged history the newest commit by
    date can sit on a side line the branch reached only later.

    Returns [(iso date, sha)]. A boundary with no commit at or before it is
    skipped; a boundary whose commit repeats the previous one is dropped, so
    a quiet fortnight yields one point rather than two identical ones.
    """
    start = _dt.date.fromisoformat(since)
    end = _dt.date.fromisoformat(until) if until else _dt.date.today()
    points, seen = [], set()
    day = start
    while day <= end:
        sha = subprocess.run(
            ['git', 'rev-list', '-1', '--first-parent', f'--before={day} 23:59:59', branch],
            cwd=str(REPO),
            capture_output=True,
            text=True,
        ).stdout.strip()
        if sha and sha not in seen:
            seen.add(sha)
            points.append((day.isoformat(), sha[:8]))
        day += _dt.timedelta(days=every_days)
    return points


# (folder, files column, lines column): the size denominators, read by
# SIZE_COLUMNS and `render`. The column keys are spelled out rather than
# built from the folder, so a folder that moves keeps its columns' names and
# a series spanning the move stays one series.
SIZE_FOLDERS = (
    ('ui', 'ui_files', 'ui_lines'),
    ('src/_lumascope/modules', 'modules_files', 'modules_lines'),
    ('tests', 'tests_files', 'tests_lines'),
)


def _file_count(folder):
    def count():
        return dict.fromkeys(_seams.tracked_files((folder,)), 1)

    return count


def _line_count(folder):
    def count():
        return {
            rel: len((_seams.REPO_ROOT / rel).read_text(errors='replace').splitlines())
            for rel in _seams.tracked_files((folder,))
        }

    return count


# The size cells, each shaped as a detector and measured as one, so a folder
# the sampled tree lacks records None naming it, as a detector's missing
# folder does: counted as 0 lines it would read as a folder emptied.
SIZE_COLUMNS = tuple(
    column
    for folder, files_key, lines_key in SIZE_FOLDERS
    for column in ((files_key, _file_count(folder)), (lines_key, _line_count(folder)))
)


def measure_tree(worktree):
    """Run every detector against `worktree`, today's instrument throughout.

    The redirection is undone before returning. The detectors read their
    module's `REPO_ROOT` at call time (ROOTS), which is what lets one
    instrument be pointed at many trees -- and those globals belong to
    modules the test suite also imports, so leaving one redirected would
    make every guard in the same process measure whichever tree was
    sampled last.
    """
    row = {}
    previous = [(module, name, getattr(module, name)) for module, name, _kind in ROOTS]
    for module, name, kind in ROOTS:
        setattr(module, name, kind(worktree))
    try:
        for label, fn in (*DETECTORS, *SIZE_COLUMNS):
            try:
                row[label] = sum(fn().values())
            except Exception as exc:
                row[label] = None
                row[f'{label} (why)'] = f'{type(exc).__name__}: {exc}'[:150]
    finally:
        for module, name, value in previous:
            setattr(module, name, value)
    return row


# (old path, new path): a folder the code has moved. A sampled tree that
# tracks the old path, and nothing under the new, has the old path moved to
# the new before it is measured, whenever the instrument (REPO) itself
# tracks the new path, so a tree from before a move is measured in the
# layout today's detectors read and the two sides of the move compare.
# Read from the two trees, not from a commit id: until the move lands the
# instrument tracks nothing under the new path and nothing moves.
LAYOUT_MOVES = (('modules', 'src/_lumascope/modules'),)


def _tracks(root, folder):
    return bool(_seams.tracked_files(pattern=f'{folder}/**', root=root))


def _bring_to_instrument_layout(tree):
    """Move each LAYOUT_MOVES old path to its new one in `tree`'s index and
    disk, creating every folder above the new path; returns the moves made."""
    moved = []
    for old, new in LAYOUT_MOVES:
        if _tracks(REPO, new) and _tracks(tree, old) and not _tracks(tree, new):
            pathlib.Path(tree, new).parent.mkdir(parents=True, exist_ok=True)
            _git('mv', old, new, cwd=tree)
            moved.append(f'{old} -> {new}')
    return moved


def run(points, branch, repo=REPO):
    """Measure each (date, sha) of `repo`'s `branch` with this checkout's
    instrument. The scratch worktree is reset before each checkout, so a
    move made in one sample is never carried into the next."""
    worktree = pathlib.Path(tempfile.mkdtemp(prefix='ratchet_history_'))
    rows = []
    try:
        _git('worktree', 'add', '-q', '--detach', str(worktree), branch, cwd=repo)
        for date, sha in points:
            _git('reset', '--hard', '-q', cwd=worktree)
            _git('checkout', '--detach', '-q', sha, cwd=worktree)
            moved = _bring_to_instrument_layout(worktree)
            rows.append({'date': date, 'sha': sha, 'layout moved': moved, **measure_tree(worktree)})
            print(f'  measured {date} {sha}', file=sys.stderr, flush=True)
    finally:
        with contextlib.suppress(Exception):
            _git('worktree', 'remove', '--force', str(worktree), cwd=repo)
        shutil.rmtree(worktree, ignore_errors=True)
    return rows


def render(rows):
    labels = [lab for lab, _ in DETECTORS]
    width = max(len(lab) for lab in labels) + 2
    head = f'{"date":<12}{"sha":<10}' + ''.join(f'{lab:>{width}}' for lab in labels)
    lines = [head, '-' * len(head)]
    for r in rows:
        cells = ''.join(f'{("n/a" if r.get(lab) is None else r[lab])!s:>{width}}' for lab in labels)
        lines.append(f'{r["date"]:<12}{r["sha"]:<10}{cells}')
    if len(rows) >= 2:
        first, last = rows[0], rows[-1]
        deltas = ''.join(
            f'{("n/a" if first.get(lab) is None or last.get(lab) is None else f"{last[lab] - first[lab]:+d}")!s:>{width}}'
            for lab in labels
        )
        lines += ['-' * len(head), f'{"net":<12}{"":<10}{deltas}']
        for folder, _files_key, lines_key in SIZE_FOLDERS:
            a, b = first.get(lines_key), last.get(lines_key)
            if a and b:
                lines.append(f'{folder}/ lines {a} -> {b}  ({(b / a - 1) * 100:+.0f}%)')
    return '\n'.join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--since', required=True, help='first sample date, YYYY-MM-DD')
    ap.add_argument('--until', default=None, help='last sample date (default: today)')
    ap.add_argument('--every', type=int, default=7, help='days between samples')
    ap.add_argument(
        '--branch', default='HEAD', help="branch to walk; default: this checkout's own line"
    )
    ap.add_argument('--json', default=None, help='also write the rows here')
    args = ap.parse_args(argv)

    points = sample_points(args.since, args.until, args.every, args.branch)
    if not points:
        print(f'no commits on {args.branch} in that range', file=sys.stderr)
        return 1
    print(f'measuring {len(points)} points on {args.branch}', file=sys.stderr)
    rows = run(points, args.branch)
    print(render(rows))
    if args.json:
        pathlib.Path(args.json).write_text(json.dumps(rows, indent=1), encoding='utf-8')
    return 0


if __name__ == '__main__':
    sys.exit(main())
