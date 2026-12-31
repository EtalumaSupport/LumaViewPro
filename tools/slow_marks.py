# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""Judge every ``slow`` mark by what deselecting the test saves.

A test is slow when it takes 1 s or more of its own, or needs a module or
class fixture that takes 1 s or more to build and tear down (an autouse
fixture excepted: it is built beside the test whether the test runs or not).
That is what a run saves by leaving the test out; a fixture's cost charged to
whichever test happens to build it first is not. For a guard
(``tests/guards/``) the line is 45 s: the guards find far more of the faults a
push brings for the time they take, and the runner that judges them takes
about four times as long over one as a development machine does. A marked test
keeps its mark down to half its line, so a test near the line is not marked one
night and unmarked the next.

The judge is the nightly's runner; a timing from a development machine reads,
it never decides.

METHOD. One run of the whole suite with each file whole on one worker
(``--dist loadfile``), every fixture of module, class, package or session
scope timed by itself, so its cost is never charged to the test whose setup
happened to build it. Load only makes a test slower, never faster, so that
run settles every test whose mark agrees with it; a file holding a test whose
mark does not is run again alone, one file at a time, and that run decides.
A test that did not pass every phase is not judged.

What ``--apply`` writes: a function's own ``@pytest.mark.slow``, added or
removed. Everything else it lists and leaves for a hand edit: a mark from a
module's or class's ``pytestmark`` or a parametrized case's ``marks=`` (a
module mark may hold a cost shared through a cache the fixture graph cannot
see), and a parametrized function whose cases are judged differently.

Usage:
    python tools/slow_marks.py measure --report slow_marks.json [--summary PATH] [-- -n logical]
    gh run download <run id> -n slow-marks-report
    python tools/slow_marks.py apply slow_marks.json
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import pathlib
import platform
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from dataclasses import dataclass, field

import pytest

REPO = pathlib.Path(__file__).resolve().parent.parent
LINE_S = 1.0
GUARD_LINE_S = 45.0
# The inner runs' records; set by `measure`, and the plugin records nothing
# without it.
RECORDS_ENV = 'LVP_SLOW_MARKS_RECORDS'
_SHARED_SCOPES = ('module', 'class', 'package', 'session')
_NEEDED_SCOPES = ('module', 'class')


# --- the plugin, loaded into each inner pytest process with -p tools.slow_marks


class _Recorder:
    """One process's records: each test's phases and every shared fixture's
    setup and teardown, charged to the test that was running."""

    def __init__(self, path: pathlib.Path) -> None:
        self._out = path.open('a', encoding='utf-8')
        self._current: str | None = None
        self._shared_s: dict[str, float] = defaultdict(float)
        self._teardown_started: dict[int, float] = {}

    def _write(self, record: dict) -> None:
        self._out.write(json.dumps(record) + '\n')
        self._out.flush()

    @pytest.hookimpl(wrapper=True)
    def pytest_runtest_protocol(self, item: pytest.Item, nextitem: pytest.Item | None):
        self._current = item.nodeid
        try:
            return (yield)
        finally:
            self._current = None

    @pytest.hookimpl(wrapper=True)
    def pytest_fixture_setup(self, fixturedef, request):
        # The fixtures it requests are built before this hook, so the time
        # here is this fixture's own.
        if fixturedef.scope not in _SHARED_SCOPES:
            return (yield)
        started = time.perf_counter()
        try:
            return (yield)
        finally:
            seconds = time.perf_counter() - started
            # Registered after the fixture's own teardown, so it runs first:
            # the start of the teardown pytest_fixture_post_finalizer ends.
            fixturedef.addfinalizer(
                lambda: self._teardown_started.__setitem__(id(fixturedef), time.perf_counter())
            )
            self._charge(fixturedef, request, 'setup', seconds)

    def pytest_fixture_post_finalizer(self, fixturedef, request) -> None:
        started = self._teardown_started.pop(id(fixturedef), None)
        if started is not None:
            self._charge(fixturedef, request, 'teardown', time.perf_counter() - started)

    def _charge(self, fixturedef, request, phase: str, seconds: float) -> None:
        if self._current is not None:
            self._shared_s[self._current] += seconds
        if fixturedef.scope in _NEEDED_SCOPES and not fixturedef._autouse:
            key = _fixture_key(request.node.nodeid, fixturedef.argname, request.param_index)
            self._write({'fixture': key, 'phase': phase, 'seconds': seconds})

    def pytest_runtest_logreport(self, report: pytest.TestReport) -> None:
        self._write(
            {
                'test': report.nodeid,
                'phase': report.when,
                'outcome': report.outcome,
                'seconds': report.duration,
            }
        )

    @pytest.hookimpl(trylast=True)
    def pytest_runtest_teardown(self, item: pytest.Item) -> None:
        self._write(
            {
                'test': item.nodeid,
                'needs': _needed_fixtures(item),
                'declared': _declared(item),
                'shared_seconds': self._shared_s.pop(item.nodeid, 0.0),
            }
        )


def _fixture_key(node_id: str, argname: str, param_index: int) -> str:
    return f'{node_id}::{argname}#{param_index}'


def _needed_fixtures(item: pytest.Item) -> list[str]:
    """The module and class fixtures, not autouse, the test needs, each the
    instance its parameters pick."""
    infos = getattr(item, '_fixtureinfo', None)
    if infos is None:
        return []
    indices = item.callspec.indices if hasattr(item, 'callspec') else {}
    needed = []
    for name in item.fixturenames:
        defs = infos.name2fixturedefs.get(name)
        if not defs:
            continue
        fixturedef = defs[-1]
        if fixturedef.scope not in _NEEDED_SCOPES or fixturedef._autouse:
            continue
        # A class fixture a module-level test needs is built once for the module.
        holder = (
            item.getparent(pytest.Class) if fixturedef.scope == 'class' else None
        ) or item.getparent(pytest.Module)
        needed.append(_fixture_key(holder.nodeid, name, indices.get(name, 0)))
    return needed


def _is_slow(mark) -> bool:
    return getattr(mark, 'name', None) == 'slow'


def _marks_of(obj) -> list:
    marks = getattr(obj, 'pytestmark', [])
    return marks if isinstance(marks, list) else [marks]


def _declared(item: pytest.Item) -> list[str]:
    """Where the test's slow mark is written: its function, its case, its
    class, its module."""
    where = []
    function = getattr(item, 'function', None)
    if any(_is_slow(m) for m in _marks_of(function)):
        where.append('function')
    if hasattr(item, 'callspec') and any(_is_slow(m) for m in item.callspec.marks):
        where.append('case')
    if any(_is_slow(m) for m in _marks_of(getattr(item, 'cls', None))):
        where.append('class')
    if any(_is_slow(m) for m in _marks_of(getattr(item, 'module', None))):
        where.append('module')
    return where


def pytest_configure(config: pytest.Config) -> None:
    folder = os.environ.get(RECORDS_ENV)
    # Under xdist the workers run the tests; the controller only relays them.
    controller = config.getoption('numprocesses', None) and not hasattr(config, 'workerinput')
    if folder and not controller:
        recorder = _Recorder(pathlib.Path(folder) / f'{os.getpid()}.jsonl')
        config.pluginmanager.register(recorder, 'slow_marks_recorder')


# --- the judge


@dataclass
class Verdict:
    slow: bool
    own_s: float
    fixture: str | None
    fixture_s: float
    declared: list[str]
    timed: str


@dataclass
class _Test:
    phases: dict[str, tuple[str, float]] = field(default_factory=dict)
    needs: list[str] = field(default_factory=list)
    declared: list[str] = field(default_factory=list)
    shared_s: float = 0.0


def read_records(folder: pathlib.Path) -> tuple[dict[str, _Test], dict[str, float]]:
    """Each test's record and each fixture's cost: its setup and teardown, the
    largest one build where a fixture is built more than once."""
    tests: dict[str, _Test] = defaultdict(_Test)
    builds: dict[str, list[float]] = defaultdict(list)
    for path in sorted(folder.glob('*.jsonl')):
        for line in path.read_text(encoding='utf-8').splitlines():
            record = json.loads(line)
            if 'fixture' in record:
                if record['phase'] == 'setup':
                    builds[record['fixture']].append(record['seconds'])
                else:
                    builds[record['fixture']][-1] += record['seconds']
            elif 'needs' in record:
                test = tests[record['test']]
                test.needs = record['needs']
                test.declared = record['declared']
                test.shared_s = record['shared_seconds']
            else:
                tests[record['test']].phases[record['phase']] = (
                    record['outcome'],
                    record['seconds'],
                )
    return dict(tests), {key: max(seconds) for key, seconds in builds.items()}


def _line_of(node_id: str, declared: list[str]) -> float:
    line = GUARD_LINE_S if node_id.startswith('tests/guards/') else LINE_S
    return line / 2 if declared else line


def judge(tests: dict[str, _Test], fixtures: dict[str, float], timed: str) -> dict[str, Verdict]:
    """The verdict on every test that passed each phase."""
    verdicts = {}
    for node_id, test in tests.items():
        phases = test.phases
        if [phases.get(p, ('', 0))[0] for p in ('setup', 'call', 'teardown')] != ['passed'] * 3:
            continue
        own = sum(seconds for _, seconds in phases.values()) - test.shared_s
        costliest = max(test.needs, key=lambda key: fixtures.get(key, 0.0), default=None)
        fixture_s = fixtures.get(costliest, 0.0) if costliest else 0.0
        line = _line_of(node_id, test.declared)
        verdicts[node_id] = Verdict(
            slow=own >= line or fixture_s >= line,
            own_s=round(own, 2),
            fixture=costliest if fixture_s >= line else None,
            fixture_s=round(fixture_s, 2),
            declared=test.declared,
            timed=timed,
        )
    return verdicts


def _run_pytest(args: list[str], folder: pathlib.Path) -> None:
    env = dict(os.environ, **{RECORDS_ENV: str(folder)})
    command = [sys.executable, '-m', 'pytest', '-p', 'tools.slow_marks', *args]
    print('+', ' '.join(command), flush=True)
    code = subprocess.run(command, cwd=REPO, env=env, check=False).returncode
    # 0 all passed, 1 some failed (those are not judged), 5 none collected.
    if code not in (0, 1, 5):
        raise SystemExit(f'pytest ended with exit code {code}: {" ".join(command)}')


def _file_of(node_id: str) -> str:
    return node_id.split('::', 1)[0]


def measure(pytest_args: list[str]) -> dict[str, Verdict]:
    with tempfile.TemporaryDirectory() as scratch:
        loaded = pathlib.Path(scratch, 'loaded')
        loaded.mkdir()
        _run_pytest(
            ['--every-test', '--dist', 'loadfile', '-p', 'no:cacheprovider', *pytest_args], loaded
        )
        verdicts = judge(*read_records(loaded), timed='loaded')
        again = sorted({_file_of(n) for n, v in verdicts.items() if v.slow != bool(v.declared)})
        print(f'{len(again)} files hold a test its mark disagrees with: each run again alone')
        for index, path in enumerate(again):
            alone = pathlib.Path(scratch, f'alone{index}')
            alone.mkdir()
            _run_pytest(['-n', '0', '-p', 'no:cacheprovider', path], alone)
            for node_id in [n for n in verdicts if _file_of(n) == path]:
                del verdicts[node_id]
            verdicts.update(judge(*read_records(alone), timed='alone'))
    return verdicts


# --- the comparison


def _function_of(node_id: str) -> str:
    return node_id.split('[', 1)[0]


def compare(verdicts: dict[str, Verdict]) -> dict[str, list[dict]]:
    """Each function whose mark disagrees with its verdict, and whether
    `apply` writes the change or lists it for a hand edit."""
    by_function: dict[str, list[tuple[str, Verdict]]] = defaultdict(list)
    for node_id, verdict in verdicts.items():
        by_function[_function_of(node_id)].append((node_id, verdict))
    changes: dict[str, list[dict]] = {'add': [], 'remove': [], 'left': []}
    for function, cases in sorted(by_function.items()):
        wrong = [(n, v) for n, v in cases if v.slow != bool(v.declared)]
        if not wrong:
            continue
        entry = {
            'test': function,
            'cases': [{'test': n, **_reason(v)} for n, v in wrong],
        }
        declared = {where for _, v in cases for where in v.declared}
        verdicts_differ = len({v.slow for _, v in cases}) > 1
        if verdicts_differ:
            changes['left'].append({**entry, 'why': 'its cases are judged differently'})
        elif declared - {'function'}:
            changes['left'].append({**entry, 'why': f'marked by its {", ".join(sorted(declared))}'})
        elif wrong[0][1].slow:
            changes['add'].append(entry)
        else:
            changes['remove'].append(entry)
    return changes


def _reason(verdict: Verdict) -> dict:
    reason = {'own_s': verdict.own_s, 'timed': verdict.timed}
    if verdict.fixture:
        reason.update(fixture=verdict.fixture, fixture_s=verdict.fixture_s)
    return reason


def _commit() -> str:
    return subprocess.run(
        ['git', 'rev-parse', 'HEAD'], cwd=REPO, capture_output=True, text=True, check=True
    ).stdout.strip()


def summary_markdown(report: dict) -> str:
    changes = report['changes']
    lines = [
        f'## Slow marks at `{report["commit"][:10]}` ({report["host"]})',
        '',
        f'{report["judged"]} tests judged; {len(changes["add"])} marks to add, '
        f'{len(changes["remove"])} to remove, {len(changes["left"])} for a hand edit.',
    ]
    for kind, heading in (('add', 'Add'), ('remove', 'Remove'), ('left', 'By hand')):
        if changes[kind]:
            lines += ['', f'### {heading}', '']
            for entry in changes[kind]:
                case = entry['cases'][0]
                why = f' -- {entry["why"]}' if 'why' in entry else ''
                cost = f'own {case["own_s"]} s ({case["timed"]})'
                if 'fixture' in case:
                    cost += f', needs `{case["fixture"]}` {case["fixture_s"]} s'
                lines.append(f'- `{entry["test"]}`: {cost}{why}')
    return '\n'.join(lines) + '\n'


# --- apply


def _locate(tree: ast.Module, qualname: list[str]):
    body = tree.body
    found = None
    for name in qualname:
        found = next(
            (
                n
                for n in body
                if isinstance(n, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef)
                and n.name == name
            ),
            None,
        )
        if found is None:
            return None
        body = found.body
    return found


def _slow_decorator(function) -> ast.expr | None:
    for decorator in function.decorator_list:
        if ast.unparse(decorator) == 'pytest.mark.slow':
            return decorator
    return None


def apply(report: dict, root: pathlib.Path = REPO) -> list[str]:
    """Write the report's adds and removes into the test files; return what
    could not be written, each with its reason."""
    by_file: dict[str, list[tuple[str, list[str]]]] = defaultdict(list)
    for kind in ('add', 'remove'):
        for entry in report['changes'][kind]:
            path, *qualname = entry['test'].split('::')
            by_file[path].append((kind, qualname))
    missed = []
    for path, edits in sorted(by_file.items()):
        file = root / path
        lines = file.read_text(encoding='utf-8').splitlines(keepends=True)
        tree = ast.parse(''.join(lines))
        # (line index, lines removed, lines inserted), applied from the bottom.
        splices = []
        for kind, qualname in edits:
            function = _locate(tree, qualname)
            if function is None:
                missed.append(f'{path}::{"::".join(qualname)}: not found in the file')
                continue
            decorator = _slow_decorator(function)
            if kind == 'remove' and decorator is not None:
                splices.append(
                    (decorator.lineno - 1, decorator.end_lineno - decorator.lineno + 1, [])
                )
            elif kind == 'add' and decorator is None:
                first = min([d.lineno for d in function.decorator_list] + [function.lineno])
                indent = ' ' * function.col_offset
                splices.append((first - 1, 0, [f'{indent}@pytest.mark.slow\n']))
        if any(kind == 'add' for kind, _ in edits) and not _imports_pytest(tree):
            splices.append(_pytest_import_splice(tree))
        for index, removed, inserted in sorted(splices, reverse=True):
            lines[index : index + removed] = inserted
        file.write_text(''.join(_without_an_unused_pytest_import(lines)), encoding='utf-8')
    return missed


# The checkout's own packages, the import block's last group.
_FIRST_PARTY = frozenset({'_lumascope', 'lumascope', 'qt', 'tests', 'tools'})


def _import_group(node: ast.Import | ast.ImportFrom) -> str:
    module = node.names[0].name if isinstance(node, ast.Import) else node.module or ''
    root = module.split('.')[0]
    if (isinstance(node, ast.ImportFrom) and node.level) or root in _FIRST_PARTY:
        return 'first'
    return 'stdlib' if root in sys.stdlib_module_names else 'third'


def _pytest_import_splice(tree: ast.Module) -> tuple[int, int, list[str]]:
    """Where ``import pytest`` goes in the file's import block: last in its
    third-party group; with none, a group of its own before the first-party
    imports, or after the standard library's."""
    imports = [n for n in tree.body if isinstance(n, ast.Import | ast.ImportFrom)]
    third = [n for n in imports if _import_group(n) == 'third']
    if third:
        return (third[-1].end_lineno, 0, ['import pytest\n'])
    first = [n for n in imports if _import_group(n) == 'first']
    if first:
        return (first[0].lineno - 1, 0, ['import pytest\n', '\n'])
    if imports:
        return (imports[-1].end_lineno, 0, ['\n', 'import pytest\n'])
    return (0, 0, ['import pytest\n', '\n'])


def _without_an_unused_pytest_import(lines: list[str]) -> list[str]:
    """The file's lines less its ``import pytest`` when a removed mark was
    its last use."""
    tree = ast.parse(''.join(lines))
    if any(isinstance(n, ast.Name) and n.id == 'pytest' for n in ast.walk(tree)):
        return lines
    imports = [
        n
        for n in tree.body
        if isinstance(n, ast.Import) and [(a.name, a.asname) for a in n.names] == [('pytest', None)]
    ]
    if not imports:
        return lines
    start, end = imports[0].lineno - 1, imports[0].end_lineno
    # An import alone between two blank lines takes one of them with it.
    if start > 0 and end < len(lines) and not lines[start - 1].strip() and not lines[end].strip():
        end += 1
    return lines[:start] + lines[end:]


def _imports_pytest(tree: ast.Module) -> bool:
    return any(
        isinstance(n, ast.Import) and any(a.name == 'pytest' and a.asname is None for a in n.names)
        for n in tree.body
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    sub = parser.add_subparsers(dest='command', required=True)
    run = sub.add_parser('measure', help='time the suite and judge every mark')
    run.add_argument('--report', type=pathlib.Path, required=True)
    run.add_argument('--summary', type=pathlib.Path, help='append the findings as markdown')
    run.add_argument('pytest_args', nargs='*', help='after --: passed to the loaded run')
    write = sub.add_parser('apply', help="write a report's adds and removes")
    write.add_argument('report', type=pathlib.Path)
    args = parser.parse_args(argv)

    if args.command == 'measure':
        verdicts = measure(args.pytest_args)
        report = {
            'commit': _commit(),
            'host': f'{platform.system()} {platform.machine()}, Python {platform.python_version()}',
            'judged': len(verdicts),
            'changes': compare(verdicts),
            'verdicts': {n: vars(v) for n, v in sorted(verdicts.items())},
        }
        args.report.write_text(json.dumps(report, indent=1), encoding='utf-8')
        text = summary_markdown(report)
        print(text)
        if args.summary:
            with args.summary.open('a', encoding='utf-8') as out:
                out.write(text)
        return 0

    report = json.loads(args.report.read_text(encoding='utf-8'))
    print(f'Report of {report["commit"][:10]} on {report["host"]}; this tree is {_commit()[:10]}')
    for line in apply(report):
        print('not written:', line)
    for entry in report['changes']['left']:
        print('by hand:', entry['test'], '--', entry['why'])
    return 0


if __name__ == '__main__':
    sys.exit(main())
