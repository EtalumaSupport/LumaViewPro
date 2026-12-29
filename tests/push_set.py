"""What a plain run in a development tree leaves out, and what it takes back.

A run that names no test (no target, or ``tests/`` alone, and no ``-m`` or
``-k``) leaves out the tests marked ``slow`` and ``needs_display``: it is what
a session runs before a push, and GitHub runs every test at every push
(``.github/workflows/tests.yml``). It takes back the slow ones that belong to
the tree's change, which is every file that differs from where the tree left
the trunk, committed or not:

- a test in a file the change touches, or a case whose parameter is such a
  file (a capability probe is one);
- every Qt test, when the change touches the Qt window or the startup
  window it shows a refusal in.

A window test is not taken back, so a push opens no window. Nothing is left
out of a tree that cannot say what its change is (no git, or not exactly one
trunk on origin), nor of a release's, whose version never ends in ``-dev``: a
release ships on every test. ``--every-test`` leaves nothing out anywhere.

Registered by ``tests/conftest.py``; a plugin of its own so a ``pytester``
run can load it alone.
"""

import collections
import pathlib
import subprocess

import pytest

_LEFT_OUT = ('slow', 'needs_display')

# The files the tree's change touches; None where the run leaves nothing out.
_CHANGE = pytest.StashKey[list[str] | None]()
# How many tests were left out, and how many each rule took back.
_COUNTS = pytest.StashKey[tuple[int, dict[str, int]]]()


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        '--every-test',
        action='store_true',
        help='Leave out neither the slow tests nor the window tests.',
    )


def pytest_configure(config: pytest.Config) -> None:
    # Read once, by the controller: a fetch while the workers start would
    # otherwise give two of them different tests.
    worker = getattr(config, 'workerinput', None)
    config.stash[_CHANGE] = _change(config) if worker is None else worker['change']


@pytest.hookimpl(optionalhook=True)
def pytest_configure_node(node) -> None:
    node.workerinput['change'] = node.config.stash[_CHANGE]


def _change(config: pytest.Config) -> list[str] | None:
    root = config.rootpath
    option = config.option
    names_no_test = config.args_source is pytest.Config.ArgsSource.TESTPATHS or [
        arg.rstrip('/') for arg in config.args
    ] == ['tests']
    if option.every_test or option.markexpr or option.keyword or not names_no_test:
        return None
    if not (root / 'version.txt').read_text(encoding='utf-8').split('\n')[0].endswith('-dev'):
        return None
    try:
        trunks = _git(root, 'for-each-ref', '--format=%(refname)', 'refs/remotes/origin/dev/')
        if len(trunks) != 1:
            return None
        (left_at,) = _git(root, 'merge-base', 'HEAD', trunks[0])
        return _git(root, 'diff', '--name-only', left_at)
    except (OSError, subprocess.CalledProcessError):
        return None


def _git(root: pathlib.Path, *args: str) -> list[str]:
    return subprocess.run(
        ['git', *args], cwd=root, capture_output=True, text=True, check=True
    ).stdout.splitlines()


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    change = config.stash[_CHANGE]
    if change is None:
        return
    kept, left_out = [], []
    taken_back = collections.Counter()
    for item in items:
        if not any(item.get_closest_marker(mark) for mark in _LEFT_OUT):
            kept.append(item)
        elif rule := _belongs_by(item, config.rootpath, change):
            taken_back[rule] += 1
            kept.append(item)
        else:
            left_out.append(item)
    config.hook.pytest_deselected(items=left_out)
    items[:] = kept
    config.stash[_COUNTS] = (len(left_out), dict(taken_back))


def _belongs_by(item: pytest.Item, root: pathlib.Path, change: list[str]) -> str | None:
    """The rule by which a test left out belongs to the change, or None."""
    if item.get_closest_marker('needs_display'):
        return None
    files = {root / name for name in change}
    cases = item.callspec.params.values() if hasattr(item, 'callspec') else ()
    if item.path in files or any(isinstance(c, pathlib.Path) and c in files for c in cases):
        return 'in a file it touches'
    touches_qt = any(
        name.startswith('qt/') or name in ('lumaviewpro_qt.py', 'startup_window.py')
        for name in change
    )
    if touches_qt and item.path.is_relative_to(root / 'qt' / 'tests'):
        return 'Qt'
    return None


def pytest_sessionfinish(session: pytest.Session) -> None:
    workeroutput = getattr(session.config, 'workeroutput', None)
    if workeroutput is not None:
        workeroutput['push_set'] = session.config.stash.get(_COUNTS, None)


@pytest.hookimpl(optionalhook=True)
def pytest_testnodedown(node, error) -> None:
    # Every worker collects the same tests, so any one's counts are the run's.
    counts = getattr(node, 'workeroutput', {}).get('push_set')
    if counts is not None:
        node.config.stash[_COUNTS] = counts


def pytest_terminal_summary(terminalreporter, config: pytest.Config) -> None:
    if _COUNTS not in config.stash:
        return
    left_out, taken_back = config.stash[_COUNTS]
    back = ', '.join(f'{n} {rule}' for rule, n in sorted(taken_back.items(), reverse=True))
    terminalreporter.line(
        f'left out {left_out} tests; taken back for this change: {back or "none"}. '
        '--every-test runs them all'
    )
