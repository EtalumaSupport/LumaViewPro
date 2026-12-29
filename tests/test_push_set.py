"""A plain run in a development tree leaves out the slow and the window tests,
and takes back the slow ones that belong to the tree's change
(``tests/push_set.py``)."""

import re
import subprocess

import pytest

_INI = """
[pytest]
testpaths = tests qt/tests
markers =
    slow: a long test
    needs_display: opens a window
"""

_THREE_KINDS = """
import pytest
def test_quick(): pass
@pytest.mark.slow
def test_slow(): pass
@pytest.mark.slow
@pytest.mark.needs_display
def test_slow_window(): pass
@pytest.mark.needs_display
def test_window(): pass
"""

_PROBES = """
import pathlib
import pytest
@pytest.mark.slow
@pytest.mark.parametrize(
    'probe', sorted(pathlib.Path(__file__).parent.glob('probes/*.py')), ids=lambda p: p.stem
)
def test_probe(probe): pass
"""

_QUICK = {
    'tests/test_a.py::test_quick',
    'tests/test_b.py::test_quick',
    'qt/tests/test_q.py::test_quick',
}
_EVERY = {
    f'{path}::{name}'
    for path in ('tests/test_a.py', 'tests/test_b.py', 'qt/tests/test_q.py')
    for name in ('test_quick', 'test_slow', 'test_slow_window', 'test_window')
} | {'tests/test_probes.py::test_probe[p1]', 'tests/test_probes.py::test_probe[p2]'}


class _Tree:
    """A small repository whose HEAD is its trunk's tip."""

    def __init__(self, pytester: pytest.Pytester) -> None:
        self._pytester = pytester
        for path, text in {
            'pytest.ini': _INI,
            'version.txt': '4.1.0-dev\n',
            'lumaviewpro_qt.py': '',
            'startup_window.py': '',
            'qt/panel.py': '',
            'src/module.py': '',
            'tests/test_a.py': _THREE_KINDS,
            'tests/test_b.py': _THREE_KINDS,
            'tests/test_probes.py': _PROBES,
            'tests/probes/p1.py': '',
            'tests/probes/p2.py': '',
            'qt/tests/test_q.py': _THREE_KINDS,
        }.items():
            self.write(path, text)
        self.git('init', '-q')
        self.commit()
        self.trunk('dev/4.1')

    def write(self, path: str, text: str) -> None:
        file = self._pytester.path / path
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(text)

    def touch(self, path: str) -> None:
        self.write(path, (self._pytester.path / path).read_text() + '# changed\n')

    def git(self, *args: str) -> None:
        identity = ('-c', 'user.name=t', '-c', 'user.email=t@t')
        subprocess.run(['git', *identity, *args], cwd=self._pytester.path, check=True)

    def commit(self) -> None:
        self.git('add', '-A')
        self.git('commit', '-q', '--no-verify', '-m', 'a change')

    def trunk(self, branch: str) -> None:
        self.git('update-ref', f'refs/remotes/origin/{branch}', 'HEAD')

    def run(self, *args: str) -> pytest.RunResult:
        return self._pytester.runpytest('-p', 'tests.push_set', *args)

    def collected(self, *args: str) -> set[str]:
        result = self.run('--collect-only', '-q', *args)
        return {line for line in result.outlines if '::' in line}


@pytest.fixture
def tree(pytester: pytest.Pytester, monkeypatch: pytest.MonkeyPatch) -> _Tree:
    # The inner run loads no installed plugin: their entry points meet the
    # suite's module stand-ins.
    monkeypatch.setenv('PYTEST_DISABLE_PLUGIN_AUTOLOAD', '1')
    return _Tree(pytester)


def test_a_run_naming_no_test_leaves_out_the_slow_and_the_window_tests(tree: _Tree) -> None:
    assert tree.collected() == _QUICK
    assert tree.collected('tests/') == {n for n in _QUICK if n.startswith('tests/')}


def test_a_changed_test_files_slow_tests_come_back_and_its_window_tests_do_not(
    tree: _Tree,
) -> None:
    tree.touch('tests/test_a.py')
    tree.commit()
    tree.touch('tests/test_b.py')  # not committed yet: a change all the same

    assert tree.collected() == _QUICK | {'tests/test_a.py::test_slow', 'tests/test_b.py::test_slow'}


def test_a_changed_file_that_is_a_cases_parameter_brings_back_that_case_alone(tree: _Tree) -> None:
    tree.touch('tests/probes/p2.py')
    tree.commit()

    assert tree.collected() == _QUICK | {'tests/test_probes.py::test_probe[p2]'}


@pytest.mark.parametrize('path', ['qt/panel.py', 'lumaviewpro_qt.py', 'startup_window.py'])
def test_a_change_to_the_qt_window_brings_back_every_slow_qt_test(tree: _Tree, path: str) -> None:
    tree.touch(path)
    tree.commit()

    assert tree.collected() == _QUICK | {'qt/tests/test_q.py::test_slow'}


def test_a_change_to_production_code_alone_brings_nothing_back(tree: _Tree) -> None:
    tree.touch('src/module.py')
    tree.commit()

    assert tree.collected() == _QUICK


def test_a_tree_that_cannot_say_what_its_change_is_leaves_nothing_out(tree: _Tree) -> None:
    tree.trunk('dev/4.2')
    assert tree.collected() == _EVERY

    tree.git('update-ref', '-d', 'refs/remotes/origin/dev/4.1')
    tree.git('update-ref', '-d', 'refs/remotes/origin/dev/4.2')
    assert tree.collected() == _EVERY


def test_a_releases_tree_leaves_nothing_out(tree: _Tree) -> None:
    tree.write('version.txt', '4.1.0-beta1\n')

    assert tree.collected() == _EVERY


def test_a_run_that_says_which_tests_it_wants_gets_them_all(tree: _Tree) -> None:
    assert tree.collected('--every-test') == _EVERY
    assert tree.collected('tests/test_a.py') == {n for n in _EVERY if 'test_a.py' in n}
    assert tree.collected('-m', 'slow') == {n for n in _EVERY if 'slow' in n or 'probe' in n}
    assert tree.collected('-k', 'window') == {n for n in _EVERY if 'window' in n}


def test_the_workers_leave_out_what_the_run_does_and_its_last_lines_say_so(
    tree: _Tree, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv('PYTEST_XDIST_WORKER', raising=False)
    tree.touch('tests/test_a.py')
    tree.touch('qt/panel.py')
    tree.commit()

    result = tree.run('-p', 'xdist', '-n', '2', '-v')

    result.assert_outcomes(passed=5)
    passed = {m[1] for line in result.outlines if (m := re.search(r'PASSED (\S+)', line))}
    assert passed == _QUICK | {'tests/test_a.py::test_slow', 'qt/tests/test_q.py::test_slow'}
    result.stdout.fnmatch_lines(
        [
            'left out 9 tests; taken back for this change: 1 in a file it touches, 1 Qt. '
            '--every-test runs them all'
        ]
    )
