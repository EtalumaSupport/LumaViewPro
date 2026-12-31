"""``tools/slow_marks.py`` judges a ``slow`` mark by what deselecting the test
saves (the marker's text in ``pyproject.toml``): 1 s or more of its own, 45 s
for a guard, or a module or class fixture that costs as much; ``apply`` writes
a function's own mark and lists every other for a hand edit."""

import json
import pathlib

import pytest

from tools import slow_marks

# Each costly step sleeps this long; the line is set just under it, so the
# rule is pinned without a test as long as the real line.
_STEP_S = 0.3

_TIMED_FILE = f"""
import time
import pytest

@pytest.fixture(scope='module')
def costly():
    time.sleep({_STEP_S})
    yield
    time.sleep({_STEP_S})

@pytest.fixture(scope='module', autouse=True)
def beside():
    time.sleep({_STEP_S})

def test_first_builds_it(costly): pass
def test_second_needs_it(costly): pass
def test_long(): time.sleep({_STEP_S})
def test_last_tears_it_down(): pass
"""


@pytest.mark.slow
def test_a_fixture_is_charged_to_every_test_that_needs_it_and_to_none_that_builds_it(
    pytester: pytest.Pytester, monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    # The inner run loads no installed plugin: their entry points meet the
    # suite's module stand-ins, and the records need none of them.
    monkeypatch.setenv('PYTEST_DISABLE_PLUGIN_AUTOLOAD', '1')
    monkeypatch.setenv(slow_marks.RECORDS_ENV, str(tmp_path))
    monkeypatch.setattr(slow_marks, 'LINE_S', _STEP_S * 0.8)
    pytester.makepyfile(test_timed=_TIMED_FILE)

    pytester.runpytest('-p', 'tools.slow_marks').assert_outcomes(passed=4)
    verdicts = slow_marks.judge(*slow_marks.read_records(tmp_path), timed='alone')

    assert {node_id: v.slow for node_id, v in verdicts.items()} == {
        'test_timed.py::test_first_builds_it': True,
        'test_timed.py::test_second_needs_it': True,
        'test_timed.py::test_long': True,
        'test_timed.py::test_last_tears_it_down': False,
    }
    first = verdicts['test_timed.py::test_first_builds_it']
    # Its setup built both module fixtures, and neither is its own time; the
    # autouse one is needed by no test.
    assert first.own_s < _STEP_S * 0.8
    assert first.fixture == 'test_timed.py::costly#0'
    assert first.fixture_s >= 2 * _STEP_S
    assert verdicts['test_timed.py::test_long'].fixture is None


def test_a_test_is_slow_from_1_s_a_guard_from_45_and_a_marked_one_down_to_half_its_line() -> None:
    def timed(seconds: float, *declared: str) -> slow_marks._Test:
        phases = {
            'setup': ('passed', 0.0),
            'call': ('passed', seconds),
            'teardown': ('passed', 0.0),
        }
        return slow_marks._Test(phases=phases, declared=list(declared))

    verdicts = slow_marks.judge(
        {
            'tests/test_a.py::test_under': timed(0.9),
            'tests/test_a.py::test_at': timed(1.0),
            'tests/test_a.py::test_marked_over_half': timed(0.6, 'function'),
            'tests/test_a.py::test_marked_under_half': timed(0.4, 'function'),
            'tests/guards/test_g.py::test_under': timed(44.9),
            'tests/guards/test_g.py::test_at': timed(45.0),
            'tests/guards/test_g.py::test_marked_over_half': timed(22.6, 'function'),
            'tests/guards/test_g.py::test_marked_under_half': timed(22.4, 'function'),
        },
        {},
        timed='alone',
    )

    assert {node_id for node_id, v in verdicts.items() if v.slow} == {
        'tests/test_a.py::test_at',
        'tests/test_a.py::test_marked_over_half',
        'tests/guards/test_g.py::test_at',
        'tests/guards/test_g.py::test_marked_over_half',
    }


def test_only_a_file_whose_marks_disagree_with_the_loaded_run_is_timed_again_alone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    loaded = {
        'tests/test_agrees.py::test_long': (3.0, ['function']),
        'tests/test_agrees.py::test_short': (0.1, []),
        'tests/test_unmarked.py::test_long_under_load': (1.4, []),
        'tests/test_stale.py::test_marked_short': (0.1, ['function']),
    }
    alone = {
        'tests/test_unmarked.py::test_long_under_load': (0.7, []),
        'tests/test_stale.py::test_marked_short': (0.1, ['function']),
    }
    timed_alone = []

    # A stand-in by design: the inner pytest run, whose records the first test
    # of this file pins; here the subject is which files get a second run.
    def _run(args: list[str], folder: pathlib.Path) -> None:
        records = loaded
        if 'loadfile' not in args:
            timed_alone.append(args[-1])
            records = {n: r for n, r in alone.items() if n.startswith(args[-1])}
        lines = []
        for node_id, (seconds, declared) in records.items():
            for phase in ('setup', 'call', 'teardown'):
                spent = seconds if phase == 'call' else 0.0
                lines.append(
                    {'test': node_id, 'phase': phase, 'outcome': 'passed', 'seconds': spent}
                )
            lines.append(
                {'test': node_id, 'needs': [], 'declared': declared, 'shared_seconds': 0.0}
            )
        (folder / 'records.jsonl').write_text('\n'.join(map(json.dumps, lines)))

    monkeypatch.setattr(slow_marks, '_run_pytest', _run)
    verdicts = slow_marks.measure([])

    assert timed_alone == ['tests/test_stale.py', 'tests/test_unmarked.py']
    assert {n: (v.slow, v.timed) for n, v in verdicts.items()} == {
        'tests/test_agrees.py::test_long': (True, 'loaded'),
        'tests/test_agrees.py::test_short': (False, 'loaded'),
        'tests/test_unmarked.py::test_long_under_load': (False, 'alone'),
        'tests/test_stale.py::test_marked_short': (False, 'alone'),
    }


def _verdict(slow: bool, declared: list[str]) -> slow_marks.Verdict:
    return slow_marks.Verdict(
        slow=slow, own_s=6.0 if slow else 0.1, fixture=None, fixture_s=0.0,
        declared=declared, timed='alone',
    )  # fmt: skip


def test_a_function_mark_is_changed_and_every_other_is_left_for_a_hand_edit() -> None:
    changes = slow_marks.compare(
        {
            't.py::test_agrees': _verdict(True, ['function']),
            't.py::test_unmarked_long': _verdict(True, []),
            't.py::test_marked_short': _verdict(False, ['function']),
            't.py::test_module_marked_short': _verdict(False, ['module']),
            't.py::test_cases[a]': _verdict(True, []),
            't.py::test_cases[b]': _verdict(False, []),
        }
    )

    assert [e['test'] for e in changes['add']] == ['t.py::test_unmarked_long']
    assert [e['test'] for e in changes['remove']] == ['t.py::test_marked_short']
    assert {e['test']: e['why'] for e in changes['left']} == {
        't.py::test_cases': 'its cases are judged differently',
        't.py::test_module_marked_short': 'marked by its module',
    }


def test_apply_writes_and_removes_a_functions_own_mark_and_an_import_left_unused(
    tmp_path: pathlib.Path,
) -> None:
    (tmp_path / 'test_a.py').write_text(
        'import pytest\n'
        '\n'
        '@pytest.mark.slow\n'
        '@pytest.mark.parametrize("x", [1])\n'
        'def test_short(x): pass\n'
        '\n'
        'class TestGroup:\n'
        '    @pytest.mark.parametrize("x", [1])\n'
        '    def test_long(self, x): pass\n'
    )
    (tmp_path / 'test_b.py').write_text('"""A file."""\n\nimport time\n\ndef test_long(): pass\n')
    (tmp_path / 'test_d.py').write_text(
        'import os\n\nimport numpy\n\nfrom tests.x import y\n\ndef test_long(): pass\n'
    )
    (tmp_path / 'test_e.py').write_text(
        'import os\n\nfrom tests.x import y\n\ndef test_long(): pass\n'
    )
    (tmp_path / 'test_c.py').write_text(
        'import time\n\nimport pytest\n\nfrom os import path\n\n@pytest.mark.slow\ndef test_short(): pass\n'
    )
    report = {
        'changes': {
            'add': [
                {'test': 'test_a.py::TestGroup::test_long'},
                {'test': 'test_b.py::test_long'},
                {'test': 'test_d.py::test_long'},
                {'test': 'test_e.py::test_long'},
            ],
            'remove': [{'test': 'test_a.py::test_short'}, {'test': 'test_c.py::test_short'}],
            'left': [],
        }
    }

    assert slow_marks.apply(report, root=tmp_path) == []

    # pin-justified: the files read are the tool's output, written here, not
    # production source.
    assert (tmp_path / 'test_a.py').read_text() == (
        'import pytest\n'
        '\n'
        '@pytest.mark.parametrize("x", [1])\n'
        'def test_short(x): pass\n'
        '\n'
        'class TestGroup:\n'
        '    @pytest.mark.slow\n'
        '    @pytest.mark.parametrize("x", [1])\n'
        '    def test_long(self, x): pass\n'
    )
    # pin-justified: as above.
    assert (tmp_path / 'test_b.py').read_text() == (
        '"""A file."""\n\nimport time\n\nimport pytest\n\n@pytest.mark.slow\ndef test_long(): pass\n'
    )
    # pin-justified: as above. A new import joins the third-party group, or
    # stands as its own group before the first-party imports.
    assert (tmp_path / 'test_d.py').read_text() == (
        'import os\n\nimport numpy\nimport pytest\n\nfrom tests.x import y\n\n'
        '@pytest.mark.slow\ndef test_long(): pass\n'
    )
    # pin-justified: as above.
    assert (tmp_path / 'test_e.py').read_text() == (
        'import os\n\nimport pytest\n\nfrom tests.x import y\n\n@pytest.mark.slow\ndef test_long(): pass\n'
    )
    # pin-justified: as above. A removed mark that was the file's last use
    # of pytest takes its import with it.
    assert (tmp_path / 'test_c.py').read_text() == (
        'import time\n\nfrom os import path\n\ndef test_short(): pass\n'
    )
