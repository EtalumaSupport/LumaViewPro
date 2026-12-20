"""``tools/slow_marks.py`` judges a ``slow`` mark by what deselecting the test
saves (the marker's text in ``pyproject.toml``): 5 s or more of its own, or a
module or class fixture of 5 s or more it needs; ``apply`` writes a
function's own mark and lists every other for a hand edit."""

import pathlib

import pytest

from tools import slow_marks

# Each costly step sleeps this long; the line is set just under it, so the
# rule is pinned without a 5 s test.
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
