"""The suite hands out every file holding a slow test or carrying an
``xdist_group`` mark before the rest (``tests/suite_order.py``), each file
whole and in its own order."""

import pytest

_FAST_FILE = """
def test_one(): pass
def test_two(): pass
"""

_SLOW_FILE = """
import pytest
def test_before(): pass
@pytest.mark.slow
def test_long(): pass
def test_after(): pass
"""

_GROUPED_FILE = """
import pytest
pytestmark = pytest.mark.xdist_group('test_d_grouped')
def test_first(): pass
def test_second(): pass
"""


def test_a_slow_or_grouped_file_is_collected_first_whole_and_in_its_order(
    pytester: pytest.Pytester, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The inner run loads no installed plugin: their entry points meet the
    # suite's module stand-ins, and the order needs none of them.
    monkeypatch.setenv('PYTEST_DISABLE_PLUGIN_AUTOLOAD', '1')
    pytester.makepyfile(
        test_a_fast=_FAST_FILE,
        test_b_fast=_FAST_FILE,
        test_c_slow=_SLOW_FILE,
        test_d_grouped=_GROUPED_FILE,
    )
    pytester.makeini('[pytest]\nmarkers =\n    slow: a long test\n    xdist_group: one worker\n')

    result = pytester.runpytest('-p', 'tests.suite_order', '--collect-only', '-q')

    collected = [line for line in result.outlines if '::' in line]
    assert collected == [
        'test_c_slow.py::test_before',
        'test_c_slow.py::test_long',
        'test_c_slow.py::test_after',
        'test_d_grouped.py::test_first',
        'test_d_grouped.py::test_second',
        'test_a_fast.py::test_one',
        'test_a_fast.py::test_two',
        'test_b_fast.py::test_one',
        'test_b_fast.py::test_two',
    ]
