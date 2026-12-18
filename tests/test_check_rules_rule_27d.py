"""Tests for tools/check_rules.py rule_27d: a bookkeeping reference in a docstring.

A docstring is read line by line, as a comment is: a pattern matches within
one line, and a match is reported on the line it is on. The pre-commit hook
keeps only a violation on a line the commit added, so one reported at the
docstring's first line let a reference added further down pass every local
commit and fail CI, which checks the whole file.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tools.check_rules import check_source

_PATH = 'src/_lumascope/modules/foo.py'


def _violations(content: str) -> list:
    return [v for v in check_source(content, _PATH) if v.rule == 'rule_27d']


def test_a_list_items_number_after_a_line_ending_in_a_keyword_is_no_reference():
    src = (
        'def deploy():\n'
        '    """Deploy.\n'
        '\n'
        '    The sequence:\n'
        '      2. Back up config files through a file session\n'
        '      3. Write new main.py through a file session\n'
        '    """\n'
    )

    assert _violations(src) == []


def test_a_reference_is_reported_on_the_line_it_is_on():
    src = 'def deploy():\n    """Deploy.\n\n    Settled in session 3.\n    """\n'

    assert [(v.line, v.col) for v in _violations(src)] == [(4, 15)]


def test_a_reference_is_reported_on_its_line_below_a_form_feed():
    """Python reads a form feed within a line; a line count that broke there would miss the reference."""
    src = 'x = 1  # \x0c\ndef deploy():\n    """Deploy.\n\n    Settled in session 3.\n    """\n'

    assert [v.line for v in _violations(src)] == [5]
