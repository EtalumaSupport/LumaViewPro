# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""Every REST twin under ``docs/api_examples/`` ends on an answer it did not expect, and prints it.

A twin a reader runs is a shell script: without ``set -euo pipefail`` it runs
on past a failed line, and a ``curl`` without ``--fail-with-body`` exits 0 on
a 4xx or 5xx, so the next line takes a problem body's ``null`` for an id and
the script ends green having done nothing it says. And a ``curl`` whose
answer is captured or piped into ``jq`` hands the problem it was answered to
the capture, so the script ends with curl's status line and never the
problem. So each twin sets ``set -euo pipefail`` before its first ``curl``,
and calls the server through its ``call`` helper, the one ``curl`` with
``--fail-with-body`` that prints an answer it did not expect to stderr and
fails. Two other ``curl`` forms are kept: a refusal shown on purpose, its
answer captured with ``|| true`` and checked to be the refusal named by
``tests/test_api_examples.py``; and a download to a file (``-o``), with
``--fail``, so a problem is not written into the file.
"""

from __future__ import annotations

import shlex

from tests.ast_seams import REPO_ROOT, tracked_files

_STRICT = 'set -euo pipefail'
_FAIL = '--fail-with-body'
_FAIL_NO_BODY = '--fail'
# The shell's operators, as shlex splits them out: each one ends a command.
_OPERATOR_CHARS = set('();<>|&')


def _commands(line):
    """The words of each simple command on ``line``, its comment left out."""
    lexer = shlex.shlex(line, posix=True, punctuation_chars=True)
    lexer.whitespace_split = True
    command = []
    for token in lexer:
        if set(token) <= _OPERATOR_CHARS:
            if command:
                yield command
            command = []
        else:
            command.append(token)
    if command:
        yield command


def _curl_calls(line):
    """The words of each ``curl`` call on ``line``, from ``curl`` to the command's end."""
    for command in _commands(line):
        for i, word in enumerate(command):
            # ``NAME=$(curl ...`` splits as ``NAME=$`` ``(`` ``curl``.
            if word == 'curl':
                yield command[i:]
                break


def _how_called(line, call):
    """Why the curl ``call`` on ``line`` is a form a twin keeps, or None."""
    if call[-1] == '$@':
        return 'the call helper' if _FAIL in call else None
    if '|| true' in line:
        return 'a refusal shown on purpose' if _FAIL in call else None
    if '-o' in call:
        return 'a download' if _FAIL_NO_BODY in call else None
    return None


def twin_failures(label, text):
    """A line per way ``text``, a twin, can run on past a failure or hide its problem."""
    failures = []
    lines = text.splitlines()
    first_curl = next((n for n, line in enumerate(lines, 1) if any(_curl_calls(line))), None)
    strict = next((n for n, line in enumerate(lines, 1) if line.strip() == _STRICT), None)
    if first_curl is None:
        failures.append(f'  {label}  calls no curl')
    elif strict is None or strict > first_curl:
        failures.append(f'  {label}  has no `{_STRICT}` before its first curl, line {first_curl}')
    for lineno, line in enumerate(lines, 1):
        for call in _curl_calls(line):
            if _how_called(line, call) is None:
                failures.append(
                    f'  {label}:{lineno}  a curl that is not the call helper '
                    f'({_FAIL} on "$@"), a refusal kept with `|| true` ({_FAIL}) '
                    f'or a download with -o ({_FAIL_NO_BODY})'
                )
    return failures


def test_every_twin_sets_strict_mode_and_calls_through_its_helper():
    twins = tracked_files(('docs/api_examples',), '*.sh')
    assert twins, 'no REST twin found under docs/api_examples'
    failures = [
        failure
        for rel in twins
        for failure in twin_failures(rel, (REPO_ROOT / rel).read_text(encoding='utf-8'))
    ]
    assert not failures, (
        'A REST twin can run on past an answer it did not expect, or end without '
        f'printing it. Put `{_STRICT}` before its first curl and call the server '
        "through the twin's call helper; a refusal shown on purpose is kept with "
        '`|| true` and checked at its own line, and a download to a file carries '
        f'{_FAIL_NO_BODY}.\n' + '\n'.join(failures)
    )


def test_a_twin_that_runs_on_past_a_failure_or_hides_its_problem_is_reported():
    planted = (
        '#!/usr/bin/env bash\n'
        '# curl in a comment is no call\n'
        'ID=$(curl -s --json "{}" $API/a | jq -r .id)   # 202\n'
        'set -euo pipefail\n'
        'curl --fail-with-body -sS $API/jobs/$ID | jq -c . && curl -sS $API/b   # 200\n'
        'ANSWER=$(curl -sS $API/c || true)   # 409\n'
        'curl --fail-with-body -sS -o still.tiff $API/files/x   # 200\n'
    )
    kept = '  a curl that is not the call helper (--fail-with-body on "$@"), a refusal kept with `|| true` (--fail-with-body) or a download with -o (--fail)'
    assert twin_failures('planted.sh', planted) == [
        '  planted.sh  has no `set -euo pipefail` before its first curl, line 3',
        f'  planted.sh:3{kept}',
        f'  planted.sh:5{kept}',
        f'  planted.sh:5{kept}',
        f'  planted.sh:6{kept}',
        f'  planted.sh:7{kept}',
    ]
    assert twin_failures('quiet.sh', 'set -euo pipefail\necho no call\n') == [
        '  quiet.sh  calls no curl'
    ]


def test_the_three_kept_forms_pass():
    kept = (
        'set -euo pipefail\n'
        'call() {\n'
        '    local answer\n'
        '    answer=$(curl --fail-with-body -sS "$@") || { printf "%s\\n" "$answer" >&2; return 1; }\n'
        '}\n'
        'ANSWER=$(curl --fail-with-body -sS $API/c || true)   # 409\n'
        'curl --fail -sS -o still.tiff $API/files/x   # 200\n'
    )
    assert twin_failures('kept.sh', kept) == []
