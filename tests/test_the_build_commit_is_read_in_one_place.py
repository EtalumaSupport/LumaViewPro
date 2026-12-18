# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The commit a build came from is read in one place, where the code lives.

The startup banner's ``Git:`` line, the bench harness's verdict file, a
profile trace and every plugin record name the build through
``_lumascope.lvp_logger.git_revision``, so they cannot disagree. A GitHub ZIP carries
the commit in ``.git_archival.txt``, which is read first. The simulator is
launched from a folder of links into a clone; the commit is the clone's,
where the folder has no ``.git``.

Run in a subprocess: the suite replaces ``lvp_logger`` with a mock.
"""

from __future__ import annotations

import json
import pathlib
import subprocess
import sys

from tests.bench_results import launched_from, linked_checkout

REPO = pathlib.Path(__file__).resolve().parents[1]


def _revision(code: str, folder: pathlib.Path) -> str:
    done = subprocess.run(
        [sys.executable, '-c', code],
        capture_output=True,
        text=True,
        timeout=60,
        cwd=str(folder),
        env=launched_from(folder),
    )
    assert done.returncode == 0, done.stderr
    return done.stdout.strip().splitlines()[-1]


def test_the_archival_file_names_the_commit(tmp_path):
    (tmp_path / '.git_archival.txt').write_text('node: 0123456789abcdef0123456789abcdef01234567\n')
    code = (
        'import pathlib, _lumascope.lvp_logger; '
        f'_lumascope.lvp_logger.build_root = lambda: pathlib.Path({str(tmp_path)!r}); '
        'print(_lumascope.lvp_logger.git_revision())'
    )

    assert _revision(code, linked_checkout(tmp_path)) == '0123456789ab'


def test_a_launch_from_a_folder_of_links_names_the_clones_commit(tmp_path):
    # The simulator recipe's shape: the launch folder holds links into the
    # clone and no .git of its own.
    folder = linked_checkout(tmp_path)
    head = subprocess.run(
        ['git', 'rev-parse', '--short', 'HEAD'],
        cwd=str(REPO),
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()

    assert (
        _revision(
            'import _lumascope.lvp_logger; print(_lumascope.lvp_logger.git_revision())', folder
        )
        == head
    )


def test_a_frozen_build_asks_git_nothing(tmp_path):
    # A clone's archival file holds the unsubstituted placeholder, so only git
    # could answer here; a frozen build must not ask it.
    code = (
        'import sys, _lumascope.lvp_logger; sys.frozen = True; '
        f'sys._MEIPASS = {str(REPO)!r}; print(_lumascope.lvp_logger.git_revision())'
    )

    assert _revision(code, linked_checkout(tmp_path)) == 'None'


def test_the_banner_reads_the_commit_guid_from_line_3_and_names_no_branch(tmp_path):
    (tmp_path / 'version.txt').write_text('4.0.0-x\n2026-10-09 00:00\nabcd1234\n')
    code = (
        'import json, logging, _lumascope.lvp_logger; lines = []; '
        '_lumascope.lvp_logger.start_program_logging(); '
        'handler = logging.Handler(); handler.emit = lambda r: lines.append(r.getMessage()); '
        '_lumascope.lvp_logger.logger.addHandler(handler); '
        f'_lumascope.lvp_logger.log_environment_banner({str(tmp_path)!r}, "4.0.0-x", [], []); '
        'print(json.dumps(lines))'
    )

    lines = json.loads(_revision(code, linked_checkout(tmp_path)))

    assert '[LVP Main  ] CommitGUID: abcd1234' in lines
    assert '[LVP Main  ] Built:     2026-10-09 00:00' in lines
    assert not [line for line in lines if 'Committed on' in line]
