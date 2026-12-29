# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""``path_utils.what_is_at`` calls a path missing only when the system says nothing is there.

What is at a path was asked of pathlib, whose answer to a failed look
changed in Python 3.14: 3.13 answers False for a missing path, a path
through a file, a bad descriptor and a link loop, and raises every other
error; 3.14 answers False for all of them. A file in a folder this process
may not search was then "not there" on 3.14, and a raw ``PermissionError``
out of the check on 3.13. ``what_is_at`` answers the same on every version:
3.13's set is nothing there, and any other refusal to look is handed back
as the system's error, for the read or write that follows to refuse in its
words.
"""

from __future__ import annotations

import errno
import os
import sys

import pytest

from _lumascope.modules.path_utils import At, file_to_write, folder_to_make, what_is_at


_MODES_BIND = pytest.mark.skipif(
    sys.platform == 'win32' or os.geteuid() == 0,
    reason='a file mode binds neither on Windows nor for root',
)


def test_each_thing_at_a_path_is_answered_as_what_it_is(tmp_path, request):
    a_file = tmp_path / 'a_file.tiff'
    a_file.write_bytes(b'x')
    a_folder = tmp_path / 'a_folder'
    a_folder.mkdir()
    cases = {
        'a file': (a_file, At.FILE),
        'a folder': (a_folder, At.FOLDER),
        'nothing': (tmp_path / 'gone.tiff', At.NOTHING),
        'a path through a file': (a_file / 'inside.tiff', At.NOTHING),
        'a NUL in the path': (str(tmp_path / 'bad\0name.tiff'), At.NOTHING),
    }
    if sys.platform != 'win32':
        broken = tmp_path / 'broken'
        broken.symlink_to(tmp_path / 'never_made')
        loop = tmp_path / 'loop'
        loop.symlink_to(loop)
        # Left behind, it stops the search CI makes of the run's folders for a
        # red probe's logs, and none is uploaded.
        request.addfinalizer(loop.unlink)
        linked = tmp_path / 'linked'
        linked.symlink_to(a_file)
        pipe = tmp_path / 'pipe'
        os.mkfifo(pipe)
        cases |= {
            'a link to a file, followed': (linked, At.FILE),
            'a broken link': (broken, At.NOTHING),
            'a link to itself': (loop, At.NOTHING),
            'a pipe': (pipe, At.OTHER),
        }

    misread = {
        name: what_is_at(path) for name, (path, at) in cases.items() if what_is_at(path) is not at
    }

    assert misread == {}


@_MODES_BIND
def test_a_file_in_a_folder_it_may_not_search_is_the_systems_refusal_not_nothing(tmp_path):
    shut = tmp_path / 'shut'
    shut.mkdir()
    (shut / 'inside.tiff').write_bytes(b'x')
    shut.chmod(0)
    try:
        at = what_is_at(shut / 'inside.tiff')
    finally:
        shut.chmod(0o700)

    assert isinstance(at, PermissionError), at
    assert at.errno == errno.EACCES


@_MODES_BIND
def test_a_place_to_write_it_may_not_look_at_is_left_to_the_writer(tmp_path):
    # The writer's refusal is the system's; a look that raised here would
    # refuse it in Python's rendering, or not at all.
    shut = tmp_path / 'shut'
    shut.mkdir()
    shut.chmod(0)
    try:
        handed = {
            'folder_to_make': folder_to_make(shut / 'Build'),
            'file_to_write': file_to_write(shut / 'out.tiff', extension='.tiff'),
        }
    finally:
        shut.chmod(0o700)

    assert handed == {
        'folder_to_make': shut / 'Build',
        'file_to_write': shut / 'out.tiff',
    }


@pytest.mark.skipif(sys.platform == 'win32', reason='Windows answers a long name its own way')
def test_a_name_too_long_to_look_up_is_the_systems_refusal_not_nothing(tmp_path):
    at = what_is_at(tmp_path / ('n' * 300))

    assert isinstance(at, OSError), at
    assert at.errno == errno.ENAMETOOLONG
