# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The plugin tutorial's hello-world plugins, and the tests it teaches, run as written.

``docs/plugin-tutorial.md`` is the plugin contract's worked example, two
post-processors and a panel: a plugin author copies a package and its test file. Both are taken from the
document into a folder of their own, and the test file is run there by
pytest in a fresh interpreter, as an author runs it: its imports, its own
fixture and its tests are the tutorial's, with nothing from this checkout's
``tests`` on the path, so an example the contract no longer takes fails here,
not in an author's hands. The plugin is installed as the tutorial's
``pyproject.toml`` installs it, by its entry point: the tutorial's tests load
it through ``load_plugins``, as LumaViewPro does.
"""

from __future__ import annotations

import os
import pathlib
import re
import subprocess
import sys
import tomllib

import pytest

_TUTORIAL = pathlib.Path(__file__).resolve().parents[1] / 'docs' / 'plugin-tutorial.md'


def _block_of(text: str, marker: str, language: str) -> str:
    """The first fenced *language* block after *marker* in the tutorial."""
    found = re.search(
        re.escape(marker) + r'.*?^```' + language + r'\n(.*?)^```$', text, re.M | re.S
    )
    assert found, f'the tutorial has no {language} block after {marker!r}'
    return found.group(1)


def _install_as_its_pyproject_says(text: str, folder: pathlib.Path, marker: str) -> None:
    """A tutorial plugin installed into *folder* as ``pip install -e`` installs it.

    The metadata pip writes, read from the ``pyproject.toml`` after *marker*:
    its name, version and ``lvp.plugins`` entry point, which is how the host
    finds a plugin.
    """
    project = tomllib.loads(_block_of(text, marker, 'toml'))['project']
    info = folder / f'{project["name"].replace("-", "_")}-{project["version"]}.dist-info'
    info.mkdir()
    (info / 'METADATA').write_text(
        f'Metadata-Version: 2.1\nName: {project["name"]}\nVersion: {project["version"]}\n',
        encoding='utf-8',
    )
    points = project['entry-points']['lvp.plugins']
    (info / 'entry_points.txt').write_text(
        '[lvp.plugins]\n' + ''.join(f'{name} = {target}\n' for name, target in points.items()),
        encoding='utf-8',
    )


def _passed(tmp_path, plugin: str, pyproject: str, tests: str) -> list[str]:
    """The tutorial's *plugin* installed and its tests, taken from after *tests*, run by pytest as an author runs them; the tests that passed."""
    text = _TUTORIAL.read_text(encoding='utf-8')
    _install_as_its_pyproject_says(text, tmp_path, pyproject)
    package = tmp_path / plugin
    package.mkdir()
    (package / '__init__.py').write_text(
        _block_of(text, f'### `{plugin}/__init__.py`', 'python'), encoding='utf-8'
    )
    (tmp_path / 'tests').mkdir()
    (tmp_path / 'tests' / f'test_{plugin}.py').write_text(
        _block_of(text, tests, 'python'), encoding='utf-8'
    )
    # The author's folder holds the plugin; lumascope comes from the
    # PYTHONPATH the suite exports, as the .pth gives it to an author.
    env = {**os.environ, 'PYTHONPATH': os.pathsep.join([str(tmp_path), os.environ['PYTHONPATH']])}
    proc = subprocess.run(
        [
            sys.executable,
            '-m',
            'pytest',
            '-p',
            'no:cacheprovider',
            '-v',
            '-rA',
            f'tests/test_{plugin}.py',
        ],
        capture_output=True,
        text=True,
        timeout=120,
        cwd=tmp_path,
        env=env,
    )
    assert proc.returncode == 0, proc.stdout[-3000:] + proc.stderr[-2000:]
    return sorted(re.findall(rf'^PASSED tests/test_{plugin}\.py::(\w+)', proc.stdout, re.M))


@pytest.mark.slow
def test_the_tutorials_post_processor_passes_the_tutorials_tests(tmp_path):
    passed = _passed(
        tmp_path,
        'hello_postproc',
        'A minimum `pyproject.toml`',
        'Place this in `tests/test_hello_postproc.py`',
    )
    assert passed == [
        'test_loads_in_post_processing_namespace',
        'test_processor_writes_summary',
        'test_unregister_does_not_raise',
    ]


@pytest.mark.slow
def test_the_tutorials_post_processor_a_person_runs_passes_the_tutorials_tests(tmp_path):
    passed = _passed(
        tmp_path,
        'image_table',
        'Its `pyproject.toml`, for the `image_table` package',
        'Its tests, in `tests/test_image_table.py`',
    )
    assert passed == [
        'test_a_shorter_exposure_than_asked_is_left_out',
        'test_an_emptied_box_is_refused_before_the_run',
        'test_the_table_lists_the_folders_images',
    ]


@pytest.mark.slow
def test_the_tutorials_panel_passes_the_tutorials_tests(tmp_path):
    passed = _passed(
        tmp_path,
        'hello_panel',
        "Its `pyproject.toml` is the post-processor's",
        'Its tests, in `tests/test_hello_panel.py`',
    )
    assert passed == [
        'test_a_box_holding_no_number_is_refused_before_the_run',
        'test_a_stop_ends_the_run_stopped',
        'test_the_count_runs_once_the_question_is_answered_yes',
    ]
