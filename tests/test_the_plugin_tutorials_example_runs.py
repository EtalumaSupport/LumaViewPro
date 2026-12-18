# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The plugin tutorial's hello-world plugin, and the tests it teaches, run as written.

``docs/plugin-tutorial.md`` is the plugin contract's one worked example: a
plugin author copies its package and its test file. Both are taken from the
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

_TUTORIAL = pathlib.Path(__file__).resolve().parents[1] / 'docs' / 'plugin-tutorial.md'


def _block_of(text: str, marker: str, language: str) -> str:
    """The first fenced *language* block after *marker* in the tutorial."""
    found = re.search(
        re.escape(marker) + r'.*?^```' + language + r'\n(.*?)^```$', text, re.M | re.S
    )
    assert found, f'the tutorial has no {language} block after {marker!r}'
    return found.group(1)


def _install_as_its_pyproject_says(text: str, folder: pathlib.Path) -> None:
    """The tutorial's plugin installed into *folder* as ``pip install -e`` installs it.

    The metadata pip writes, read from the tutorial's ``pyproject.toml``:
    its name, version and ``lvp.plugins`` entry point, which is how the host
    finds a plugin.
    """
    project = tomllib.loads(_block_of(text, 'A minimum `pyproject.toml`', 'toml'))['project']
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


def test_the_tutorials_plugin_passes_the_tutorials_tests(tmp_path):
    text = _TUTORIAL.read_text(encoding='utf-8')
    _install_as_its_pyproject_says(text, tmp_path)
    package = tmp_path / 'hello_postproc'
    package.mkdir()
    (package / '__init__.py').write_text(
        _block_of(text, '### `hello_postproc/__init__.py`', 'python'), encoding='utf-8'
    )
    (tmp_path / 'tests').mkdir()
    (tmp_path / 'tests' / 'test_hello_postproc.py').write_text(
        _block_of(text, 'Place this in `tests/test_hello_postproc.py`', 'python'), encoding='utf-8'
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
            'tests/test_hello_postproc.py',
        ],
        capture_output=True,
        text=True,
        timeout=120,
        cwd=tmp_path,
        env=env,
    )
    assert proc.returncode == 0, proc.stdout[-3000:] + proc.stderr[-2000:]
    passed = sorted(re.findall(r'^PASSED tests/test_hello_postproc\.py::(\w+)', proc.stdout, re.M))
    assert passed == [
        'test_loads_in_post_processing_namespace',
        'test_processor_writes_summary',
        'test_register_refuses_a_level_below_the_one_it_needs',
        'test_unregister_does_not_raise',
    ], proc.stdout[-3000:]
