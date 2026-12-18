# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""A Python older than the floor is refused at the package's import, before anything else of it loads.

The package's import checks ``sys.version_info`` against ``PYTHON_FLOOR``
first and raises ``PythonBelowFloorError``, so every host (the GUI, REST,
headless, an SDK script) meets one refusal that names the versions, never
the ``StrEnum`` ImportError of the first module that needs a newer Python.
The GUI entry shows it in its startup window and exits 1.

A stand-in by design: each child sets ``sys.version_info`` below the floor
before the import, since the suite runs on a Python at or above it. The
floor's version is named through the constant, never a literal. The real
older Python is the build's hand run on ``/usr/bin/python3`` (3.9).
"""

from __future__ import annotations

import os
import subprocess
import sys

from _lumascope.lib.build_files import build_root
from _lumascope.lib.python_floor import PYTHON_FLOOR

REPO = build_root()
BELOW_THE_FLOOR = (PYTHON_FLOOR[0], PYTHON_FLOOR[1] - 1, 4, 'final', 0)
SHOWN_BELOW = f'{PYTHON_FLOOR[0]}.{PYTHON_FLOOR[1] - 1}.4'


def _child(tmp_path, code):
    """Run ``code`` in a fresh Python from outside the checkout, its version below the floor."""
    env = {**os.environ, 'PYTHONPATH': str(REPO / 'src')}
    return subprocess.run(
        [sys.executable, '-c', f'import sys\nsys.version_info = {BELOW_THE_FLOOR!r}\n{code}'],
        capture_output=True,
        text=True,
        cwd=str(tmp_path),
        env=env,
        timeout=60,
    )


def test_the_package_s_import_refuses_an_older_python_before_anything_else_of_it_loads(tmp_path):
    done = _child(
        tmp_path,
        'try:\n'
        '    import _lumascope\n'
        'except Exception as refused:\n'
        '    print(type(refused).__name__)\n'
        '    print(refused)\n'
        "    print(sorted(name for name in sys.modules if name.startswith('_lumascope')))\n",
    )

    assert done.returncode == 0, done.stderr
    floor = '.'.join(str(part) for part in PYTHON_FLOOR)
    assert done.stdout.splitlines() == [
        'PythonBelowFloorError',
        f'LumaViewPro requires Python {floor} or later.',
        f'You are running Python {SHOWN_BELOW}.',
        '',
        'Supported versions: 3.12, 3.13',
        "['_lumascope.lib', '_lumascope.lib.python_floor']",
    ]


def test_the_gui_entry_shows_the_floor_refusal_and_exits_1(tmp_path):
    # A stand-in by design: tkinter is made unimportable in the child, as on a
    # Python built without it, so no window opens on the host running the suite.
    # The entry's folder goes first on the path, as `python lumaviewpro.py` puts it.
    done = _child(
        tmp_path,
        'import runpy\n'
        "sys.modules['tkinter'] = None\n"
        f'sys.path.insert(0, {str(REPO)!r})\n'
        f'sys.argv = [{str(REPO / "lumaviewpro.py")!r}]\n'
        f'runpy.run_path({str(REPO / "lumaviewpro.py")!r}, run_name="__main__")\n',
    )

    assert done.returncode == 1
    assert done.stderr.startswith('ERROR: LumaViewPro requires Python'), done.stderr
    assert f'You are running Python {SHOWN_BELOW}.' in done.stderr
    assert 'Traceback' not in done.stderr
