# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The Qt window's process loads PySide6 with every class built at its import, never one at a time on first use.

PySide6 6.12.1's lazy loading builds a Qt type's Python class the first time
it is used, and that build crashed the process twice in one day's suites
(Shiboken's ``incarnateType``, reached through an application event filter
while a widget was constructed); the window installs such filters, so a
person's window can reach it on any event. ``qt/__init__.py`` turns lazy
loading off, which PySide6 reads once, at its first import, so it holds only
where ``qt`` is imported first. A module loaded eagerly holds every class
from its import: ``QStyleOptionViewItem``, which nothing in the window names
at startup, is in ``QtWidgets``'s namespace at once. Each case runs in a
process of its own, since PySide6 is imported once a process.
"""

import os
import pathlib
import subprocess
import sys

CHECKOUT = pathlib.Path(__file__).resolve().parents[2]

_BUILT_AT_IMPORT = (
    "import PySide6.QtWidgets as widgets; print('QStyleOptionViewItem' in vars(widgets))"
)


def _built_at_import(first: str) -> bool:
    environment = {k: v for k, v in os.environ.items() if k != 'PYSIDE6_OPTION_LAZY'}
    environment['PYTHONPATH'] = os.pathsep.join([str(CHECKOUT / 'src'), str(CHECKOUT)])
    done = subprocess.run(
        [sys.executable, '-c', f'{first}; {_BUILT_AT_IMPORT}'],
        cwd=CHECKOUT,
        env=environment,
        capture_output=True,
        text=True,
        timeout=120,
        check=True,
    )
    return done.stdout.strip().splitlines()[-1] == 'True'


def test_the_launcher_loads_pyside_with_every_class_built():
    assert _built_at_import('import lumaviewpro_qt')


def test_a_module_of_the_window_loads_pyside_with_every_class_built():
    # The checks and the drives reach PySide6 through the window's modules.
    assert _built_at_import('import qt.dispatch')
