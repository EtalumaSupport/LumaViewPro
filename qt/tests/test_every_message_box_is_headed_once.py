# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""Every message box the Qt window shows is headed through ``qt.questions.headed``, so its title shows once on every platform.

A box that decides for itself where its title goes is right on one platform
and wrong on the other: the title in the title bar and again as the box's
text shows twice on Windows; the title in the title bar alone is never shown
on the Mac, whose alert draws no title bar. ``headed`` puts the title in the
box, as Kivy's popup heads itself, and the program's name in the title bar.

The guard walks the window's code outside ``qt/tests/``: every
``QMessageBox(...)`` is the first argument of a ``headed(...)`` call, and no
static box (``QMessageBox.critical``, ``warning``, ``information``,
``question``) is called, since each sets its own title.
"""

import ast
import pathlib

import lumaviewpro_qt

REPO = pathlib.Path(__file__).resolve().parents[2]
_STATIC_BOXES = {'critical', 'warning', 'information', 'question'}


def _window_code() -> list[pathlib.Path]:
    qt = REPO / 'qt'
    tests = qt / 'tests'
    return [pathlib.Path(lumaviewpro_qt.__file__).resolve()] + [
        path for path in sorted(qt.rglob('*.py')) if tests not in path.parents
    ]


def _is_headed(node: ast.Call) -> bool:
    function = node.func
    name = function.attr if isinstance(function, ast.Attribute) else getattr(function, 'id', '')
    return name == 'headed'


def _unheaded_boxes(path: pathlib.Path) -> list[str]:
    tree = ast.parse(path.read_text(encoding='utf-8'), filename=str(path))
    headed_boxes = {
        id(node.args[0])
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and _is_headed(node) and node.args
    }
    found = []
    where = path.relative_to(REPO)
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        function = node.func
        if (
            isinstance(function, ast.Name)
            and function.id == 'QMessageBox'
            and id(node) not in headed_boxes
        ):
            found.append(f'{where}:{node.lineno}: QMessageBox(...) not headed through headed()')
        if (
            isinstance(function, ast.Attribute)
            and isinstance(function.value, ast.Name)
            and function.value.id == 'QMessageBox'
            and function.attr in _STATIC_BOXES
        ):
            found.append(
                f'{where}:{node.lineno}: QMessageBox.{function.attr}(...) sets its own title'
            )
    return found


def test_every_message_box_is_headed_through_the_one_routine():
    offenders = [found for path in _window_code() for found in _unheaded_boxes(path)]
    assert offenders == [], (
        'head every message box as headed(QMessageBox(...), title, body):\n' + '\n'.join(offenders)
    )
