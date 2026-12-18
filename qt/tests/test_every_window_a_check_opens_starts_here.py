# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""Every Qt window a check opens on the screen starts through ``qt.testing``, which makes it say whether it runs in front.

A window the checks open runs either in front or as macOS's background app
(``qt.background``), and ``qt.testing`` is the one place that asks which:
``Installation.run_host``, ``start_host_here`` and ``window_application``
each take ``background`` with no default. A check that builds its own
application on the native platform, calls ``lumaviewpro_qt.main`` itself, or
runs ``lumaviewpro_qt.py`` without ``--background``, starts an ordinary app
that comes to the front, taking the focus of the person working at the Mac.
An application built for the offscreen platform opens nothing and passes.

The benchmarks (``qt/bench``) are not checks: they measure the shipped window,
which runs in front.
"""

import ast
import pathlib

QT_TESTS = pathlib.Path(__file__).resolve().parent

_APPLICATIONS = ('QApplication', 'QGuiApplication')


def _docstrings(tree: ast.Module) -> set[int]:
    found = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            body = node.body
            if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant):
                found.add(id(body[0].value))
    return found


def _called(node: ast.Call) -> str:
    function = node.func
    if isinstance(function, ast.Name):
        return function.id
    if isinstance(function, ast.Attribute):
        owner = function.value.id if isinstance(function.value, ast.Name) else ''
        return f'{owner}.{function.attr}'
    return ''


def _offscreen(node: ast.Call) -> bool:
    return any(
        isinstance(constant, ast.Constant) and constant.value == 'offscreen'
        for argument in node.args
        for constant in ast.walk(argument)
    )


def _starts_of_their_own(path: pathlib.Path) -> list[str]:
    tree = ast.parse(path.read_text(encoding='utf-8'), filename=str(path))
    docstrings = _docstrings(tree)
    strings = [
        node.value
        for node in ast.walk(tree)
        if isinstance(node, ast.Constant)
        and isinstance(node.value, str)
        and id(node) not in docstrings
    ]
    found = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        called = _called(node)
        if called.split('.')[-1] in _APPLICATIONS and not _offscreen(node):
            found.append(f'{path.name}:{node.lineno}: builds {called}(...) on the native platform')
        if called == 'lumaviewpro_qt.main':
            found.append(f'{path.name}:{node.lineno}: calls lumaviewpro_qt.main itself')
    if any('lumaviewpro_qt.py' in text for text in strings) and not any(
        '--background' in text for text in strings
    ):
        found.append(f'{path.name}: runs lumaviewpro_qt.py without --background')
    return found


def test_every_window_a_check_opens_starts_through_qt_testing():
    offenders = [
        start for path in sorted(QT_TESTS.glob('*.py')) for start in _starts_of_their_own(path)
    ]
    assert offenders == [], (
        'start the window through qt.testing (run_host, start_host_here, window_application), '
        'saying background=True or False:\n' + '\n'.join(offenders)
    )
