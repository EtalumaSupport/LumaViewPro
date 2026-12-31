# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The GUI names its shipped files by absolute path, through ``build_file``.

An icon, a font or a style sheet's ``url()`` named by a relative path is
looked up in the folder the program was started in: started from inside
another checkout, the GUI drew that checkout's, and it draws nothing where
the file is not there. Every shipped file the GUI names is
``_lumascope.lib.build_files.build_file('<path under the build root>')``.
This scan refuses a relative path to a shipped file (``data/``,
``./data/``) in every string in the GUI's files (``gui_files``; the style
sheets among them), and in an f-string's literal parts.
"""

from __future__ import annotations

import ast
import re

from tests.ast_seams import gui_modules

_HELPER = 'build_file'
# A whole string that is a relative path to one of our shipped files.
_SHIPPED = re.compile(r'^(?:\./)?data/.+$')
# The same path quoted inside a longer string, or in a style sheet's url(), quoted or not.
_QUOTED = re.compile(
    r"""(['"])(?:\./)?data/[^'"]+\1"""
    r"""|url\(\s*['"]?(?:\./)?data/[^'")]*"""
)
# A constant that names a file for a function of its own module, which hands
# it to the helper: {module: {path: the function}}.
_HANDED_ON = {
    'qt/style.py': {
        'data/fonts/Roboto-Regular.ttf': '_font_family',
        'data/fonts/Inter-Medium.ttf': '_font_family',
    },
}


def _quoted_offences(text: str) -> list[tuple[int, str]]:
    """(line within ``text``, the quoted path) for each relative shipped path inside it."""
    return [
        (number, match.group(0))
        for number, line in enumerate(text.splitlines(), 1)
        for match in _QUOTED.finditer(line)
    ]


def _helper_arguments(tree: ast.AST) -> set[int]:
    """The ids of the string nodes handed to the helper, an f-string's parts included."""
    return {
        id(part)
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and getattr(node.func, 'id', getattr(node.func, 'attr', None)) == _HELPER
        for arg in node.args
        for part in ast.walk(arg)
    }


def _python_offences(tree: ast.Module) -> list[tuple[int, str]]:
    """(line, the path) for each relative shipped path in a module's strings."""
    handed = _helper_arguments(tree)
    found = []
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Constant) and isinstance(node.value, str)):
            continue
        if id(node) in handed:
            continue
        if _SHIPPED.match(node.value):
            found.append((node.lineno, node.value))
        else:
            found.extend(
                (node.lineno + offset - 1, path) for offset, path in _quoted_offences(node.value)
            )
    return found


def _gui_sources():
    """(path, offences) for every module of the GUI."""
    for rel_path, tree in gui_modules():
        yield rel_path, _python_offences(tree)


def test_the_gui_names_no_shipped_file_by_a_relative_path():
    found = [
        f'{rel_path}:{line} {path}'
        for rel_path, offences in _gui_sources()
        for line, path in offences
        if path not in _HANDED_ON.get(rel_path, {})
    ]
    assert found == [], f"name a shipped file as {_HELPER}('<path under the build root>'): {found}"


def test_each_function_a_named_file_is_handed_to_calls_the_helper():
    """An exemption stands only while its path is named there and its function hands it on."""
    trees = dict(gui_modules())
    stale = [
        f'{rel_path}: {path}'
        for rel_path, handed_on in _HANDED_ON.items()
        for path, function in handed_on.items()
        if path not in {named for _line, named in _python_offences(trees[rel_path])}
        or not any(
            isinstance(node, ast.FunctionDef) and node.name == function and _helper_arguments(node)
            for node in ast.walk(trees[rel_path])
        )
    ]
    assert stale == [], f'drop the exemption, or name the function that hands it on: {stale}'


def test_the_scan_refuses_planted_paths_and_passes_the_helper():
    planted = ast.parse(
        "ICON = './data/icons/a.png'\n"
        'NAME = f"data/icons/{name}.png"\n'
        "OK = build_file('data/icons/a.png')\n"
        "OK = build_file(f'data/icons/{name}.png')\n"
        "SHEET = 'border-image: url(data/icons/e.png);'\n"
        'HTML = "<img src=\'data/icons/b.png\'>"\n'
    )
    assert sorted(path for _line, path in _python_offences(planted)) == [
        "'data/icons/b.png'",
        './data/icons/a.png',
        'data/icons/',
        'url(data/icons/e.png',
    ]
