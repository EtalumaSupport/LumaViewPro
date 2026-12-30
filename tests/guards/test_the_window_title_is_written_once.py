# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The window's title is the product name and version, written once, at startup.

What LumaViewPro is doing is on the status line, read from the session's
live work. The title was a second place for it, written by the status
tick and by every piece that started some work, each setting and clearing
one shared slot; and the tick overwrote the startup title, so its build
stamp showed only until the first tick. Each window sets its title once and
nothing writes it again. In the Kivy window that is the App's: no
``Window.set_title`` and no ``.title =`` on the App or the ``Window``. In the
Qt window it is the ``QMainWindow``'s, as it is built: no ``setWindowTitle``
on itself anywhere else in the class, and none on it from outside, where it
is reached as ``window`` or ``window()``. A popup, a dialog or a drawer
setting its own title is its own widget's, and not the window's.
"""

import ast

from tests.ast_seams import Words, gui_modules

# The one module of each window that writes its title.
_TITLE_MODULES = ['lumaviewpro.py', 'qt/main_window.py']
# What the main window is reached as outside its class.
_WINDOW_NAMES = Words({'window', '_window', 'main_window', '_main_window'})


def _subclasses(tree: ast.Module, base_name: str) -> set[str]:
    return {
        node.name
        for node in ast.walk(tree)
        if isinstance(node, ast.ClassDef)
        and any(isinstance(base, ast.Name) and base.id == base_name for base in node.bases)
    }


def _reaches_the_main_window(owner: ast.expr) -> bool:
    """``window``, ``<x>.window`` or ``<x>.window()``, under any of its names."""
    if isinstance(owner, ast.Call):
        owner = owner.func
    name = owner.attr if isinstance(owner, ast.Attribute) else getattr(owner, 'id', None)
    return name in _WINDOW_NAMES


def _title_writes(rel_path: str, tree: ast.Module) -> list[str]:
    """Each write of the window's title in *rel_path*, as ``path:line what``."""
    apps = _subclasses(tree, 'App')
    main_windows = _subclasses(tree, 'QMainWindow')
    writes = []
    for cls in [n for n in ast.walk(tree) if isinstance(n, ast.ClassDef)] + [tree]:
        in_app = isinstance(cls, ast.ClassDef) and cls.name in apps
        in_main_window = isinstance(cls, ast.ClassDef) and cls.name in main_windows
        for node in ast.walk(cls):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == 'set_title'
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id == 'Window'
            ):
                writes.append(f'{rel_path}:{node.lineno} Window.set_title')
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == 'setWindowTitle'
            ):
                owner = node.func.value
                if (
                    in_main_window and isinstance(owner, ast.Name) and owner.id == 'self'
                ) or _reaches_the_main_window(owner):
                    writes.append(f'{rel_path}:{node.lineno} setWindowTitle')
            if isinstance(node, ast.Assign):
                for target in node.targets:
                    if not (isinstance(target, ast.Attribute) and target.attr == 'title'):
                        continue
                    owner = target.value
                    if isinstance(owner, ast.Name) and owner.id == 'Window':
                        writes.append(f'{rel_path}:{node.lineno} Window.title =')
                    elif in_app and isinstance(owner, ast.Name) and owner.id == 'self':
                        writes.append(f'{rel_path}:{node.lineno} App.title =')
    return sorted(set(writes))


def test_each_window_writes_its_title_once_at_startup():
    writes = [w for rel_path, tree in gui_modules() for w in _title_writes(rel_path, tree)]
    assert [write.split(':')[0] for write in writes] == _TITLE_MODULES, (
        f'each window writes its title once, as it is built, and nowhere else: {writes}'
    )
