# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""No Kivy property in the window is named ``on_*``.

Kivy reads a name beginning ``on_`` as an event: a kv rule whose expression
reads such a property is evaluated once, when the widget is built, and never
again when the property changes. Nothing raises and nothing is logged; the
widget keeps the value the property had at build. Advanced Settings' fan
row was built that way and never drew its on/off fan, though the property
said it was fitted (the simulator walk caught it; the suite runs no Kivy).
This walk over every module under ``ui/`` refuses a class attribute named
``on_*`` that is assigned a Kivy property.
"""

from __future__ import annotations

import ast

from tests.ast_seams import iter_package_modules


def _is_a_kivy_property(value: ast.AST) -> bool:
    if not isinstance(value, ast.Call):
        return False
    func = value.func
    name = func.attr if isinstance(func, ast.Attribute) else getattr(func, 'id', '')
    return name.endswith('Property')


def test_no_kivy_property_in_the_window_is_named_on():
    found = [
        f'{rel_path}:{node.lineno}: {ast.unparse(target)}'
        for rel_path, tree in iter_package_modules(('ui',))
        for cls in ast.walk(tree)
        if isinstance(cls, ast.ClassDef)
        for node in cls.body
        if isinstance(node, ast.Assign) and _is_a_kivy_property(node.value)
        for target in node.targets
        if isinstance(target, ast.Name) and target.id.startswith('on_')
    ]
    assert not found, (
        'a Kivy property named on_*, which Kivy reads as an event, so a kv rule '
        'bound to it never runs again; rename it:\n' + '\n'.join(found)
    )
