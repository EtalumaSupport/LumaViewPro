# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The engine names no display: a window draws from the API's events, never by the engine's call.

The Z slider was once driven by a widget writer handed to the session and
called by the autofocus and step runners, and the run's cleanup re-synced a
window's layer widgets and restored its shader. A window now does each from
what it is told (a position change, the run's end), and none of it may
drift back below the GUI.
"""

import ast

from tests.ast_seams import iter_package_modules, parse_module


def test_the_engine_names_no_display_hook():
    retired = {'move_position', 'ui_update_func', 'z_ui_update_func', 'af_ui_update_func'}
    found = []
    for rel_path, tree in iter_package_modules(('src/_lumascope/modules',)):
        for node in ast.walk(tree):
            name = (
                node.arg
                if isinstance(node, (ast.arg, ast.keyword))
                else node.attr
                if isinstance(node, ast.Attribute)
                else node.value
                if isinstance(node, ast.Constant) and isinstance(node.value, str)
                else None
            )
            if name in retired:
                found.append(f'{rel_path}:{node.lineno} {name}')
    assert found == [], found


def test_the_cleanup_names_no_widget_sync_and_no_shader():
    tree = parse_module('src/_lumascope/modules/protocol_cleanup.py')
    names = {
        node.attr if isinstance(node, ast.Attribute) else node.id
        for node in ast.walk(tree)
        if isinstance(node, (ast.Attribute, ast.Name))
    }
    assert names, 'nothing was read'
    assert not [n for n in names if n == 'sync_layer_widgets' or 'shader' in n.lower()]
