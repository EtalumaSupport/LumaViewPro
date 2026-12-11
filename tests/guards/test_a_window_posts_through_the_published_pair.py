# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""A window reaches its UI thread through the published posts, never the queue's own.

LumaViewPro's one ordered queue onto the UI thread is published as
``ScopeSession.post_to_ui`` (an event) and ``ScopeSession.post_state_to_ui``
(a state). LumaViewPro's own window once posted through the queue's module
functions directly, a door no customer's window had, so the example wrote a
queue of its own. This walk refuses those functions in every window LVP
ships: the Kivy window and its panels, the Qt window and its panels, and the
API examples, imported by name or reached through the module. Qt's bench and
its tests are not windows: the bench times the queue's own path, and a test of
the dispatcher drives the queue it serves.
"""

from __future__ import annotations

import ast

from tests.ast_seams import MemberNames, iter_package_modules, parse_module

_QUEUE_MODULE = '_lumascope.modules.ui_queue'
_QUEUE_POSTS = MemberNames(
    'src/_lumascope/modules/ui_queue.py', {'schedule_ui', 'schedule_ui_latest'}
)


_NOT_WINDOWS = ('qt/bench/', 'qt/tests/')


def _windows():
    yield 'lumaviewpro.py', parse_module('lumaviewpro.py')
    yield from iter_package_modules(('ui', 'docs/api_examples'))
    yield from (
        (rel_path, tree)
        for rel_path, tree in iter_package_modules(('qt',))
        if not rel_path.startswith(_NOT_WINDOWS)
    )


def _queue_aliases(tree: ast.Module) -> set[str]:
    """The names the module binds to the queue's module itself."""
    aliases = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            aliases |= {a.asname for a in node.names if a.name == _QUEUE_MODULE and a.asname}
        elif isinstance(node, ast.ImportFrom) and node.module == '_lumascope.modules':
            aliases |= {a.asname or a.name for a in node.names if a.name == 'ui_queue'}
    return aliases


def _offences(rel_path: str, tree: ast.Module) -> list[str]:
    found = []
    aliases = _queue_aliases(tree)
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module == _QUEUE_MODULE:
            found += [
                (node.lineno, f'imports {a.name}') for a in node.names if a.name in _QUEUE_POSTS
            ]
        elif (
            isinstance(node, ast.Attribute)
            and node.attr in _QUEUE_POSTS
            and (
                (isinstance(node.value, ast.Name) and node.value.id in aliases)
                or ast.unparse(node.value) == _QUEUE_MODULE
            )
        ):
            found.append((node.lineno, f'reaches {ast.unparse(node)}'))
    return [f'{rel_path}:{line} {what}' for line, what in sorted(found)]


def test_no_window_posts_through_the_queues_own_functions():
    found = [line for rel_path, tree in _windows() for line in _offences(rel_path, tree)]
    assert found == [], (
        'a window posts to its UI thread through the published pair, '
        'ScopeSession.post_to_ui(func) or ScopeSession.post_state_to_ui((owner, name), func):\n'
        + '\n'.join(found)
    )


def test_the_walk_sees_each_way_a_module_reaches_the_queue():
    """The walk names an import by name, through ``from ... import ui_queue`` and through ``import ... as``."""
    source = (
        'from _lumascope.modules.ui_queue import schedule_ui as post\n'
        'from _lumascope.modules import ui_queue\n'
        'import _lumascope.modules.ui_queue as q\n'
        'ui_queue.schedule_ui_latest(key, f)\n'
        'q.schedule_ui(f)\n'
        '_lumascope.modules.ui_queue.schedule_ui(f)\n'
        'ui_queue.UiDispatcher\n'
    )
    assert _offences('m.py', ast.parse(source)) == [
        'm.py:1 imports schedule_ui',
        'm.py:4 reaches ui_queue.schedule_ui_latest',
        'm.py:5 reaches q.schedule_ui',
        'm.py:6 reaches _lumascope.modules.ui_queue.schedule_ui',
    ]
