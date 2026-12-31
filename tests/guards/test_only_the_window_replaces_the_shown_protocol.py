# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""Only the window's protocol panel calls the members that replace the person's protocol.

``ScopeSession.shown_protocol`` is replaced by ``open_protocol``,
``new_shown_protocol`` and ``open_remembered_protocol``, and nothing tells
a listener it changed: the panel draws each from the member's own answer.
A second caller outside the Session would replace the protocol under a
panel still showing the old one, so a new caller fails here, and is the
fact that asks for a change signal on the store first.
"""

import ast

from tests.ast_seams import MemberNames, Packages, gui_files, parse_module, tracked_files

_REPLACERS = MemberNames(
    'src/_lumascope/modules/scope_session.py',
    {'open_protocol', 'new_shown_protocol', 'open_remembered_protocol'},
)
# The window's one caller, which draws the answer.
_PANEL = 'qt/panels/protocol.py'
# The Session itself, and that caller.
_OWNERS = {'src/_lumascope/modules/scope_session.py', _PANEL}
_SEARCHED = Packages({'src', 'tools', 'scripts'})


def _calls(tree: ast.Module) -> list[tuple[int, str]]:
    return [
        (n.lineno, n.func.attr)
        for n in ast.walk(tree)
        if isinstance(n, ast.Call)
        and isinstance(n.func, ast.Attribute)
        and n.func.attr in _REPLACERS
    ]


def test_only_the_window_and_the_session_replace_the_shown_protocol():
    files = [*tracked_files(_SEARCHED), *gui_files()]
    callers = {
        path: calls
        for path in files
        if path not in _OWNERS and (calls := _calls(parse_module(path)))
    }

    assert callers == {}


def test_the_instrument_sees_a_call_and_the_panel_makes_every_one():
    assert _calls(ast.parse('session.open_protocol(path)\nsession.load_protocol(path)\n')) == [
        (1, 'open_protocol')
    ]
    assert {name for _, name in _calls(parse_module(_PANEL))} == _REPLACERS
