# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""Every run the GUI starts asks for its handlers on the UI thread.

A run's events arrive on the thread that sends them unless its
``RunEvents`` says ``on_ui_thread``, so a REST client's run in the GUI's
process never waits on the UI thread. The GUI's handlers draw widgets, so
a ``RunEvents`` the GUI builds with any handler but ``frame_captured``
(delivered in place, on the run's thread, whatever the flag) must say
``on_ui_thread=True``; one that forgets would draw off the UI thread.
"""

from __future__ import annotations

import ast
from collections import Counter

from tests.ast_seams import gui_modules

# By window folder, the constructions whose absence would mean the walk lost its way.
AT_LEAST = {'qt': 3, 'ui': 4}


def _constructions():
    for path, tree in gui_modules():
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and getattr(node.func, 'id', None) == 'RunEvents':
                yield path, node


def test_every_gui_run_events_with_a_handler_asks_for_the_ui_thread():
    checked = Counter()
    forgot = []
    for path, call in _constructions():
        keywords = {k.arg: k.value for k in call.keywords}
        if not set(keywords) - {'frame_captured', 'on_ui_thread'}:
            continue
        checked[path.split('/')[0]] += 1
        flag = keywords.get('on_ui_thread')
        if not (isinstance(flag, ast.Constant) and flag.value is True):
            forgot.append(f'{path}:{call.lineno}')
    short = {window: checked[window] for window, n in AT_LEAST.items() if checked[window] < n}
    assert not short, f'GUI RunEvents with handlers found, by window: {short}, of {AT_LEAST}'
    assert forgot == [], f'RunEvents the GUI builds without on_ui_thread=True: {forgot}'
