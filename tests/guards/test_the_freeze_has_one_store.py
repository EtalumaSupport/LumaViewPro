# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""Whether the live picture is frozen has one store, and the button is drawn from it.

The live view's own freeze, ``LiveView.frozen``, is the store. A second flag
beside it (the Kivy window's retired ``play``) drifted from it whenever the
display thread was restarted. Qt flips the button on the click, and the
capture panel's ``redraw`` is the one writer that draws it from the live view.
"""

from __future__ import annotations

import ast

from tests.ast_seams import gui_modules, production_modules, walk_defs


def test_the_qt_freeze_button_is_drawn_from_the_live_view_and_is_never_disabled():
    """One call checks the button, from the live view's freeze; nothing grays
    it, so a person can freeze the picture during a run."""
    changes = {
        (rel, qualname, ast.unparse(node))
        for rel, tree in gui_modules()
        for qualname, fn in walk_defs(tree.body)
        for node in ast.walk(fn)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr
        in ('setChecked', 'toggle', 'setEnabled', 'setDisabled', 'setVisible', 'hide')
        and ast.unparse(node.func.value).endswith('._freeze')
    }
    assert changes == {
        (
            'qt/panels/capture.py',
            'CapturePanel.redraw',
            'self._freeze.setChecked(self.context.live_view.frozen)',
        )
    }


def test_no_production_code_reads_or_writes_a_play_flag():
    sites = [
        f'{rel}:{node.lineno}'
        for rel, tree in production_modules()
        for node in ast.walk(tree)
        if isinstance(node, ast.Attribute) and node.attr == 'play'
    ]
    assert not sites, (
        "whether the picture is frozen is the display's own (is_paused, LiveView.frozen); "
        f'a play flag beside it is a second store: {sites}'
    )
