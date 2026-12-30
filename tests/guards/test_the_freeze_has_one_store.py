# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""Whether the live picture is frozen has one store, and the button is drawn from it.

The display's own freeze is the store: the display thread's pause in the
Kivy window, ``LiveView.frozen`` in the Qt one. A second flag beside it (the
retired ``ScopeDisplay.play``) drifted from it whenever the thread was
restarted, and a Freeze button written by Kivy alone showed paused on a
press no handler saw (a touch ending off the button fires no
``on_release``). The Kivy button acts on press and ``draw_live_button`` is its
one Python writer; Qt flips its button on the click too, and the capture
panel's ``redraw`` is the one writer that draws it from the live view.
"""

from __future__ import annotations

import ast
import re

from tests.ast_seams import REPO_ROOT, gui_modules, production_modules, walk_defs

_DRAWER = ('ui/main_display.py', 'draw_live_button')


def _is_the_freeze_button(node) -> bool:
    return (
        isinstance(node, ast.Subscript)
        and isinstance(node.slice, ast.Constant)
        and node.slice.value == 'live_btn'
    )


def _freeze_button_writers():
    """``(file, enclosing def)`` of every write to the Freeze button's state."""
    found = []
    for rel, tree in production_modules():
        for fn in ast.walk(tree):
            if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            for node in ast.walk(fn):
                if not isinstance(node, ast.Assign):
                    continue
                for target in node.targets:
                    if (
                        isinstance(target, ast.Attribute)
                        and target.attr == 'state'
                        and _is_the_freeze_button(target.value)
                    ):
                        found.append((rel, fn.name, node.lineno))
    return found


def test_only_draw_live_button_writes_the_freeze_button():
    writers = _freeze_button_writers()
    others = [w for w in writers if w[:2] != _DRAWER]
    assert writers, 'draw_live_button no longer writes the Freeze button; the guard is stale'
    assert not others, (
        'the Freeze button is drawn from the display thread by draw_live_button alone; '
        f'other writers: {others}'
    )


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


def _kv_block(control_id: str) -> str:
    kv = (REPO_ROOT / 'ui' / 'lumaviewpro.kv').read_text()
    start = kv.index(f'id: {control_id}')
    following = re.search(r'\n\s+[A-Z][A-Za-z_]*:\s*\n', kv[start:])
    return kv[start : start + following.start()]


def test_the_freeze_button_acts_on_press_and_stays_live_during_a_run():
    block = _kv_block('live_btn')
    assert 'on_press: root.cam_toggle()' in block
    assert 'on_release' not in block
    assert 'disabled:' not in block, (
        "a freeze is the display's alone, so the button is live during a run"
    )
