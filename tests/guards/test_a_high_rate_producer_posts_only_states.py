# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""What posts to the UI thread at a rate it may not keep up with posts only states.

The display thread posted each frame's validity dot as a fresh Clock
callback, so a UI thread held up for four days held every one: 8.7 GB. An
event (``ScopeSession.post_to_ui``) is one entry per post; a state
(``ScopeSession.post_state_to_ui``) keeps one entry per key however long the
UI thread waits. So every producer that posts at the rate its source changes -- the
display's frames, a run's saved frames, post-processing's derived images, a
build's and the support zip's progress, and every listener the GUI adds
(positions, LEDs, shown channel, settings, run state) -- posts states only.
The listeners are read from the GUI's ``add_..._listener`` calls; the rest
are named. This walk follows each producer through the functions of
its own module it calls (``self.<method>`` and module-level names) and
refuses any event post, raw ``Clock`` or ``QTimer`` post, or signal emitted
(queued across threads, one entry per emit) on the way. A lambda or nested
``def`` is what the producer hands to the UI thread, so the walk does not
enter it: it runs there, and may post events of its own.
"""

from __future__ import annotations

import ast

from tests.ast_seams import Words, gui_modules, parse_module, walk_defs

# (file, qualname) of each producer that is no listener.
_PRODUCERS = (
    ('qt/host.py', 'QtHost._start_bring_up.on_progress'),
    ('qt/panels/held_frames.py', 'hold'),
    ('qt/panels/post_processing_work.py', 'run_build.progress'),
    ('qt/panels/settings_advanced.py', '_FanRows._watch.shown'),
    ('qt/panels/settings_support.py', 'SupportActions._make_zip.progress'),
    ('ui/scope_display.py', 'ScopeDisplay._render_one_frame'),
    ('ui/scope_display.py', 'ScopeDisplay.hold_protocol_saved_image'),
    ('ui/scope_display.py', 'ScopeDisplay._show_saved_frame'),
    ('ui/ui_helpers.py', 'show_captured_frame'),
    ('ui/post_processing.py', 'QuickEnhanceControls._queue_derived_image'),
    ('ui/progress_popup.py', '_PopupProxy.__setattr__'),
    ('ui/progress_popup.py', '_HostWidgetProxy.__setattr__'),
    ('ui/microscope_settings.py', 'MicroscopeSettings._make_zip._progress'),
)
# Listeners the reading of the GUI's calls must find, one or more per window.
_KNOWN_LISTENERS = {
    ('lumaviewpro.py', 'LumaViewProApp._on_run_state'),
    ('qt/live_view.py', 'LiveView._on_frame'),
    ('qt/panels/motion.py', 'MotionPanel._position_changed'),
    ('ui/listener_bridge.py', 'UIListenerBridge._on_position_change'),
}
# An event post, under its published name and the queue's own, and each toolkit's raw posts.
_EVENT_POSTS = Words(
    {
        'post_to_ui',
        'schedule_ui',
        'schedule_once',
        'schedule_interval',
        'create_trigger',
        'singleShot',
        'emit',
    }
)
# (file, qualname, post) -> why it leaves at most one entry waiting.
_ONE_WAITING = {
    ('qt/live_view.py', 'LiveView._on_frame', 'emit'): (
        'emitted only while no repaint it asked for is waiting'
    ),
}


def _defs(rel_path: str) -> dict[str, ast.AST]:
    return dict(walk_defs(parse_module(rel_path).body))


def _calls(node: ast.AST):
    """Every call in ``node``'s body; a lambda or nested def is posted, not followed."""
    for child in ast.iter_child_nodes(node):
        if isinstance(child, (ast.Lambda, ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        if isinstance(child, ast.Call):
            yield child
        yield from _calls(child)


def _followed(call: ast.Call, qualname: str, defs: dict[str, ast.AST]) -> str | None:
    """The def in the same module ``call`` runs, if the walk can name it."""
    func = call.func
    if isinstance(func, ast.Name) and func.id in defs:
        return func.id
    if (
        isinstance(func, ast.Attribute)
        and isinstance(func.value, ast.Name)
        and func.value.id == 'self'
        and '.' in qualname
    ):
        method = f'{qualname.split(".", 1)[0]}.{func.attr}'
        if method in defs:
            return method
    return None


def _listeners() -> set[tuple[str, str]]:
    """(file, qualname) of every method the GUI hands to an ``add_..._listener`` call."""
    found, unread = set(), []
    for rel_path, tree in gui_modules():
        for cls in [node for node in ast.walk(tree) if isinstance(node, ast.ClassDef)]:
            for call in [node for node in ast.walk(cls) if isinstance(node, ast.Call)]:
                name = getattr(call.func, 'attr', '')
                if not (name.startswith('add_') and name.endswith('_listener')):
                    continue
                heard = call.args[0] if call.args else None
                if isinstance(heard, ast.Attribute) and ast.unparse(heard.value) == 'self':
                    found.add((rel_path, f'{cls.name}.{heard.attr}'))
                else:
                    unread.append(f'{rel_path}:{call.lineno}')
    assert unread == [], f'a listener this walk cannot follow; hand it a method: {unread}'
    return found


def test_a_high_rate_producer_posts_only_states():
    found, one_waiting = [], set()
    listeners = _listeners()
    assert listeners >= _KNOWN_LISTENERS, f'not read: {sorted(_KNOWN_LISTENERS - listeners)}'
    for rel_path, root in (*_PRODUCERS, *sorted(listeners)):
        defs = _defs(rel_path)
        assert root in defs, f'{rel_path} {root} is gone; re-pin the producer'
        todo, seen = [root], set()
        while todo:
            qualname = todo.pop()
            if qualname in seen:
                continue
            seen.add(qualname)
            for call in _calls(defs[qualname]):
                func = call.func
                name = func.attr if isinstance(func, ast.Attribute) else getattr(func, 'id', None)
                if (rel_path, qualname, name) in _ONE_WAITING:
                    one_waiting.add((rel_path, qualname, name))
                elif name in _EVENT_POSTS:
                    found.append(
                        f'{rel_path}:{call.lineno} {qualname} (from {root}) posts by {name}'
                    )
                followed = _followed(call, qualname, defs)
                if followed is not None:
                    todo.append(followed)
    assert found == [], (
        'a producer that posts at its source rate posts an event; post the state it shows '
        'with ScopeSession.post_state_to_ui((owner, name), ...):\n' + '\n'.join(found)
    )
    gone = sorted(set(_ONE_WAITING) - one_waiting)
    assert gone == [], f'named here, and posting that way no more: {gone}'
