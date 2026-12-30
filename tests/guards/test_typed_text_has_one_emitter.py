# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""Typed text has one emitter, and it is never deferred.

A deferring wrapper around the typed-text emitter meant the apply record
reached the file BEFORE the line saying what was typed, and a freeze inside
the deferral window lost the last entry entirely. Every adopter now calls
``gui_logger.text_input`` directly, so the record lands before the entry does
anything. The fact pinned is that no call defers it, whatever the wrapper is
named: a ``gui_logger.text_input`` call is never the body of a callable handed
to run later (the Kivy clock, a Qt timer, a post to the UI thread, a queued
signal), and never inside a ``@debounce`` handler, which drops a call made
inside its window and the record with it.
"""

from __future__ import annotations

import ast

from tests.ast_seams import Words, production_modules, walk_defs

# The calls that run a callable later: the Kivy clock's and the Scheduler's,
# QTimer's, and the Session's posts to the UI thread.
_DEFERRING = Words(
    {
        'schedule_once',
        'schedule_interval',
        'create_trigger',
        'singleShot',
        'post_to_ui',
        'post_state_to_ui',
    }
)
_DEBOUNCE = 'debounce'


def _is_text_input(node):
    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == 'text_input'
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id == 'gui_logger'
    )


def _is_text_input_reference(node):
    return (
        isinstance(node, ast.Attribute)
        and node.attr == 'text_input'
        and isinstance(node.value, ast.Name)
        and node.value.id == 'gui_logger'
    )


def _records_typed_text(node):
    """True when ``node`` holds a typed-text record (a call, or the emitter itself)."""
    return any(_is_text_input(n) or _is_text_input_reference(n) for n in ast.walk(node))


def _is_debounced(fn):
    for decorator in fn.decorator_list:
        target = decorator.func if isinstance(decorator, ast.Call) else decorator
        name = target.attr if isinstance(target, ast.Attribute) else getattr(target, 'id', '')
        if name == _DEBOUNCE:
            return True
    return False


def _defers(node):
    """Whether the call runs a callable it is handed later.

    A signal's ``connect`` does where the signal is a timer's ``timeout`` or
    the connection is queued.
    """
    if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.args):
        return False
    if node.func.attr in _DEFERRING:
        return True
    signal = node.func.value
    return node.func.attr == 'connect' and (
        (isinstance(signal, ast.Attribute) and signal.attr == 'timeout')
        or any(getattr(arg, 'attr', None) == 'QueuedConnection' for arg in node.args)
    )


def _callable_bodies(callable_, defs):
    """What runs when ``callable_`` does: itself, and each def of the module it names or calls."""
    if isinstance(callable_, ast.Lambda):
        reached = [node.func for node in ast.walk(callable_) if isinstance(node, ast.Call)]
    elif isinstance(callable_, ast.Call):
        reached = callable_.args
    else:
        reached = [callable_]
    names = [
        node.attr if isinstance(node, ast.Attribute) else getattr(node, 'id', None)
        for node in reached
        if not _is_text_input_reference(node)
    ]
    return [callable_, *(body for name in names for body in defs.get(name, []))]


def deferred_typed_text(tree):
    """``(line, how)`` for every typed-text record that is deferred or droppable.

    The callable handed on is read where it is written: a lambda or
    ``functools.partial`` in the call itself, or a def of that name in the same
    module (a closure, a method reached through ``self``), named in the call or
    called by its lambda.
    """
    defs = {}
    for qualname, fn in walk_defs(tree.body):
        defs.setdefault(qualname.rsplit('.', 1)[-1], []).append(fn)
    found = []
    for qualname, fn in walk_defs(tree.body):
        if _is_debounced(fn) and _records_typed_text(fn):
            found.append((fn.lineno, f'{qualname} records typed text under @{_DEBOUNCE}'))
    for node in ast.walk(tree):
        if not _defers(node):
            continue
        for callable_ in node.args:
            if any(_records_typed_text(body) for body in _callable_bodies(callable_, defs)):
                found.append(
                    (node.lineno, f'{node.func.attr}({ast.unparse(callable_)}) records typed text')
                )
    return found


def test_the_typed_text_record_is_never_deferred():
    """The typed-text record is written by the handler as it runs, before the
    entry acts: never handed on to be written later, never inside a
    handler that drops a call made too soon."""
    offenders = [
        f'{rel}:{line} {how}'
        for rel, tree in production_modules()
        for line, how in deferred_typed_text(tree)
    ]
    assert not offenders, (
        'a typed-text record is deferred or droppable; call gui_logger.text_input '
        'in the handler itself, before the entry acts, so the record lands in '
        'the order the user acted and a freeze cannot lose it:\n  ' + '\n  '.join(offenders)
    )


def test_the_deferral_scan_sees_each_form():
    """Guards the test above against passing because it matches nothing."""
    tree = ast.parse(
        'class Box:\n'
        '    def commit(self):\n'
        '        Clock.schedule_once(lambda dt: gui_logger.text_input("A", 1))\n'
        '        Clock.schedule_once(self._later)\n'
        '        Clock.create_trigger(functools.partial(gui_logger.text_input, "C", 3))\n'
        '    def _later(self, dt):\n'
        '        gui_logger.text_input("B", 2)\n'
        '    @debounce(0.3)\n'
        '    def typed(self):\n'
        '        gui_logger.text_input("D", 4)\n'
        '    def now(self):\n'
        '        gui_logger.text_input("E", 5)\n'
        '        Clock.schedule_once(self.redraw)\n'
        '    def redraw(self, dt):\n'
        '        pass\n'
        '    def in_qt(self):\n'
        '        QTimer.singleShot(0, self, self._later)\n'
        '        ScopeSession.post_to_ui(lambda: self._later(0))\n'
        '        ScopeSession.post_state_to_ui((self, "x"), lambda: gui_logger.text_input("F", 6))\n'
        '        self._settle.timeout.connect(self._later)\n'
        '        self.committed.connect(self._later, Qt.ConnectionType.QueuedConnection)\n'
        '        self.committed.connect(self._later)\n'
    )
    assert [line for line, _how in deferred_typed_text(tree)] == [9, 3, 4, 5, 17, 18, 19, 20, 21]
