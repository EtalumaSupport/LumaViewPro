# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""A broad catch in the drivers or the API raises nothing but what it caught.

A handler around a hardware call catches that SDK's or library's family and
answers it as the hardware's (``HardwareError`` and its kin); our own defect
leaves as itself. A handler that catches ``Exception`` or ``BaseException``
(or everything, bare) and raises something else answers our defect as the
hardware's failure: a ``TypeError`` in our code told as a camera that did
not start. ruff's ``BLE`` selection catches a new broad handler in
``drivers/`` that swallows; this guard catches the one ruff passes, a broad
handler that raises from what it caught, in ``drivers/`` and in the API
(``modules/lumascope_api/``), whose doors answer what the drivers raise.

A broad handler that cleans up and re-raises what it caught (``raise``,
``raise e``) passes: the defect still leaves as itself. Any other raise in
it fails, whatever names the class: a class written at the raise, or one
chosen into a variable first (``fault = A if opened else B``). A helper
that raises for the handler is out of reach of a syntax read, so the
handler is split instead: the family's catch, and a broad one that undoes
and re-raises.

A handler held broad on purpose, until the bench records what the SDK
raises there, is listed in ``_HELD_FOR_THE_BENCH`` by its file and function,
with the bench question that retires it.
"""

from __future__ import annotations

import ast

from tests.ast_seams import Words, iter_package_modules

_SCANNED = ('src/_lumascope/drivers', 'src/_lumascope/modules/lumascope_api')
_BROAD = Words({'Exception', 'BaseException'})

# (file, function): the bench question that retires the hold.
_HELD_FOR_THE_BENCH = {
    ('src/_lumascope/drivers/idscamera.py', '_find_device'): (
        "the IDS sitting's I4: what Library.Initialize and DeviceManager.Update raise "
        'on a Windows host with no IDS producer, and whether it derives from '
        'ids_peak.Exception'
    ),
}


def _is_broad(handler: ast.ExceptHandler) -> bool:
    if handler.type is None:
        return True
    caught = handler.type.elts if isinstance(handler.type, ast.Tuple) else [handler.type]
    return any(isinstance(name, ast.Name) and name.id in _BROAD for name in caught)


def _reraises(raise_node: ast.Raise, handler: ast.ExceptHandler) -> bool:
    raised = raise_node.exc
    return raised is None or (isinstance(raised, ast.Name) and raised.id == handler.name)


def _offenders(tree: ast.Module) -> list[tuple[str, int, str]]:
    """Each broad handler's raise of anything but what it caught: (function, line, the raise)."""
    functions = [
        node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef)
    ]
    owner = {}
    # Outer functions first, so a nested function's handlers end as its own.
    for function in sorted(functions, key=lambda f: f.lineno):
        for node in ast.walk(function):
            owner[id(node)] = function.name
    found = []
    for handler in ast.walk(tree):
        if not (isinstance(handler, ast.ExceptHandler) and _is_broad(handler)):
            continue
        for node in ast.walk(ast.Module(body=handler.body, type_ignores=[])):
            if isinstance(node, ast.Raise) and not _reraises(node, handler):
                found.append((owner.get(id(handler), '<module>'), node.lineno, ast.unparse(node)))
    return found


def test_no_broad_catch_raises_what_it_did_not_catch():
    offenders = []
    held_seen = set()
    for rel_path, tree in iter_package_modules(_SCANNED):
        for function, line, raised in _offenders(tree):
            if (rel_path, function) in _HELD_FOR_THE_BENCH:
                held_seen.add((rel_path, function))
                continue
            offenders.append(f'{rel_path}:{line} ({function}) {raised}')

    assert offenders == [], (
        "a broad catch answers our own defect as the hardware's failure; catch the "
        "SDK's family for the raise, and re-raise anything else as itself:\n" + '\n'.join(offenders)
    )
    assert held_seen == set(_HELD_FOR_THE_BENCH), (
        'a hold listed for the bench no longer raises from a broad catch; take it off '
        f'the list: {sorted(set(_HELD_FOR_THE_BENCH) - held_seen)}'
    )


def test_the_guard_finds_each_shape_of_a_broad_catch_that_raises_another_class():
    source = """
def chosen_class(opened):
    try:
        connect()
    except Exception as ex:
        fault = SetupFailed if opened else OpenFailed
        raise fault('failed') from ex

def named_class():
    try:
        connect()
    except BaseException as ex:
        raise SetupFailed('failed') from ex

def bare_handler():
    try:
        connect()
    except:
        raise RuntimeError('failed')

def reraises():
    try:
        connect()
    except Exception as ex:
        undo()
        raise ex

def reraises_bare():
    try:
        connect()
    except Exception:
        undo()
        raise

def narrow():
    try:
        connect()
    except SdkError as ex:
        raise SetupFailed('failed') from ex
"""
    found = {function for function, _, _ in _offenders(ast.parse(source))}

    assert found == {'chosen_class', 'named_class', 'bare_handler'}
