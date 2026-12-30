"""Regression test: do not wrap self-dispatching motion wrappers in IOTask.

The windows' gestures (``ui/ui_helpers.py``'s ``move_z``, ``jog`` and
``move_home``; ``qt/gestures.py``'s ``jog`` and ``submit_move``) already submit their hardware call to the motion lane
through ``submit_reported(..., lane=motion_executor)``. Wrapping
them in an outer ``IOTask(action=move_z, ...)`` causes TWO
trips through the executor for one hardware move -- redundant queue puts,
context switches, and callback dispatches.

The correct pattern is to call the wrapper directly from any thread off
the motion lane (UI thread, session init, REST handler):

    move_z(z_um)   # wrapper internally dispatches

Not:

    motion_executor.put(IOTask(action=move_z, args=(z_um,)))
"""

from __future__ import annotations

import ast
import pathlib

from tests.ast_seams import REPO_ROOT, MemberNames, Words, gui_files, tracked_files


SELF_DISPATCHING_WRAPPERS = MemberNames(
    ('ui/ui_helpers.py', 'qt/gestures.py'),
    {
        'move_z',
        'jog',
        'move_home',
        'submit_move',
    },
)
# The modules that hold them, for a wrapper named through its module: the
# motion API has members of the same names, which an IOTask may hold.
_WRAPPER_MODULES = Words({'ui_helpers', 'gestures'})


def _iter_production_python_files() -> list[pathlib.Path]:
    return [REPO_ROOT / rel for rel in [*tracked_files(('src/_lumascope/modules',)), *gui_files()]]


def _iotask_action_argument(call: ast.Call) -> ast.expr | None:
    """Return the AST node passed as the IOTask action (first positional or
    ``action=`` kwarg), or None if the call isn't an IOTask invocation."""
    func = call.func
    if (isinstance(func, ast.Name) and func.id == 'IOTask') or (
        isinstance(func, ast.Attribute) and func.attr == 'IOTask'
    ):
        pass
    else:
        return None

    if call.args:
        return call.args[0]
    for kw in call.keywords:
        if kw.arg == 'action':
            return kw.value
    return None


def _violations_in_file(path: pathlib.Path) -> list[tuple[int, str]]:
    src = path.read_text(encoding='utf-8')
    try:
        tree = ast.parse(src, filename=str(path))
    except SyntaxError:
        return []

    out: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        action = _iotask_action_argument(node)
        if action is None:
            continue
        name = None
        if isinstance(action, ast.Name):
            name = action.id
        elif (
            isinstance(action, ast.Attribute)
            and isinstance(action.value, ast.Name)
            and action.value.id in _WRAPPER_MODULES
        ):
            name = action.attr
        if name in SELF_DISPATCHING_WRAPPERS:
            out.append((node.lineno, name))
    return out


def test_no_iotask_wrap_of_motion_wrappers():
    findings: list[str] = []
    for path in _iter_production_python_files():
        for lineno, name in _violations_in_file(path):
            rel = path.relative_to(REPO_ROOT)
            findings.append(f'{rel}:{lineno} wraps {name} in IOTask')

    assert not findings, (
        'Self-dispatching motion wrappers must not be wrapped in IOTask. '
        'Call them directly; the wrapper submits the hardware IOTask itself. '
        'Offending sites:\n  ' + '\n  '.join(findings)
    )
