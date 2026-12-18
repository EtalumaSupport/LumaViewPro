"""A test's child process that builds a real scope refuses the serial layer for itself.

The suite's refusal of a real serial port (``tests/serial_refusal.py``) is
installed in the pytest process; a child process the suite starts with
``sys.executable`` inherits none of it, nor any fixture's stand-in. A child
script that built a real scope therefore searched the host's USB for its
boards: during a full run one held a Pico on the Mac's USB as a motor board
for about 40 s while firmware was reading it. Every such script calls
``serial_refusal.refuse_in_this_child()``, which exits the child non-zero if
anything reaches the serial layer, so the boards have to be stood in.

The scripts are the string constants in the test files that parse as Python
and build a scope (``ScopeSession.create``, ``construct_scope`` or
``Lumascope``) without ``simulate=True``. Script files a child runs are not
walked: the one that builds a real scope, the capability harness, does it
only behind its ``--hardware`` door.
"""

import ast
from pathlib import Path

from tests.ast_seams import REPO_ROOT, tracked_files


def _builds_a_real_scope(call: ast.Call) -> bool:
    """``ScopeSession.create``, ``construct_scope`` or ``Lumascope``, without ``simulate=True``."""
    builds = ast.unparse(call.func) in ('ScopeSession.create', 'construct_scope', 'Lumascope')
    return builds and not any(
        kw.arg == 'simulate' and isinstance(kw.value, ast.Constant) and kw.value.value is True
        for kw in call.keywords
    )


def _refuses_the_serial_layer(script: ast.Module) -> bool:
    return any(
        isinstance(node, ast.Call)
        and (
            (isinstance(node.func, ast.Attribute) and node.func.attr == 'refuse_in_this_child')
            or (isinstance(node.func, ast.Name) and node.func.id == 'refuse_in_this_child')
        )
        for node in ast.walk(script)
    )


def _imports_the_api(script: ast.Module) -> bool:
    return any(
        (isinstance(node, ast.ImportFrom) and (node.module or '').startswith('_lumascope'))
        or (
            isinstance(node, ast.Import)
            and any(alias.name.startswith('_lumascope') for alias in node.names)
        )
        for node in ast.walk(script)
    )


def _child_scripts(source: str):
    """(line, script) for each string constant in ``source`` that parses as
    Python and imports the API: a label such as ``'Lumascope()'`` parses too,
    and builds nothing."""
    for node in ast.walk(ast.parse(source)):
        if not (isinstance(node, ast.Constant) and isinstance(node.value, str)):
            continue
        if '_lumascope' not in node.value:
            continue
        try:
            script = ast.parse(node.value)
        except SyntaxError:
            continue
        if _imports_the_api(script):
            yield node.lineno, script


def test_every_child_script_that_builds_a_real_scope_refuses_the_serial_layer():
    offenders = []
    for rel in tracked_files(['tests']):
        source = Path(REPO_ROOT, rel).read_text(encoding='utf-8')
        for line, script in _child_scripts(source):
            builds = [
                node
                for node in ast.walk(script)
                if isinstance(node, ast.Call) and _builds_a_real_scope(node)
            ]
            if builds and not _refuses_the_serial_layer(script):
                offenders.append(f'{rel}:{line}')
    assert offenders == [], (
        'a child script builds a real scope without '
        "tests.serial_refusal.refuse_in_this_child(), so it reaches the host's "
        f'serial ports: {offenders}'
    )
