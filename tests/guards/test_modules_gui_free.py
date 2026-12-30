# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""src/_lumascope/modules/ imports no GUI framework and no window's code.

The layering rule is that src/_lumascope/modules/ sits below the GUI, so a headless or REST
caller can import any of it without a display. That held only by habit: the
previous guard read source LINE BY LINE, skipped indented lines as "deferred
imports", guessed at triple-quoted strings, and listed files with a
non-recursive glob -- so it saw 84 of the 99 files under src/_lumascope/modules/ and none of
src/_lumascope/modules/lumascope_api/, which is the L2 surface the rule most exists to
protect. Both real violations in the tree were function-local, so it reported
a clean sweep while both stood.

An AST walk sees every import node at any nesting depth, in every file the
package actually contains. A deferred import is still an import: it fails at
call time on a headless host, which is worse than failing at import time
because it fails in front of a user.
"""

from __future__ import annotations

from tests.ast_seams import imported_names, iter_package_modules

# No exemption. The one file that held one -- the GUI's event subscriber --
# now lives in the window, where its widget writes belong. A window's import under
# src/_lumascope/modules/ has no legitimate form: the work belongs in the window, or the host
# injects what the lower layer needs.
_UI_IMPORT_EXEMPT: frozenset[str] = frozenset()

# No allowlist. A GUI-framework import in src/_lumascope/modules/ has no legitimate form:
# the work either belongs in the window, or it needs a scheduler injected by the
# host. Enumerating exceptions here would re-admit exactly what the rule
# forbids.
_FRAMEWORK_IMPORT_EXEMPT: frozenset[str] = frozenset()


def _violations(prefix: str, exempt: frozenset[str]) -> list[str]:
    found = []
    for rel_path, tree in iter_package_modules(('src/_lumascope/modules',)):
        if rel_path in exempt:
            continue
        for lineno, name in imported_names(tree):
            if name == prefix or name.startswith(f'{prefix}.'):
                found.append(f'{rel_path}:{lineno} imports {name}')
    return found


def test_modules_imports_no_gui_framework():
    violations = [
        hit
        for framework in ('kivy', 'PySide6')
        for hit in _violations(framework, _FRAMEWORK_IMPORT_EXEMPT)
    ]
    assert not violations, (
        'src/_lumascope/modules/ must import no GUI framework -- a headless or REST caller '
        'imports these:\n  ' + '\n  '.join(violations)
    )


def test_modules_imports_no_window():
    violations = [hit for window in ('ui', 'qt') for hit in _violations(window, _UI_IMPORT_EXEMPT)]
    assert not violations, (
        'src/_lumascope/modules/ sits below the GUI and must not import it:\n  '
        + '\n  '.join(violations)
    )


def test_the_sweep_reaches_the_whole_package():
    """The gap that let both real violations hide.

    The retired guard globbed src/_lumascope/modules/*.py non-recursively, so the L2 API
    package was never examined. Pin the walker's reach directly, or a future
    narrowing goes unnoticed exactly the way the last one did.
    """
    swept = {rel for rel, _ in iter_package_modules(('src/_lumascope/modules',))}
    assert 'src/_lumascope/modules/lumascope_api/__init__.py' in swept or any(
        rel.startswith('src/_lumascope/modules/lumascope_api/') for rel in swept
    ), 'the sweep must reach src/_lumascope/modules/lumascope_api/'
    assert any(rel.startswith('src/_lumascope/modules/plugins/') for rel in swept), (
        'the sweep must reach src/_lumascope/modules/plugins/'
    )
    assert len(swept) > 90, f'expected the whole package, swept only {len(swept)}'


def test_the_exemption_is_real():
    """An exemption for a file with nothing to exempt is a stale allowlist."""
    for rel_path, tree in iter_package_modules(('src/_lumascope/modules',)):
        if rel_path not in _UI_IMPORT_EXEMPT:
            continue
        assert any(name.split('.')[0] in ('ui', 'qt') for _, name in imported_names(tree)), (
            f"{rel_path} is exempt from the ban on the window's code but imports none of it"
        )
