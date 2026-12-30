# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""AST seam checks: assert a function/method EXISTS on a production
module without pinning its source text.

A string pin like ``'def x(' in src`` breaks when the signature is
reformatted, wrapped, or gains a parameter; an AST lookup asserts the
seam itself (name, optionally parameter names and return annotation)
and survives any behavior-preserving refactor. Use these helpers for
"the API/driver must implement X" locks; keep behavioral assertions
for what X actually does.
"""

from __future__ import annotations

import ast
import subprocess
from functools import lru_cache
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

_DEF_TYPES = (ast.FunctionDef, ast.AsyncFunctionDef)


# Bounded: a scan of every file otherwise leaves some four million tree objects
# in its worker, and each full collection after it walks them all, seconds long
# on a slow runner.
@lru_cache(maxsize=16)
def parse_module(rel_path: str) -> ast.Module:
    """Parse a production module, keeping the last few parsed."""
    return ast.parse((REPO_ROOT / rel_path).read_text(encoding='utf-8'))


def iter_package_modules(packages):
    """Yield ``(rel_path, ast.Module)`` for every ``.py`` under ``packages``.

    The one walker for whole-package AST scans, so guards that sweep
    `src/_lumascope/modules/` share it instead of each hand-rolling a
    `rglob` + `ast.parse` loop. Paths are POSIX-relative to the repo
    root and sorted, so failure messages are stable across platforms.
    A package git tracks nothing under is refused (``tracked_files``).
    """
    for rel_path in tracked_files(packages):
        path = REPO_ROOT / rel_path
        yield (
            rel_path,
            ast.parse(path.read_text(encoding='utf-8'), filename=str(path)),
        )


def imported_names(tree: ast.Module):
    """Yield ``(lineno, dotted_name)`` for every import anywhere in the module.

    Every ``import`` and absolute ``from`` at any nesting depth -- a
    deferred import is still an import, and fails at call time on a host
    without its target -- and every ``__import__`` / ``importlib.import_module``
    whose first argument is a literal. A relative import has no root to
    police; a computed name cannot be read here.
    """
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            if node.level == 0 and node.module:
                yield node.lineno, node.module
        elif isinstance(node, ast.Import):
            for alias in node.names:
                yield node.lineno, alias.name
        elif (
            isinstance(node, ast.Call)
            and _names_a_dynamic_import(node.func)
            and node.args
            and isinstance(node.args[0], ast.Constant)
            and isinstance(node.args[0].value, str)
        ):
            yield node.lineno, node.args[0].value


def _names_a_dynamic_import(func: ast.AST) -> bool:
    if isinstance(func, ast.Name):
        return func.id in ('__import__', 'import_module')
    return isinstance(func, ast.Attribute) and func.attr == 'import_module'


def tracked_files(folders=None, pattern='**/*.py', root=None) -> list[str]:
    """The files the repository tracks, repo-relative POSIX paths, sorted.

    The one lister of the repository's files: every scan of a source
    folder reads through it. ``pattern`` is read as ``pathlib`` reads a
    glob, relative to each folder (git's ``:(glob)`` pathspec: ``*``
    stays inside one folder, ``**`` crosses any number of them). With
    ``folders``, each folder's matching files; a folder git tracks no
    file of any kind under raises ``FileNotFoundError`` naming it, so a
    scan of a folder that moved or was never there fails instead of
    passing over nothing, while a folder holding files, none matching,
    answers no files. With no folders, the files matching ``pattern``
    from the root: the default is every ``.py`` in the tree.

    Tracked only. The disk under the root holds more than the tree:
    ignored census scripts under ``build/``, ``.hypothesis/``, a clone
    dropped beside the code, an untracked scratch file. A scan that
    reads them moves with files outside the tree a suite run is
    recorded against (a MicroPython clone under ``build/`` failed the
    compile guard on the clone's own tests, 2026-09-23); a new file is
    read once it is staged. ``root`` is the git tree answered for, read
    at the call so a redirected ``REPO_ROOT`` (``tools/ratchet_history``)
    is the tree listed.
    """
    root = REPO_ROOT if root is None else root
    if folders is None:
        return _git_ls_files(root, [f':(glob){pattern}'])
    folders = [str(folder).strip('/') for folder in folders]
    holding = _git_ls_files(root, [f':(literal){folder}/' for folder in folders])
    for folder in folders:
        if not any(path.startswith(f'{folder}/') for path in holding):
            raise FileNotFoundError(f'git tracks no file under {folder!r} in {root}')
    return _git_ls_files(root, [f':(glob){folder}/{pattern}' for folder in folders])


def _git_ls_files(root, pathspecs) -> list[str]:
    listed = subprocess.run(
        ['git', 'ls-files', '-z', '--', *pathspecs],
        cwd=root,
        capture_output=True,
        check=True,
    )
    return sorted({path for path in listed.stdout.decode().split('\0') if path})


def module_name(rel_path: str) -> str:
    """The name a production file is imported by, from its repo-relative path.

    A package is imported by its own name: as ``<package>.__init__`` it
    would load a second time and define every class in it twice, which a
    guard reading classes by name then sees as two classes. A file under
    ``src/`` is imported from there, so ``src`` is no part of its name, for
    the same reason.
    """
    parts = Path(rel_path).with_suffix('').parts
    if parts[0] == 'src':
        parts = parts[1:]
    return '.'.join(parts[:-1] if parts[-1] == '__init__' else parts)


# In qt/ and not the window: its tests, its bench, and what they build an installation with.
_NOT_THE_WINDOW = ('qt/tests/', 'qt/bench/', 'qt/testing.py')


def gui_files() -> list[str]:
    """The GUI's own ``.py`` files, repo-relative, sorted: each window's folder and its entry script.

    The one answer to which files are the GUI, for every guard that holds a
    rule over its code: the Qt window (``qt/`` without its tests, its bench
    and ``testing.py``, with ``lumaviewpro_qt.py``) and the Kivy window
    (``ui/``, with ``lumaviewpro.py``) while the tree holds it.
    """
    qt = [path for path in tracked_files(('qt',)) if not path.startswith(_NOT_THE_WINDOW)]
    return sorted([*qt, 'lumaviewpro_qt.py', *tracked_files(('ui',)), 'lumaviewpro.py'])


def gui_modules():
    """Yield ``(rel_path, ast.Module)`` for every file of the GUI (``gui_files``)."""
    for rel_path in gui_files():
        yield rel_path, parse_module(rel_path)


def production_modules():
    """Yield ``(rel_path, ast.Module)`` for the API's modules and the GUI (``gui_modules``)."""
    yield from iter_package_modules(('src/_lumascope/modules',))
    yield from gui_modules()


def walk_defs(body, prefix=''):
    """Yield ``(qualname, node)`` for every def, methods and closures included."""
    for node in body:
        if isinstance(node, ast.ClassDef):
            yield from walk_defs(node.body, f'{prefix}{node.name}.')
        elif isinstance(node, _DEF_TYPES):
            qualname = f'{prefix}{node.name}'
            yield qualname, node
            yield from walk_defs(node.body, f'{qualname}.')


def innermost_subscript_key(node, keys):
    """The literal key in ``keys`` at the innermost slice of a subscript chain, else None.

    A fact written one level in -- ``settings['section'][n] = ...`` --
    has its key at the inner slice, so a slice-only match on the outer
    subscript would miss it.
    """
    while isinstance(node, ast.Subscript):
        key = node.slice
        if isinstance(key, ast.Constant) and key.value in keys:
            return key.value
        node = node.value
    return None


def writers_of_settings_keys(keys) -> set[tuple[str, str]]:
    """``(rel_path, qualname)`` for every production function that writes one of ``keys``.

    A write is a subscript store into the live settings store
    (``settings_store_root``) whose innermost literal key is in ``keys``, or
    an ``set_setting(path, ...)`` / ``_store_setting(path, ...)`` call
    whose dotted path ends in one -- the path's last segment is the key a
    subscript store would name innermost. A store keyed the same into any
    other dict (a file's record, a snapshot, a recording's claim) is not a
    write of the setting. The census a single-writer guard pins against:
    the guard names the one home of each fact and this returns everywhere
    that fact is written.
    """
    found = set()
    for rel_path, tree in production_modules():
        for qualname, fn in walk_defs(tree.body):
            aliases = settings_store_aliases(fn)
            for node in ast.walk(fn):
                if isinstance(node, ast.Subscript) and isinstance(node.ctx, ast.Store):
                    if innermost_subscript_key(node, keys) is not None and settings_store_root(
                        node.value, aliases
                    ):
                        found.add((rel_path, qualname))
                elif (
                    isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Attribute)
                    and node.func.attr in ('set_setting', '_store_setting')
                    and node.args
                    and _settings_path_leaf(node.args[0]) in keys
                ):
                    found.add((rel_path, qualname))
    return found


# The live settings store's names: ``settings`` everywhere, and
# ``settings_dict`` in settings_init's preparation of a loaded file, where
# the dict being repaired is the store every host then runs on.
_SETTINGS_STORE_NAMES = frozenset({'settings', 'settings_dict'})


def settings_store_root(node: ast.AST, aliases: set[str]) -> bool:
    """Whether ``node`` reaches the live settings store.

    The store is a name in ``_SETTINGS_STORE_NAMES``, an attribute chain
    ending ``.settings``, a subscript, ``.get`` or other call chain rooted
    there, or a local in ``aliases`` (``settings_store_aliases``). The one
    resolver for the guards that count the store's writers and its readers'
    second values.
    """
    while isinstance(node, (ast.Subscript, ast.Attribute, ast.Call)):
        if isinstance(node, ast.Attribute) and node.attr == 'settings':
            return True
        node = node.func if isinstance(node, ast.Call) else node.value
    return isinstance(node, ast.Name) and (node.id in _SETTINGS_STORE_NAMES or node.id in aliases)


def settings_store_aliases(fn: ast.AST) -> set[str]:
    """Locals bound to the live settings or a block inside it, in this function.

    A block is reached by subscript (``settings['video']``), by ``.get``
    (``settings.get('video', {})``), or by either behind an ``or``
    (``settings.get('video') or {}``), so a read through the local is a
    read of the store.
    """
    found: set[str] = set()
    for node in ast.walk(fn):
        if not (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
        ):
            continue
        value = node.value
        if isinstance(value, ast.BoolOp) and isinstance(value.op, ast.Or):
            value = value.values[0]
        binds = (
            isinstance(value, ast.Subscript)
            or (isinstance(value, ast.Attribute) and value.attr == 'settings')
            or (
                isinstance(value, ast.Call)
                and isinstance(value.func, ast.Attribute)
                and value.func.attr == 'get'
            )
        )
        if binds and settings_store_root(value, found):
            found.add(node.targets[0].id)
    return found


def _settings_path_leaf(node: ast.AST) -> str | None:
    """The last segment of a settings path written as a literal or an f-string."""
    if isinstance(node, ast.JoinedStr) and node.values:
        node = node.values[-1]
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value.rsplit('.', 1)[-1]
    return None


def direct_call_names(fn) -> list[str]:
    """Names called in this function's OWN body; nested defs excluded.

    Without the exclusion an outer function would be credited with every
    call its closures make, and a "called exactly once" count would
    silently drift.
    """
    names = []
    stack = list(fn.body)
    while stack:
        node = stack.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                names.append(node.func.id)
            elif isinstance(node.func, ast.Attribute):
                names.append(node.func.attr)
        stack.extend(ast.iter_child_nodes(node))
    return names


def find_def(rel_path: str, name: str, class_name: str | None = None):
    """Return the FunctionDef node for ``name``, or None when absent.

    With ``class_name``, only that class's subtree is searched;
    otherwise the whole module (nested and method defs included).
    """
    tree = parse_module(rel_path)
    scopes: list[ast.AST] = [tree]
    if class_name is not None:
        scopes = [
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.ClassDef) and node.name == class_name
        ]
    for scope in scopes:
        for node in ast.walk(scope):
            if isinstance(node, _DEF_TYPES) and node.name == name:
                return node
    return None


def assert_def(
    rel_path: str,
    name: str,
    *,
    class_name: str | None = None,
    params: list[str] | None = None,
    has_params: list[str] | None = None,
    returns: str | None = None,
    msg: str = '',
) -> None:
    """Assert the function exists; optionally check its signature seam.

    Args:
        params: exact positional-arg name list (including self) when the
            full parameter list is the contract.
        has_params: parameter names that must be present (by name,
            positional or keyword-only) without constraining the rest.
        returns: the return annotation as source text (e.g. 'bool').
    """
    fn = find_def(rel_path, name, class_name)
    assert fn is not None, msg or f'{rel_path}: def {name}(...) not found'
    if params is not None:
        actual = [a.arg for a in fn.args.args]
        assert actual == list(params), (
            f'{rel_path}: {name} params {actual} != expected {list(params)}. {msg}'
        )
    if has_params is not None:
        present = {a.arg for a in fn.args.args} | {a.arg for a in fn.args.kwonlyargs}
        missing = [p for p in has_params if p not in present]
        assert not missing, f'{rel_path}: {name} missing param(s) {missing}. {msg}'
    if returns is not None:
        actual_ret = ast.unparse(fn.returns) if fn.returns is not None else None
        assert actual_ret == returns, (
            f'{rel_path}: {name} return annotation {actual_ret!r} != {returns!r}. {msg}'
        )


# --- A guard's table of names says what kind of name it holds ---
#
# A guard that searches production for the names in a hardcoded table passes
# with nothing checked once one of those names is renamed or deleted: the
# search finds no site, which reads as no offender. Every table of names in
# tests/guards is built as one of these four, and
# tests/guards/test_every_name_table_is_classified.py holds each kind to its
# meaning.


class MemberNames(frozenset):
    """Production member names a guard looks for, and the modules that define them.

    Each name must be defined in one of ``owners`` (repo-relative module or
    package paths): a rename or a deletion fails the classification guard
    instead of narrowing the guard that lists it.
    """

    def __new__(cls, owners: str | tuple[str, ...], names):
        table = super().__new__(cls, names)
        table.owners = (owners,) if isinstance(owners, str) else tuple(owners)
        return table


class RetiredNames(frozenset):
    """Names a guard holds absent: the guard listing them asserts that, not this."""


class Packages(frozenset):
    """Directories or modules a guard scans, each of which must exist under ``under``."""

    def __new__(cls, names, under: str = ''):
        table = super().__new__(cls, names)
        table.under = under
        return table


class Words(frozenset):
    """Names that are not production members: packages, library calls, settings keys, values."""


def defined_names(rel_path: str) -> set[str]:
    """Every name a production module, or every module of a package, defines.

    Defs, classes, parameters, assignments and ``self`` attributes.
    """
    if (REPO_ROOT / rel_path).is_dir():
        return set().union(*(defined_names(path) for path in tracked_files((rel_path,))))
    names: set[str] = set()
    for node in ast.walk(parse_module(rel_path)):
        if isinstance(node, (*_DEF_TYPES, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, ast.arg):
            names.add(node.arg)
        elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            names.add(node.id)
        elif (
            isinstance(node, ast.Attribute)
            and isinstance(node.ctx, ast.Store)
            and isinstance(node.value, ast.Name)
            and node.value.id == 'self'
        ):
            names.add(node.attr)
    return names


_LOG_METHODS = Words({'debug', 'info', 'warning', 'warn', 'error', 'exception', 'critical', 'log'})


def _is_logger_call(node: ast.AST) -> bool:
    if not (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr in _LOG_METHODS
    ):
        return False
    receiver = node.func.value
    name = receiver.attr if isinstance(receiver, ast.Attribute) else getattr(receiver, 'id', '')
    name = name.lower()
    return name.endswith('logger') or name in ('log', '_log')


def _docstring(node: ast.AST) -> ast.AST | None:
    body = getattr(node, 'body', None)
    if (
        isinstance(node, (ast.Module, ast.ClassDef, *_DEF_TYPES))
        and body
        and isinstance(body[0], ast.Expr)
        and isinstance(body[0].value, ast.Constant)
        and isinstance(body[0].value.value, str)
    ):
        return body[0].value
    return None


def sentences_a_person_reads(tree: ast.Module) -> list[tuple[int, str, str]]:
    """``(line, enclosing class, text)`` for each string in ``tree`` a person may read.

    Every string that is neither a docstring nor a logger call's argument,
    an f-string's literal parts joined, its whitespace collapsed. A string
    with no whitespace is a name or a path, never a sentence, and is left out.
    """
    unread = set()
    for node in ast.walk(tree):
        doc = _docstring(node)
        if doc is not None:
            unread.add(id(doc))
        if _is_logger_call(node):
            for arg in [*node.args, *(k.value for k in node.keywords)]:
                unread.update(id(n) for n in ast.walk(arg))

    found = []

    def visit(node: ast.AST, cls: str) -> None:
        if isinstance(node, ast.ClassDef):
            cls = node.name
        if id(node) not in unread:
            text = None
            if isinstance(node, ast.JoinedStr):
                text = ''.join(v.value for v in node.values if isinstance(v, ast.Constant))
                unread.update(id(v) for v in node.values)
            elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                text = node.value
            if text is not None and any(c.isspace() for c in text.strip()):
                found.append((node.lineno, cls, ' '.join(text.split())))
        for child in ast.iter_child_nodes(node):
            visit(child, cls)

    visit(tree, '')
    return found
