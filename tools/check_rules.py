#!/usr/bin/env python3
"""Mechanical pre-commit gate for the numbered CLAUDE.md rules.

This file is BYTE-IDENTICAL in the LumaViewPro and Firmware repos -- one
canonical implementation, two tracked copies. The os_census drift
detector fails loud when the two copies diverge; edit both together.
Which checks run in which repo is decided by `_REPO_CHECK_MAP`, keyed by
the `[tool.etaluma] repo` value in the repo's own pyproject.toml (never
a path substring, which lies in renamed clones and worktrees).

Run as a pre-commit hook (via tools/install_hooks.py) or directly:

    python tools/check_rules.py --staged
    python tools/check_rules.py --staged --all
    python tools/check_rules.py --paths src/_lumascope/drivers/foo.py src/_lumascope/drivers/bar.py

Default mode in --staged is diff-only: violations are reported only when
they appear on lines added by the staged commit. Pre-existing violations
in untouched lines are not blocked. Use --all to flag every violation in
every modified file (useful for cleanup sweeps).

Checks implemented (universal -- both repos):
    build_untracked -- nothing under build/ is committed (BLOCK on any staged
                add, modify or rename into it): the directory is local evidence,
                clones and toolchains; 1,020 files got in by convention alone
    rule_24  -- ASCII-only over the full source text per CLAUDE.md spec
                ('every string ... every comment ... every docstring ...
                every identifier in .py / .c / .h / .kv / similar files').
                Source-text scan (not AST), so escape sequences like
                '\\r\\n' read as ASCII source even though the resolved
                string value contains U+000D. File-level exempt:
                test_check_rules*.py.
    rule_27a -- no `# TODO` / `# FIXME` / `# XXX` in source comments
    rule_27b -- no rule / audit / session / smoke / wave / phase IDs in comments
    rule_27d -- same patterns as 27b but applied to docstrings
    rule_28  -- no internal IDs and no exception reprs in
                notifications.{level} string args
    rule_35d -- no bare scope.<method> for methods relocated to sub-APIs
    rule_42  -- WARN on "healthy"/"fine"/"within range" in comments without a
                `PERFORMANCE_BUDGETS.md` cite in the same file

LumaViewPro-only (kv_ascii + cv2_channel + rule_37 families):
    rule_37  -- a PUBLIC function in src/_lumascope/modules/, src/_lumascope/drivers/, or a top-level
                script that a staged commit adds or touches must carry
                full type hints (params + return); the untouched legacy
                backlog is never demanded (ratchet RULED 2026-08-24)
    rule_24 over staged .kv files, and the cv2_channel_* guards that keep
    channel order / bit depth / false-color application on their canonical
    routes:
    cv2_channel_io          -- bare cv2.imread/imwrite/VideoWriter
    cv2_channel_false_color -- add_false_color outside the display/encode
                               boundary
    tifffile_one_importer   -- tifffile imported outside image_utils, whose
                               writers own the codec and record and whose
                               load_pixels owns the depth

Firmware-only (doc_status family):
    rule_45  -- plan/audit docs (AUDIT_*.md, *_PLAN*.md in docs/) carry a
                `## Status` section (WARN if absent) and an edit to such a
                doc must touch that section (BLOCK)
    daily_log_frozen -- the un-suffixed docs/DAILY_LOG.md is frozen; an
                edit that grows it is BLOCKED (append to the monthly
                shard docs/DAILY_LOG_<YYYY-MM>.md)
    daily_log_ordering -- shard entries are newest-first; an entry dated
                newer than the one above it, or after today, is BLOCKED
                (insert at top, dated by `date`)
    daily_log_entries_kept -- a shard commit that drops an entry HEAD has
                is BLOCKED (a prepend that truncated the file)
    handover_shape -- a live docs/SESSION_HANDOVER_*.md gains no heading
                outside Branch tips / Next / Rulings, and a new one has
                Branch tips and Next, Rulings only when there is one
                (WARN, diff-aware)
    handover_length -- a live docs/SESSION_HANDOVER_*.md a commit grows is
                at most 150 words (WARN, diff-aware)
    next_file_tiers -- every row of a docs/NEXT_*.md a commit touches
                starts with its tier, (before 4.0), (after 4.0) or
                (internal), and the rows run in that order (BLOCK)
    next_row_length -- every row of a docs/NEXT_*.md a commit touches is
                at most 300 words (WARN)

Severities: 'block' fails the commit (exit 1); 'warn' prints to stderr
but does not affect exit code.

Exit code: 0 clean (warns allowed), 1 blocks present, 2 repo identity
undeterminable (a gate that cannot know which checks apply must not
silently pass).
"""

from __future__ import annotations

import argparse
import ast
import datetime
import io
import re
import subprocess
import sys
import tokenize
import tomllib
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

# Which check families run in which repo. Keys are the `[tool.etaluma]
# repo` values in each repo's pyproject.toml. The split preserves each
# repo's pre-unification behavior exactly: the kv/cv2 families never ran
# in Firmware, the doc-status family never ran in LumaViewPro.
_REPO_CHECK_MAP: dict[str, dict[str, bool | str]] = {
    'lumaviewpro': {
        'kv_ascii': True,
        'cv2_channel': True,
        'doc_status': False,
        'rule_37': True,
        'sibling': 'Firmware',
    },
    'etaluma-firmware': {
        'kv_ascii': False,
        'cv2_channel': False,
        'doc_status': True,
        'rule_37': False,
        'sibling': 'LumaViewPro',
    },
}


def _repo_config() -> dict[str, bool | str]:
    """Resolve the current repo's check families, failing LOUD on doubt.

    The key comes from `[tool.etaluma] repo` in the pyproject.toml at the
    git toplevel. A gate that cannot determine which checks apply must
    refuse to pass rather than silently run the wrong subset.
    """
    try:
        top = subprocess.check_output(
            ['git', 'rev-parse', '--show-toplevel'], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (subprocess.CalledProcessError, OSError) as e:
        print(f'check_rules: cannot locate the git toplevel: {e}', file=sys.stderr)
        raise SystemExit(2) from e
    pyproject = Path(top) / 'pyproject.toml'
    try:
        data = tomllib.loads(pyproject.read_text(encoding='utf-8'))
    except (OSError, tomllib.TOMLDecodeError) as e:
        print(f'check_rules: cannot read {pyproject}: {e}', file=sys.stderr)
        raise SystemExit(2) from e
    key = data.get('tool', {}).get('etaluma', {}).get('repo')
    config = _REPO_CHECK_MAP.get(key)
    if config is None:
        print(
            f'check_rules: unknown or missing [tool.etaluma] repo key {key!r} in '
            f'{pyproject}; expected one of {sorted(_REPO_CHECK_MAP)}',
            file=sys.stderr,
        )
        raise SystemExit(2)
    return config


@dataclass
class Violation:
    path: str
    line: int
    col: int
    rule: str
    message: str
    severity: str = 'block'  # 'block' = exit 1; 'warn' = stderr only

    def format(self) -> str:
        prefix = 'WARN ' if self.severity == 'warn' else ''
        return f'{prefix}{self.path}:{self.line}:{self.col} {self.rule}: {self.message}'


_NON_ASCII = re.compile(r'[^\x09\x0a\x20-\x7e]')

_TODO_PATTERN = re.compile(r'\b(TODO|FIXME|XXX)\b')

_COMMENT_ID_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r'\bRule\s+\d+\b'), 'Rule N reference'),
    (re.compile(r'\baudit\s+[A-Z][A-Za-z0-9_-]*\b', re.IGNORECASE), 'audit reference'),
    # Snake-case audit-doc identifiers -- the form audit docs ship with
    # as filenames. Distinct from the natural-language pattern above
    # because the snake-case form has no space between the keyword and
    # the rest of the identifier.
    (re.compile(r'\bAUDIT_[A-Z][A-Z0-9_-]*\b'), 'AUDIT_* doc reference'),
    (re.compile(r'\bfix\s+#\d+\b', re.IGNORECASE), 'fix #N reference'),
    (re.compile(r'\bsession\s+\d+\b', re.IGNORECASE), 'session N reference'),
    (re.compile(r'\bSmoke\s+\d+\b'), 'Smoke N reference'),
    (re.compile(r'\bWave\s+\d+\b'), 'Wave N reference'),
    (re.compile(r'\bPhase\s+[A-Z]\b'), 'Phase X reference'),
)

_INTERNAL_ID_PATTERN = re.compile(r'\b(A\d+|LV-\d+|F\d+|M\d+|LVP-A-\d+|Rule\s+\d+)\b')

_RULE_42_TRIGGER = re.compile(r'\b(healthy|fine|within\s+range)\b', re.IGNORECASE)
_RULE_42_SUPPRESS = re.compile(r'PERFORMANCE_BUDGETS\.md')

_NOTIFICATIONS_BASES = frozenset({'notifications'})
_NOTIFICATIONS_METHODS = frozenset({'info', 'warning', 'error', 'critical'})


def _is_notification_call(node: ast.AST) -> bool:
    if not isinstance(node, ast.Call):
        return False
    fn = node.func
    return (
        isinstance(fn, ast.Attribute)
        and isinstance(fn.value, ast.Name)
        and fn.value.id in _NOTIFICATIONS_BASES
        and fn.attr in _NOTIFICATIONS_METHODS
    )


_EXC_REPR_NAMES = frozenset({'e', 'ex', 'exc', 'err', 'error', 'exception', 'exc_type'})


def _expr_is_exception_repr(expr: ast.AST) -> bool:
    """True when an f-string replacement field renders a caught exception's
    repr or class name -- the pattern that leaks SDK / registry internals
    into an L1 popup. Matches a caught-exception name (`{e}`, `{exc}`, ...),
    `{type(x).__name__}`, a bare `{type(x)}`, and `repr(e)` / `str(e)` over
    such a name. The exception detail belongs in the paired logger call, not
    the user-facing body.
    """
    if isinstance(expr, ast.Name):
        return expr.id in _EXC_REPR_NAMES
    if isinstance(expr, ast.Attribute) and expr.attr == '__name__':
        inner = expr.value
        if (
            isinstance(inner, ast.Call)
            and isinstance(inner.func, ast.Name)
            and inner.func.id == 'type'
        ):
            return True
    if isinstance(expr, ast.Call) and isinstance(expr.func, ast.Name):
        if expr.func.id == 'type':
            return True
        if expr.func.id in ('repr', 'str') and expr.args:
            first = expr.args[0]
            return isinstance(first, ast.Name) and first.id in _EXC_REPR_NAMES
    return False


def _notification_exc_reprs(call: ast.Call) -> list[tuple[int, int]]:
    """Return (line, col) for every f-string replacement field in `call`'s
    direct arguments that renders an exception repr / class name."""
    hits: list[tuple[int, int]] = []
    arg_roots: list[ast.AST] = list(call.args)
    arg_roots.extend(kw.value for kw in call.keywords)
    for root in arg_roots:
        for child in _walk_excluding_calls(root):
            if isinstance(child, ast.FormattedValue) and _expr_is_exception_repr(child.value):
                hits.append((child.lineno, child.col_offset))
    return hits


def _walk_excluding_calls(node: ast.AST):
    """Walk AST yielding `node` and its descendants, but skipping into Call subtrees.

    A nested Call inside an arg expression (e.g. `logger.info(f"x: {f()}")`)
    has its own argument scope and may itself be checked separately if it's
    a logger/notification call. We don't want strings inside its args to
    count toward the outer call's args.
    """
    yield node
    for child in ast.iter_child_nodes(node):
        if isinstance(child, ast.Call):
            continue
        yield from _walk_excluding_calls(child)


def _arg_string_constants(call: ast.Call) -> list[tuple[str, int, int]]:
    """Return (string, line, col) for every str Constant reachable from
    `call`'s direct arguments (and any non-Call subtrees of those args)."""
    results: list[tuple[str, int, int]] = []
    arg_roots: list[ast.AST] = list(call.args)
    arg_roots.extend(kw.value for kw in call.keywords)
    for root in arg_roots:
        for child in _walk_excluding_calls(root):
            if isinstance(child, ast.Constant) and isinstance(child.value, str):
                results.append((child.value, child.lineno, child.col_offset))
    return results


def _is_rule_24_exempt(path: str) -> bool:
    """File-level exempt: test files whose purpose is to construct
    synthetic non-ASCII fixtures for the rule_24 check itself. Pattern
    matches test_check_rules*.py (sibling variants included).
    """
    norm = path.replace('\\', '/')
    basename = norm.rsplit('/', 1)[-1]
    return basename.startswith('test_check_rules')


def _check_rule_24(source: str, path: str) -> list[Violation]:
    """ASCII-only check over the full source text.

    Per CLAUDE.md Rule 24, every string + every comment + every
    docstring + every identifier in .py / .c / .h / .kv files must be
    ASCII (0x20-0x7E plus tab + newline). Source-text line scan; this
    correctly excludes escape sequences like '\\r\\n' (the source bytes
    are ASCII even though the resolved string value contains U+000D).

    Exemption: file-level for `test_check_rules*.py` (synthetic fixtures).
    """
    if _is_rule_24_exempt(path):
        return []
    violations: list[Violation] = []
    for ln, line in enumerate(source.splitlines(), start=1):
        m = _NON_ASCII.search(line)
        if not m:
            continue
        ch = m.group(0)
        violations.append(
            Violation(
                path,
                ln,
                m.start(),
                'rule_24',
                f'non-ASCII char {ch!r} (U+{ord(ch):04X}) in source; '
                f"use ASCII (e.g. 'degC' not the degree sign, '--' not "
                f"the em-dash, 'um' not the micro sign)",
            )
        )
    return violations


def _check_rule_24_kv(content: str, path: str) -> list[Violation]:
    """Rule 24 ASCII-only check for .kv files.

    .kv files have no AST gate; the rule covers the entire file per
    CLAUDE.md ("every string in source, every comment, every docstring
    ... in .py / .c / .h / .kv / similar code files"). Same shape as
    `_check_rule_24` for .py; separate function because .kv has no
    file-level exempt today.
    """
    violations: list[Violation] = []
    for ln, line in enumerate(content.splitlines(), start=1):
        m = _NON_ASCII.search(line)
        if not m:
            continue
        ch = m.group(0)
        violations.append(
            Violation(
                path,
                ln,
                m.start(),
                'rule_24',
                f'non-ASCII char {ch!r} (U+{ord(ch):04X}) in .kv file; '
                f"use ASCII (e.g. 'um' not the micro sign, '--' not the em-dash)",
            )
        )
    return violations


def _check_rule_28(tree: ast.Module, path: str) -> list[Violation]:
    violations: list[Violation] = []
    for node in ast.walk(tree):
        if not _is_notification_call(node):
            continue
        for s, ln, col in _arg_string_constants(node):
            m = _INTERNAL_ID_PATTERN.search(s)
            if not m:
                continue
            violations.append(
                Violation(
                    path,
                    ln,
                    col,
                    'rule_28',
                    f'internal ID {m.group(0)!r} in notifications string; user-facing '
                    f'strings must not include rule tags / audit IDs / fix-N refs',
                )
            )
        for ln, col in _notification_exc_reprs(node):
            violations.append(
                Violation(
                    path,
                    ln,
                    col,
                    'rule_28',
                    'exception repr / class name in notifications string; user-facing '
                    'strings speak to researchers -- keep the exception detail in the '
                    'paired logger call, not the popup body',
                )
            )
    return violations


def _iter_comments(source: str) -> list[tokenize.TokenInfo]:
    """Return COMMENT tokens up to (but not including) the first tokenize error.

    Iterating manually rather than `list(...)`-on-the-generator preserves
    any comments emitted before a tokenize/syntax error mid-source.
    """
    comments: list[tokenize.TokenInfo] = []
    try:
        for tok in tokenize.tokenize(io.BytesIO(source.encode('utf-8')).readline):
            if tok.type == tokenize.COMMENT:
                comments.append(tok)
    except (tokenize.TokenError, SyntaxError, IndentationError):
        pass
    return comments


def _is_self_meta_path(path: str) -> bool:
    """The rule-check file's purpose is to talk about the rule
    keywords + patterns it enforces, which inherently requires
    mentioning the words "audit", "Rule N", etc. Exempt it from
    rule_27 self-flagging.
    """
    norm = path.replace('\\', '/')
    return norm.endswith('tools/check_rules.py') or norm == 'check_rules.py'


def _is_test_path(path: str) -> bool:
    """Test files are exempt from Rule 27a / 27b because naming the
    bug / issue / audit finding under regression IS the point of the
    test. ``test_issue_671_...`` and docstrings that cite the failing
    code path are load-bearing for the test's purpose; Rule 27's "no
    chronology" goal is the opposite shape -- production code.

    Matches files under any directory named ``tests`` OR whose basename
    starts with ``test_`` (the pytest convention).
    """
    norm = path.replace('\\', '/')
    if '/tests/' in norm or norm.startswith('tests/'):
        return True
    basename = norm.rsplit('/', 1)[-1]
    return basename.startswith('test_')


def _check_rule_27a(source: str, path: str) -> list[Violation]:
    if _is_test_path(path) or _is_self_meta_path(path):
        return []
    violations: list[Violation] = []
    for tok in _iter_comments(source):
        text = tok.string
        if 'TEMP:' in text:
            continue
        m = _TODO_PATTERN.search(text)
        if not m:
            continue
        violations.append(
            Violation(
                path,
                tok.start[0],
                tok.start[1],
                'rule_27a',
                f'`# {m.group(0)}` in source; extract to docs/TODO.md or delete',
            )
        )
    return violations


def _check_rule_27b(source: str, path: str) -> list[Violation]:
    if _is_test_path(path) or _is_self_meta_path(path):
        return []
    violations: list[Violation] = []
    for tok in _iter_comments(source):
        for pat, label in _COMMENT_ID_PATTERNS:
            m = pat.search(tok.string)
            if not m:
                continue
            violations.append(
                Violation(
                    path,
                    tok.start[0],
                    tok.start[1],
                    'rule_27b',
                    f'{label} {m.group(0)!r} in comment; record decisions, not chronology',
                )
            )
            break
    return violations


def _iter_docstring_lines(tree: ast.AST, lines: list[str]):
    """Yield (lineno, col, text) for each source line of each module /
    class / function docstring in the AST.

    Docstrings are string-literal expression statements, not COMMENT
    tokens, so the tokenize-based `_iter_comments` walk misses them.
    Rule 27 applies to docstrings too -- they end up in `help()`,
    `__doc__`, and IDE tooltips, so audit-doc IDs in docstrings are
    just as much chronology-leaking as comment refs.

    Line by line, as comments are read: the patterns' whitespace would
    otherwise match across a line break (a list item's number under a
    line ending in "session" read as a session reference), and a match is
    reported on its own line, the one the diff-only mode compares with
    the lines a commit added.
    """
    for node in ast.walk(tree):
        if not isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        if ast.get_docstring(node, clean=False) is None:
            continue
        first = node.body[0]
        for lineno in range(first.lineno, first.end_lineno + 1):
            start = first.col_offset if lineno == first.lineno else 0
            end = first.end_col_offset if lineno == first.end_lineno else None
            yield lineno, start, lines[lineno - 1][start:end]


def _check_rule_27d(tree: ast.AST, content: str, path: str) -> list[Violation]:
    """Same patterns as 27b (comments) but applied to docstrings."""
    if _is_test_path(path) or _is_self_meta_path(path):
        return []
    violations: list[Violation] = []
    # Python's own line breaks: str.splitlines also breaks at a form feed
    # and other separators the parser reads within a line, which would
    # number the lines unlike the AST's.
    lines = re.split(r'\r\n|\r|\n', content)
    for lineno, start, text in _iter_docstring_lines(tree, lines):
        for pat, label in _COMMENT_ID_PATTERNS:
            m = pat.search(text)
            if not m:
                continue
            violations.append(
                Violation(
                    path,
                    lineno,
                    start + m.start(),
                    'rule_27d',
                    f'{label} {m.group(0)!r} in docstring; record decisions, not chronology',
                )
            )
            break
    return violations


_TIFFFILE_OWNER = 'src/_lumascope/modules/image_utils.py'

_CV2_CHANNEL_IO_PATH_SCOPE = ('src/_lumascope/', 'ui/')
_CV2_CHANNEL_IO_FILE_EXEMPT = frozenset(
    {
        # image_utils.py owns load_pixels, the one read of a saved picture,
        # which turns a decoded colour file red-green-blue, plus the
        # imread_color / imwrite_color / videowriter_color capability-flag
        # wrappers. cv2 use is by definition boundary code.
        'src/_lumascope/modules/image_utils.py',
        # The simulated specimen keeps only a picture's brightest plane,
        # which no channel order changes.
        'src/_lumascope/drivers/simulated_specimen.py',
        # video_writer.py owns the cv2.VideoWriter XVID fallback for the
        # canonical VideoWriter class -- the wrapper that surrounding
        # callers consume; direct cv2.VideoWriter outside this class swaps
        # BGR / RGB at the file boundary.
        'src/_lumascope/modules/video_writer.py',
    }
)
_CV2_CHANNEL_IO_BANNED_ATTRS = frozenset({'imread', 'imdecode', 'imwrite', 'VideoWriter'})

_CV2_CHANNEL_FALSE_COLOR_BOUNDARY_PATHS = frozenset(
    {
        # The display / encode boundary where mono -> RGB false-color
        # widening is correct. Save / process callers must apply false
        # color via mono_to_rgb_falsecolor at the display / encode edge,
        # not at the storage edge -- mono fluorescence saves keep the
        # layer as TIFF metadata.
        'ui/main_display.py',
        'src/_lumascope/modules/video_capture.py',
        # Sanctioned save-layer exception: the user-opt-in false-color image
        # mode (default OFF) deliberately widens 16-bit fluorescence to
        # 3-channel RGB so it renders in color in Windows Preview, which
        # cannot read the TIFF-metadata color path. maybe_apply_false_color
        # is the single canonical gate for that opt-in; it no-ops when the
        # setting is off, preserving the mono-native default everywhere else.
        'src/_lumascope/modules/image_utils.py',
    }
)


def _check_tifffile_one_importer(tree: ast.AST, path: str) -> list[Violation]:
    """Block any import of tifffile in production code outside
    ``src/_lumascope/modules/image_utils.py``.

    Bug shape this prevents: a module that reaches tifffile itself can
    write a TIFF that bypasses ``write_tiff`` / ``write_hyperstack_tiff``
    (another codec or none, no false-color gate, none of the record the
    reader expects), or read one through a bare ``imread`` that hands back
    pixels with no significant-bit depth, so a right-aligned 12-bit frame
    scales ~16x dark. ``image_utils`` owns both sides: the two writers and
    ``load_pixels``, which returns the pixels and their depth together.
    Without the import, neither bypass can be written.

    Every import form is seen at any nesting depth. Test files are exempt
    via ``_is_test_path``: fixtures write their inputs directly.
    """
    if _is_test_path(path):
        return []
    norm = path.replace('\\', '/')
    if norm == _TIFFFILE_OWNER:
        return []
    violations: list[Violation] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            names = [node.module] if node.level == 0 and node.module else []
        elif isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
        else:
            continue
        for name in names:
            if name == 'tifffile' or name.startswith('tifffile.'):
                violations.append(
                    Violation(
                        path,
                        node.lineno,
                        node.col_offset,
                        'tifffile_one_importer',
                        f'imports {name}; only {_TIFFFILE_OWNER} may import '
                        f'tifffile. Write through image_utils.write_tiff / '
                        f'write_hyperstack_tiff and read through '
                        f'image_utils.load_pixels, which own the codec, the '
                        f'record and the depth.',
                    )
                )
    return violations


def _check_cv2_channel_io(tree: ast.AST, path: str) -> list[Violation]:
    """Block bare ``cv2.imread`` / ``cv2.imdecode`` / ``cv2.imwrite`` /
    ``cv2.VideoWriter`` in production ``src/_lumascope/`` and ``ui/``
    outside the canonical owner files.

    Bug shape this prevents: callers reach for ``cv2.imread`` /
    ``cv2.imwrite`` directly to read or write image files. cv2 is
    BGR-native; viewers (tifffile, FIJI, OS preview) and the rest of
    the pipeline are RGB-native, so a bare cv2 call swaps channels at
    the file boundary and silently corrupts color order. The canonical
    routes are ``image_utils.load_pixels``, the
    ``image_utils.imread_color`` / ``image_utils.imwrite_color`` /
    ``image_utils.videowriter_color`` capability-flag wrappers (which
    live in ``src/_lumascope/modules/image_utils.py``) and the
    ``_lumascope.modules.video_writer.VideoWriter`` wrapper class
    (which owns the cv2.VideoWriter XVID fallback).

    Path scope: only fires on ``src/_lumascope/`` and ``ui/`` sources. File-
    level exempt for the canonical owner files in
    ``_CV2_CHANNEL_IO_FILE_EXEMPT``. Test files exempt via
    ``_is_test_path``.
    """
    if _is_test_path(path):
        return []
    norm = path.replace('\\', '/')
    if not any(norm.startswith(scope) for scope in _CV2_CHANNEL_IO_PATH_SCOPE):
        return []
    if norm in _CV2_CHANNEL_IO_FILE_EXEMPT:
        return []
    violations: list[Violation] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        f = node.func
        if not isinstance(f, ast.Attribute):
            continue
        if (
            isinstance(f.value, ast.Name)
            and f.value.id == 'cv2'
            and f.attr in _CV2_CHANNEL_IO_BANNED_ATTRS
        ):
            violations.append(
                Violation(
                    path,
                    node.lineno,
                    node.col_offset,
                    'cv2_channel_io',
                    f'bare cv2.{f.attr} in src/_lumascope/ or ui/; route through '
                    f'image_utils.imread_color / imwrite_color / '
                    f'videowriter_color (capability-flag wrappers) or the '
                    f'canonical _lumascope.modules.video_writer.VideoWriter class. '
                    f'cv2 is BGR-native and bare calls swap channels at '
                    f'the file boundary.',
                )
            )
    return violations


def _check_cv2_channel_false_color(tree: ast.AST, path: str) -> list[Violation]:
    """Block ``add_false_color`` callsites outside the display / encode
    boundary.

    Bug shape this prevents: a save / process module widens a mono
    fluorescence frame to a 3-channel RGB replica via
    ``add_false_color`` before write. The pre-mono-native save path
    used this; the mono-native pipeline keeps the layer as TIFF
    metadata and applies false-color only at the display / encode
    boundary. Bringing ``add_false_color`` back into a save / process
    path bakes false-color into the stored file and breaks downstream
    consumers that expect mono + layer metadata.

    Path scope: any production ``.py``. Allowed call sites are listed
    in ``_CV2_CHANNEL_FALSE_COLOR_BOUNDARY_PATHS`` -- the manual record
    path, protocol video capture, and image_utils itself (the sanctioned
    save-layer exception: the false-color image mode widens 16-bit
    fluorescence to RGB for Windows-Preview color via
    maybe_apply_false_color, which no-ops when the setting is off).
    Test files exempt via ``_is_test_path``.
    """
    if _is_test_path(path):
        return []
    norm = path.replace('\\', '/')
    if norm in _CV2_CHANNEL_FALSE_COLOR_BOUNDARY_PATHS:
        return []
    violations: list[Violation] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        f = node.func
        if (isinstance(f, ast.Attribute) and f.attr == 'add_false_color') or (
            isinstance(f, ast.Name) and f.id == 'add_false_color'
        ):
            pass
        else:
            continue
        boundary_list = ', '.join(sorted(_CV2_CHANNEL_FALSE_COLOR_BOUNDARY_PATHS))
        violations.append(
            Violation(
                path,
                node.lineno,
                node.col_offset,
                'cv2_channel_false_color',
                f'add_false_color callsite outside the display / encode '
                f'boundary. Allowed call sites: {boundary_list}. Mono '
                f'fluorescence saves carry the layer as TIFF metadata; '
                f'widening to RGB at the save / process layer bakes false '
                f'color into the file. Apply false-color at the display / '
                f'encode boundary via image_utils.mono_to_rgb_falsecolor.',
            )
        )
    return violations


_BROKEN_SCOPE_METHODS = frozenset(
    {
        # Methods that were on Lumascope pre-Wave-7 and are now ONLY reachable
        # via a sub-API namespace (scope.motion.X, scope.imaging.X, etc.).
        # Lumascope itself no longer exposes a same-named forwarder, so bare
        # `scope.<name>(...)` raises AttributeError at runtime.
        # Bench-day 2026-05-26 surfaced 68 such calls in
        # etaluma-engineering/.../camera_characterization.py that the test
        # suite missed because every test scope was a MagicMock that silently
        # absorbs any attribute access. This rule catches new occurrences at
        # pre-commit, before they ship.
        #
        # New entries get added here when a method moves off Lumascope onto a
        # sub-API. Whitelist: scope.motion.X / scope.imaging.X / scope.illumination.X /
        # scope.diagnostics.X / scope.capabilities.X / scope.runtime_state.X.
        'move_absolute',
        'move_relative',
        'start_move_absolute',
        'start_move_relative',
        'move_xy',
        'move_xy_by',
        'move_z',
        'move_z_by',
        'start_move_xy',
        'start_move_xy_by',
        'start_move_z',
        'start_move_z_by',
        'get_current_position',
        'get_target_position',
        'get_target_status',
        'set_motor_precision_mode',
        'set_pixel_format',
        'set_frame_size',
        'set_gain',
        'set_gain_db',
        'set_exposure_t',
        'set_exposure_time',
        'set_exposure_ms',
        'get_channels',
        'run_pylon_diagnostic_probe',
    }
)


def _check_rule_35d(tree: ast.AST, path: str) -> list[Violation]:
    """Block bare scope.<method> calls for methods relocated to sub-APIs.

    Wave-7 sub-API decomposition moved camera / motion / diagnostics
    methods off Lumascope onto namespaced sub-APIs (scope.imaging,
    scope.motion, etc.). Lumascope no longer exposes the bare name, so
    `scope.<name>(...)` is an AttributeError at runtime -- but tests
    using MagicMock scopes silently absorb the access. This rule
    AST-greps for the broken-name set on any Attribute access whose
    base resolves to a name 'scope' (matches both bare `scope.X` and
    `<owner>.scope.X` patterns).

    Exempts test files (intentional MagicMock targeting), the lumascope_api/
    package itself (the API surface that defines or forwards these names),
    and this rule-check file. New broken-on-Lumascope names get added to
    `_BROKEN_SCOPE_METHODS` as Wave-7 phases retire more forwarders.

    On the Firmware-repo side, this rule fires primarily on plugin code
    under etaluma-engineering/ that consumes the LVP Lumascope API.
    """
    norm = path.replace('\\', '/')
    if _is_test_path(norm):
        return []
    if '/lumascope_api/' in norm or norm.endswith('lumascope_api.py'):
        return []
    violations: list[Violation] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Attribute):
            continue
        if node.attr not in _BROKEN_SCOPE_METHODS:
            continue
        base = node.value
        # Match `scope.X` (bare) and `<expr>.scope.X` (e.g. self.scope.X,
        # ctx.scope.X, lumaview.scope.X). The base of node is the thing to
        # the left of `.X`; either a Name 'scope' or an Attribute whose
        # .attr is 'scope'.
        is_scope_base = (isinstance(base, ast.Name) and base.id == 'scope') or (
            isinstance(base, ast.Attribute) and base.attr == 'scope'
        )
        if not is_scope_base:
            continue
        violations.append(
            Violation(
                path,
                node.lineno,
                node.col_offset,
                'rule_35d',
                f'bare scope.{node.attr}(...) -- the method moved to a '
                f'sub-API namespace post-Wave-7. Route through '
                f'scope.motion / scope.imaging / scope.illumination / '
                f'scope.diagnostics / scope.capabilities / '
                f'scope.runtime_state as appropriate. Lumascope no '
                f'longer exposes a same-named forwarder; MagicMock scopes '
                f'in tests will silently absorb the access but bench '
                f'hardware raises AttributeError.',
            )
        )
    return violations


def _check_rule_42(source: str, path: str) -> list[Violation]:
    """WARN on `healthy` / `fine` / `within range` in comments without a
    `PERFORMANCE_BUDGETS.md` cite anywhere in the file.

    Rule 42 says calling an observation "healthy" without citing a budget
    row is a Rule 39 violation. This catches the common case in comments;
    commit-message scanning is a future commit-msg-stage hook.
    """
    violations: list[Violation] = []
    if _RULE_42_SUPPRESS.search(source):
        return violations
    for tok in _iter_comments(source):
        m = _RULE_42_TRIGGER.search(tok.string)
        if not m:
            continue
        violations.append(
            Violation(
                path,
                tok.start[0],
                tok.start[1],
                'rule_42',
                f'{m.group(0)!r} in comment without a `PERFORMANCE_BUDGETS.md` '
                'cite; an observation called healthy needs a budget row reference',
                severity='warn',
            )
        )
    return violations


_RULE_45_DOC_RE = re.compile(r'(?:^|/)(?:AUDIT_[^/]+|[^/]*_PLAN[^/]*)\.md$')
_RULE_45_STATUS_RE = re.compile(r'^##[ \t]+Status\b', re.IGNORECASE)


def _is_rule_45_doc(path: str) -> bool:
    """Mechanical proxy for "plan / audit / design / roadmap doc" (Rule 45).

    Fires on docs/ markdown whose basename is AUDIT_* or contains _PLAN
    (FIRMWARE_PLAN, REST_API_PLAN, *_TEST_PLAN, MASTER_PLAN, ...). The
    program reference (PROGRAM_OVERVIEW) is not a tracker: it is the
    definitive description of the program, kept current by editing, with
    no Status to date its facts against, so it is exempt by construction.
    Archived docs under docs/completed/ are exempt -- they are frozen
    records, not live trackers. Handovers are exempt by name: their
    basename used to carry a free-text headline, and one headline
    contained the word PLAN, so the substring match alone is not enough.
    CLAUDE.md, DAILY_LOG, TODO, README, MEMORY, and the hardware reference
    do not match the pattern, so they are exempt by construction.
    """
    norm = path.replace('\\', '/')
    if '/completed/' in norm or '/SESSION_HANDOVER_' in norm:
        return False
    return _RULE_45_DOC_RE.search(norm) is not None


def _status_section_lines(content: str) -> set[int]:
    """1-based line numbers spanned by the doc's `## Status` section.

    The section runs from its `## Status` header to the line before the
    next h2 (`## `) header (or EOF). `### ` subheaders stay inside.
    Empty set if there is no `## Status` header.
    """
    lines = content.splitlines()
    start = None
    for i, ln in enumerate(lines):
        if _RULE_45_STATUS_RE.match(ln):
            start = i
            break
    if start is None:
        return set()
    end = len(lines)
    for j in range(start + 1, len(lines)):
        if lines[j].startswith('## ') and not lines[j].startswith('### '):
            end = j
            break
    return set(range(start + 1, end + 1))


def _check_rule_45(content: str, path: str, added: set[int] | None) -> list[Violation]:
    """Plan/audit docs carry a kept-current Status section (Rule 45).

    Two facets:
      structure (WARN) -- the doc must HAVE a `## Status` section. WARN,
        not block, while the existing missing-Status backlog is normalized
        in a separate reconciliation pass; the warning names the gap.
      freshness (BLOCK) -- when a doc that HAS a Status section is edited
        (staged diff has added/modified lines) but none of them fall inside
        the Status section, the state changed without the Status moving in
        the same commit. Only evaluated when `added` is provided.
    """
    if not _is_rule_45_doc(path):
        return []
    status_lines = _status_section_lines(content)
    if not status_lines:
        return [
            Violation(
                path,
                1,
                0,
                'rule_45',
                'plan/audit doc lacks a `## Status` section; Rule 45 requires '
                'a structured Status section as the first content after the title',
                severity='warn',
            )
        ]
    if added and not (added & status_lines):
        return [
            Violation(
                path,
                min(added),
                0,
                'rule_45',
                'plan/audit doc edited but its `## Status` section was not '
                'touched in the same commit; update Status alongside the '
                'state change (Rule 45)',
            )
        ]
    return []


_DAILY_LOG_ENTRY_RE = re.compile(r'^## \d{4}-\d{2}-\d{2}')
# RETROSPECTIVES shards are top-inserted by four tracks exactly as the log
# is, so they get the same newest-first check.
_DAILY_LOG_RE = re.compile(r'(?:^|/)docs/(?:DAILY_LOG|RETROSPECTIVES)(?:_\d{4}-\d{2})?\.md$')


def _is_daily_log(path: str) -> bool:
    """The narrative session log -- the one doc whose per-entry SHAPE
    (not Status freshness) is checked; each doc check owns the predicate
    that scopes it, and the staged-file collection is their union.
    Matches the frozen docs/DAILY_LOG.md AND the live monthly shards
    (docs/DAILY_LOG_YYYY-MM.md), so the ordering check follows the shard.
    """
    return _DAILY_LOG_RE.search(path.replace('\\', '/')) is not None


def _check_daily_log_frozen(path: str, added: set[int] | None) -> list[Violation]:
    """BLOCK growth of the frozen docs/DAILY_LOG.md.

    The un-suffixed file froze 2026-08-18 so its line-number citations
    stay valid forever; new entries go to the monthly shard. Without
    this gate the freeze is a convention holding back the corpus's most
    instructed append habit. Diff-aware only.
    """
    if not path.replace('\\', '/').endswith('docs/DAILY_LOG.md') or not added:
        return []
    return [
        Violation(
            path,
            min(added),
            0,
            'daily_log_frozen',
            'docs/DAILY_LOG.md is FROZEN (its line-number citations must stay '
            'valid); append the entry to the current monthly shard '
            'docs/DAILY_LOG_<YYYY-MM>.md instead',
        )
    ]


_HANDOVER_RE = re.compile(r'(?:^|/)docs/SESSION_HANDOVER_[^/]+\.md$')
_HEADING_RE = re.compile(r'^#{2,} +(.+?)\s*$')
# Mirrors the H2 lines of the handover block in the handover-close skill's
# Templates section; a rename lands in both or every next close WARNs.
_HANDOVER_SECTIONS = ('Branch tips', 'Next', 'Rulings')
# Rulings holds only a ruling the next session must obey that has no other
# home yet, so most closes have none and the section is absent (Eric,
# 2026-10-16: "i never told you to put rulings in there, unless they are
# critical"); the other two every handover has.
_HANDOVER_REQUIRED = ('Branch tips', 'Next')


def _is_handover(path: str) -> bool:
    """A live session handover (docs/SESSION_HANDOVER_*.md). Archived
    copies under docs/completed/ are frozen history and never checked.
    """
    return _HANDOVER_RE.search(path.replace('\\', '/')) is not None


def _check_handover_shape(content: str, path: str, added: set[int] | None) -> list[Violation]:
    """WARN when a handover gains a heading outside its closed shape, or a
    new handover arrives without Branch tips or Next.

    The handover's length lives in sections the writer adds beside the
    template's ("the three facts a builder will rediscover", "what was
    established"), not in the template's own sections, so the shape is
    closed: the one sentence under the H1, then Branch tips / Next,
    Rulings only when there is one, and nothing deeper. Diff-aware:
    only an ADDED heading line fires, so an old handover left as written
    stays silent; a missing section is reported only when every line of
    the file is added (a new handover), for the same reason. WARN, not
    BLOCK, so the close commit lands and the writer fixes it in the same
    session.
    """
    if not _is_handover(path) or not added:
        return []
    lines = content.splitlines()
    violations: list[Violation] = []
    shape = ' / '.join(_HANDOVER_SECTIONS)
    for ln in sorted(added):
        if ln - 1 >= len(lines):
            continue
        m = _HEADING_RE.match(lines[ln - 1])
        if m and m.group(1) not in _HANDOVER_SECTIONS:
            violations.append(
                Violation(
                    path,
                    ln,
                    0,
                    'handover_shape',
                    f'handover section `{m.group(1)}` is outside the closed shape '
                    f'({shape}); a fact goes to its doc with a pointer in Next, '
                    'a lesson to the RETROSPECTIVES entry',
                    severity='warn',
                )
            )
    if added >= set(range(1, len(lines) + 1)):
        present = {m.group(1) for m in map(_HEADING_RE.match, lines) if m}
        for name in _HANDOVER_REQUIRED:
            if name not in present:
                violations.append(
                    Violation(
                        path,
                        1,
                        0,
                        'handover_shape',
                        f'new handover has no `## {name}` section; the closed shape is {shape}',
                        severity='warn',
                    )
                )
    return violations


# The head under the H1 is one sentence, not a paragraph: a paragraph under a
# ceiling drifts to the ceiling (the 350-word cap of 2026-10-16 halved the
# median once, to about 160 words, and then held it there), and the paragraph
# re-told the DAILY_LOG entry. With a one-sentence head, four of the five live
# handovers of 2026-10-25 weigh 103 to 110 words; the Branch tips table is
# where the rest goes, and the cap is set to bound it.
_HANDOVER_MAX_WORDS = 150


def _check_handover_length(content: str, path: str, added: set[int] | None) -> list[Violation]:
    """WARN when a commit grows a live handover past ``_HANDOVER_MAX_WORDS``.

    Diff-aware like the shape check: a handover this commit does not touch
    stays silent, so an old long one is not re-reported at every commit.
    WARN, not BLOCK, so the close commit lands and the writer trims it in
    the same session; the drift is prose, never a broken build.
    """
    if not _is_handover(path) or not added:
        return []
    words = len(content.split())
    if words <= _HANDOVER_MAX_WORDS:
        return []
    return [
        Violation(
            path,
            1,
            0,
            'handover_length',
            f'handover is {words} words; the shape fits in {_HANDOVER_MAX_WORDS}: '
            'one sentence naming the DAILY_LOG entry, Branch tips as SHAs, the '
            'Next pointer, and a ruling only when the next session must obey one '
            'that has no home yet',
            severity='warn',
        )
    ]


_NEXT_FILE_RE = re.compile(r'(?:^|/)docs/NEXT_[^/]+\.md$')
_NEXT_ROW_RE = re.compile(r'^- \[[ x]\] ')
# A row's tier, in the order a Next file ranks them: the user-facing rows
# needed before 4.0, the other user-facing rows, then the internal ones.
_NEXT_TIERS = ('before 4.0', 'after 4.0', 'internal')
_NEXT_TIER_RE = re.compile(r'^- \[[ x]\] \((' + '|'.join(map(re.escape, _NEXT_TIERS)) + r')\) ')


def _check_next_file_tiers(content: str, path: str, added: set[int] | None) -> list[Violation]:
    """BLOCK a commit to a track's Next file whose rows are untagged or out of tier order.

    Each row starts ``- [ ] (<tier>) `` with a tier from ``_NEXT_TIERS``,
    and no row sits above a row of an earlier tier, so a catchup reading
    the file top to bottom never reaches an after-4.0 row while a
    before-4.0 row remains. The order within a tier is the writer's
    judgment and is not checked. Checked whole on any commit that touches
    the file, since a row moved or added anywhere can break the order;
    an untouched file stays silent.
    """
    if not _NEXT_FILE_RE.search(path.replace('\\', '/')) or not added:
        return []
    violations: list[Violation] = []
    highest = 0
    for ln, line in enumerate(content.splitlines(), start=1):
        if not _NEXT_ROW_RE.match(line):
            continue
        m = _NEXT_TIER_RE.match(line)
        if m is None:
            violations.append(
                Violation(
                    path,
                    ln,
                    0,
                    'next_file_tiers',
                    'Next row has no tier: it starts `- [ ] (<tier>) ` with one of '
                    f'{", ".join(_NEXT_TIERS)}',
                )
            )
            continue
        tier = _NEXT_TIERS.index(m.group(1))
        if tier < highest:
            violations.append(
                Violation(
                    path,
                    ln,
                    0,
                    'next_file_tiers',
                    f'`({m.group(1)})` row sits below a `({_NEXT_TIERS[highest]})` row; '
                    f'a Next file ranks {" > ".join(_NEXT_TIERS)}',
                )
            )
        highest = max(highest, tier)
    return violations


# A catchup reads the whole Next file, so a row is its open step and the
# pointers to where its facts live; a step done, a ruling or the history
# belongs in the plan's Status or the DAILY_LOG.
_NEXT_ROW_MAX_WORDS = 300


def _check_next_row_length(content: str, path: str, added: set[int] | None) -> list[Violation]:
    """WARN on a commit to a track's Next file holding a row over ``_NEXT_ROW_MAX_WORDS`` words.

    Checked whole on any commit that touches the file, as the tiers are, so
    a row grown at an earlier close is named at the next one; an untouched
    file stays silent. WARN, not BLOCK: a block makes a close cut a row's
    facts to land, and a fact that lives only in its row is lost.
    """
    if not _NEXT_FILE_RE.search(path.replace('\\', '/')) or not added:
        return []
    violations: list[Violation] = []
    for ln, line in enumerate(content.splitlines(), start=1):
        if not _NEXT_ROW_RE.match(line):
            continue
        words = len(line.split())
        if words > _NEXT_ROW_MAX_WORDS:
            violations.append(
                Violation(
                    path,
                    ln,
                    0,
                    'next_row_length',
                    f'Next row is {words} words, over {_NEXT_ROW_MAX_WORDS}: keep its open step and '
                    'pointers; move done steps, rulings and history to the plan or the DAILY_LOG',
                    severity='warn',
                )
            )
    return violations


def _check_daily_log_ordering(content: str, path: str) -> list[Violation]:
    """BLOCK a DAILY_LOG or RETROSPECTIVES shard whose entry dates are not newest-first.

    The shard header promises newest-at-top; four recurrences of
    bottom-appended entries outlived that prose, and the Rulings check
    examines only the top entry, so a bottom-append also dodged it
    silently. Whole-file on purpose: a bottom-append IS an out-of-order
    date pair wherever the staged diff landed. Frozen DAILY_LOG.md is
    exempt (its history predates newest-first and cannot grow anyway).

    An entry dated after today is refused too: once at the top, it makes
    every true-dated entry after it an older date above a newer one, and
    its heading is an entry's identity, so it can never be corrected.
    """
    p = path.replace('\\', '/')
    if not _is_daily_log(p) or p.endswith('docs/DAILY_LOG.md'):
        return []
    today = datetime.date.today().isoformat()
    violations: list[Violation] = []
    prev: tuple[str, int] | None = None  # (date, lineno) of the entry above
    for lineno, line in enumerate(content.splitlines(), start=1):
        if not _DAILY_LOG_ENTRY_RE.match(line):
            continue
        date = line[3:13]
        if date > today:
            violations.append(
                Violation(
                    path,
                    lineno,
                    0,
                    'daily_log_ordering',
                    f'{p.rsplit("/", 1)[-1]}: the {date} entry is dated after today '
                    f'(`date` says {today}); date an entry by the day it is written',
                )
            )
        elif prev is not None and date > prev[0]:
            violations.append(
                Violation(
                    path,
                    lineno,
                    0,
                    'daily_log_ordering',
                    f'{p.rsplit("/", 1)[-1]} entries are newest-first: the '
                    f'{date} entry sits below the older {prev[0]} entry (line '
                    f'{prev[1]}); insert new entries at the TOP, directly '
                    'under the header block',
                )
            )
        prev = (date, lineno)
    return violations


def _entry_keys(content: str) -> Counter[str]:
    """The identity of each shard entry: its heading up to the first colon
    (date, track, session), so a reworded headline is the same entry and
    only a vanished one counts. A Counter, because two closes of one track
    on one day can share a key."""
    keys: Counter[str] = Counter()
    for line in content.splitlines():
        if _DAILY_LOG_ENTRY_RE.match(line):
            keys[line.split(':', 1)[0].rstrip()] += 1
    return keys


def _check_daily_log_entries_kept(content: str, path: str, previous: str | None) -> list[Violation]:
    """BLOCK a shard commit that loses an entry the previous revision had.

    Every close prepends its entry with a freshly written command, four
    tracks a day; one of them opened the file for writing before reading
    it, which truncates the file first, so the committed shard was the
    new entry alone and the ordering check saw a valid newest-first file
    of one entry. Only what the commit REMOVES tells the two apart.
    `previous` is the shard as the parent revision has it; None means
    there is no parent copy (a new shard, or no diff context), and the
    check has nothing to compare.
    """
    p = path.replace('\\', '/')
    if previous is None or not _is_daily_log(p) or p.endswith('docs/DAILY_LOG.md'):
        return []
    missing = _entry_keys(previous) - _entry_keys(content)
    if not missing:
        return []
    lost = sum(missing.values())
    first = next(iter(missing))
    return [
        Violation(
            path,
            1,
            0,
            'daily_log_entries_kept',
            f'{p.rsplit("/", 1)[-1]} loses {lost} entr{"y" if lost == 1 else "ies"} '
            f'the previous revision has (first: `{first}`); a close PREPENDS '
            'its entry -- read the file before opening it for writing',
        )
    ]


def _merge_in_progress() -> bool:
    """True while a merge is being concluded.

    A merge commit authors no lines. Every line it stages came from the
    commits being merged, each of which faced this gate on its own branch.
    The staged diff against HEAD is nonetheless the union of the whole
    incoming stack, so a diff-aware ratchet reads that union as freshly
    written code -- and a ratchet adopted partway along a branch then
    demands the entire backlog beneath it, which is the one demand it
    promises never to make. Conflict resolutions are authored here, but
    the merge playbook reviews those hunk by hunk.
    """
    try:
        git_dir = subprocess.run(
            ['git', 'rev-parse', '--git-dir'],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (subprocess.CalledProcessError, OSError):
        return False
    return (Path(git_dir) / 'MERGE_HEAD').exists()


_RULE_37_ARG_EXEMPT = {'self', 'cls'}


def _is_rule_37_path(path: str) -> bool:
    """Rule 37's stated scope: src/_lumascope/modules/, src/_lumascope/drivers/, top-level scripts."""
    p = path.replace('\\', '/')
    if p.startswith(('src/_lumascope/modules/', 'src/_lumascope/drivers/')):
        return True
    return '/' not in p and p.endswith('.py')


def _check_rule_37(content: str, path: str, added: set[int] | None) -> list[Violation]:
    """BLOCK an added-or-touched public function missing type hints.

    The Rule 37 ratchet (RULED 2026-08-24; built at the 2026-08-31 pass):
    prose was not landing -- new public functions shipped untyped at the
    same ~20% rate as the legacy backlog. Fails ONLY on a public function
    whose span intersects the staged diff; the legacy backlog is never
    demanded, so this check is diff-aware only (no added lines -> no
    violations, including under --all). Scope is the rule's own text:
    src/_lumascope/modules/, src/_lumascope/drivers/, top-level scripts; underscore helpers (dunders
    included) exempt. Named params need annotations (self/cls and bare
    *args/**kwargs exempt) and the return needs one. Nested functions are
    not public surfaces.
    """
    if not added or not _is_rule_37_path(path):
        return []
    try:
        tree = ast.parse(content, filename=path)
    except SyntaxError:
        return []  # the parse violation is already reported by check_source

    def surface_functions(body):
        for node in body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                yield node
            elif isinstance(node, ast.ClassDef):
                yield from surface_functions(node.body)

    violations: list[Violation] = []
    for fn in surface_functions(tree.body):
        if fn.name.startswith('_'):
            continue
        span = set(range(fn.lineno, (fn.end_lineno or fn.lineno) + 1))
        if not (span & added):
            continue
        a = fn.args
        untyped = [
            arg.arg
            for arg in (a.posonlyargs + a.args + a.kwonlyargs)
            if arg.annotation is None and arg.arg not in _RULE_37_ARG_EXEMPT
        ]
        missing_return = fn.returns is None
        if not untyped and not missing_return:
            continue
        parts = []
        if untyped:
            parts.append('untyped param(s) ' + ', '.join(untyped))
        if missing_return:
            parts.append('no return annotation')
        violations.append(
            Violation(
                path,
                fn.lineno,
                0,
                'rule_37',
                f'public function `{fn.name}` touched by this commit has '
                + ' and '.join(parts)
                + ' (Rule 37 ratchet: functions a commit adds or touches are '
                'fully hinted; the untouched legacy backlog is never demanded)',
            )
        )
    return violations


def check_source(content: str, path: str, *, cv2_channel: bool = True) -> list[Violation]:
    """Run the .py rule checks against one source file's content.

    `cv2_channel` gates the LVP-only false-color / channel-order family;
    main() passes the repo map's value, and the default keeps direct
    callers (tests) on the full check set.
    """
    violations: list[Violation] = []
    # Rule 24 is text-scan only -- run regardless of AST parseability.
    violations.extend(_check_rule_24(content, path))
    try:
        tree = ast.parse(content, filename=path)
    except SyntaxError as e:
        violations.append(
            Violation(
                path,
                e.lineno or 1,
                e.offset or 0,
                'parse',
                f'could not parse: {e.msg}',
            )
        )
    else:
        violations.extend(_check_rule_28(tree, path))
        violations.extend(_check_rule_27d(tree, content, path))
        if cv2_channel:
            violations.extend(_check_cv2_channel_io(tree, path))
            violations.extend(_check_cv2_channel_false_color(tree, path))
            violations.extend(_check_tifffile_one_importer(tree, path))
        violations.extend(_check_rule_35d(tree, path))
    violations.extend(_check_rule_27a(content, path))
    violations.extend(_check_rule_27b(content, path))
    violations.extend(_check_rule_42(content, path))
    return violations


def check_doc(
    content: str, path: str, added: set[int] | None, previous: str | None = None
) -> list[Violation]:
    """Run the doc-status checks against one markdown file's content.

    `previous` is the parent revision's copy of the file, for the checks
    that look at what a commit removes; None where no parent copy exists.
    """
    violations: list[Violation] = []
    violations.extend(_check_rule_45(content, path, added))
    violations.extend(_check_daily_log_frozen(path, added))
    violations.extend(_check_daily_log_ordering(content, path))
    violations.extend(_check_daily_log_entries_kept(content, path, previous))
    violations.extend(_check_handover_shape(content, path, added))
    violations.extend(_check_handover_length(content, path, added))
    violations.extend(_check_next_file_tiers(content, path, added))
    violations.extend(_check_next_row_length(content, path, added))
    return violations


@dataclass(frozen=True)
class _StagedEntry:
    """A path the commit adds, changes or renames into, with the path HEAD
    holds it at: itself when changed, the source when renamed, None when
    added. A renamed file's added lines and committed copy are read from
    that pair, so the lines it carried from the old path are not new."""

    path: str
    head_path: str | None
    pure_rename: bool


def _staged_entries() -> list[_StagedEntry]:
    """Every path entering the commit; deletions and rename sources are not
    entries. `-M` makes rename detection independent of the user's
    `diff.renames`, and `-z` keeps a non-ASCII path unquoted, so it still
    matches its suffix."""
    out = subprocess.check_output(
        ['git', 'diff', '--cached', '--name-status', '-M', '-z', '--diff-filter=AMR'],
        text=True,
    )
    fields = out.split('\0')[:-1]
    entries: list[_StagedEntry] = []
    i = 0
    while i < len(fields):
        status = fields[i]
        if status.startswith('R'):
            entries.append(_StagedEntry(fields[i + 2], fields[i + 1], status == 'R100'))
            i += 3
        else:
            path = fields[i + 1]
            entries.append(_StagedEntry(path, path if status == 'M' else None, False))
            i += 2
    return entries


def _staged_files(entries: list[_StagedEntry], suffix: str) -> list[_StagedEntry]:
    """The entries whose content the checks read: a pure rename changes no
    line, so it is checked as an in-place commit that changes nothing."""
    return [e for e in entries if e.path.endswith(suffix) and not e.pure_rename]


def _check_build_untracked(paths: list[str]) -> list[Violation]:
    """BLOCK a commit that puts anything under build/.

    build/ is local: bench evidence, pass reports, skeptic clones, the
    MicroPython source and toolchain. The convention held it out of the
    repo in prose only, and 1,020 files got in over five months; sources,
    images and curated vendor docs that had landed there were moved to
    boards/, tools/ and docs/reference/vendor/ when the directory was
    untracked; bench records worth keeping are promoted to docs/reference/.
    One violation names the first path and the count.
    """
    inside = [p for p in paths if p.replace('\\', '/').startswith('build/')]
    if not inside:
        return []
    return [
        Violation(
            inside[0],
            1,
            0,
            'build_untracked',
            f'{len(inside)} staged path(s) under build/ (first: {inside[0]}); build/ is '
            'local and never committed -- sources go to boards/ or tools/, curated '
            'vendor docs and kept bench records to docs/reference/, the rest stays on disk',
        )
    ]


_CHECKER_PATH = 'tools/check_rules.py'


def sibling_checkout(sibling_dir: str, top: Path) -> Path:
    """The other repo's checkout beside `top` carrying `top`'s own track
    suffix: `<other>-<track>` beside `<repo>-<track>`, the bare `<other>`
    beside the bare checkout.

    Every track commits in its own worktree, `<repo>-<track>`, and the
    shared checkouts move only when someone pulls a pushed trunk, so what
    a track reads of the other repo is its own sibling worktree, the tree
    it commits the same concern in. The one rule serves the checker's
    mirror witness here and, in Firmware, every test, probe and tool that
    imports LumaViewPro (`tools/lvp_checkout.py`): reading the shared
    checkout instead made two concerns land as one Firmware commit, with
    that checkout's tree dirtied to clear the block, and ran a worktree's
    tests against production code 17 commits behind its trunk.
    """
    suffix = top.name[top.name.index('-') :] if '-' in top.name else ''
    return top.parent / f'{sibling_dir}{suffix}'


def _sibling_checker(sibling_dir: str) -> Path:
    """The other repo's copy of this checker, in the checkout `sibling_checkout`
    names beside the one this process runs in. The two repos share the
    checker by copy, and the copies drifted twice before the witness."""
    top = Path(subprocess.check_output(['git', 'rev-parse', '--show-toplevel'], text=True).strip())
    return sibling_checkout(sibling_dir, top) / _CHECKER_PATH


def _check_sibling_copy(staged: str, sibling: Path) -> list[Violation]:
    if not sibling.is_file():
        return [
            Violation(
                _CHECKER_PATH,
                1,
                1,
                'sibling_copy',
                f'no copy at {sibling}; the checker is one file in both repos and its '
                "witness is the other repo's checkout with this one's track suffix: "
                'add or move that worktree there before committing',
            )
        ]
    if staged == sibling.read_text(encoding='utf-8'):
        return []
    return [
        Violation(
            _CHECKER_PATH,
            1,
            1,
            'sibling_copy',
            f'differs from {sibling}; the checker is one file in both repos: copy the '
            'staged file there and commit it there as the same concern',
        )
    ]


def _read_staged_content(path: str) -> str:
    return subprocess.check_output(['git', 'show', f':{path}'], text=True)


def _read_head_content(path: str | None) -> str | None:
    """The committed copy the staged one replaces; None when HEAD has no
    such file (a new file, or an unborn branch)."""
    if path is None:
        return None
    try:
        return subprocess.check_output(
            ['git', 'show', f'HEAD:{path}'], text=True, stderr=subprocess.DEVNULL
        )
    except subprocess.CalledProcessError:
        return None


_HUNK_HEADER = re.compile(r'^@@ -\d+(?:,\d+)? \+(\d+)(?:,(\d+))? @@')


def _added_lines(entry: _StagedEntry) -> set[int]:
    """Return the set of line numbers added (or modified) in the entry's staged diff.

    Uses --unified=0 so the diff has no context lines; every '+' in the diff
    body corresponds to a line in the new file. Both paths of a rename are
    named: given the destination alone, git shows the whole file as added.
    """
    paths = [entry.path] if entry.head_path in (None, entry.path) else [entry.head_path, entry.path]
    out = subprocess.check_output(
        ['git', 'diff', '--cached', '--unified=0', '-M', '--', *paths],
        text=True,
    )
    added: set[int] = set()
    cur_new = 0
    for line in out.splitlines():
        if line.startswith('@@'):
            m = _HUNK_HEADER.match(line)
            if m:
                cur_new = int(m.group(1))
            continue
        if line.startswith('+++') or line.startswith('---'):
            continue
        if line.startswith('+'):
            added.add(cur_new)
            cur_new += 1
        elif line.startswith('-'):
            continue
        else:
            cur_new += 1
    return added


def _filter_to_added(violations: list[Violation], added: set[int]) -> list[Violation]:
    return [v for v in violations if v.line in added]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split('\n', 1)[0])
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument('--staged', action='store_true', help='check staged content')
    src.add_argument('--paths', nargs='+', help='explicit file paths to check')
    parser.add_argument(
        '--all',
        action='store_true',
        help='flag every violation (default with --staged: only NEW lines)',
    )
    args = parser.parse_args(argv)

    config = _repo_config()
    violations: list[Violation] = []

    if args.staged:
        merging = _merge_in_progress()
        entries = _staged_entries()
        entering = [e.path for e in entries]
        violations.extend(_check_build_untracked(entering))
        if _CHECKER_PATH in entering:
            violations.extend(
                _check_sibling_copy(
                    _read_staged_content(_CHECKER_PATH), _sibling_checker(config['sibling'])
                )
            )
        for e in _staged_files(entries, '.py'):
            p = e.path
            try:
                content = _read_staged_content(p)
            except subprocess.CalledProcessError:
                continue
            file_violations = check_source(content, p, cv2_channel=config['cv2_channel'])
            if not args.all:
                added = _added_lines(e)
                file_violations = _filter_to_added(file_violations, added)
            violations.extend(file_violations)
            if config.get('rule_37') and not merging:
                # Diff-aware by design (backlog never demanded), so it does
                # its own line-range logic like the doc checks.
                violations.extend(_check_rule_37(content, p, _added_lines(e)))
        if config['kv_ascii']:
            for e in _staged_files(entries, '.kv'):
                p = e.path
                try:
                    content = _read_staged_content(p)
                except subprocess.CalledProcessError:
                    continue
                file_violations = _check_rule_24_kv(content, p)
                if not args.all:
                    added = _added_lines(e)
                    file_violations = _filter_to_added(file_violations, added)
                violations.extend(file_violations)
        if config['doc_status']:
            # Every staged markdown file goes to check_doc: each doc check
            # names the files it governs, so a second list here would drop
            # a check whose files it forgot.
            for e in _staged_files(entries, '.md'):
                p = e.path
                try:
                    content = _read_staged_content(p)
                except subprocess.CalledProcessError:
                    continue
                # The doc checks are diff-aware (freshness) and content-aware
                # (structure); they do their own line-range filtering, so they
                # are not subject to the --all / added-line filter above.
                violations.extend(
                    check_doc(content, p, _added_lines(e), _read_head_content(e.head_path))
                )
    else:
        for p in args.paths or []:
            try:
                content = Path(p).read_text(encoding='utf-8', errors='replace')
            except OSError as e:
                print(f'{p}: cannot read: {e}', file=sys.stderr)
                continue
            if p.endswith('.kv'):
                if config['kv_ascii']:
                    violations.extend(_check_rule_24_kv(content, p))
            elif p.endswith('.md'):
                # Structural-only in --paths mode (no diff available).
                if config['doc_status']:
                    violations.extend(check_doc(content, p, None))
            else:
                violations.extend(check_source(content, p, cv2_channel=config['cv2_channel']))

    if not violations:
        return 0

    blocks = [v for v in violations if v.severity == 'block']
    warns = [v for v in violations if v.severity == 'warn']

    if blocks:
        print(f'\n{len(blocks)} rule violation(s) found:\n', file=sys.stderr)
        for v in blocks:
            print(v.format(), file=sys.stderr)

    if warns:
        print(f'\n{len(warns)} rule warning(s):\n', file=sys.stderr)
        for v in warns:
            print(v.format(), file=sys.stderr)

    print('', file=sys.stderr)
    if blocks:
        print('See .claude/rules/ for the mechanically enforced rules.', file=sys.stderr)
        print('To bypass (NOT recommended): git commit --no-verify', file=sys.stderr)
        return 1
    print('Warnings only; commit allowed.', file=sys.stderr)
    return 0


if __name__ == '__main__':
    sys.exit(main())
