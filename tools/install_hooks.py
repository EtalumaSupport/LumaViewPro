#!/usr/bin/env python3
"""Install / uninstall the pre-commit hook in this git repo.

The hook delegates to ``tools/check_rules.py --staged`` so every commit
runs the mechanical CLAUDE.md rule checks before the commit lands.

LVP-specific: the managed hook ALSO runs the no-quick-fix judge on the
staged production change, judged whole, when a Claude Code session names one
(COMMIT_JUDGE; a terminal commit and a merge commit are not judged),
and bumps version.txt (timestamp + commit GUID) after everything else
passes, replacing the standalone version-bump hook that lived in LVP
previously. Order is intentional: rule check first so a violation fails
fast, the paid judge after the free gates, and version.txt isn't touched
on a doomed commit.

The tests under tests/guards/ are not run here. Every push to the trunk
runs the quick ones in its suite, and the push gate (~/.claude
hooks/shipping_push_gate.sh) refuses a trunk push without that suite
green at the commit it pushes; GitHub runs every one at the push. A
per-commit copy cost about 100 s a commit.

Modes:

    python tools/install_hooks.py --install
    python tools/install_hooks.py --uninstall
    python tools/install_hooks.py --dry-run   # scan whole repo, no install

Idempotent: ``--install`` against a hook this tool previously wrote
overwrites it. Against a hook this tool did NOT write (no marker), the
install refuses and asks the user to integrate manually -- repos that
already have a pre-commit hook (e.g. the standalone version.txt hook
LVP shipped before this integration) need conscious replacement, not
silent clobber.

The dry-run mode is the punch-list generator: it scans every .py file
under the repo and reports violations regardless of staged state, so a
fresh install on a repo with pre-existing violations gives a concrete
cleanup list instead of failing on the first commit.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

_HOOK_MARKER = '# managed by tools/install_hooks.py (CLAUDE.md Rule 31)'

# The one writer of version.txt, embedded in the pre-commit hook; nothing
# else in it writes the file. Expects $VERSION_FILE set and present. It
# names no branch: a commit made from a detached worktree, as every track's
# are, cannot know the branch it is going to, and a branch line kept the
# name the worktree inherited (`fx2/stage4` on 30 of 40 trunk commits,
# 2026-10-08). The GUID finds the commit, and the commit its branches.
_STAMP_BLOCK = """VERSION=$(head -1 "$VERSION_FILE")
TIMESTAMP=$(date "+%Y-%m-%d %H:%M")
GUID=$(python3 -c "import uuid; print(uuid.uuid4().hex[:8])" 2>/dev/null \\
    || openssl rand -hex 4 2>/dev/null \\
    || echo "nogenuid")
printf "%s\\n%s\\n%s\\n" "$VERSION" "$TIMESTAMP" "$GUID" > "$VERSION_FILE"
git add "$VERSION_FILE"
"""

# The no-quick-fix judge on the staged production change, judged whole. Only a Claude Code
# session names a judge (its settings set COMMIT_JUDGE), so a terminal
# commit is not judged; a merge commit is not judged either (Eric,
# 2026-10-03): the commits it carries were judged when made, and the stage
# would otherwise read the whole incoming side, 95 to 201 hunks on the real
# trunk merges. The subshell keeps pipefail local: a git diff that fails
# must refuse the commit, not hand the judge an empty diff, which it reads
# as nothing to judge. The flags make the diff the stage's own whatever the
# session's git configuration says: --text --no-textconv against a -diff
# attribute or a textconv, -M against diff.renames, the prefixes against
# diff.noprefix, GIT_DIFF_OPTS unset against a context override. -W shows
# the whole enclosing function of every hunk (the def, from .gitattributes'
# `*.py diff=python`): three lines of context hid a refusal a few lines up
# or the call below whose callee refuses, and the judge read a deleted
# sentinel answer as a deleted guard (triage, 2026-10-15; Eric: "it isn't
# looking at a big enough scope"). Measured on the twelve trunk commits
# before it: 1.3x to 4.3x the payload, the largest 101 KB to 289 KB, which
# the judge read and answered in seconds. --color=always with
# --color-moved=blocks and the two moved colours pinned is read by the
# stage for one thing: a block git finds removed in one place and added
# byte for byte in another is one marker line to the judge, not two copies
# (a 191-file move of camera members was 840 KB with every moved body shown
# twice, and the model answered "Prompt is too long"; collapsed, 512 KB,
# judged in 43 s, a band-aid planted at either end denied 4 of 4 cold runs;
# primary, 2026-10-18). An amend
# replaces HEAD, so the commit it produces is the index against HEAD's
# parent, and that is what the judge reads; git tells a hook nothing about
# an amend, but the hook's parent process is the `git commit` itself and
# its command line carries the flag. The index against HEAD alone is the
# amend's delta, and a delta that only removes lines reads as a guard
# deleted even when the same commit keeps the refusal a few lines away
# (triage, 2026-10-14). A `--amend` inside a message widens the read to the
# whole commit, which is harmless; a root commit has no parent and keeps
# HEAD. An amend of a merge commit is not judged, as the merge is not:
# against its first parent it is the whole merged branch, more than the
# judge reads, and its own change is read at the push as a merge's
# resolution is.
_JUDGE_STAGE = """if [ -n "${COMMIT_JUDGE:-}" ]; then
    if git rev-parse -q --verify MERGE_HEAD >/dev/null 2>&1; then
        echo "pre-commit: merge commit, not judged by the no-quick-fix judge (Eric, 2026-10-03)" >&2
    else
        JUDGE_BASE=HEAD
        case " $(ps -o command= -p "$PPID" 2>/dev/null) " in
            *" --amend "*)
                if git rev-parse -q --verify 'HEAD^2' >/dev/null 2>&1; then JUDGE_BASE=''
                elif git rev-parse -q --verify 'HEAD^' >/dev/null 2>&1; then JUDGE_BASE='HEAD^'; fi ;;
        esac
        if [ -z "$JUDGE_BASE" ]; then
            echo "pre-commit: amend of a merge commit, not judged by the no-quick-fix judge, as the merge is not" >&2
        else
        (
            set -o pipefail
            unset GIT_DIFF_OPTS
            git -c color.diff.oldMoved='bold magenta' -c color.diff.newMoved='bold cyan' \\
                diff --cached --color=always --color-moved=blocks --no-ext-diff --text --no-textconv -M --src-prefix=a/ --dst-prefix=b/ -U3 -W "$JUDGE_BASE" -- '*.py' \\
                | "$COMMIT_JUDGE" --repo "$REPO_ROOT"
        ) || exit 1
        fi
    fi
fi
"""

_HOOK_SCRIPT = f"""#!/usr/bin/env bash
{_HOOK_MARKER}
# Mechanical Rule 24 / 27 / 28 pre-commit gate + ruff + the
# no-quick-fix judge (sessions only) + version.txt bump. Edit
# tools/check_rules.py to change the checks; do NOT edit this hook directly
# (re-running tools/install_hooks.py --install will overwrite).
set -e
REPO_ROOT="$(git rev-parse --show-toplevel)"

# Rule 31 mechanical gate (fail fast on Rule 24 / 27 / 28 violations
# in staged lines before any other hook side-effects). Skip gracefully on
# branches that predate the check_rules.py port (e.g. main) so the gate's
# absence never blocks a commit there.
if [ -f "$REPO_ROOT/tools/check_rules.py" ]; then
    python3 "$REPO_ROOT/tools/check_rules.py" --staged
else
    echo "pre-commit: tools/check_rules.py absent on this branch -- skipping rule gate" >&2
fi

# Ruff gate (zero-tolerance) on the INDEX: each staged .py is read from
# the index (git show :path), so a file formatted after staging, or
# partially staged, is judged as it will be committed, not as it sits
# in the working tree. The absolute --stdin-filename keeps pyproject's
# per-file-ignores and [tool.ruff.format].exclude binding; --force-exclude
# keeps the top-level exclude lists binding for stdin. Skips, and says so,
# when ruff is unavailable so branches without it never block.
if python3 -m ruff --version >/dev/null 2>&1; then
    while IFS= read -r -d '' f; do
        if ! git show ":$f" | python3 -m ruff check --force-exclude --stdin-filename "$REPO_ROOT/$f" -; then
            echo "pre-commit: ruff check found issues in staged $f -- fix them or add a justified '# noqa: <RULE>' line" >&2
            exit 1
        fi
        if ! git show ":$f" | python3 -m ruff format --check --force-exclude --stdin-filename "$REPO_ROOT/$f" - >/dev/null; then
            echo "pre-commit: ruff format drift in staged $f -- run python3 -m ruff format on it, then restage" >&2
            exit 1
        fi
    done < <(git diff --cached --name-only --diff-filter=ACMR -z -- '*.py')
else
    echo "pre-commit: ruff not importable by $(command -v python3) -- skipping the ruff gate; staged .py files were NOT linted" >&2
fi

{_JUDGE_STAGE}
# version.txt refresh (LVP-specific). 3-line format:
#   Line 1: release moniker (manual bump on promotion; path-safe)
#   Line 2: commit timestamp (this hook rewrites)
#   Line 3: COMMIT GUID -- random per commit, embedded IN the commit
#           that produces it. Sidesteps the SHA chicken-and-egg: the
#           GUID does not need to match the resulting SHA; a unique
#           tag per commit is enough for log triage. Lookup via:
#               git log -S "<guid>" -- version.txt
# The stamp block below is version.txt's only writer. The BUILD ID lives in its own
# build_id.txt, written by scripts/appBuild/build.ps1, and identifies a
# build event rather than a commit. The two shared this file until a
# build-time rewrite left a byte-order mark on line 1 -- and line 1 is
# not a diagnostic: it names the user's Documents data folder and is
# stamped into every saved image's TIFF Software tag, so the mark cost
# every image save until the writers were separated.
# Line 2 gives triage a timestamp for bench bundles; line 3 gives an
# exact commit lookup that works in any distribution (ZIP, clone,
# installer alike) without depending on GitHub or git archive
# substitution; build_id.txt separates "which build" from "which
# commit", which line 3 alone cannot do -- rebuilding one SHA produces
# identical lines 1-3, so builds that differ only in bundled inputs
# were previously indistinguishable in the banner.
VERSION_FILE="$REPO_ROOT/version.txt"
if [ -f "$VERSION_FILE" ]; then
{_STAMP_BLOCK}else
    echo "pre-commit: version.txt absent on this branch -- skipping the version stamp" >&2
fi
"""

# Directories whose .py files are not subject to the rule check.
_EXCLUDE_DIR_NAMES = frozenset(
    {
        '.git',
        '__pycache__',
        'build',
        'dist',
        'venv',
        '.venv',
        'env',
        '.env',
        'node_modules',
        'completed',
    }
)


def _hooks_dir() -> Path:
    """Return the hooks directory git actually reads.

    From a linked worktree ``--git-dir`` is ``.git/worktrees/<name>``, and a
    hook written under it is never executed: git reads hooks from the
    common directory. ``--git-path hooks`` resolves to that directory
    from the main checkout and every worktree alike.
    """
    out = subprocess.check_output(['git', 'rev-parse', '--git-path', 'hooks'], text=True).strip()
    return Path(out).resolve()


def _repo_root() -> Path:
    out = subprocess.check_output(['git', 'rev-parse', '--show-toplevel'], text=True).strip()
    return Path(out).resolve()


def _managed_hooks() -> list[tuple[Path, str]]:
    return [(_hooks_dir() / 'pre-commit', _HOOK_SCRIPT)]


def _remove_retired_hooks() -> None:
    """Remove a post-merge hook this tool installed, which no longer exists.

    It restamped version.txt's branch line after a merge, and the file names
    no branch now. Left installed, its old stamp would write the line back on
    every merge. One this tool did not write is left alone.
    """
    hook = _hooks_dir() / 'post-merge'
    if hook.exists() and _HOOK_MARKER in hook.read_text(encoding='utf-8', errors='replace'):
        hook.unlink()
        print(f'Removed the retired post-merge hook at {hook}')


def install() -> int:
    for hook, _script in _managed_hooks():
        if hook.exists():
            existing = hook.read_text(encoding='utf-8', errors='replace')
            if _HOOK_MARKER not in existing:
                print(
                    f'ERROR: {hook} already exists and was not installed by '
                    f'this tool.\n'
                    f'  Refusing to overwrite. Move the existing hook aside and '
                    f're-run --install.',
                    file=sys.stderr,
                )
                return 2
    for hook, script in _managed_hooks():
        hook.parent.mkdir(parents=True, exist_ok=True)
        hook.write_text(script, encoding='utf-8')
        hook.chmod(0o755)
        print(f'Installed {hook.name} hook at {hook}')
    _remove_retired_hooks()
    print('  pre-commit delegates to tools/check_rules.py --staged, runs ruff on the index,')
    print('  judges the staged production change whole when the session sets')
    print('  COMMIT_JUDGE, then stamps version.txt.')
    print('  To bypass for one commit: git commit --no-verify')
    print('  To remove: tools/install_hooks.py --uninstall')
    return 0


def uninstall() -> int:
    rc = 0
    for hook, _script in _managed_hooks():
        if not hook.exists():
            print(f'No {hook.name} hook at {hook}; nothing to uninstall.')
            continue
        existing = hook.read_text(encoding='utf-8', errors='replace')
        if _HOOK_MARKER not in existing:
            print(
                f'ERROR: {hook} exists but was not installed by this tool.\n'
                f'  Refusing to remove. Inspect manually.',
                file=sys.stderr,
            )
            rc = 2
            continue
        hook.unlink()
        print(f'Removed {hook.name} hook at {hook}')
    _remove_retired_hooks()
    return rc


def _walk_python_files(root: Path) -> list[Path]:
    out: list[Path] = []
    stack = [root]
    while stack:
        d = stack.pop()
        try:
            entries = list(d.iterdir())
        except OSError:
            continue
        for entry in entries:
            if entry.is_dir():
                if entry.name in _EXCLUDE_DIR_NAMES:
                    continue
                if entry.name.startswith('.') and entry.name != '.':
                    continue
                stack.append(entry)
            elif entry.is_file() and entry.suffix == '.py':
                out.append(entry)
    out.sort()
    return out


def dry_run() -> int:
    """Scan every .py file in the repo and report violations.

    Uses tools/check_rules.py --paths so the same rule logic runs for
    both modes. Prints the file:line:rule list to stderr; returns 1
    if any violations found, 0 otherwise.
    """
    root = _repo_root()
    files = _walk_python_files(root)
    if not files:
        print('No .py files found.')
        return 0
    rel_paths = [str(f.relative_to(root)) for f in files]
    checker = root / 'tools' / 'check_rules.py'
    if not checker.exists():
        print(f'ERROR: {checker} not found.', file=sys.stderr)
        return 2
    print(f'Scanning {len(rel_paths)} Python file(s) under {root}')
    rc = subprocess.run(
        [sys.executable, str(checker), '--paths', *rel_paths],
        cwd=root,
    ).returncode
    if rc == 0:
        print('No Rule 24 / 27 / 28 violations found.')
    else:
        print(
            '\n(Above violations are the cleanup punch list. The hook '
            'only blocks NEW violations on staged lines by default; '
            'pre-existing violations like these are surfaced here for '
            'visibility but do not block commits.)'
        )
    return rc


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split('\n', 1)[0])
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--install', action='store_true', help='install pre-commit hook')
    mode.add_argument(
        '--uninstall', action='store_true', help='remove the hook installed by this tool'
    )
    mode.add_argument(
        '--dry-run', action='store_true', help='scan whole repo for violations; do not install'
    )
    args = parser.parse_args(argv)

    if args.install:
        return install()
    if args.uninstall:
        return uninstall()
    if args.dry_run:
        return dry_run()
    return 0


if __name__ == '__main__':
    sys.exit(main())
